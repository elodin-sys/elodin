use arrow::{
    array::{
        Array, ArrayRef, ArrowPrimitiveType, BooleanArray, BooleanBufferBuilder,
        FixedSizeListArray, Int32Array, NullBufferBuilder, PrimitiveArray, RecordBatch,
        TimestampMicrosecondArray,
    },
    buffer::{BooleanBuffer, Buffer, ScalarBuffer},
    compute,
    datatypes::*,
};
use datafusion::{
    catalog::{SchemaProvider, TableProvider, streaming::StreamingTable},
    datasource::MemTable,
    execution::RecordBatchStream,
    physical_plan::streaming::PartitionStream,
    prelude::SessionContext,
};
use futures_lite::{Stream, StreamExt};
use impeller::types::{PrimType, Timestamp};
use impeller_wkt::ArchiveFormat;
use std::{
    collections::HashMap,
    fs::File,
    io,
    ops::{Bound, RangeBounds},
    path::{Path, PathBuf},
    pin::Pin,
    ptr::NonNull,
    sync::Arc,
    task::{Context, Poll},
};
use tracing::{error, info, warn};
use zerocopy::{Immutable, IntoBytes};

/// Sanitize a string to be a valid SQL table name.
/// Replaces invalid characters (like '.', '>', '<', '-', etc.) with underscores.
pub fn sanitize_sql_table_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

use crate::{Component, DB, Error, append_log::AppendLog};

mod fft;
pub mod lttb;
use fft::{FftUDF, FrequencyDomainUDF};

impl<T: IntoBytes + Immutable> AppendLog<T> {
    pub fn as_arrow_buffer(&self, element_size: usize) -> Buffer {
        self.as_arrow_buffer_range(.., element_size)
    }

    pub fn as_arrow_buffer_range<R: RangeBounds<usize>>(
        &self,
        range: R,
        element_size: usize,
    ) -> Buffer {
        let data = self.data();
        let start = match range.start_bound() {
            Bound::Included(&n) => n * element_size,
            Bound::Excluded(&n) => (n + 1) * element_size,
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(&n) => (n + 1) * element_size,
            Bound::Excluded(&n) => n * element_size,
            Bound::Unbounded => data.len(),
        };
        let start = start.min(data.len());
        let end = end.min(data.len());
        let len = end.saturating_sub(start);

        unsafe {
            let ptr = NonNull::new(data.as_ptr().add(start) as *mut _).expect("mmap null");
            Buffer::from_custom_allocation(ptr, len, self.raw_mmap().clone())
        }
    }
}

impl Component {
    pub fn as_data_array(&self, name: impl ToString) -> (FieldRef, ArrayRef) {
        self.as_data_array_range(name, ..)
    }

    pub fn as_data_array_range<R: RangeBounds<usize>>(
        &self,
        name: impl ToString,
        range: R,
    ) -> (FieldRef, ArrayRef) {
        self.as_data_array_range_with_metadata(name, range, None)
    }

    pub fn as_data_array_range_with_metadata<R: RangeBounds<usize>>(
        &self,
        name: impl ToString,
        range: R,
        element_names: Option<&str>,
    ) -> (FieldRef, ArrayRef) {
        let size = self.schema.dim.iter().product::<usize>() as i32;
        let buf = self.time_series.data();
        let element_size = self.time_series.element_size();
        let array = match self.schema.prim_type {
            PrimType::F64 => array_ref::<Float64Type, _>(buf, range, element_size),
            PrimType::F32 => array_ref::<Float32Type, _>(buf, range, element_size),
            PrimType::U64 => array_ref::<UInt64Type, _>(buf, range, element_size),
            PrimType::U32 => array_ref::<UInt32Type, _>(buf, range, element_size),
            PrimType::U16 => array_ref::<UInt16Type, _>(buf, range, element_size),
            PrimType::U8 => array_ref::<UInt8Type, _>(buf, range, element_size),
            PrimType::I64 => array_ref::<Int64Type, _>(buf, range, element_size),
            PrimType::I32 => array_ref::<Int32Type, _>(buf, range, element_size),
            PrimType::I16 => array_ref::<Int16Type, _>(buf, range, element_size),
            PrimType::I8 => array_ref::<Int8Type, _>(buf, range, element_size),
            PrimType::Bool => bool_ref(buf, range, element_size),
        };

        let inner_field = Arc::new(Field::new(
            name.to_string(),
            array.data_type().clone(),
            false,
        ));

        if self.schema.dim.is_empty() {
            return (inner_field, array);
        }

        let mut field = Arc::new(Field::new_fixed_size_list(
            name.to_string(),
            inner_field.clone(),
            size,
            false,
        ));
        if let Some(ens) = element_names {
            let mut meta = HashMap::new();
            meta.insert("element_names".to_string(), ens.to_string());
            field = Arc::new((*field).clone().with_metadata(meta));
        }
        let array = FixedSizeListArray::new(inner_field, size, array, None);
        let array = Arc::new(array);
        (field, array)
    }

    pub fn as_flattened_columns<R: RangeBounds<usize> + Clone>(
        &self,
        name: impl ToString,
        range: R,
        element_names: &str,
    ) -> (Vec<FieldRef>, Vec<ArrayRef>) {
        let name = name.to_string();
        let size = self.schema.dim.iter().product::<usize>();
        let _span = tracing::trace_span!("as_flattened_columns", component = %name, size).entered();
        let (field, array) = self.as_data_array_range(name.clone(), range);
        // Only return early if dim is empty (scalar type, not a FixedSizeList)
        // When dim is not empty but size == 1, we still need to flatten to extract from FixedSizeList
        if self.schema.dim.is_empty() {
            return (vec![field], vec![array]);
        }

        let list_array = array.as_any().downcast_ref::<FixedSizeListArray>().unwrap();
        let values = list_array.values();
        let num_lists = list_array.len();

        // Parse element names from metadata
        let element_name_parts: Vec<&str> = if element_names.is_empty() {
            Vec::new()
        } else {
            element_names.split(',').map(|s| s.trim()).collect()
        };

        let make_field = |i: usize, dt: DataType| -> FieldRef {
            let suffix = if i < element_name_parts.len() && !element_name_parts[i].is_empty() {
                element_name_parts[i].to_string()
            } else {
                i.to_string()
            };
            Arc::new(Field::new(format!("{}_{}", name, suffix), dt, false))
        };

        // For primitives (the universal case for time-series mmap data) extract via a
        // single strided walk over the contiguous values buffer. This avoids one
        // `Vec<i32>` index allocation + one `compute::take` call per output column.
        let arrays = match values.data_type() {
            DataType::Float64 => stride_split_primitive::<Float64Type>(values, num_lists, size),
            DataType::Float32 => stride_split_primitive::<Float32Type>(values, num_lists, size),
            DataType::Int64 => stride_split_primitive::<Int64Type>(values, num_lists, size),
            DataType::Int32 => stride_split_primitive::<Int32Type>(values, num_lists, size),
            DataType::Int16 => stride_split_primitive::<Int16Type>(values, num_lists, size),
            DataType::Int8 => stride_split_primitive::<Int8Type>(values, num_lists, size),
            DataType::UInt64 => stride_split_primitive::<UInt64Type>(values, num_lists, size),
            DataType::UInt32 => stride_split_primitive::<UInt32Type>(values, num_lists, size),
            DataType::UInt16 => stride_split_primitive::<UInt16Type>(values, num_lists, size),
            DataType::UInt8 => stride_split_primitive::<UInt8Type>(values, num_lists, size),
            DataType::Boolean => stride_split_bool(values, num_lists, size),
            _ => {
                // Fallback: one `compute::take` per output column. Only reached for
                // unusual element types (none of which are produced by Component::create).
                (0..size)
                    .map(|i| {
                        let indices: Vec<i32> =
                            (0..num_lists).map(|row| (row * size + i) as i32).collect();
                        let indices_array = Int32Array::from(indices);
                        compute::take(values, &indices_array, None)
                            .expect("Failed to take elements")
                    })
                    .collect::<Vec<_>>()
            }
        };

        let fields: Vec<FieldRef> = arrays
            .iter()
            .enumerate()
            .map(|(i, a)| make_field(i, a.data_type().clone()))
            .collect();

        (fields, arrays)
    }

    pub fn as_time_series_array(&self) -> ArrayRef {
        self.as_time_series_array_range(..)
    }

    pub fn as_time_series_array_range<R: RangeBounds<usize>>(&self, range: R) -> ArrayRef {
        let buf = self.time_series.index();
        let array =
            scalar_buffer::<TimestampMicrosecondType, _>(buf, range, size_of::<Timestamp>());
        let array = TimestampMicrosecondArray::new(array, None);
        Arc::new(array)
    }

    pub fn as_record_batch(&self, name: impl ToString) -> RecordBatch {
        self.as_record_batch_range_with_element_names(name, .., None)
    }

    pub fn as_record_batch_range(
        &self,
        name: impl ToString,
        range: impl RangeBounds<usize> + Clone,
    ) -> RecordBatch {
        self.as_record_batch_range_with_element_names(name, range, None)
    }

    fn as_record_batch_range_with_element_names(
        &self,
        name: impl ToString,
        range: impl RangeBounds<usize> + Clone,
        element_names: Option<&str>,
    ) -> RecordBatch {
        let name = name.to_string();
        let (data_field, data_array) =
            self.as_data_array_range_with_metadata(name.clone(), range.clone(), element_names);
        let time_array = self.as_time_series_array_range(range);
        let len = data_array.len().min(time_array.len());
        let time_field = Arc::new(Field::new(
            "time",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ));
        let fields = vec![time_field, data_field];
        let columns = vec![time_array.slice(0, len), data_array.slice(0, len)];

        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
            .expect("record batch params wrong")
    }

    pub fn as_record_batch_with_element_names(
        &self,
        name: impl ToString,
        element_names: &str,
    ) -> RecordBatch {
        self.as_record_batch_range_with_element_names(name, .., Some(element_names))
    }

    pub fn as_flat_record_batch(&self, name: impl ToString, element_names: &str) -> RecordBatch {
        let name = name.to_string();
        let range = ..;
        let (data_fields, data_arrays) = self.as_flattened_columns(name, range, element_names);
        let time_array = self.as_time_series_array_range(range);

        let min_len = data_arrays
            .iter()
            .map(|a| a.len())
            .min()
            .unwrap_or(0)
            .min(time_array.len());

        let time_field = Arc::new(Field::new(
            "time",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ));

        let mut fields = vec![time_field];
        fields.extend(data_fields);

        let mut columns = vec![time_array.slice(0, min_len)];
        columns.extend(data_arrays.into_iter().map(|a| a.slice(0, min_len)));

        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
            .expect("record batch params wrong")
    }

    pub fn as_stream_table(&self, name: impl ToString) -> StreamingTable {
        let stream = Arc::new(ComponentPartStream::new(name.to_string(), self.clone()));
        StreamingTable::try_new(stream.schema.clone(), vec![stream])
            .expect("streaming table create failed")
            .with_infinite_table(true)
    }
    pub fn as_mem_table(&self, name: impl ToString) -> MemTable {
        self.as_mem_table_with_element_names(name, "")
    }

    pub fn as_mem_table_with_element_names(
        &self,
        name: impl ToString,
        element_names: &str,
    ) -> MemTable {
        let record_batch = if element_names.is_empty() {
            self.as_record_batch(name)
        } else {
            self.as_record_batch_with_element_names(name, element_names)
        };
        let schema = record_batch.schema();
        let record_batches = vec![record_batch];
        MemTable::try_new(schema, vec![record_batches])
            .expect("mem table create failed")
            .with_sort_order(vec![vec![datafusion::logical_expr::SortExpr::new(
                datafusion::prelude::col("time"),
                true,
                false,
            )]])
    }
}

struct DbSchemaProvider {
    db: Arc<DB>,
}

impl std::fmt::Debug for DbSchemaProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DbSchemaProvider").finish_non_exhaustive()
    }
}

impl DbSchemaProvider {
    fn resolve_table(&self, name: &str) -> Option<Arc<dyn TableProvider>> {
        self.db.with_state(|state| {
            let stream_base = name.strip_suffix("_stream");
            let mut stream_match: Option<(&Component, String)> = None;

            for component in state.components.values() {
                let Some(meta) = state.component_metadata.get(&component.component_id) else {
                    continue;
                };
                let component_name = eql::sql_table_name(&meta.name);
                if component_name == name {
                    let mem_table = component
                        .as_mem_table_with_element_names(&component_name, meta.element_names());
                    return Some(Arc::new(mem_table) as Arc<dyn TableProvider>);
                }
                if stream_match.is_none() && stream_base == Some(component_name.as_str()) {
                    stream_match = Some((component, component_name));
                }
            }

            let (component, component_name) = stream_match?;
            let stream_table = component.as_stream_table(component_name);
            Some(Arc::new(stream_table) as Arc<dyn TableProvider>)
        })
    }
}

impl SchemaProvider for DbSchemaProvider {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn table_names(&self) -> Vec<String> {
        self.db.with_state(|state| {
            let mut names = Vec::with_capacity(state.components.len() * 2);
            for component in state.components.values() {
                let Some(meta) = state.component_metadata.get(&component.component_id) else {
                    continue;
                };
                let component_name = eql::sql_table_name(&meta.name);
                let stream_name = format!("{component_name}_stream");
                names.push(component_name);
                names.push(stream_name);
            }
            names
        })
    }

    fn table<'life0, 'life1, 'async_trait>(
        &'life0 self,
        name: &'life1 str,
    ) -> Pin<
        Box<
            dyn std::future::Future<
                    Output = Result<
                        Option<Arc<dyn TableProvider>>,
                        datafusion::error::DataFusionError,
                    >,
                > + Send
                + 'async_trait,
        >,
    >
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        let table = self.resolve_table(name);
        Box::pin(std::future::ready(Ok(table)))
    }

    fn table_exist(&self, name: &str) -> bool {
        self.db.with_state(|state| {
            let stream_base = name.strip_suffix("_stream");
            state.components.values().any(|component| {
                let Some(meta) = state.component_metadata.get(&component.component_id) else {
                    return false;
                };
                let component_name = eql::sql_table_name(&meta.name);
                component_name == name || stream_base == Some(component_name.as_str())
            })
        })
    }
}

impl DB {
    pub fn as_session_context(
        self: &Arc<Self>,
    ) -> Result<SessionContext, datafusion::error::DataFusionError> {
        use datafusion::prelude::*;
        let config = SessionConfig::new().set_bool("datafusion.catalog.information_schema", true);
        let ctx = SessionContext::new_with_config(config);

        ctx.register_udf(datafusion::logical_expr::ScalarUDF::new_from_impl(
            FftUDF::new(),
        ));
        ctx.register_udf(datafusion::logical_expr::ScalarUDF::new_from_impl(
            FrequencyDomainUDF::new(),
        ));

        let catalog = ctx.catalog("datafusion").ok_or_else(|| {
            datafusion::error::DataFusionError::Internal("default catalog missing".to_string())
        })?;
        catalog.register_schema(
            "public",
            Arc::new(DbSchemaProvider {
                db: Arc::clone(self),
            }),
        )?;
        Ok(ctx)
    }
    pub async fn insert_views(
        &self,
        _ctx: &mut SessionContext,
    ) -> Result<(), datafusion::error::DataFusionError> {
        // Views are no longer needed without entity grouping
        Ok(())
    }

    pub fn save_archive(&self, path: impl AsRef<Path>, format: ArchiveFormat) -> Result<(), Error> {
        let raw_path = path.as_ref();
        let hostname = current_hostname();

        #[cfg(not(windows))]
        if looks_like_windows_absolute(raw_path) {
            let target = format_host_target(&hostname, raw_path);
            let message = format!(
                "Cannot save db to {target}, the path looks like a Windows-style location. \
Use a path that exists on the database host."
            );
            error!("{}", message);
            return Err(Error::Io(io::Error::new(io::ErrorKind::NotFound, message)));
        }

        let resolved = if raw_path.is_absolute() {
            raw_path.to_path_buf()
        } else {
            self.archive_base_dir().join(raw_path)
        };
        let target = format_host_target(&hostname, &resolved);

        if let Err(err) = std::fs::create_dir_all(&resolved) {
            let message = format!("Cannot save db to {}, {}", target, err);
            error!("{}", message);
            return Err(Error::Io(io::Error::new(err.kind(), message)));
        }

        let resolved_dir = resolved.clone();
        let export_format = format.clone();
        let flatten_for_csv = matches!(format, ArchiveFormat::Csv);
        let export: Result<(), Error> = self.with_state(move |state| {
            for component in state.components.values() {
                let Some(component_metadata) =
                    state.component_metadata.get(&component.component_id)
                else {
                    continue;
                };

                let column_name = component_metadata.name.to_lowercase();
                let element_names = component_metadata.element_names().to_lowercase();

                let record_batch = if flatten_for_csv {
                    component.as_flat_record_batch(column_name.clone(), &element_names)
                } else {
                    component.as_record_batch(column_name.clone())
                };
                let schema = record_batch.schema_ref();

                const FILE_BUF_CAP: usize = 1 << 20;
                match export_format.clone() {
                    ArchiveFormat::ArrowIpc => {
                        let file_name = format!("{column_name}.arrow");
                        let file_path = resolved_dir.join(file_name);
                        let file = File::create(file_path)?;
                        let mut buf = std::io::BufWriter::with_capacity(FILE_BUF_CAP, file);
                        let mut writer = arrow::ipc::writer::FileWriter::try_new(&mut buf, schema)?;
                        writer.write(&record_batch)?;
                        writer.finish()?;
                        drop(writer);
                        std::io::Write::flush(&mut buf)?;
                    }
                    #[cfg(feature = "parquet")]
                    ArchiveFormat::Parquet => {
                        let file_name = format!("{column_name}.parquet");
                        let file_path = resolved_dir.join(file_name);
                        let file = File::create(file_path)?;
                        let mut buf = std::io::BufWriter::with_capacity(FILE_BUF_CAP, file);
                        let mut writer =
                            parquet::arrow::ArrowWriter::try_new(&mut buf, schema.clone(), None)?;
                        writer.write(&record_batch)?;
                        writer.close()?;
                        std::io::Write::flush(&mut buf)?;
                    }
                    ArchiveFormat::Csv => {
                        let file_name = format!("{column_name}.csv");
                        let file_path = resolved_dir.join(file_name);
                        let file = File::create(file_path)?;
                        let mut buf = std::io::BufWriter::with_capacity(FILE_BUF_CAP, file);
                        let mut writer = arrow::csv::Writer::new(&mut buf);
                        writer.write(&record_batch)?;
                        drop(writer);
                        std::io::Write::flush(&mut buf)?;
                    }
                    #[allow(unreachable_patterns)]
                    _ => return Err(Error::UnsupportedArchiveFormat),
                }
            }
            Ok(())
        });

        match export {
            Ok(()) => {
                info!("Saved db to {}", target);
                Ok(())
            }
            Err(Error::Io(source)) => {
                let kind = source.kind();
                let message = format!("Cannot save db to {}, {}", target, source);
                error!("{}", message);
                Err(Error::Io(io::Error::new(kind, message)))
            }
            Err(err) => {
                error!("Cannot save db to {}, {}", target, err);
                Err(err)
            }
        }
    }

    fn archive_base_dir(&self) -> PathBuf {
        match std::env::current_dir() {
            Ok(dir) => std::fs::canonicalize(&dir).unwrap_or(dir),
            Err(err) => {
                warn!(
                    ?err,
                    "Failed to read current working directory; falling back to DB path."
                );
                let base = self
                    .path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("."));
                std::fs::canonicalize(&base).unwrap_or(base)
            }
        }
    }
}

fn current_hostname() -> String {
    hostname::get()
        .map(|s| s.to_string_lossy().into())
        .unwrap_or_else(|err| {
            warn!("Could not resolve hostname: {err}");
            "unknown-host".to_string()
        })
}

fn format_host_target(host: &str, path: &Path) -> String {
    let mut display = path.display().to_string();
    let sep = std::path::MAIN_SEPARATOR;
    if !display.ends_with(sep) {
        display.push(sep);
    }
    format!("{host}:{display}")
}

#[cfg(not(windows))]
fn looks_like_windows_absolute(path: &Path) -> bool {
    path.to_str().is_some_and(|s| {
        let bytes = s.as_bytes();
        (bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':')
            || s.starts_with("\\\\")
    })
}

/// Split a `FixedSizeList<PrimitiveArray<T>>`-style values buffer into `size` per-element
/// columns by striding through the contiguous values. Replaces the previous
/// `compute::take` per-column gather: one walk over the source instead of `size` separate
/// gathers, no `Vec<i32>` index allocations.
fn stride_split_primitive<T: ArrowPrimitiveType>(
    values: &ArrayRef,
    num_lists: usize,
    size: usize,
) -> Vec<ArrayRef> {
    let arr = values
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .expect("FixedSizeList values primitive type mismatch");
    let raw: &[T::Native] = arr.values();
    let has_nulls = arr.null_count() > 0;

    let mut cols: Vec<Vec<T::Native>> = (0..size).map(|_| Vec::with_capacity(num_lists)).collect();
    for row in 0..num_lists {
        let base = row * size;
        for j in 0..size {
            cols[j].push(raw[base + j]);
        }
    }

    if has_nulls {
        // Rare path: also gather per-cell null bits per output column.
        let mut null_builders: Vec<NullBufferBuilder> = (0..size)
            .map(|_| NullBufferBuilder::new(num_lists))
            .collect();
        for row in 0..num_lists {
            let base = row * size;
            for (j, nb) in null_builders.iter_mut().enumerate().take(size) {
                nb.append(!arr.is_null(base + j));
            }
        }
        cols.into_iter()
            .zip(null_builders)
            .map(|(c, mut nb)| {
                let nulls = nb.finish();
                Arc::new(PrimitiveArray::<T>::new(ScalarBuffer::from(c), nulls)) as ArrayRef
            })
            .collect()
    } else {
        cols.into_iter()
            .map(|c| Arc::new(PrimitiveArray::<T>::new(ScalarBuffer::from(c), None)) as ArrayRef)
            .collect()
    }
}

/// Boolean variant of [`stride_split_primitive`]. BooleanArray uses bit-packed storage so
/// we go through `BooleanBufferBuilder` rather than a typed slice.
fn stride_split_bool(values: &ArrayRef, num_lists: usize, size: usize) -> Vec<ArrayRef> {
    let arr = values
        .as_any()
        .downcast_ref::<BooleanArray>()
        .expect("FixedSizeList values BooleanArray mismatch");
    let has_nulls = arr.null_count() > 0;

    let mut col_bufs: Vec<BooleanBufferBuilder> = (0..size)
        .map(|_| BooleanBufferBuilder::new(num_lists))
        .collect();
    for row in 0..num_lists {
        let base = row * size;
        for (j, buf) in col_bufs.iter_mut().enumerate().take(size) {
            buf.append(arr.value(base + j));
        }
    }

    if has_nulls {
        let mut null_builders: Vec<NullBufferBuilder> = (0..size)
            .map(|_| NullBufferBuilder::new(num_lists))
            .collect();
        for row in 0..num_lists {
            let base = row * size;
            for (j, nb) in null_builders.iter_mut().enumerate().take(size) {
                nb.append(!arr.is_null(base + j));
            }
        }
        col_bufs
            .into_iter()
            .zip(null_builders)
            .map(|(mut buf, mut nb)| {
                Arc::new(BooleanArray::new(buf.finish(), nb.finish())) as ArrayRef
            })
            .collect()
    } else {
        col_bufs
            .into_iter()
            .map(|mut buf| Arc::new(BooleanArray::new(buf.finish(), None)) as ArrayRef)
            .collect()
    }
}

fn bool_ref<T: IntoBytes + Immutable, R: RangeBounds<usize>>(
    buf: &AppendLog<T>,
    range: R,
    element_size: usize,
) -> ArrayRef {
    let buffer = buf.as_arrow_buffer_range(range, element_size);
    let bytes = buffer.as_slice();
    // Impeller uses one byte per bool; Arrow's BooleanBuffer is bit-packed.
    // Wire format is one byte per logical bool (PrimType::Bool size). Arrow packs
    // booleans by bit; BooleanBuffer::new(..., len) expects len in bits, so using
    // buffer.len() as the bit count misread the first byte as eight values.
    let bits = BooleanBuffer::collect_bool(bytes.len(), |i| bytes[i] != 0);
    Arc::new(BooleanArray::new(bits, None))
}

fn array_ref<P: ArrowPrimitiveType, T: IntoBytes + Immutable>(
    buf: &AppendLog<T>,
    range: impl RangeBounds<usize>,
    element_size: usize,
) -> ArrayRef {
    let scalar_buffer = scalar_buffer::<P, T>(buf, range, element_size);
    let array = PrimitiveArray::<P>::new(scalar_buffer, None);
    Arc::new(array)
}

fn scalar_buffer<P: ArrowPrimitiveType, T: IntoBytes + Immutable>(
    buf: &AppendLog<T>,
    range: impl RangeBounds<usize>,
    element_size: usize,
) -> ScalarBuffer<P::Native> {
    let buffer = buf.as_arrow_buffer_range(range, element_size);
    let len = buffer.len() / std::mem::size_of::<P::Native>();
    ScalarBuffer::<P::Native>::new(buffer, 0, len)
}

#[pin_project::pin_project]
pub struct ComponentStream {
    stream: Pin<
        Box<
            dyn Stream<Item = Result<RecordBatch, datafusion::error::DataFusionError>>
                + Send
                + Sync,
        >,
    >,
    schema: SchemaRef,
}

pub struct ComponentPartStream {
    name: String,
    component: Component,
    schema: SchemaRef,
}

impl ComponentPartStream {
    pub fn new(name: String, component: Component) -> Self {
        let record_batch = component.as_record_batch(&name);
        let schema = record_batch.schema();
        Self {
            name,
            component,
            schema,
        }
    }
}

impl std::fmt::Debug for ComponentPartStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComponentPartStream")
            .field("name", &self.name)
            .field("schema", &self.schema)
            .finish()
    }
}

impl std::fmt::Debug for ComponentStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComponentStream").finish()
    }
}

pub fn component_stream(
    component: Component,
    name: impl ToString,
) -> impl futures_lite::Stream<Item = Result<RecordBatch, datafusion::error::DataFusionError>> {
    let name = name.to_string();
    let current_len = component.time_series.index().len() as usize / size_of::<Timestamp>();
    futures_lite::stream::unfold(
        (component, current_len, name),
        |(component, last_pos, name)| async move {
            let waiter = component.time_series.waiter();
            let _ = waiter.wait().await;

            let current_len = component.time_series.index().len() as usize / size_of::<Timestamp>();
            let record_batch = component.as_record_batch_range(name.clone(), last_pos..current_len);

            Some((Ok(record_batch), (component, current_len, name)))
        },
    )
}

impl Stream for ComponentStream {
    type Item = Result<RecordBatch, datafusion::error::DataFusionError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.project();
        this.stream.poll_next(cx)
    }
}

impl RecordBatchStream for ComponentStream {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

impl PartitionStream for ComponentPartStream {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(
        &self,
        _ctx: Arc<datafusion::execution::TaskContext>,
    ) -> datafusion::execution::SendableRecordBatchStream {
        Box::pin(ComponentStream {
            stream: Box::pin(component_stream(self.component.clone(), self.name.clone())),
            schema: self.schema.clone(),
        })
    }
}
