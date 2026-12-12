use pyo3::prelude::*;
use std::collections::HashSet;
use std::time::Instant;

use crate::cranelift_exec::CraneliftExec;
use crate::error::Error;
use crate::exec::ExecMetadata;
use crate::system::{CompiledSystem, noxpr_to_callable};
use crate::tick_metrics::{CompileReport, Timing};
use crate::utils::PrimTypeExt;
use crate::world::World;

/// StableHLO text compiled ahead of time into an object file for this host; see
/// `cranelift_mlir::lower::compile_module_to_object`.
#[pyfunction]
#[pyo3(signature = (mlir, prefix, workers = 1, cpu = "native"))]
pub fn _compile_stablehlo_object<'py>(
    py: Python<'py>,
    mlir: &str,
    prefix: &str,
    workers: usize,
    cpu: &str,
) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let mut ir_module = cranelift_mlir::parser::parse_module(mlir)
        .map_err(|e| Error::CraneliftBackend(format!("MLIR parse failed: {e}")))?;
    cranelift_mlir::const_fold::fold_module(&mut ir_module);
    let object = cranelift_mlir::lower::compile_module_to_object(&ir_module, prefix, workers, cpu)
        .map_err(|e| Error::CraneliftBackend(format!("Cranelift compile failed: {e}")))?;
    Ok(pyo3::types::PyBytes::new(py, &object))
}

#[pyfunction]
#[pyo3(signature = (cpu = "native"))]
pub fn _stablehlo_object_target(cpu: &str) -> PyResult<String> {
    let (triple, features) = cranelift_mlir::lower::object_target(cpu)
        .map_err(|e| Error::CraneliftBackend(format!("Cranelift target failed: {e}")))?;
    Ok(serde_json::json!({
        "triple": triple,
        "cpu": cpu,
        "features": features.into_iter().collect::<std::collections::BTreeMap<_, _>>(),
    })
    .to_string())
}

#[pyfunction]
pub fn _externalize_stablehlo_constants(mlir: &str) -> PyResult<String> {
    cranelift_mlir::parser::externalize_large_constants(mlir)
        .map_err(|e| Error::CraneliftBackend(format!("StableHLO externalize failed: {e}")).into())
}

#[pyfunction]
pub fn _cached_stablehlo_constants_available(mlir: &str) -> bool {
    cranelift_mlir::parser::cached_constants_available(mlir)
}

pub fn compile_cranelift_module(
    py: Python<'_>,
    compiled_system: &CompiledSystem,
    world: &World,
    reuse_lowering: bool,
) -> Result<CraneliftExec, Error> {
    let func = noxpr_to_callable(compiled_system.computation.func.clone());

    let mut input_arrays = vec![];
    let mut visited_ids = HashSet::new();

    for slot in &compiled_system.input_slots {
        if !visited_ids.insert(slot.component_id) {
            continue;
        }
        let col = world
            .column_by_id(slot.component_id)
            .ok_or(Error::ComponentNotFound)?;
        let elem_ty = col.schema.prim_type;
        let dtype = nox::jax::dtype(&elem_ty.to_element_type())?;
        let shape_vec: Vec<_> = slot.shape.iter().map(|&dim| dim as u64).collect();
        let jnp = py.import("jax.numpy")?;
        let arr = jnp.getattr("zeros")?.call((shape_vec, dtype), None)?;
        input_arrays.push(arr.unbind());
    }

    let stablehlo = py.import("elodin.stablehlo")?;
    let lower = if reuse_lowering {
        "lower_system_to_stablehlo"
    } else {
        "lower_to_stablehlo"
    };
    let lower_fn: Py<PyAny> = stablehlo.getattr(lower)?.into();

    let py_input_arrays = pyo3::types::PyList::new(py, input_arrays.iter().map(|a| a.bind(py)))?;
    let func_for_xla = func.clone_ref(py);

    let lower_start = Instant::now();
    let result = lower_fn.call1(py, (func, py_input_arrays))?;
    let lower_ms = lower_start.elapsed().as_secs_f64() * 1000.0;

    let parse_start = Instant::now();
    let mut ir_module = {
        let mlir_str = result
            .downcast_bound::<pyo3::types::PyString>(py)
            .map_err(PyErr::from)?;
        let mlir = mlir_str.to_str()?;
        cranelift_mlir::parser::parse_module(mlir)
            .map_err(|e| Error::CraneliftBackend(format!("MLIR parse failed: {e}")))?
    };
    drop(result);
    let parse_ms = parse_start.elapsed().as_secs_f64() * 1000.0;

    let fold_start = Instant::now();
    cranelift_mlir::const_fold::fold_module(&mut ir_module);
    let fold_ms = fold_start.elapsed().as_secs_f64() * 1000.0;

    let compile_start = Instant::now();
    let mut config = cranelift_mlir::lower::CompileConfig {
        workers: world.metadata.workers,
        ..cranelift_mlir::lower::CompileConfig::from_env()
    };
    config.profile_enabled |= world.metadata.timing >= Timing::Systems;
    config.profile_op_times |= world.metadata.timing >= Timing::Operations;
    let compiled = cranelift_mlir::lower::compile_module_with_config(&ir_module, config)
        .map_err(|e| Error::CraneliftBackend(format!("Cranelift compile failed: {e}")))?;
    let compile_ms = compile_start.elapsed().as_secs_f64() * 1000.0;

    let timings = compiled.timings;
    let total_ms = lower_ms + parse_ms + fold_ms + compile_ms;
    eprintln!(
        "[elodin-cranelift] lower={lower_ms:.1}ms parse={parse_ms:.1}ms \
         fold={fold_ms:.1}ms ir_build={ir_build_ms:.1}ms codegen={codegen_ms:.1}ms \
         link={link_ms:.1}ms total={total_ms:.1}ms",
        ir_build_ms = timings.ir_build_ms,
        codegen_ms = timings.codegen_ms,
        link_ms = timings.link_ms,
    );

    if let Ok(debug_dir) = std::env::var("ELODIN_CRANELIFT_DEBUG_DIR") {
        let xla_ref_fn: Py<PyAny> = stablehlo.getattr("run_xla_reference")?.into();
        let np = py.import("numpy")?;
        let jnp = py.import("jax.numpy")?;
        let mut real_inputs = vec![];
        let mut visited = HashSet::new();
        for slot in &compiled_system.input_slots {
            if !visited.insert(slot.component_id) {
                continue;
            }
            if let Some(col) = world.column_by_id(slot.component_id) {
                let dtype = nox::jax::dtype(&col.schema.prim_type.to_element_type())?;
                let arr = np
                    .getattr("frombuffer")?
                    .call1((pyo3::types::PyBytes::new(py, col.column), dtype))?;
                let shape_vec: Vec<i64> = slot.shape.to_vec();
                let reshaped = arr.call_method1("reshape", (shape_vec,))?;
                let jax_arr = jnp.getattr("array")?.call1((reshaped,))?;
                real_inputs.push(jax_arr.unbind());
            }
        }
        let real_list = pyo3::types::PyList::new(py, real_inputs.iter().map(|a| a.bind(py)))?;
        let _ = xla_ref_fn.call1(py, (func_for_xla, real_list, &debug_dir));
    }

    let metadata = ExecMetadata {
        arg_ids: compiled_system.inputs.clone(),
        ret_ids: compiled_system.outputs.clone(),
        arg_slots: compiled_system.input_slots.clone(),
    };

    let mut exec = CraneliftExec::new(metadata, compiled, world)?;
    exec.compile_ms = CompileReport {
        lower: lower_ms,
        parse: parse_ms,
        fold: fold_ms,
        ir_build: timings.ir_build_ms,
        codegen: timings.codegen_ms,
        link: timings.link_ms,
    };
    Ok(exec)
}
