use crate::PyUntypedArrayExt;
use crate::archetype::Spawnable;
use crate::entity::EntityId;
use crate::error::Error;
use crate::exec::{PyExec, WorldExec};
use crate::jax_exec::{JaxExec, JaxWorldExec};
use crate::native_hook::NativeStepHook;
use crate::prepared::{
    BatchHandle, CallbackCounters, ComponentHandle, HistoryHandle, PreCommit, PythonPreCommit,
    TickExchange, TimestampedWriter,
};
use crate::step_context::{StepContext, new_video_readers};
use crate::system::{CompiledSystemExt, PySystem};
use crate::tick_metrics::Timing;
use crate::witness::{Channels, DeterminismTrace, Witness};
use crate::{
    ComponentSchema, TimeStep, World, globals::increment_sim_tick, system::IntoSystem,
    system::System as _,
};
use ::s10::{GroupRecipe, SimRecipe, cli::run_recipe_with_token};
use clap::Parser;
use convert_case::Casing;
use impeller::types::{ComponentId, PrimType, Timestamp};
use impeller_kdl::FromKdl;
use impeller_wkt::{BloomConfig, ComponentMetadata, EntityMetadata, EnvironmentConfig, Schematic};
use miette::miette;
use numpy::{PyArray, PyArrayMethods, ndarray::IntoDimension};
use pyo3::exceptions::{PyRuntimeError, PySystemExit, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::{
    IntoPyObjectExt, Py, PyAny,
    types::{PyDict, PyDictMethods, PyList, PyListMethods},
};
use std::{
    collections::{HashMap, HashSet},
    iter,
    net::SocketAddr,
    path::{Path, PathBuf},
    str::FromStr,
    sync::{Arc, atomic},
    time,
};
use stellarator::util::CancelToken;
use tracing::{error, info};
use zerocopy::{FromBytes, TryFromBytes};

// Keep one CPython thread state for the executor's lifetime. Callbacks still
// acquire/release the GIL normally; allowing threads here leaves it available
// to the rest of Python between callbacks. Otherwise each callback on this
// native thread creates and deletes a thread state (and its frame arenas).
fn on_python_runtime_thread<T: Send>(run: impl FnOnce() -> T + Send) -> T {
    Python::with_gil(|py| py.allow_threads(run))
}

fn normalize_log_level(level: &str) -> Result<&'static str, Error> {
    match level.to_ascii_lowercase().as_str() {
        "error" => Ok("error"),
        "warn" => Ok("warn"),
        "info" => Ok("info"),
        "debug" => Ok("debug"),
        "trace" => Ok("trace"),
        _ => Err(Error::InvalidLogLevel(level.to_string())),
    }
}

fn unix_now_ns() -> u64 {
    time::SystemTime::now()
        .duration_since(time::UNIX_EPOCH)
        .ok()
        .and_then(|duration| u64::try_from(duration.as_nanos()).ok())
        .unwrap_or_default()
}

fn install_signal_handlers(cancel_token: CancelToken) {
    use signal_hook::consts::signal::*;
    use signal_hook::iterator::Signals;

    // Note: signal_hook's iterator API is Unix-focused; native Windows support may be limited.
    // We currently rely on WSL/Linux for Ctrl-C handling. If native Windows is required,
    // consider switching to the `ctrlc` crate or conditional compilation.
    let mut signals = Signals::new([SIGINT, SIGTERM]).expect("create signal handler iterator");
    std::thread::spawn(move || {
        for _ in signals.forever() {
            cancel_token.cancel();
        }
    });
}

fn capture_simulation_source(
    py: Python<'_>,
    db_path: &Path,
    entrypoint: Option<&str>,
) -> Result<(), Error> {
    let Some(entrypoint) = entrypoint else {
        return Ok(());
    };
    py.import("elodin")?
        .getattr("_capture_simulation_source")?
        .call1((db_path.to_string_lossy().as_ref(), entrypoint))?;
    Ok(())
}

#[derive(Parser, Debug)]
#[command(
    version = concat!(env!("CARGO_PKG_VERSION"), "+", env!("GIT_HASH")),
    about,
    long_about = None
)]
pub enum Args {
    Run {
        #[arg(default_value = "[::]:2240")]
        addr: SocketAddr,
        #[arg(long, default_value = "false")]
        no_s10: bool,
        #[arg(long, default_value = None)]
        liveness_port: Option<u16>,
        #[arg(long, default_value = "false", hide = true)]
        optimize: bool,
    },
    Plan {
        out_dir: PathBuf,
        #[arg(default_value = "[::]:2240")]
        addr: SocketAddr,
    },
    #[clap(hide = true)]
    TerrainPrepare {
        output: PathBuf,
    },
    Params,
    Components,
    #[clap(hide = true)]
    Bench {
        #[arg(long, default_value = "1000")]
        ticks: usize,
        #[arg(long, default_value = "false")]
        profile: bool,
        #[arg(long, default_value = "false")]
        detail: bool,
    },
}

#[derive(Default)]
#[pyclass(subclass)]
pub struct WorldBuilder {
    pub world: World,
    pub recipes: HashMap<String, ::s10::Recipe>,
    pub terrain_preparation: Option<serde_json::Value>,
    /// Bumped by every insert, which can move a column's rows under a prepared handle.
    topology_generation: u64,
    prepared: Vec<Py<ComponentHandle>>,
    /// Handles and batches that failed to prepare.
    validation_failures: u64,
    /// History handles or timestamped writers were prepared, so commits must land each cycle.
    uses_history: bool,
    /// The last witness prepared, which `replay_pre_commit` replays.
    witness: Option<Py<Witness>>,
}

fn py_json_value(obj: &Bound<'_, PyAny>) -> Result<serde_json::Value, Error> {
    let json = obj.py().import("json")?;
    let dumped: String = json.call_method1("dumps", (obj,))?.extract()?;
    Ok(serde_json::from_str(&dumped)?)
}

fn parse_sensor_camera_environment(obj: &Bound<'_, PyAny>) -> Result<EnvironmentConfig, Error> {
    let value = py_json_value(obj)?;
    serde_json::from_value(value).map_err(|err| {
        Error::PyO3(PyValueError::new_err(format!(
            "sensor_camera environment is invalid: {err}"
        )))
    })
}

fn parse_sensor_camera_bloom(obj: &Bound<'_, PyAny>) -> Result<BloomConfig, Error> {
    let value = py_json_value(obj)?;
    serde_json::from_value(value).map_err(|err| {
        Error::PyO3(PyValueError::new_err(format!(
            "sensor_camera bloom is invalid: {err}"
        )))
    })
}

fn cinematic_look_requires_cinematic(
    cinematic: bool,
    has_environment: bool,
    has_ev100: bool,
    has_bloom: bool,
) -> bool {
    cinematic || !(has_environment || has_ev100 || has_bloom)
}

impl WorldBuilder {
    fn parsed_schematic(&self) -> Option<Schematic> {
        let content = self.world.metadata.schematic.as_deref()?;
        Schematic::from_kdl(content).ok()
    }

    fn validate_cinematic_owners(&self) -> Result<(), Error> {
        impeller_wkt::validate_single_cinematic_environment(
            self.parsed_schematic().as_ref(),
            &self.world.metadata.sensor_cameras,
        )
        .map_err(|err| Error::PyO3(PyValueError::new_err(err.to_string())))
    }

    fn sim_recipe(&mut self, path: PathBuf, addr: SocketAddr, optimize: bool) -> ::s10::Recipe {
        let mut depends_on = self
            .recipes
            .iter()
            .filter(|(_, recipe)| recipe.has_ready_probe())
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>();
        depends_on.sort();
        let sim = SimRecipe {
            path,
            addr,
            optimize,
            env: HashMap::new(),
            log_path: None,
            depends_on,
            ready: None,
            ready_timeout: None,
            own_process_group: false,
        };
        let mut recipes: HashMap<String, ::s10::Recipe> = self
            .recipes
            .iter()
            .map(|(n, r)| (n.clone(), r.clone()))
            .chain(iter::once(("sim".to_string(), ::s10::Recipe::Sim(sim))))
            .collect();

        if self
            .world
            .metadata
            .sensor_cameras
            .iter()
            .any(|camera| !camera.render_local)
        {
            #[cfg(target_family = "unix")]
            let (cmd, args) = (
                "nice",
                vec![
                    "-n".to_string(),
                    std::env::var("ELODIN_RENDER_SERVER_NICE").unwrap_or_else(|_| "19".to_string()),
                    "elodin".to_string(),
                    "render-server".to_string(),
                    "--addr".to_string(),
                    addr.to_string(),
                ],
            );
            #[cfg(not(target_family = "unix"))]
            let (cmd, args) = (
                "elodin",
                vec![
                    "render-server".to_string(),
                    "--addr".to_string(),
                    addr.to_string(),
                ],
            );
            recipes.insert(
                "render-server".to_string(),
                ::s10::Recipe::Process(::s10::ProcessRecipe {
                    cmd: cmd.to_string(),
                    process_args: ::s10::ProcessArgs {
                        args,
                        cwd: None,
                        env: std::collections::HashMap::from([(
                            "TRACY_PORT".to_string(),
                            "8088".to_string(),
                        )]),
                        restart_policy: ::s10::RestartPolicy::Never,
                        fail_on_error: false,
                        log_path: None,
                        silence: false,
                        depends_on: Vec::new(),
                        ready: None,
                        ready_timeout: None,
                        // nice is the leader; the group sweep reaps the render server.
                        own_process_group: true,
                    },
                    no_watch: true,
                }),
            );
        }

        ::s10::Recipe::Group(GroupRecipe {
            refs: vec![],
            recipes,
        })
    }

    /// The launcher started this sim from the plan at `plan`, or alone when there is none. A
    /// world whose recipes differ writes its own plan there and exits for a relaunch.
    fn check_plan(
        &mut self,
        plan: &Path,
        sim: &Path,
        addr: SocketAddr,
        optimize: bool,
    ) -> Result<(), Error> {
        let retrying = std::fs::remove_file(::s10::plan_retry_marker(plan)).is_ok();
        let sim = std::fs::canonicalize(sim).unwrap_or_else(|_| sim.to_path_buf());
        let recipe = self.sim_recipe(sim, addr, optimize);
        let mine = toml::to_string_pretty(&recipe)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let matches = match std::fs::read_to_string(plan) {
            Ok(launched) => launched.parse::<toml::Table>().ok() == mine.parse().ok(),
            Err(_) => matches!(&recipe, ::s10::Recipe::Group(group) if group.recipes.len() == 1),
        };
        if matches {
            return Ok(());
        }
        if retrying {
            // Recipes that differ on every launch: stop launching this sim from a saved plan.
            let _ = std::fs::remove_file(plan);
            return Ok(());
        }
        std::fs::write(plan, mine)?;
        Err(PySystemExit::new_err(::s10::REPLAN_EXIT_CODE).into())
    }
}

fn is_snake_case(s: &str) -> bool {
    // This may look dumb and it is, but the [`is_case()` implementation][1] is
    // no better and less expressive in that you can't express boundaries.
    //
    // TODO: Don't allocate a string to test a string.
    //
    // [1]: https://github.com/rutrum/convert-case/blob/b9dd92b4394745e15943a604890cdc57fa6bd289/src/lib.rs#L366
    s.split('.').all(|segment| {
        !segment.is_empty()
            && segment
                .without_boundaries(&convert_case::Boundary::digits())
                .to_case(convert_case::Case::Snake)
                == segment
    })
}

#[derive(Clone, Copy)]
enum BackendEngine {
    Jax,
    Cranelift,
}

fn validate_rates(
    simulation_rate: f64,
    telemetry_rate: Option<f64>,
) -> Result<(time::Duration, u64), Error> {
    if simulation_rate <= 0.0 {
        return Err(Error::UnknownCommand(format!(
            "simulation_rate must be > 0 Hz, got {}",
            simulation_rate
        )));
    }
    let sim_time_step = time::Duration::from_secs_f64(1.0 / simulation_rate);
    let ticks_per_telemetry = match telemetry_rate {
        Some(rate) => {
            if rate <= 0.0 {
                return Err(Error::UnknownCommand(format!(
                    "telemetry_rate must be > 0 Hz, got {}",
                    rate
                )));
            }
            let ratio = simulation_rate / rate;
            let rounded = ratio.round();
            if (ratio - rounded).abs() > 1e-9 || rounded < 1.0 {
                return Err(Error::UnknownCommand(format!(
                    "telemetry_rate ({} Hz) must evenly divide simulation_rate ({} Hz); got ratio {}",
                    rate, simulation_rate, ratio
                )));
            }
            rounded as u64
        }
        None => 1,
    };
    Ok((sim_time_step, ticks_per_telemetry.max(1)))
}

fn parse_backend_config(
    requested_backend: &str,
) -> Result<(BackendEngine, &'static str, bool), Error> {
    let selected = std::env::var("ELODIN_BACKEND")
        .unwrap_or_else(|_| requested_backend.to_string())
        .trim()
        .to_ascii_lowercase();
    match selected.as_str() {
        "cranelift" | "cpu" => Ok((BackendEngine::Cranelift, "cpu", false)),
        "jax-cpu" | "jax" => Ok((BackendEngine::Jax, "cpu", false)),
        "jax-gpu" => Ok((BackendEngine::Jax, "gpu", true)),
        other => Err(Error::UnknownCommand(format!(
            "unknown backend '{other}': expected one of 'cranelift', 'cpu', 'jax-cpu', 'jax-gpu'"
        ))),
    }
}

fn validate_component_metadata(component: &crate::PyComponent) -> Result<(), Error> {
    if component
        .metadata
        .get("transient")
        .is_some_and(|value| value == "true")
    {
        for conflicting_key in ["external_control", "wait_for_write", "record_every_tick"] {
            if component
                .metadata
                .get(conflicting_key)
                .is_some_and(|value| value == "true")
            {
                return Err(Error::PyO3(PyValueError::new_err(format!(
                    "component '{}' cannot be both transient and {conflicting_key}",
                    component.name
                ))));
            }
        }
    }
    Ok(())
}

#[pymethods]
impl WorldBuilder {
    #[new]
    pub fn new() -> Self {
        Self::default()
    }
    #[pyo3(signature = (spawnable, name=None, id=None))]
    pub fn spawn(
        &mut self,
        spawnable: Spawnable,
        name: Option<String>,
        id: Option<String>,
    ) -> Result<EntityId, Error> {
        let entity_id = EntityId {
            inner: impeller::types::EntityId(self.world.entity_len()),
        };
        self.insert(entity_id, spawnable)?;
        self.world.metadata.entity_len += 1;
        let derived_id = match (&name, id) {
            (Some(name), None) => {
                let new_id = name
                    .without_boundaries(&convert_case::Boundary::digits())
                    .to_case(convert_case::Case::Snake);
                if name != &new_id {
                    info!("convert name {:?} to ID {:?}", &name, &new_id);
                }
                Some(new_id)
            }
            (_, Some(id)) => Some(id),
            _ => None,
        };

        if let Some(derived_id) = derived_id {
            if !is_snake_case(&derived_id) {
                error!("the ID should be snake_case but was {:?}", derived_id);
            }
            self.world.metadata.entity_metadata.insert(
                entity_id.inner,
                EntityMetadata {
                    entity_id: entity_id.inner,
                    // TODO: Consider changing this `name` field to `id`.
                    // Perhaps add a human-readable field `display_name` or
                    // `name` after that.
                    name: derived_id,
                    metadata: Default::default(),
                },
            );
        }
        Ok(entity_id)
    }

    pub fn insert(&mut self, entity_id: EntityId, spawnable: Spawnable) -> Result<(), Error> {
        self.topology_generation += 1;
        match spawnable {
            Spawnable::Archetypes(archetypes) => {
                for archetype in &archetypes {
                    for component in &archetype.component_data {
                        validate_component_metadata(component)?;
                    }
                }

                for archetype in archetypes {
                    for (arr, component) in archetype.arrays.iter().zip(archetype.component_data) {
                        let component_id = ComponentId::new(&component.name);
                        let metadata = ComponentMetadata {
                            component_id,
                            name: component.name.clone(),
                            metadata: component.metadata.clone(),
                        };

                        self.world.metadata.component_map.insert(
                            component_id,
                            (ComponentSchema::from(component.clone()), metadata),
                        );
                        let buffer = self.world.host.entry(component_id).or_default();
                        let ty = component.ty.unwrap();
                        let prim_ty: PrimType = ty.ty.into();
                        let size = prim_ty.size();
                        let buf = unsafe { arr.buf(size) };
                        buffer.buffer.extend_from_slice(buf);
                        buffer
                            .entity_ids
                            .extend_from_slice(&entity_id.inner.0.to_le_bytes());
                        self.world.dirty_components.insert(component_id);
                    }
                }
                Ok(())
            }
        }
    }

    /// Resolves the rows of component `name` for `entities`, in that order, once, for
    /// `pre_commit` callbacks to view. Spawning afterwards invalidates the handle.
    #[pyo3(signature = (name, entities, access = "read"))]
    fn prepare_component(
        &mut self,
        py: Python<'_>,
        name: &str,
        entities: Vec<EntityId>,
        access: &str,
    ) -> PyResult<Py<ComponentHandle>> {
        let handle = ComponentHandle::prepare(
            py,
            &self.world,
            name,
            entities,
            access,
            self.topology_generation,
        )
        .and_then(|handle| Py::new(py, handle))
        .inspect_err(|_| self.validation_failures += 1)?;
        // Preparing a handle again after a spawn retires its stale registration.
        self.prepared
            .retain(|old| !handle.get().replaces(old.get()));
        self.prepared.push(handle.clone_ref(py));
        Ok(handle)
    }

    /// Groups handles over the same number of rows, viewed together by `WorldStepContext.batch`.
    fn prepare_batch(&mut self, fields: &Bound<'_, PyDict>) -> PyResult<BatchHandle> {
        fields
            .iter()
            .map(|(name, handle)| Ok((name.extract()?, handle.extract()?)))
            .collect::<PyResult<Vec<_>>>()
            .and_then(BatchHandle::new)
            .inspect_err(|_| self.validation_failures += 1)
    }

    /// The committed history of the `entity.component` pair `name`, for
    /// `WorldStepContext.read_at`.
    fn prepare_component_history(&mut self, name: &str) -> PyResult<HistoryHandle> {
        let handle = HistoryHandle::component(&self.world, name)
            .inspect_err(|_| self.validation_failures += 1)?;
        self.uses_history = true;
        Ok(handle)
    }

    /// The committed history of the message log `name`, for `WorldStepContext.read_at`.
    fn prepare_message_history(&mut self, name: &str) -> HistoryHandle {
        self.uses_history = true;
        HistoryHandle::message(name)
    }

    /// The imported MP4 indexed by component `name`, for `WorldStepContext.read_at`.
    ///
    /// `format` is `"rgba"` (decoded pixels, the default) or `"annexb"`.
    #[pyo3(signature = (name, format="rgba"))]
    fn prepare_video_history(&mut self, name: &str, format: &str) -> PyResult<HistoryHandle> {
        let format = match format {
            "rgba" => elodin_db::video_frames::VideoFormat::Rgba,
            "annexb" => elodin_db::video_frames::VideoFormat::AnnexB,
            other => {
                self.validation_failures += 1;
                return Err(PyValueError::new_err(format!(
                    "video format must be \"rgba\" or \"annexb\", got {other:?}"
                )));
            }
        };
        self.uses_history = true;
        Ok(HistoryHandle::video(name, format))
    }

    /// Components that `WorldStepContext.defer_write` appends to: `fields` maps each value's key
    /// to an `entity.component` pair marked `external_control`.
    fn prepare_timestamped_writer(
        &mut self,
        fields: &Bound<'_, PyDict>,
    ) -> PyResult<TimestampedWriter> {
        let writer = fields
            .iter()
            .map(|(key, name)| Ok((key.extract()?, name.extract()?)))
            .collect::<PyResult<Vec<_>>>()
            .and_then(|fields| TimestampedWriter::new(&self.world, fields))
            .inspect_err(|_| self.validation_failures += 1)?;
        self.uses_history = true;
        Ok(writer)
    }

    /// The batches and hook channels a run's deterministic witness records. `channels` and
    /// `external` map each channel name to `(batch, row_bytes)`: one row per row of one of the
    /// batches. External channels hold what came from outside the simulation; a replay feeds
    /// them back, and no comparison looks at them. `stages` keeps only the stages it names.
    #[pyo3(signature = (batches, channels = None, external = None, stages = None))]
    fn prepare_witness(
        &mut self,
        py: Python<'_>,
        batches: &Bound<'_, PyDict>,
        channels: Option<&Bound<'_, PyDict>>,
        external: Option<&Bound<'_, PyDict>>,
        stages: Option<Vec<String>>,
    ) -> PyResult<Py<Witness>> {
        let witness = Witness::new(batches, channels, external, stages)
            .and_then(|witness| Py::new(py, witness))
            .inspect_err(|_| self.validation_failures += 1)?;
        self.witness = Some(witness.clone_ref(py));
        Ok(witness)
    }

    /// Runs `pre_commit`, the hooks of the run that recorded `trace`, on the rows its witness
    /// kept exactly, without the systems or the DB, and compares what each hook writes with the
    /// recording. The hooks read the recorded external channels unless `live`.
    #[pyo3(signature = (trace, pre_commit, live = false))]
    fn replay_pre_commit(
        &mut self,
        py: Python<'_>,
        trace: PathBuf,
        pre_commit: Option<PyObject>,
        live: bool,
    ) -> PyResult<PyObject> {
        self.validate_prepared()?;
        let witness = self
            .witness
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("prepare_witness first"))?
            .clone_ref(py);
        let witness = witness.get();
        let channels = witness.channels(!live);
        let counters = Arc::new(CallbackCounters::default());
        let hooks = hook_list(py, pre_commit)?
            .iter()
            .map(|hook| Some(hook_runner(py, hook, &channels, None, &counters, None)))
            .collect();
        let mut world = World {
            host: self.world.host.clone(),
            dirty_components: HashSet::new(),
            metadata: self.world.metadata.clone(),
        };
        let report = crate::witness::replay_world(&trace, witness, &mut world, hooks, channels)
            .map_err(PyRuntimeError::new_err)?;
        let json = serde_json::to_string(&report).expect("replay report serializes");
        Ok(py.import("json")?.call_method1("loads", (json,))?.unbind())
    }

    fn recipe(&mut self, py: Python<'_>, recipe_obj: PyObject) -> PyResult<()> {
        // Extract PyRecipe instead of Recipe directly
        let pyrecipe = recipe_obj.extract::<crate::s10::PyRecipe>(py)?;
        let name = pyrecipe.name();
        let rust_recipe = pyrecipe.to_json()?;
        // Parse from JSON since we can't access the inner Recipe directly
        let recipe: ::s10::Recipe = serde_json::from_str(&rust_recipe)
            .map_err(|e| PyValueError::new_err(format!("Failed to parse recipe: {}", e)))?;
        self.recipes.insert(name, recipe);
        Ok(())
    }

    #[pyo3(signature = (entity, temperature_c, emissivity = 1.0))]
    fn thermal_tag(
        &mut self,
        entity: crate::entity::EntityId,
        temperature_c: f32,
        emissivity: f32,
    ) -> Result<(), crate::error::Error> {
        if !temperature_c.is_finite() {
            return Err(Error::PyO3(PyValueError::new_err(
                "thermal_tag temperature_c must be finite",
            )));
        }
        if !(emissivity.is_finite() && (0.0..=1.0).contains(&emissivity)) {
            return Err(Error::PyO3(PyValueError::new_err(
                "thermal_tag emissivity must be finite and between 0 and 1",
            )));
        }
        let entity_name = self
            .world
            .metadata
            .entity_metadata
            .get(&entity.inner)
            .ok_or_else(|| {
                Error::PyO3(PyValueError::new_err(format!(
                    "entity {:?} not found in metadata; spawn it before calling thermal_tag()",
                    entity.inner
                )))
            })?
            .name
            .clone();
        let tag = crate::world::ThermalTagConfig {
            entity_name: entity_name.clone(),
            temperature_c,
            emissivity,
        };
        if let Some(existing) = self
            .world
            .metadata
            .thermal_tags
            .iter_mut()
            .find(|existing| existing.entity_name == entity_name)
        {
            *existing = tag;
        } else {
            self.world.metadata.thermal_tags.push(tag);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        entity,
        name,
        width,
        height,
        fov = None,
        near = 0.01,
        far = 1000.0,
        pos_offset = vec![0.0, 0.0, 0.0],
        rot_offset = vec![0.0, 0.0, 0.0],
        format = "rgba",
        effect = "normal",
        effect_params = None,
        lens_hfov = None,
        create_frustum = false,
        show_ellipsoids = false,
        frustums_color = None,
        projection_color = None,
        frustums_thickness = 0.006,
        frustums_up_marker = "none",
        frustums_up_marker_overlay = true,
        fps = 30.0,
        cinematic = false,
        ev100 = None,
        bloom = None,
        environment = None,
        frustums_face_alpha = impeller_wkt::default_frustums_face_alpha(),
        render_local = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn sensor_camera(
        &mut self,
        entity: crate::entity::EntityId,
        name: String,
        width: u32,
        height: u32,
        fov: Option<f32>,
        near: f32,
        far: f32,
        pos_offset: Vec<f64>,
        rot_offset: Vec<f64>,
        format: &str,
        effect: &str,
        effect_params: Option<&Bound<'_, PyAny>>,
        lens_hfov: Option<f32>,
        create_frustum: bool,
        show_ellipsoids: bool,
        frustums_color: Option<Vec<f32>>,
        projection_color: Option<Vec<f32>>,
        frustums_thickness: f32,
        frustums_up_marker: &str,
        frustums_up_marker_overlay: bool,
        fps: f32,
        cinematic: bool,
        ev100: Option<f32>,
        bloom: Option<&Bound<'_, PyAny>>,
        environment: Option<&Bound<'_, PyAny>>,
        frustums_face_alpha: f32,
        render_local: bool,
    ) -> Result<(), crate::error::Error> {
        if name.chars().any(|c| c.is_whitespace()) {
            return Err(crate::error::Error::PyO3(
                pyo3::exceptions::PyValueError::new_err(
                    "sensor_camera name must not contain whitespace (use dot-separated identifiers, e.g. 'scene_cam')",
                ),
            ));
        }
        let entity_meta = self
            .world
            .metadata
            .entity_metadata
            .get(&entity.inner)
            .ok_or_else(|| {
                crate::error::Error::PyO3(pyo3::exceptions::PyValueError::new_err(format!(
                    "entity {:?} not found in metadata; spawn it before calling sensor_camera()",
                    entity.inner
                )))
            })?;
        let pair_name = format!("{}.{}", entity_meta.name, name);
        if width == 0 || height == 0 {
            return Err(Error::PyO3(PyValueError::new_err(
                "sensor_camera width and height must be greater than zero",
            )));
        }
        if fov.is_some() && lens_hfov.is_some() {
            return Err(Error::PyO3(PyValueError::new_err(
                "sensor_camera fov and lens_hfov are mutually exclusive",
            )));
        }
        if lens_hfov.is_some_and(|fov| !(fov > 0.0 && fov < 180.0 && fov.is_finite())) {
            return Err(Error::PyO3(PyValueError::new_err(
                "sensor_camera lens_hfov must be finite and between 0 and 180 degrees",
            )));
        }
        let fov = fov
            .or_else(|| {
                lens_hfov.map(|hfov| impeller_wkt::vertical_fov_from_hfov(hfov, width, height))
            })
            .unwrap_or(90.0);
        if !(fov > 0.0 && fov < 180.0 && fov.is_finite()) {
            return Err(Error::PyO3(PyValueError::new_err(
                "sensor_camera fov must be finite and between 0 and 180 degrees",
            )));
        }
        if !(near > 0.0 && far > near && near.is_finite() && far.is_finite()) {
            return Err(Error::PyO3(PyValueError::new_err(
                "sensor_camera requires finite clipping planes with 0 < near < far",
            )));
        }
        match format {
            "rgba" | "gray8" | "h264" => {}
            _ => {
                return Err(crate::error::Error::PyO3(
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "unsupported format '{}': expected 'rgba', 'gray8', or 'h264'",
                        format
                    )),
                ));
            }
        }
        if matches!(format, "gray8" | "h264")
            && (!width.is_multiple_of(2) || !height.is_multiple_of(2))
        {
            return Err(Error::PyO3(PyValueError::new_err(
                "sensor_camera gray8 and h264 width and height must be even",
            )));
        }
        let effect_params = match effect_params {
            Some(params) => py_json_value(params)?,
            None => serde_json::json!({}),
        };
        impeller_wkt::SensorEffect::parse(effect, &effect_params, ev100)
            .map_err(|err| Error::PyO3(PyValueError::new_err(format!("sensor_camera {err}"))))?;

        let pos_off = [
            *pos_offset.first().unwrap_or(&0.0),
            *pos_offset.get(1).unwrap_or(&0.0),
            *pos_offset.get(2).unwrap_or(&0.0),
        ];
        if rot_offset.len() != 3 {
            return Err(crate::error::Error::PyO3(
                pyo3::exceptions::PyValueError::new_err(
                    "sensor_camera rot_offset must be a 3-element list [roll, pitch, yaw] in degrees",
                ),
            ));
        }
        if !rot_offset.iter().all(|v| v.is_finite()) {
            return Err(crate::error::Error::PyO3(
                pyo3::exceptions::PyValueError::new_err(
                    "sensor_camera rot_offset must contain finite values",
                ),
            ));
        }
        let rot_off = [rot_offset[0], rot_offset[1], rot_offset[2]];
        if frustums_thickness <= 0.0 {
            return Err(crate::error::Error::PyO3(
                pyo3::exceptions::PyValueError::new_err(
                    "sensor_camera frustums_thickness must be > 0",
                ),
            ));
        }
        if !frustums_face_alpha.is_finite() || !(0.0..=1.0).contains(&frustums_face_alpha) {
            return Err(crate::error::Error::PyO3(
                pyo3::exceptions::PyValueError::new_err(
                    "sensor_camera frustums_face_alpha must be finite and between 0 and 1",
                ),
            ));
        }
        if !(fps > 0.0 && fps.is_finite()) {
            return Err(crate::error::Error::PyO3(
                pyo3::exceptions::PyValueError::new_err(format!(
                    "sensor_camera fps must be a positive finite number, got {fps}"
                )),
            ));
        }
        let frustums_up_marker = impeller_wkt::FrustumUpMarker::from_str(frustums_up_marker)
            .map_err(|_| {
                Error::PyO3(PyValueError::new_err(format!(
                    "sensor_camera frustums_up_marker must be 'none' or 'highlight', got '{frustums_up_marker}'"
                )))
            })?;
        if !cinematic_look_requires_cinematic(
            cinematic,
            environment.is_some(),
            ev100.is_some() && effect != "lwir",
            bloom.is_some(),
        ) {
            return Err(Error::PyO3(PyValueError::new_err(
                "bloom and environment require cinematic=True; ev100 requires cinematic=True or effect='lwir'",
            )));
        }
        let bloom = bloom.map(parse_sensor_camera_bloom).transpose()?;
        let environment = environment
            .map(parse_sensor_camera_environment)
            .transpose()?;
        if render_local && environment.is_some() {
            return Err(Error::PyO3(PyValueError::new_err(
                "render_local sensor cameras share the schematic environment; configure it there",
            )));
        }

        let color_from_vec = |value: Option<Vec<f32>>,
                              default_color: impeller_wkt::Color,
                              field: &str|
         -> Result<impeller_wkt::Color, crate::error::Error> {
            let Some(value) = value else {
                return Ok(default_color);
            };
            if !(value.len() == 3 || value.len() == 4) {
                return Err(crate::error::Error::PyO3(
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "sensor_camera {field} must be [r, g, b] or [r, g, b, a]"
                    )),
                ));
            }
            Ok(impeller_wkt::Color::rgba(
                value[0].clamp(0.0, 1.0),
                value[1].clamp(0.0, 1.0),
                value[2].clamp(0.0, 1.0),
                value.get(3).copied().unwrap_or(1.0).clamp(0.0, 1.0),
            ))
        };

        self.world
            .metadata
            .sensor_cameras
            .push(crate::world::SensorCameraConfig {
                render_local,
                entity_name: entity_meta.name.clone(),
                camera_name: pair_name,
                width,
                height,
                fov_degrees: fov,
                near,
                far,
                pos_offset: pos_off,
                rot_offset: rot_off,
                format: format.to_string(),
                effect: effect.to_string(),
                effect_params,
                lens_hfov_degrees: lens_hfov,
                create_frustum,
                show_ellipsoids,
                frustums_color: color_from_vec(
                    frustums_color,
                    impeller_wkt::default_viewport_frustums_color(),
                    "frustums_color",
                )?,
                frustums_face_alpha,
                projection_color: color_from_vec(
                    projection_color,
                    impeller_wkt::default_viewport_projection_color(),
                    "projection_color",
                )?,
                frustums_thickness,
                frustums_up_marker,
                frustums_up_marker_overlay,
                fps,
                cinematic,
                ev100,
                bloom,
                environment,
            });
        if let Err(err) = self.validate_cinematic_owners() {
            self.world.metadata.sensor_cameras.pop();
            return Err(err);
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        sys,
        simulation_rate = 120.0,
        generate_real_time = false,
        telemetry_rate = None,
        default_playback_speed = 1.0,
        max_ticks = None,
        optimize = false,
        is_canceled = None,
        pre_step = None,
        post_step = None,
        db_path = None,
        interactive = true,
        start_timestamp = None,
        log_level = None,
        backend = "cranelift",
        simulation_source_entrypoint = None,
        on_receipt = None,
        workers = 1,
        pre_commit = None,
        timing = None,
        synchronous_commits = false,
        determinism_trace = None,
        tick_exchange = None,
    ))]
    pub fn run(
        &mut self,
        py: Python<'_>,
        sys: PySystem,
        simulation_rate: f64,
        generate_real_time: bool,
        telemetry_rate: Option<f64>,
        default_playback_speed: f64,
        max_ticks: Option<u64>,
        optimize: bool,
        is_canceled: Option<PyObject>,
        pre_step: Option<PyObject>,
        post_step: Option<PyObject>,
        db_path: Option<String>,
        interactive: bool,
        start_timestamp: Option<i64>,
        log_level: Option<String>,
        backend: &str,
        simulation_source_entrypoint: Option<String>,
        on_receipt: Option<PyObject>,
        workers: usize,
        pre_commit: Option<PyObject>,
        timing: Option<Timing>,
        synchronous_commits: bool,
        determinism_trace: Option<Py<DeterminismTrace>>,
        tick_exchange: Option<Py<TickExchange>>,
    ) -> Result<Option<String>, Error> {
        let log_level = log_level.as_deref().map(normalize_log_level).transpose()?;
        let filter = if std::env::var("RUST_LOG").is_ok() {
            tracing_subscriber::EnvFilter::builder().from_env_lossy()
        } else if let Some(log_level) = log_level {
            tracing_subscriber::EnvFilter::builder()
                .parse_lossy(format!("info,elodin_db={log_level}"))
        } else {
            tracing_subscriber::EnvFilter::builder()
                .with_default_directive("info".parse().expect("invalid filter"))
                .from_env_lossy()
        };
        let _ = tracing_subscriber::fmt::fmt()
            .with_env_filter(filter)
            .with_timer(tracing_subscriber::fmt::time::ChronoLocal::new(
                "%Y-%m-%d %H:%M:%S%.3f".to_string(),
            ))
            .try_init();

        let args = py
            .import("sys")?
            .getattr("argv")?
            .extract::<Vec<String>>()?;
        let path = args.first().ok_or(Error::MissingArg("path".to_string()))?;
        let path = PathBuf::from(path);
        let args = Args::parse_from(args);
        self.validate_cinematic_owners()?;
        match args {
            Args::Run {
                addr,
                no_s10,
                liveness_port,
                optimize: _,
            } => {
                if let Some(plan) = std::env::var_os(::s10::PLAN_ENV) {
                    self.check_plan(Path::new(&plan), &path, addr, optimize)?;
                }
                // Safety: set before the sim runtime thread starts; used only by this process's
                // final `ELODIN_SIM_SUMMARY_JSON` emission.
                unsafe {
                    std::env::set_var("ELODIN_SIM_ENTRY_UNIX_NS", unix_now_ns().to_string());
                }
                let cancel_token = CancelToken::new();
                install_signal_handlers(cancel_token.clone());
                self.validate_prepared()?;
                let mut exec = self.build_with_backend(
                    py,
                    sys,
                    simulation_rate,
                    generate_real_time,
                    telemetry_rate,
                    default_playback_speed,
                    max_ticks,
                    backend,
                    workers,
                    timing.unwrap_or_default(),
                    true,
                )?;
                if let Some(exchange) = &tick_exchange {
                    for (_, handle) in &exchange.get().components.get().fields {
                        if !self.prepared.iter().any(|own| own.is(handle)) {
                            return Err(PyValueError::new_err(
                                "tick_exchange requires current handles prepared on this world",
                            )
                            .into());
                        }
                    }
                }
                if pre_commit.is_some() || tick_exchange.is_some() {
                    self.reject_shared_writes(&exec)?;
                }
                // Safety: set before the sim runtime thread starts; see note above.
                unsafe {
                    std::env::set_var("ELODIN_SIM_COMPILE_DONE_UNIX_NS", unix_now_ns().to_string());
                }
                let recipes = self.recipes.clone();
                // Create a cancel token that can be used to gracefully stop s10 recipes
                // from within the simulation callbacks (e.g., post_step)
                // Also store the thread handle so we can join it before Python cleanup
                let (recipe_cancel_token, s10_thread_handle) = if !no_s10 && !recipes.is_empty() {
                    let token = CancelToken::new();
                    let s10_token = token.clone();
                    let handle = std::thread::spawn(move || {
                        let rt = tokio::runtime::Builder::new_current_thread()
                            .enable_all() // Enable IO, time, and signal drivers for process spawning
                            .build()
                            .map_err(|err| miette!("rt err {}", err))
                            .unwrap();
                        let group = ::s10::Recipe::Group(GroupRecipe {
                            recipes,
                            ..Default::default()
                        });
                        rt.block_on(run_recipe_with_token(
                            "world".to_string(),
                            group,
                            false,
                            false,
                            s10_token,
                        ))
                        .unwrap();
                    });
                    (Some(token), Some(handle))
                } else {
                    (None, None)
                };
                if let Some(port) = liveness_port {
                    stellarator::struc_con::stellar(move || ::s10::liveness::monitor(port));
                }

                // Only a persistent DB keeps a snapshot of the simulation source.
                let source_capture_entrypoint = db_path
                    .as_ref()
                    .and(simulation_source_entrypoint.as_deref());
                let db_path = match db_path {
                    Some(p) => PathBuf::from(p),
                    None => tempfile::tempdir()?.keep().join("db"),
                };
                let cancel_token_for_loop = cancel_token.clone();
                // Clone cancel tokens for each closure that needs it
                let pre_step_cancel_token = recipe_cancel_token.clone();
                let post_step_cancel_token = recipe_cancel_token.clone();
                let counters = Arc::new(CallbackCounters::default());
                counters
                    .prepared_handles
                    .store(self.prepared.len() as u64, atomic::Ordering::Relaxed);
                counters
                    .validation_failures
                    .store(self.validation_failures, atomic::Ordering::Relaxed);
                let hooks = hook_list(py, pre_commit)?;
                let (pre_step_counters, post_step_counters) = (counters.clone(), counters.clone());
                let video_readers = new_video_readers();
                let (pre_video_readers, post_video_readers) =
                    (video_readers.clone(), video_readers);
                let step_callbacks = pre_step.is_some() || post_step.is_some();
                let synchronous_commits = synchronous_commits || self.uses_history;
                let db_server = elodin_db::Server::new(&db_path, addr)
                    .map_err(|e| {
                        if matches!(&e, elodin_db::Error::Io(io) if io.kind() == std::io::ErrorKind::AddrInUse) {
                            crate::Error::Io(std::io::Error::new(
                                std::io::ErrorKind::AddrInUse,
                                format!("port {} is already in use — is another elodin instance running? Kill it with: lsof -tiTCP:{} -sTCP:LISTEN | xargs kill -9", addr.port(), addr.port()),
                            ))
                        } else {
                            crate::Error::DB(e)
                        }
                    })?;
                let trace = determinism_trace.as_ref().map(|trace| trace.get());
                let channels =
                    trace.map_or_else(Channels::default, |t| t.witness().channels(false));
                let pre_commit = hooks
                    .iter()
                    .map(|hook| {
                        let db = Some(db_server.db.clone());
                        hook_runner(
                            py,
                            hook,
                            &channels,
                            db,
                            &counters,
                            recipe_cancel_token.clone(),
                        )
                    })
                    .collect::<Vec<_>>();
                let witness = match trace {
                    Some(trace) => {
                        let labels = trace.witness().labels(&hooks, &pre_commit);
                        Some(trace.plan(exec.world(), channels, labels)?)
                    }
                    None => None,
                };
                let grpc_addr = elodin_db::grpc::grpc_addr(addr);
                let grpc_db = db_server.db.clone();
                let listener = std::net::TcpListener::bind(grpc_addr).map_err(|e| {
                    crate::Error::Io(std::io::Error::new(
                        e.kind(),
                        format!("failed to bind gRPC server at {grpc_addr}: {e}"),
                    ))
                })?;
                stellarator::struc_con::tokio(move |_| async move {
                    if let Err(error) = elodin_db::grpc::serve_listener(listener, grpc_db).await {
                        tracing::error!(?error, "gRPC server exited");
                    }
                });
                crate::impeller_server::prime_schematic_assets(
                    &db_server.db,
                    exec.world_mut(),
                    simulation_source_entrypoint.as_deref().map(Path::new),
                )
                .map_err(crate::Error::DB)?;
                elodin_db::assets_http::spawn_assets_http(
                    &db_path,
                    addr,
                    true,
                    Some(db_server.db.clone()),
                )?;
                capture_simulation_source(py, &db_path, source_capture_entrypoint)?;
                let run_result = py.allow_threads(|| {
                    // Run the async executor (and therefore the JIT tick_fn) on a
                    // dedicated thread with a 256 MB stack. Large customer simulations
                    // compile many Cranelift ExplicitSlot buffers per function; the
                    // default 8 MB main-thread stack is insufficient for ticks that
                    // chain hundreds of large intermediate tensors. This matches the
                    // stack size used by `cranelift-mlir`'s checkpoint verifier.
                    let handle = std::thread::Builder::new()
                        .name("elodin-sim-runtime".into())
                        .stack_size(256 * 1024 * 1024)
                        .spawn(move || {
                            on_python_runtime_thread(|| {
                                stellarator::run(|| {
                                    crate::impeller_server::Server::new(db_server, exec)
                                    .run_with_cancellation(
                                        move || {
                                            let cancelled = if let Some(ref func) = is_canceled {
                                                Python::with_gil(|py| {
                                                    func.call0(py).and_then(|result| {
                                                        result.extract::<bool>(py)
                                                    })
                                                })
                                                .unwrap_or(false)
                                            } else {
                                                false
                                            };
                                            if cancelled {
                                                cancel_token_for_loop.cancel();
                                            }
                                            cancelled
                                        },
                                        move |tick_count,
                                              db: &Arc<elodin_db::DB>,
                                              timestamp: Timestamp| {
                                            if let Some(ref func) = pre_step {
                                                Python::with_gil(|py| {
                                                    let tick_count_py = tick_count
                                                        .into_bound_py_any(py)
                                                        .unwrap_or_else(|_| {
                                                            py.None().into_bound(py)
                                                        });
                                                    let ctx = StepContext::new(
                                                        db.clone(),
                                                        timestamp,
                                                        tick_count,
                                                        pre_step_cancel_token.clone(),
                                                        pre_step_counters.clone(),
                                                        pre_video_readers.clone(),
                                                    );
                                                    match Py::new(py, ctx) {
                                                        Ok(ctx_py) => {
                                                            if let Err(e) = func
                                                                .call1(py, (tick_count_py, ctx_py))
                                                            {
                                                                tracing::warn!(
                                                                    "pre_step error {e}"
                                                                );
                                                            }
                                                        }
                                                        Err(e) => {
                                                            tracing::warn!(
                                                                "failed to create StepContext: {e}"
                                                            );
                                                        }
                                                    }
                                                });
                                            }
                                        },
                                        move |tick_count,
                                              db: &Arc<elodin_db::DB>,
                                              timestamp: Timestamp| {
                                            if let Some(ref func) = post_step {
                                                Python::with_gil(|py| {
                                                    let tick_count_py = tick_count
                                                        .into_bound_py_any(py)
                                                        .unwrap_or_else(|_| {
                                                            py.None().into_bound(py)
                                                        });
                                                    let ctx = StepContext::new(
                                                        db.clone(),
                                                        timestamp,
                                                        tick_count,
                                                        post_step_cancel_token.clone(),
                                                        post_step_counters.clone(),
                                                        post_video_readers.clone(),
                                                    );
                                                    match Py::new(py, ctx) {
                                                        Ok(ctx_py) => {
                                                            if let Err(e) = func
                                                                .call1(py, (tick_count_py, ctx_py))
                                                            {
                                                                tracing::warn!(
                                                                    "post_step error {e}"
                                                                );
                                                            }
                                                        }
                                                        Err(e) => {
                                                            tracing::warn!(
                                                                "failed to create StepContext: {e}"
                                                            );
                                                        }
                                                    }
                                                });
                                            }
                                        },
                                        step_callbacks,
                                        synchronous_commits,
                                        tick_exchange,
                                        pre_commit,
                                        counters,
                                        witness,
                                        interactive,
                                        start_timestamp.map(Timestamp),
                                        cancel_token,
                                    )
                                })
                            })
                        })
                        .expect("failed to spawn elodin-sim-runtime thread");
                    let result = match handle.join() {
                        Ok(r) => r,
                        Err(payload) => {
                            std::panic::resume_unwind(payload);
                        }
                    };

                    // Clean up s10 thread before exiting py.allow_threads() to prevent
                    // race conditions between s10's tokio runtime cleanup and Python's
                    // garbage collector. This fixes "corrupted double-linked list" errors.
                    if let Some(token) = recipe_cancel_token {
                        tracing::debug!("Cancelling s10 recipes...");
                        token.cancel();
                    }
                    if let Some(handle) = s10_thread_handle {
                        tracing::debug!("Waiting for s10 thread to finish...");
                        match handle.join() {
                            Ok(_) => tracing::debug!("s10 thread joined successfully"),
                            Err(e) => tracing::warn!("s10 thread panicked: {:?}", e),
                        }
                    }

                    result
                });
                let receipt = run_result?;
                capture_simulation_source(py, &db_path, source_capture_entrypoint)?;
                let Some(receipt) = receipt else {
                    return Ok(None);
                };
                if let Some(on_receipt) = on_receipt {
                    on_receipt.call1(py, (receipt.to_py(py)?,))?;
                }
                match receipt.failure() {
                    Some(failure) => Err(PyRuntimeError::new_err(failure.to_string()).into()),
                    None => Ok(None),
                }
            }
            Args::TerrainPrepare { output } => {
                let request = self.terrain_preparation.as_ref().ok_or_else(|| {
                    PyValueError::new_err(
                        "Declare terrain regions in the Python schematic before preparation",
                    )
                })?;
                std::fs::write(
                    output,
                    serde_json::to_vec_pretty(request)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?,
                )?;
                Ok(None)
            }
            Args::Plan { addr, out_dir } => {
                // Canonicalize the path to ensure s10 can find the file regardless of working directory
                let canonical_path = std::fs::canonicalize(&path).unwrap_or(path);
                let recipe = self.sim_recipe(canonical_path, addr, optimize);
                let toml = toml::to_string_pretty(&recipe)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?;
                let plan_path = out_dir.join("s10.toml");
                std::fs::write(&plan_path, toml)?;
                Ok(None)
            }
            Args::Params => {
                println!("{}", crate::monte_carlo::spec_json()?);
                Ok(None)
            }
            Args::Bench {
                ticks,
                profile: enable_profiling,
                detail: enable_detail,
            } => {
                if !enable_profiling {
                    // Standard bench mode - just run and show timing
                    let mut exec = self.build(
                        py,
                        sys,
                        simulation_rate,
                        generate_real_time,
                        telemetry_rate,
                        default_playback_speed,
                        max_ticks,
                        optimize,
                        db_path.clone(),
                        backend,
                        start_timestamp,
                        workers,
                        None,
                    )?;
                    exec.exec.profiler_mut().detailed_timing = enable_detail;
                    exec.run(py, ticks, true, None)?;
                    let profile = exec.profile();
                    let tpt = profile.get("ticks_per_telemetry").copied().unwrap_or(1.0) as u64;
                    println!(
                        "= tick time:          {:.3} ms (median {:.3} ms, batch of {} ticks)",
                        profile["tick"], profile["tick_median"], tpt
                    );
                    println!(
                        "warm-up:              {:.3} ms (first batch)",
                        profile["warmup"]
                    );
                    println!("build time:           {:.3} ms", profile["build"]);
                    println!("real_time_factor:     {:.3}", profile["real_time_factor"]);
                    println!(
                        "real_time_factor_median: {:.3}",
                        profile["real_time_factor_median"]
                    );
                    if enable_detail {
                        println!("copy_to_client time:  {:.3} ms", profile["copy_to_client"]);
                        println!("execute_buffers time: {:.3} ms", profile["execute_buffers"]);
                        println!("copy_to_host time:    {:.3} ms", profile["copy_to_host"]);
                        println!("h2d_upload time:      {:.3} ms", profile["h2d_upload"]);
                        println!(
                            "kernel_invoke time:   {:.3} ms ({} invocations)",
                            profile["kernel_invoke"], tpt
                        );
                        println!("d2h_download time:    {:.3} ms", profile["d2h_download"]);
                        println!("add_to_history time:  {:.3} ms", profile["add_to_history"]);
                    }
                    Ok(None)
                } else {
                    // Profiling mode enabled - run full analysis with DOT graph export

                    // Set up output directory near the simulation file
                    let sim_file_dir = path.parent().unwrap_or_else(|| Path::new("."));
                    let output_dir = sim_file_dir.join("profile_output");
                    std::fs::create_dir_all(&output_dir)?;

                    // Set XLA flags for DOT graph output
                    let dot_dir = output_dir.join("graphs");
                    std::fs::create_dir_all(&dot_dir)?;

                    // Save existing XLA_FLAGS to restore later
                    let previous_xla_flags = std::env::var("XLA_FLAGS").ok();
                    let new_flags =
                        format!("--xla_dump_to={} --xla_dump_hlo_as_dot", dot_dir.display());

                    // Combine with existing flags if present
                    let combined_flags = if let Some(ref prev) = previous_xla_flags {
                        format!("{} {}", prev, new_flags)
                    } else {
                        new_flags
                    };

                    unsafe {
                        std::env::set_var("XLA_FLAGS", &combined_flags);
                    }

                    // Guard to restore XLA_FLAGS on scope exit (even on error)
                    struct XlaFlagsGuard(Option<String>);
                    impl Drop for XlaFlagsGuard {
                        fn drop(&mut self) {
                            unsafe {
                                match &self.0 {
                                    Some(prev) => std::env::set_var("XLA_FLAGS", prev),
                                    None => std::env::remove_var("XLA_FLAGS"),
                                }
                            }
                        }
                    }
                    let _xla_guard = XlaFlagsGuard(previous_xla_flags);

                    let mut exec = self.build_with_backend(
                        py,
                        sys,
                        simulation_rate,
                        generate_real_time,
                        telemetry_rate,
                        default_playback_speed,
                        max_ticks,
                        backend,
                        workers,
                        Timing::Summary,
                        false,
                    )?;

                    let build_time_ms = exec.profiler_mut().build.mean();
                    let mut compiled_exec = exec;

                    // XLA_FLAGS automatically restored when _xla_guard is dropped here
                    drop(_xla_guard);

                    // Rename DOT files to simpler names while preserving module numbers
                    if let Ok(entries) = std::fs::read_dir(&dot_dir) {
                        for entry in entries.filter_map(|e| e.ok()) {
                            let path = entry.path();
                            if let Some(filename) = path.file_name().and_then(|n| n.to_str()) {
                                // Extract module number if present (e.g., "module_0001" -> "0001")
                                let module_num = filename
                                    .strip_prefix("module_")
                                    .and_then(|s| s.split('.').next())
                                    .unwrap_or("");

                                // Simplify: module_0001.jit__unnamed_wrapped_function_.cpu_after_optimizations.dot
                                // → module_0001_cpu_after_optimizations.dot (or cpu_after_optimizations.dot if no module num)
                                let new_name = if filename.contains("before_optimizations")
                                    && filename.ends_with(".dot")
                                {
                                    if module_num.is_empty() {
                                        "before_optimizations.dot".to_string()
                                    } else {
                                        format!("module_{}_before_optimizations.dot", module_num)
                                    }
                                } else if filename.contains("cpu_after_optimizations")
                                    && filename.ends_with(".dot")
                                {
                                    if module_num.is_empty() {
                                        "cpu_after_optimizations.dot".to_string()
                                    } else {
                                        format!("module_{}_cpu_after_optimizations.dot", module_num)
                                    }
                                } else if filename.contains("ir-no-opt.ll") {
                                    if module_num.is_empty() {
                                        "llvm_ir_before_opt.ll".to_string()
                                    } else {
                                        format!("module_{}_llvm_ir_before_opt.ll", module_num)
                                    }
                                } else if filename.contains("ir-with-opt.ll") {
                                    if module_num.is_empty() {
                                        "llvm_ir_after_opt.ll".to_string()
                                    } else {
                                        format!("module_{}_llvm_ir_after_opt.ll", module_num)
                                    }
                                } else if filename.ends_with(".o") {
                                    if module_num.is_empty() {
                                        "compiled_module.o".to_string()
                                    } else {
                                        format!("module_{}_compiled.o", module_num)
                                    }
                                } else {
                                    continue; // Keep other files as-is
                                };

                                let new_path = dot_dir.join(new_name);
                                let _ = std::fs::rename(&path, &new_path);
                            }
                        }
                    }

                    let hlo_text = match &compiled_exec {
                        WorldExec::Jax(_) => String::from("JAX backend profile"),
                        WorldExec::Cranelift(_) => String::from("Cranelift backend profile"),
                    };

                    // Save HLO dump to output directory
                    let hlo_dump_path = output_dir.join("hlo_dump.txt");
                    std::fs::write(&hlo_dump_path, &hlo_text)?;

                    // === FULL PROFILING ANALYSIS ===

                    // Parse and analyze HLO
                    let mut op_counts = HashMap::<String, usize>::new();
                    let mut instruction_count = 0;
                    let mut op_details = HashMap::<String, Vec<String>>::new();
                    let mut source_line_ops = HashMap::<String, Vec<String>>::new();

                    // Build location map
                    let mut loc_map = HashMap::<String, String>::new();
                    let mut fused_map = HashMap::<String, Vec<String>>::new();

                    for line in hlo_text.lines() {
                        let trimmed = line.trim();

                        // Parse direct location definitions
                        if trimmed.starts_with("#loc") && trimmed.contains(" = loc(\"") {
                            if let Some(eq_pos) = trimmed.find(" = loc(\"") {
                                let loc_id = &trimmed[..eq_pos];
                                let after_eq = &trimmed[eq_pos + 8..];
                                if let Some(quote_end) = after_eq.find('"') {
                                    let file_path = &after_eq[..quote_end];
                                    let after_quote = &after_eq[quote_end + 1..];
                                    if file_path.contains(".py") && after_quote.starts_with(':') {
                                        let line_col = &after_quote[1..];
                                        if let Some(colon_pos) = line_col.find(':') {
                                            let line_num = &line_col[..colon_pos];
                                            let filename = if let Some(slash) = file_path.rfind('/')
                                            {
                                                &file_path[slash + 1..]
                                            } else {
                                                file_path
                                            };
                                            loc_map.insert(
                                                loc_id.to_string(),
                                                format!("{}:{}", filename, line_num),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        // Parse fused locations
                        else if trimmed.starts_with("#loc")
                            && trimmed.contains(" = loc(fused[")
                            && let Some(eq_pos) = trimmed.find(" = loc(fused[")
                        {
                            let loc_id = &trimmed[..eq_pos];
                            let after_fused = &trimmed[eq_pos + 13..];
                            if let Some(bracket_end) = after_fused.find("])") {
                                let locs_str = &after_fused[..bracket_end];
                                let fused_locs: Vec<String> =
                                    locs_str.split(',').map(|s| s.trim().to_string()).collect();
                                fused_map.insert(loc_id.to_string(), fused_locs);
                            }
                        }
                    }

                    // Resolve fused locations
                    let mut fused_resolutions = Vec::new();
                    for (fused_id, constituent_locs) in &fused_map {
                        for constituent_loc in constituent_locs {
                            if let Some(resolved) = loc_map.get(constituent_loc) {
                                fused_resolutions.push((fused_id.clone(), resolved.clone()));
                                break;
                            }
                        }
                    }
                    for (fused_id, resolved) in fused_resolutions {
                        loc_map.insert(fused_id, resolved);
                    }

                    // Complexity estimation helpers
                    let parse_tensor_dims = |text: &str| -> Vec<u64> {
                        let mut dims = Vec::new();
                        if let Some(tensor_start) = text.find("tensor<")
                            && let Some(tensor_end) = text[tensor_start..].find('>')
                        {
                            let tensor_spec = &text[tensor_start + 7..tensor_start + tensor_end];
                            for part in tensor_spec.split('x') {
                                if let Ok(dim) = part.parse::<u64>() {
                                    dims.push(dim);
                                } else {
                                    break;
                                }
                            }
                        }
                        dims
                    };

                    let estimate_op_complexity = |op_name: &str, hlo_line: &str| -> u64 {
                        let dims = parse_tensor_dims(hlo_line);
                        let tensor_size: u64 = if dims.is_empty() {
                            1
                        } else {
                            dims.iter().product()
                        };

                        let base_cost = if op_name.contains("dot_general") {
                            return tensor_size * 10;
                        } else if op_name.contains("dot") {
                            return tensor_size * 2;
                        } else if op_name.contains("convolution") {
                            return tensor_size * 20;
                        } else if op_name.contains("reduce") {
                            return tensor_size * 2;
                        } else if op_name.contains("sin")
                            || op_name.contains("cos")
                            || op_name.contains("exp")
                            || op_name.contains("log")
                            || op_name.contains("sqrt")
                            || op_name.contains("rsqrt")
                        {
                            return tensor_size * 10;
                        } else if op_name.contains("divide") {
                            5
                        } else if op_name == "call"
                            || op_name.contains("gather")
                            || op_name.contains("scatter")
                        {
                            3
                        } else if op_name.contains("select") {
                            2
                        } else if op_name.contains("add")
                            || op_name.contains("subtract")
                            || op_name.contains("multiply")
                            || op_name.contains("compare")
                            || op_name.contains("negate")
                        {
                            1
                        } else if op_name.contains("reshape")
                            || op_name.contains("transpose")
                            || op_name.contains("broadcast")
                            || op_name.contains("constant")
                            || op_name.contains("convert")
                        {
                            0
                        } else {
                            1
                        };

                        base_cost * tensor_size
                    };

                    // Analyze HLO: count ops and calculate complexity
                    let mut source_line_complexity = HashMap::<String, u64>::new();
                    let mut op_complexity = HashMap::<String, u64>::new();
                    let mut total_complexity = 0u64;

                    for line in hlo_text.lines() {
                        let trimmed = line.trim();
                        if trimmed.starts_with('%') {
                            instruction_count += 1;
                            if let Some(eq_pos) = trimmed.find('=') {
                                let after_eq = &trimmed[eq_pos + 1..].trim();
                                if let Some(op_name) = after_eq.split_whitespace().next() {
                                    *op_counts.entry(op_name.to_string()).or_insert(0) += 1;

                                    let complexity = estimate_op_complexity(op_name, trimmed);
                                    *op_complexity.entry(op_name.to_string()).or_insert(0) +=
                                        complexity;
                                    total_complexity += complexity;

                                    op_details
                                        .entry(op_name.to_string())
                                        .or_default()
                                        .push(trimmed.to_string());

                                    // Extract source location
                                    if let Some(loc_ref_start) = trimmed.rfind("loc(#loc")
                                        && let Some(loc_ref_end) =
                                            trimmed[loc_ref_start..].find(')')
                                    {
                                        let loc_ref = &trimmed
                                            [loc_ref_start + 4..loc_ref_start + loc_ref_end];
                                        if let Some(source_loc) = loc_map.get(loc_ref) {
                                            source_line_ops
                                                .entry(source_loc.clone())
                                                .or_default()
                                                .push(op_name.to_string());
                                            *source_line_complexity
                                                .entry(source_loc.clone())
                                                .or_insert(0) += complexity;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Sort operations
                    let mut op_vec: Vec<_> = op_counts.iter().collect();
                    op_vec.sort_by(|a, b| b.1.cmp(a.1));
                    let mut op_complexity_vec: Vec<_> = op_complexity.iter().collect();
                    op_complexity_vec.sort_by(|a, b| b.1.cmp(a.1));

                    // Analyze components memory
                    let element_size = |prim_type: impeller::types::PrimType| -> usize {
                        match prim_type {
                            impeller::types::PrimType::Bool
                            | impeller::types::PrimType::U8
                            | impeller::types::PrimType::I8 => 1,
                            impeller::types::PrimType::U16 | impeller::types::PrimType::I16 => 2,
                            impeller::types::PrimType::U32
                            | impeller::types::PrimType::I32
                            | impeller::types::PrimType::F32 => 4,
                            impeller::types::PrimType::U64
                            | impeller::types::PrimType::I64
                            | impeller::types::PrimType::F64 => 8,
                        }
                    };

                    let mut input_memory_bytes = 0usize;
                    let mut component_memory: Vec<(String, usize)> = Vec::new();

                    let arg_ids: Vec<_> = match &compiled_exec {
                        WorldExec::Jax(e) => e.tick_exec.metadata.arg_ids.clone(),
                        WorldExec::Cranelift(e) => e.tick_exec.metadata.arg_ids.clone(),
                    };
                    for id in &arg_ids {
                        if let Some(col) = compiled_exec.world().column_by_id(*id) {
                            let shape_size: usize =
                                col.schema.shape().iter().map(|&x| x as usize).product();
                            let elem_size = element_size(col.schema.prim_type);
                            let mem_bytes = col.len() * shape_size * elem_size;
                            input_memory_bytes += mem_bytes;
                            component_memory.push((col.metadata.name.clone(), mem_bytes));
                        }
                    }

                    component_memory.sort_by_key(|m| std::cmp::Reverse(m.1));
                    let input_memory_kb = input_memory_bytes as f64 / 1024.0;

                    // Print analysis
                    println!("\n=== SYSTEM PROFILE ===");
                    println!("\n[Compilation]");
                    println!("  Build time:        {:.3} ms", build_time_ms);

                    println!("\n[HLO Analysis]");
                    println!("  Total instructions: {}", instruction_count);
                    println!("  HLO text dump:      {}", hlo_dump_path.display());

                    // Check for DOT graph files
                    if let Ok(entries) = std::fs::read_dir(&dot_dir) {
                        let dot_files: Vec<_> = entries
                            .filter_map(|e| e.ok())
                            .map(|e| e.path())
                            .filter(|p| p.extension().map(|ext| ext == "dot").unwrap_or(false))
                            .collect();

                        if !dot_files.is_empty() {
                            println!(
                                "  Graph visualization: {} ({} DOT file{})",
                                dot_dir.display(),
                                dot_files.len(),
                                if dot_files.len() == 1 { "" } else { "s" }
                            );

                            // Show example viewing command for the first optimized graph found
                            let example_file = dot_files
                                .iter()
                                .find(|p| {
                                    p.file_name()
                                        .and_then(|n| n.to_str())
                                        .map(|n| n.contains("after_optimizations"))
                                        .unwrap_or(false)
                                })
                                .or_else(|| dot_files.first());

                            if let Some(file) = example_file {
                                println!("    View with: xdot {}", file.display());
                                println!(
                                    "    Or render: dot -Tpng {} -o graph.png",
                                    file.display()
                                );
                            }
                        }
                    }

                    println!("\n[Operation Breakdown]");
                    println!("  By Complexity (estimated FLOPs):");
                    for (op, complexity) in op_complexity_vec.iter().take(10) {
                        let count = op_counts.get(*op).unwrap_or(&0);
                        let complexity_pct =
                            (**complexity as f64 / total_complexity as f64) * 100.0;
                        let count_pct = (*count as f64 / instruction_count as f64) * 100.0;
                        println!(
                            "  {:20} {:6} FLOPs ({:5.1}%) - {:4} ops ({:4.1}%)",
                            op, complexity, complexity_pct, count, count_pct
                        );
                    }
                    println!("\n  Total estimated FLOPs: {}", total_complexity);

                    println!("\n[Hot Spots by Complexity]");
                    if !source_line_ops.is_empty() {
                        let mut source_heat_map: Vec<_> = source_line_ops
                            .iter()
                            .map(|(loc, ops)| {
                                let op_count = ops.len();
                                let complexity =
                                    source_line_complexity.get(loc).copied().unwrap_or(0);
                                (loc, op_count, complexity)
                            })
                            .collect();
                        source_heat_map.sort_by_key(|h| std::cmp::Reverse(h.2));

                        println!("Top Python lines by computational cost:");
                        let sim_dir = path.parent().unwrap_or_else(|| Path::new("."));
                        let mut file_contents_cache = HashMap::<String, Vec<String>>::new();

                        for (source_loc, op_count, complexity) in source_heat_map.iter().take(10) {
                            let complexity_pct =
                                (*complexity as f64 / total_complexity as f64) * 100.0;
                            println!(
                                "\n  {} - {} ops, {} FLOPs ({:.1}%)",
                                source_loc, op_count, complexity, complexity_pct
                            );

                            if let Some(colon_pos) = source_loc.rfind(':') {
                                let file_name = &source_loc[..colon_pos];
                                let line_num_str = &source_loc[colon_pos + 1..];

                                if let Ok(line_num) = line_num_str.parse::<usize>() {
                                    let lines = file_contents_cache
                                        .entry(file_name.to_string())
                                        .or_insert_with(|| {
                                            let file_path = sim_dir.join(file_name);
                                            std::fs::read_to_string(&file_path)
                                                .ok()
                                                .map(|content| {
                                                    content.lines().map(String::from).collect()
                                                })
                                                .unwrap_or_default()
                                        });

                                    if line_num > 0 && line_num <= lines.len() {
                                        let code_line = lines[line_num - 1].trim();
                                        if !code_line.is_empty() {
                                            println!("    Code: {}", code_line);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    println!("\n[Top Components by Memory]");
                    for (name, bytes) in component_memory.iter().take(10) {
                        let kb = *bytes as f64 / 1024.0;
                        println!(
                            "  {:40} {:8.2} KB ({:.1}%)",
                            name,
                            kb,
                            (kb / input_memory_kb) * 100.0
                        );
                    }

                    // Runtime analysis follows
                    let db_path = match db_path {
                        Some(p) => PathBuf::from(p),
                        None => tempfile::tempdir()?.keep().join("db"),
                    };
                    let db = elodin_db::DB::create(db_path)?;
                    crate::impeller_server::prime_schematic_assets(
                        &db,
                        compiled_exec.world_mut(),
                        simulation_source_entrypoint.as_deref().map(Path::new),
                    )
                    .map_err(Error::DB)?;
                    let start = start_timestamp.map_or_else(Timestamp::now, Timestamp);
                    crate::impeller_server::init_db(&db, compiled_exec.world_mut(), start)?;

                    let mut exec_with_db = PyExec::new(compiled_exec, db, start);
                    exec_with_db.exec.profiler_mut().detailed_timing = true;
                    exec_with_db.run(py, ticks, true, None)?;
                    let profile = exec_with_db.profile();

                    let tpt = profile.get("ticks_per_telemetry").copied().unwrap_or(1.0) as u64;
                    println!("\n[Runtime Metrics]");
                    println!(
                        "tick time:            {:.3} ms (median {:.3} ms, batch of {} ticks)",
                        profile["tick"], profile["tick_median"], tpt
                    );
                    println!(
                        "warm-up:              {:.3} ms (first batch)",
                        profile["warmup"]
                    );
                    println!("copy_to_client time:  {:.3} ms", profile["copy_to_client"]);
                    println!("execute_buffers time: {:.3} ms", profile["execute_buffers"]);
                    println!("copy_to_host time:    {:.3} ms", profile["copy_to_host"]);
                    println!("h2d_upload time:      {:.3} ms", profile["h2d_upload"]);
                    println!(
                        "kernel_invoke time:   {:.3} ms ({} invocations)",
                        profile["kernel_invoke"], tpt
                    );
                    println!("d2h_download time:    {:.3} ms", profile["d2h_download"]);
                    println!("build time:           {:.3} ms", profile["build"]);
                    println!("real_time_factor:     {:.3}", profile["real_time_factor"]);
                    println!(
                        "real_time_factor_median: {:.3}",
                        profile["real_time_factor_median"]
                    );

                    Ok(None)
                }
            }
            Args::Components => {
                // Discover components and entities without running the simulation
                let discovery_result = self.discover_components(py)?;

                // Convert to JSON and print
                let json_module = py.import("json")?;
                let json_str = json_module.call_method1("dumps", (discovery_result,))?;
                println!("{}", json_str.extract::<String>()?);

                Ok(None)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        system,
        simulation_rate = 120.0,
        generate_real_time = false,
        telemetry_rate = None,
        default_playback_speed = 1.0,
        max_ticks = None,
        optimize = false,
        db_path = None,
        backend = "cranelift",
        start_timestamp = None,
        workers = 1,
        timing = None,
    ))]
    pub fn build(
        &mut self,
        py: Python<'_>,
        system: PySystem,
        simulation_rate: f64,
        generate_real_time: bool,
        telemetry_rate: Option<f64>,
        default_playback_speed: f64,
        max_ticks: Option<u64>,
        #[allow(unused_variables)] optimize: bool,
        db_path: Option<String>,
        backend: &str,
        start_timestamp: Option<i64>,
        workers: usize,
        timing: Option<Timing>,
    ) -> Result<PyExec, Error> {
        let mut exec = self.build_with_backend(
            py,
            system,
            simulation_rate,
            generate_real_time,
            telemetry_rate,
            default_playback_speed,
            max_ticks,
            backend,
            workers,
            timing.unwrap_or_default(),
            false,
        )?;
        let db_path = match db_path {
            Some(p) => PathBuf::from(p),
            None => tempfile::tempdir()?.keep().join("db"),
        };
        let db = elodin_db::DB::create(db_path)?;
        // No sim entrypoint is threaded into `build`; ingest falls back to
        // `$ELODIN_ASSETS` / cwd like before.
        crate::impeller_server::prime_schematic_assets(&db, exec.world_mut(), None)
            .map_err(Error::DB)?;
        let start = start_timestamp.map_or_else(Timestamp::now, Timestamp);
        crate::impeller_server::init_db(&db, exec.world_mut(), start)?;
        Ok(PyExec::new(exec, db, start))
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (
        system,
        simulation_rate = 120.0,
        default_playback_speed = 1.0,
        max_ticks = None,
        workers = None,
    ))]
    pub fn to_jax_func(
        &mut self,
        py: Python<'_>,
        system: PySystem,
        simulation_rate: f64,
        default_playback_speed: f64,
        max_ticks: Option<u64>,
        workers: Option<usize>,
    ) -> Result<
        (
            Py<PyAny>,
            Vec<u64>,
            Vec<u64>,
            Vec<Py<PyAny>>,
            Py<PyAny>,
            Py<PyAny>,
            Py<PyAny>,
            Py<PyAny>,
        ),
        Error,
    > {
        let (
            python,
            in_id,
            out_id,
            state,
            dict,
            entity_dict,
            component_entity_dict,
            component_metadata_dict,
        ) = self.build_jited(
            py,
            system,
            simulation_rate,
            default_playback_speed,
            max_ticks,
            workers,
        )?;
        Ok((
            python,
            in_id,
            out_id,
            state,
            dict,
            entity_dict,
            component_entity_dict,
            component_metadata_dict,
        ))
    }

    pub fn get_dict(&mut self, py: Python<'_>) -> Result<Py<PyAny>, Error> {
        let dict = PyDict::new(py);
        for id in self.world.host.keys() {
            let component = self.world.column_by_id(*id).unwrap();
            let comp_name = component.metadata.name.clone();
            dict.set_item(comp_name, id.0)?;
        }
        Ok(dict.into_py_any(py)?)
    }

    /// Set the schematic to represent UI and visualization.
    ///
    /// If a `path` is given and the file exists, the file's contents will be
    /// used as the schematic.
    ///
    /// In all other cases, `default_content` is used as the schematic. Accepts a
    /// KDL `str` or an `elodin.ui.Schematic` object (serialized to KDL).
    ///
    /// Primarily this affords the code a means of specifying a default
    /// schematic and location for saving custom schematics. It is expected that
    /// the user may make changes and save the schematic to the given path, but
    /// this function itself does not write to the `path`.
    #[pyo3(signature = (default_content = None, path = None,))]
    pub fn schematic(
        &mut self,
        default_content: Option<&Bound<'_, PyAny>>,
        path: Option<String>,
    ) -> Result<(), Error> {
        let terrain_preparation = default_content
            .and_then(|obj| obj.extract::<PyRef<'_, crate::ui::PySchematic>>().ok())
            .and_then(|schematic| schematic.terrain_preparation.clone());
        let (default_content, kernel_assets) = match default_content {
            None => (None, HashMap::new()),
            Some(obj) => {
                let (kdl, kernels) = crate::ui::extract_schematic_content(obj)?;
                (Some(kdl), kernels)
            }
        };
        let requested_path = path.map(PathBuf::from);
        let file_contents = requested_path
            .as_ref()
            .map(|p| impeller_kdl::env::schematic_file(p))
            .and_then(|path| {
                if path.exists() {
                    std::fs::read_to_string(&path)
                        .inspect(|_| {
                            if default_content.is_some() {
                                tracing::warn!(
                                    "using schematic file {:?} instead of the default KDL; \
                                     delete the file to use the default",
                                    path.display()
                                );
                            } else {
                                info!("read schematic at {:?}", path.display());
                            }
                        })
                        .inspect_err(|err| {
                            error!(
                                ?err,
                                "could not read schematic file at {:?}",
                                path.display()
                            )
                        })
                        .ok()
                } else {
                    None
                }
            });
        let previous = self.world.metadata.schematic.clone();
        let previous_kernels = self.world.metadata.schematic_kernels.clone();
        let use_python_terrain = file_contents.is_none();
        self.world.metadata.schematic = file_contents.or(default_content);
        self.world.metadata.schematic_kernels = kernel_assets;
        if let Err(err) = self.validate_cinematic_owners() {
            self.world.metadata.schematic = previous;
            self.world.metadata.schematic_kernels = previous_kernels;
            return Err(err);
        }
        self.terrain_preparation = use_python_terrain.then_some(terrain_preparation).flatten();
        Ok(())
    }

    pub fn discover_components(&self, py: Python<'_>) -> Result<Py<PyAny>, Error> {
        // Create lists for components and entities
        let components = PyList::empty(py);
        let entities = PyList::empty(py);

        // Build a map of entity_id -> set of component names (using HashSet to avoid duplicates)
        let mut entity_components: HashMap<impeller::types::EntityId, HashSet<String>> =
            HashMap::new();

        // Iterate through all components in the world
        for (component_id, (schema, metadata)) in &self.world.metadata.component_map {
            // Track which entities have this component
            if let Some(buffer) = self.world.host.get(component_id) {
                // Validate that entity_ids buffer is properly aligned
                if buffer.entity_ids.len() % 8 != 0 {
                    tracing::warn!(
                        "Component '{}' has misaligned entity_ids buffer (size: {}). \
                         Some entities may be missing from discovery.",
                        metadata.name,
                        buffer.entity_ids.len()
                    );
                }

                let (chunks, remainder) = buffer.entity_ids.as_chunks::<8>();
                for chunk in chunks {
                    let entity_id = u64::from_le_bytes(*chunk);
                    let entity_id = impeller::types::EntityId(entity_id);
                    entity_components
                        .entry(entity_id)
                        .or_default()
                        .insert(metadata.name.clone());
                }
                if !remainder.is_empty() {
                    tracing::warn!(
                        "Component '{}' has {} bytes of incomplete entity ID data",
                        metadata.name,
                        remainder.len()
                    );
                }
            }

            // Extract type information
            let type_str = match schema.prim_type {
                PrimType::U8 => "u8",
                PrimType::U16 => "u16",
                PrimType::U32 => "u32",
                PrimType::U64 => "u64",
                PrimType::I8 => "i8",
                PrimType::I16 => "i16",
                PrimType::I32 => "i32",
                PrimType::I64 => "i64",
                PrimType::Bool => "bool",
                PrimType::F32 => "f32",
                PrimType::F64 => "f64",
            };

            // Extract shape if it's a tensor
            let shape_vec = schema.shape();
            let shape = if !shape_vec.is_empty() {
                Some(shape_vec.to_vec())
            } else {
                None
            };

            // Convert metadata to Python dict
            let py_metadata = PyDict::new(py);
            for (key, value) in &metadata.metadata {
                py_metadata.set_item(key, value)?;
            }

            let component_name = metadata.name.clone();

            // Create component dictionary for JSON
            let component_dict = PyDict::new(py);
            component_dict.set_item("name", component_name)?;
            component_dict.set_item("type", type_str)?;
            if let Some(shape) = shape {
                component_dict.set_item("shape", shape)?;
            }
            if !metadata.metadata.is_empty() {
                component_dict.set_item("metadata", py_metadata)?;
            }

            components.append(component_dict)?;
        }

        // Create entity dictionaries for JSON
        for (entity_id, entity_meta) in &self.world.metadata.entity_metadata {
            let entity_dict = PyDict::new(py);
            entity_dict.set_item("id", entity_id.0)?;
            entity_dict.set_item("name", &entity_meta.name)?;

            // Get components for this entity
            if let Some(component_names) = entity_components.get(entity_id) {
                // Convert HashSet to Vec for JSON serialization
                let component_list: Vec<String> = component_names.iter().cloned().collect();
                entity_dict.set_item("components", component_list)?;
            } else {
                entity_dict.set_item("components", Vec::<String>::new())?;
            }

            entities.append(entity_dict)?;
        }

        // Also include entities without metadata but with components
        for (entity_id, component_names) in &entity_components {
            if !self.world.metadata.entity_metadata.contains_key(entity_id) {
                let entity_dict = PyDict::new(py);
                entity_dict.set_item("id", entity_id.0)?;
                entity_dict.set_item("name", format!("entity_{}", entity_id.0))?;
                // Convert HashSet to Vec for JSON serialization
                let component_list: Vec<String> = component_names.iter().cloned().collect();
                entity_dict.set_item("components", component_list)?;

                entities.append(entity_dict)?;
            }
        }

        // Create result dictionary
        let result = PyDict::new(py);
        result.set_item("components", components)?;
        result.set_item("entities", &entities)?;
        result.set_item("total_components", self.world.metadata.component_map.len())?;
        result.set_item("total_entities", entities.len())?;

        Ok(result.into_py_any(py)?)
    }
}

/// `pre_commit` as a list of hooks, each a callable or a `NativeStepHook`.
fn hook_list(py: Python<'_>, pre_commit: Option<PyObject>) -> PyResult<Vec<PyObject>> {
    let hooks: Vec<PyObject> = match pre_commit {
        Some(hooks) if hooks.bind(py).is_instance_of::<PyList>() => hooks.extract(py)?,
        hooks => hooks.into_iter().collect(),
    };
    if hooks.iter().any(|hook| {
        let hook = hook.bind(py);
        !hook.is_instance_of::<NativeStepHook>() && !hook.is_callable()
    }) {
        return Err(PyTypeError::new_err(
            "pre_commit takes a callable, a NativeStepHook, or a list of them",
        ));
    }
    Ok(hooks)
}

/// One run's runner of `hook`; a native hook gets a column for each of `channels` on its batch.
fn hook_runner(
    py: Python<'_>,
    hook: &PyObject,
    channels: &Channels,
    db: Option<Arc<elodin_db::DB>>,
    counters: &Arc<CallbackCounters>,
    recipe_cancel_token: Option<CancelToken>,
) -> Box<dyn PreCommit + Send> {
    if let Ok(native) = hook.downcast_bound::<NativeStepHook>(py) {
        return native.get().runner(channels);
    }
    let name = hook
        .bind(py)
        .getattr("__qualname__")
        .and_then(|name| name.extract())
        .unwrap_or_else(|_| hook.to_string());
    Box::new(PythonPreCommit {
        func: hook.clone_ref(py),
        name,
        db,
        counters: counters.clone(),
        recipe_cancel_token,
    })
}

impl WorldBuilder {
    fn validate_prepared(&self) -> PyResult<()> {
        let stale = self
            .prepared
            .iter()
            .map(|handle| handle.get())
            .find(|handle| handle.topology_generation() != self.topology_generation);
        match stale {
            Some(handle) => Err(PyValueError::new_err(format!(
                "the handle for {:?} was prepared before an entity was spawned; prepare it again",
                handle.name()
            ))),
            None => Ok(()),
        }
    }

    /// A component written by both a system and a `pre_commit` hook has no single owner.
    fn reject_shared_writes(&self, exec: &WorldExec) -> PyResult<()> {
        let system_writes = &exec.metadata().ret_ids;
        for handle in self.prepared.iter().map(|handle| handle.get()) {
            if handle.writes() && system_writes.contains(&handle.component_id()) {
                return Err(PyValueError::new_err(format!(
                    "a system writes {:?}, so a callback handle cannot write it",
                    handle.name()
                )));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_with_backend(
        &mut self,
        py: Python<'_>,
        sys: PySystem,
        simulation_rate: f64,
        generate_real_time: bool,
        telemetry_rate: Option<f64>,
        default_playback_speed: f64,
        max_ticks: Option<u64>,
        backend: &str,
        workers: usize,
        timing: Timing,
        reuse_lowering: bool,
    ) -> Result<WorldExec, Error> {
        let (engine, _device, jax_gpu) = parse_backend_config(backend)?;
        let mut start = time::Instant::now();
        let (ts, ticks_per_telemetry) = validate_rates(simulation_rate, telemetry_rate)?;
        self.world.metadata.sim_time_step = TimeStep(ts);
        self.world.metadata.generate_real_time = generate_real_time;
        self.world.metadata.ticks_per_telemetry = ticks_per_telemetry;
        self.world.metadata.default_playback_speed = default_playback_speed;
        self.world.metadata.cranelift = matches!(engine, BackendEngine::Cranelift);
        self.world.metadata.workers = workers.max(1);
        self.world.metadata.timing = timing;
        if let Some(max_ticks) = max_ticks {
            self.world.metadata.max_tick = max_ticks;
        }

        self.world.set_globals();

        let world = std::mem::take(&mut self.world);
        let compiled_sys = increment_sim_tick.pipe(sys).compile(&world)?;

        match engine {
            BackendEngine::Jax => {
                let tick_exec = JaxExec::new(py, &compiled_sys, &world, jax_gpu)?;
                let mut exec = JaxWorldExec::new(world, tick_exec);
                exec.profiler.build.observe(&mut start);
                Ok(WorldExec::Jax(Box::new(exec)))
            }
            BackendEngine::Cranelift => {
                let tick_exec = crate::cranelift_compile::compile_cranelift_module(
                    py,
                    &compiled_sys,
                    &world,
                    reuse_lowering,
                )?;
                let mut exec = crate::cranelift_exec::CraneliftWorldExec::new(world, tick_exec);
                exec.profiler.build.observe(&mut start);
                Ok(WorldExec::Cranelift(Box::new(exec)))
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn build_jited(
        &mut self,
        py: Python<'_>,
        sys: PySystem,
        simulation_rate: f64,
        default_playback_speed: f64,
        max_ticks: Option<u64>,
        workers: Option<usize>,
    ) -> Result<
        (
            Py<PyAny>,
            Vec<u64>,
            Vec<u64>,
            Vec<Py<PyAny>>,
            Py<PyAny>,
            Py<PyAny>,
            Py<PyAny>,
            Py<PyAny>,
        ),
        Error,
    > {
        let (ts, _) = validate_rates(simulation_rate, None)?;
        // Systems trace as the Cranelift backend with this many workers runs them.
        if let Some(workers) = workers {
            self.world.metadata.cranelift = true;
            self.world.metadata.workers = workers.max(1);
        }
        self.world.metadata.sim_time_step = TimeStep(ts);
        self.world.metadata.generate_real_time = false;
        self.world.metadata.ticks_per_telemetry = 1;
        self.world.metadata.default_playback_speed = default_playback_speed;
        if let Some(max_ticks) = max_ticks {
            self.world.metadata.max_tick = max_ticks;
        }

        let mut input_id = Vec::<u64>::new();
        let mut output_id = Vec::<u64>::new();
        let mut state = Vec::<Py<PyAny>>::new();
        let dict = PyDict::new(py);
        let entity_dict = PyDict::new(py);
        let component_entity_dict = PyDict::new(py);
        let component_metadata_dict = PyDict::new(py);
        self.world.set_globals();

        let world = std::mem::take(&mut self.world);
        let xla_exec = sys.compile(&world)?;

        for out_id in xla_exec.outputs.iter() {
            output_id.push(out_id.0);
        }

        let world_meta = world.entity_metadata();
        for (id, meta) in world_meta {
            entity_dict.set_item(&meta.name, id.0)?;
        }

        for id in xla_exec.inputs.iter() {
            input_id.push(id.0);
            let component = world.column_by_id(*id).unwrap();
            let schema = component.schema;
            let data = component.column;
            let dim = xla_exec
                .input_slots
                .iter()
                .find(|slot| slot.component_id == *id)
                .map(|slot| slot.shape.iter().map(|&x| x as usize).collect::<Vec<_>>())
                .unwrap_or_else(|| {
                    let mut shape = schema.dim.to_vec();
                    shape.insert(0, component.entities.len() / 8);
                    shape
                });

            let comp_name = component.metadata.name.clone();
            dict.set_item(id.0, &comp_name)?;
            component_metadata_dict.set_item(&comp_name, &component.metadata.metadata)?;

            let mut entity_vec = Vec::<u64>::new();
            for entity_id in component.entity_ids() {
                entity_vec.push(entity_id.0);
            }

            component_entity_dict.set_item(&comp_name, entity_vec)?;

            match schema.prim_type {
                PrimType::U8 => {
                    let slice = <[u8]>::ref_from_bytes(data).unwrap();
                    let py_array = PyArray::from_slice(py, slice)
                        .reshape(dim.into_dimension())
                        .unwrap();

                    state.push(py_array.into_py_any(py)?);
                }
                PrimType::U16 => {
                    let slice = <[u16]>::ref_from_bytes(data).unwrap();
                    let py_array = PyArray::from_slice(py, slice)
                        .reshape(dim.into_dimension())
                        .unwrap();

                    state.push(py_array.into_py_any(py)?);
                }
                PrimType::U32 => {
                    let slice = <[u32]>::ref_from_bytes(data).unwrap();
                    let py_array = PyArray::from_slice(py, slice)
                        .reshape(dim.into_dimension())
                        .unwrap();

                    state.push(py_array.into_py_any(py)?);
                }
                PrimType::U64 => {
                    let slice = <[u64]>::ref_from_bytes(data).unwrap();
                    let py_array = PyArray::from_slice(py, slice)
                        .reshape(dim.into_dimension())
                        .unwrap();

                    state.push(py_array.into_py_any(py)?);
                }
                PrimType::I8 => {
                    let slice = <[i8]>::ref_from_bytes(data).unwrap();
                    let py_array = PyArray::from_slice(py, slice)
                        .reshape(dim.into_dimension())
                        .unwrap();

                    state.push(py_array.into_py_any(py)?);
                }
                PrimType::I16 => {
                    let slice = <[i16]>::ref_from_bytes(data).unwrap();
                    let py_array = PyArray::from_slice(py, slice)
                        .reshape(dim.into_dimension())
                        .unwrap();

                    state.push(py_array.into_py_any(py)?);
                }
                PrimType::I32 => {
                    let slice = <[i32]>::ref_from_bytes(data).unwrap();
                    let py_array = PyArray::from_slice(py, slice)
                        .reshape(dim.into_dimension())
                        .unwrap();

                    state.push(py_array.into_py_any(py)?);
                }
                PrimType::I64 => {
                    let slice = <[i64]>::ref_from_bytes(data).unwrap();
                    let py_array = PyArray::from_slice(py, slice)
                        .reshape(dim.into_dimension())
                        .unwrap();

                    state.push(py_array.into_py_any(py)?);
                }
                PrimType::F32 => {
                    let slice = <[f32]>::ref_from_bytes(data).unwrap();
                    let py_array = PyArray::from_slice(py, slice)
                        .reshape(dim.into_dimension())
                        .unwrap();

                    state.push(py_array.into_py_any(py)?);
                }
                PrimType::F64 => {
                    let slice = <[f64]>::ref_from_bytes(data).unwrap();
                    let py_array = PyArray::from_slice(py, slice)
                        .reshape(dim.into_dimension())
                        .unwrap();

                    state.push(py_array.into_py_any(py)?);
                }
                PrimType::Bool => {
                    let slice = <[bool]>::try_ref_from_bytes(data).unwrap();
                    let py_array = PyArray::from_slice(py, slice)
                        .reshape(dim.into_dimension())
                        .unwrap();

                    state.push(py_array.into_py_any(py)?);
                }
            };
        }

        let jax_exec = xla_exec.compile_jax_module(py, &[], None)?;
        let dictionary = dict.into_py_any(py)?;
        let entity_dict = entity_dict.into_py_any(py)?;
        let component_entity_dict = component_entity_dict.into_py_any(py)?;
        let component_metadata_dict = component_metadata_dict.into_py_any(py)?;

        Ok((
            jax_exec,
            input_id,
            output_id,
            state,
            dictionary,
            entity_dict,
            component_entity_dict,
            component_metadata_dict,
        ))
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use convert_case::Casing;

    #[test]
    fn runtime_thread_state_retains_python_thread_locals() {
        pyo3::prepare_freethreaded_python();
        let counts = |retain_thread_state| {
            let local = Python::with_gil(|py| {
                py.import("threading")
                    .unwrap()
                    .call_method0("local")
                    .unwrap()
                    .unbind()
            });
            std::thread::spawn(move || {
                let callbacks = || {
                    (0..3)
                        .map(|_| {
                            Python::with_gil(|py| {
                                let local = local.bind(py);
                                let count = local
                                    .getattr("count")
                                    .map(|count| count.extract::<u32>().unwrap())
                                    .unwrap_or(0)
                                    + 1;
                                local.setattr("count", count).unwrap();
                                count
                            })
                        })
                        .collect::<Vec<_>>()
                };
                if retain_thread_state {
                    on_python_runtime_thread(callbacks)
                } else {
                    callbacks()
                }
            })
            .join()
            .unwrap()
        };
        // The old lifecycle recreated the thread state for every callback,
        // even though all callbacks ran on the same native thread.
        let without_retention = counts(false);
        let with_retention = counts(true);
        eprintln!(
            "thread-local counts: per-callback={without_retention:?}, runtime={with_retention:?}"
        );
        assert_eq!(with_retention, [1, 2, 3]);
    }

    #[test]
    fn runtime_thread_state_releases_gil_between_callbacks() {
        pyo3::prepare_freethreaded_python();
        let (worker, acquired) = on_python_runtime_thread(|| {
            let (tx, rx) = std::sync::mpsc::channel();
            let worker = std::thread::spawn(move || {
                Python::with_gil(|_| {
                    let _ = tx.send(());
                });
            });
            // Waiting in Rust does not itself release the GIL. The worker
            // must acquire it before this runtime scope ends.
            let acquired = rx.recv_timeout(std::time::Duration::from_secs(5));
            (worker, acquired)
        });
        // Join outside the runtime scope so a failed assertion cannot leave
        // the worker stuck waiting for a GIL held by this test.
        worker.join().unwrap();
        acquired.expect("the runtime retained the GIL between Python callbacks");
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn sim_recipe_waits_for_ready_sidecars() {
        let mut builder = WorldBuilder::default();
        builder.recipes.insert(
            "controller".into(),
            ::s10::Recipe::Process(::s10::ProcessRecipe {
                cmd: "true".into(),
                process_args: ::s10::ProcessArgs {
                    args: Vec::new(),
                    cwd: None,
                    env: HashMap::new(),
                    restart_policy: ::s10::RestartPolicy::Never,
                    fail_on_error: false,
                    log_path: None,
                    silence: true,
                    depends_on: Vec::new(),
                    ready: Some(::s10::ReadyProbe::Delay { ms: 100 }),
                    ready_timeout: Some("1s".into()),
                    own_process_group: false,
                },
                no_watch: true,
            }),
        );
        let ::s10::Recipe::Group(group) = builder.sim_recipe(
            PathBuf::from("main.py"),
            "127.0.0.1:2240".parse().unwrap(),
            false,
        ) else {
            panic!("expected recipe group");
        };
        let ::s10::Recipe::Sim(sim) = &group.recipes["sim"] else {
            panic!("expected simulation recipe");
        };
        assert_eq!(sim.depends_on, ["controller"]);
    }

    #[test]
    fn test_snake_case() {
        assert!(!"e1".is_case(convert_case::Case::Snake));
        // We can't express this:
        // assert!("e1"
        //         .without_boundaries(&convert_case::Boundary::digits())
        //         .is_case(convert_case::Case::Snake));
        assert!("e_1".is_case(convert_case::Case::Snake));

        assert_eq!(
            "e1".without_boundaries(&convert_case::Boundary::digits())
                .to_case(convert_case::Case::Snake),
            String::from("e1")
        );
    }

    #[test]
    fn test_our_snake_case() {
        assert!(is_snake_case("e1"));
        assert!(is_snake_case("e_1"));
        assert!(is_snake_case("vehicle_1.rocket"));
        assert!(!is_snake_case("E1"));
        assert!(!is_snake_case("vehicle_1.Rocket"));
        assert!(!is_snake_case("vehicle_1..rocket"));
    }

    #[test]
    fn cinematic_false_rejects_look_kwargs() {
        assert!(!cinematic_look_requires_cinematic(
            false, true, false, false
        ));
        assert!(!cinematic_look_requires_cinematic(
            false, false, true, false
        ));
        assert!(!cinematic_look_requires_cinematic(
            false, false, false, true
        ));
        assert!(cinematic_look_requires_cinematic(true, true, true, true));
        assert!(cinematic_look_requires_cinematic(
            false, false, false, false
        ));
    }

    #[test]
    fn two_cinematic_sensor_cameras_are_rejected() {
        let err = impeller_wkt::validate_single_cinematic_environment(
            None,
            &[
                impeller_wkt::SensorCameraConfig {
                    camera_name: "a.cam".into(),
                    cinematic: true,
                    ..Default::default()
                },
                impeller_wkt::SensorCameraConfig {
                    camera_name: "b.cam".into(),
                    cinematic: true,
                    ..Default::default()
                },
            ],
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("a.cam"), "{msg}");
        assert!(msg.contains("b.cam"), "{msg}");
    }

    #[test]
    fn cinematic_viewport_and_sensor_camera_are_rejected() {
        let schematic = impeller_wkt::Schematic::from_kdl(
            r#"
environment { earth }
viewport name="Chase" cinematic=#true
"#,
        )
        .unwrap();
        let err = impeller_wkt::validate_single_cinematic_environment(
            Some(&schematic),
            &[impeller_wkt::SensorCameraConfig {
                camera_name: "bdx.fpv_cam".into(),
                cinematic: true,
                ..Default::default()
            }],
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("Chase"), "{msg}");
        assert!(msg.contains("bdx.fpv_cam"), "{msg}");
    }
}
