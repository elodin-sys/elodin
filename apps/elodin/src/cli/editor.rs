use bevy::prelude::*;
use bevy::window::{PrimaryWindow, WindowResized};
use core::fmt;
use elodin_editor::EditorPlugin;
use miette::{IntoDiagnostic, miette};
use std::ffi::{OsStr, OsString};
use std::io::{Read, Seek, Write};
use std::net::{Ipv6Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread::JoinHandle;
use stellarator::util::CancelToken;
use tokio::runtime::Runtime;

use super::Cli;

const DEFAULT_SIM: Simulator = Simulator::None;

fn default_sim_addr() -> SocketAddr {
    SocketAddr::new(Ipv6Addr::UNSPECIFIED.into(), 2240)
}

fn app_exit_result(exit: AppExit) -> miette::Result<()> {
    match exit {
        AppExit::Success => Ok(()),
        AppExit::Error(code) => Err(miette!("Renderer exited with error code {code}")),
    }
}

#[derive(clap::Args, Clone)]
#[command(
    after_help = "Environment:\n  BLOCKADE_API_KEY    Optional. Enables Skybox AI generation from the command palette. Get one from https://skybox.blockadelabs.com/api and keep it out of source control."
)]
pub struct Args {
    #[clap(name = "addr/path", default_value_t = DEFAULT_SIM)]
    sim: Simulator,

    /// Address to use when launching a Python simulation or serving a database directory.
    /// Assets use its port + 1. Existing s10.toml plans control their own addresses.
    #[clap(long, default_value = "[::]:2240")]
    addr: SocketAddr,

    /// Open an existing database directory read-only and reject client writes.
    /// Time-series files are mapped read-only. Asset ingest and HTTP asset uploads are disabled.
    #[clap(long)]
    pub read_only: bool,

    /// Open this schematic after connecting. Accepts a `.kdl` file or a Python
    /// script that defines `build() -> elodin.ui.Schematic`. Relative paths are
    /// resolved from the current directory, then from a database directory when
    /// one is given.
    #[clap(long)]
    pub schematic: Option<PathBuf>,

    /// Deprecated alias for `--schematic`.
    #[clap(long)]
    pub kdl: Option<PathBuf>,

    /// Replay recorded data as if it were streaming in real time. The timeline
    /// reveals data progressively as the playback marker advances, simulating
    /// a live session.
    #[clap(long)]
    pub replay: bool,

    /// Use available terrain only; never contact terrain providers.
    #[arg(long)]
    pub offline: bool,

    /// Compatibility with earlier terrain previews. Cache-first streaming is the default.
    #[arg(long, hide = true, conflicts_with = "offline")]
    pub terrain_mode: Option<elodin_editor::plugins::terrain_playback::TerrainMode>,
}

#[derive(clap::Args, Clone)]
pub struct RenderServerArgs {
    /// Address of the Elodin DB to connect to.
    #[clap(long, default_value = "[::]:2240")]
    pub addr: SocketAddr,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum Simulator {
    None,
    Addr(SocketAddr),
    File(PathBuf),
    Db(PathBuf),
}

#[derive(Resource)]
struct WindowStateFile(std::fs::File);

impl Default for Args {
    fn default() -> Self {
        Self {
            sim: DEFAULT_SIM,
            addr: default_sim_addr(),
            read_only: false,
            schematic: None,
            kdl: None,
            replay: false,
            offline: false,
            terrain_mode: None,
        }
    }
}

impl Default for Simulator {
    fn default() -> Self {
        DEFAULT_SIM
    }
}

fn is_python_schematic(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("py"))
}

fn selected_schematic_arg(args: &Args) -> miette::Result<Option<PathBuf>> {
    match (&args.schematic, &args.kdl) {
        (Some(schematic), Some(kdl)) if schematic != kdl => Err(miette!(
            "use either --schematic or --kdl, not both (--kdl is deprecated)"
        )),
        (Some(path), kdl) => {
            if kdl.is_some() {
                eprintln!("warning: --kdl is deprecated; use --schematic instead");
            }
            Ok(Some(path.clone()))
        }
        (None, Some(path)) => {
            eprintln!("warning: --kdl is deprecated; use --schematic instead");
            Ok(Some(path.clone()))
        }
        (None, None) => Ok(None),
    }
}

fn resolve_schematic_path(path: &Path, sim: &Simulator) -> miette::Result<PathBuf> {
    if path.exists() {
        return Ok(path.to_path_buf());
    }
    if let Simulator::Db(db) = sim {
        let nested = db.join(path);
        if nested.exists() {
            return Ok(nested);
        }
        return Err(miette!(
            "schematic not found: {} (also tried {})",
            path.display(),
            nested.display()
        ));
    }
    Err(miette!("schematic not found: {}", path.display()))
}

pub(super) fn python_bin() -> miette::Result<String> {
    std::env::var("ELODIN_PYTHON")
        .ok()
        .or_else(|| which_bin("python3"))
        .or_else(|| which_bin("python"))
        .ok_or_else(|| miette!("python3 not found on PATH (needed to load a Python schematic)"))
}

fn which_bin(bin: &str) -> Option<String> {
    let path = std::env::var_os("PATH")?;
    find_on_path(bin, &path, &executable_suffixes())
}

/// `PATHEXT` suffixes on Windows (`python` -> `python.exe`). Empty on Unix.
fn executable_suffixes() -> Vec<OsString> {
    #[cfg(windows)]
    {
        let pathext = std::env::var_os("PATHEXT")
            .map(|value| value.to_string_lossy().into_owned())
            .unwrap_or_else(|| ".COM;.EXE;.BAT;.CMD".to_string());
        pathext_suffixes(&pathext)
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

#[cfg(any(windows, test))]
fn pathext_suffixes(pathext: &str) -> Vec<OsString> {
    pathext
        .split(';')
        .filter(|ext| !ext.is_empty())
        .map(|ext| {
            let mut suffix = OsString::from(".");
            suffix.push(ext.strip_prefix('.').unwrap_or(ext));
            suffix
        })
        .collect()
}

fn find_on_path(bin: &str, path: &OsStr, suffixes: &[OsString]) -> Option<String> {
    std::env::split_paths(path).find_map(|dir| find_in_dir(&dir, bin, suffixes))
}

fn find_in_dir(dir: &Path, bin: &str, suffixes: &[OsString]) -> Option<String> {
    let mut names = Vec::with_capacity(1 + suffixes.len());
    names.push(OsString::from(bin));
    if Path::new(bin).extension().is_none() {
        for suffix in suffixes {
            let mut name = OsString::from(bin);
            name.push(suffix);
            names.push(name);
        }
    }
    names.into_iter().find_map(|name| {
        let candidate = dir.join(name);
        candidate.is_file().then(|| candidate.display().to_string())
    })
}

const COMPILE_PYTHON_SCHEMATIC: &str = r#"
from pathlib import Path
import importlib.util
import sys
path = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(path.parent))
spec = importlib.util.spec_from_file_location("_elodin_cli_schematic", path)
if spec is None or spec.loader is None:
    raise SystemExit(f"cannot load {path}")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if not hasattr(mod, "build"):
    raise SystemExit(f"{path} must define build() -> Schematic")
schematic = mod.build()
emit = getattr(schematic, "emit_kdl", None)
if not callable(emit):
    raise SystemExit("build() must return an elodin.ui.Schematic")
sys.stdout.write(emit())
"#;

struct PreparedSchematic {
    path: PathBuf,
    generated: bool,
}

fn compile_python_schematic(script: &Path) -> miette::Result<PathBuf> {
    let script = script.canonicalize().into_diagnostic()?;
    let mut cmd = Command::new(python_bin()?);
    if let Some(dir) = script.parent() {
        cmd.current_dir(dir);
    }
    let output = cmd
        .arg("-c")
        .arg(COMPILE_PYTHON_SCHEMATIC)
        .arg(&script)
        .output()
        .into_diagnostic()?;
    if !output.status.success() {
        return Err(miette!(
            "failed to build schematic from {}:\n{}",
            script.display(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let kdl = String::from_utf8(output.stdout).into_diagnostic()?;
    let stem = script
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or("schematic");
    let name = format!(".elodin-schematic-{}-{stem}.kdl", std::process::id());
    let sibling = script.with_file_name(&name);
    match std::fs::write(&sibling, &kdl) {
        Ok(()) => Ok(sibling),
        Err(_) => {
            let out = std::env::temp_dir().join(name.trim_start_matches('.'));
            std::fs::write(&out, kdl).into_diagnostic()?;
            Ok(out)
        }
    }
}

fn prepare_initial_schematic(args: &Args) -> miette::Result<Option<PreparedSchematic>> {
    let Some(requested) = selected_schematic_arg(args)? else {
        return Ok(None);
    };
    let resolved = resolve_schematic_path(&requested, &args.sim)?;
    if is_python_schematic(&resolved) {
        Ok(Some(PreparedSchematic {
            path: compile_python_schematic(&resolved)?,
            generated: true,
        }))
    } else {
        Ok(Some(PreparedSchematic {
            path: resolved,
            generated: false,
        }))
    }
}

#[cfg(not(target_os = "windows"))]
fn recipe_sim_addr(recipe: &s10::Recipe) -> Option<SocketAddr> {
    match recipe {
        s10::Recipe::Sim(sim) => Some(sim.addr),
        s10::Recipe::Group(group) => group.recipes.values().find_map(recipe_sim_addr),
        _ => None,
    }
}

#[cfg(not(target_os = "windows"))]
fn use_plan_addr(args: &mut Args) -> miette::Result<()> {
    let Simulator::File(path) = &args.sim else {
        return Ok(());
    };
    if path.extension().and_then(|ext| ext.to_str()) != Some("toml") {
        return Ok(());
    }
    if args.addr != default_sim_addr() {
        return Err(miette!(
            "--addr cannot override an existing s10.toml plan; edit the plan instead"
        ));
    }

    let contents = std::fs::read_to_string(path).into_diagnostic()?;
    let recipe: s10::Recipe = toml::from_str(&contents).into_diagnostic()?;
    if let Some(addr) = recipe_sim_addr(&recipe) {
        args.addr = addr;
    }
    Ok(())
}

impl fmt::Display for Simulator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => write!(f, ""),
            Self::Addr(addr) => write!(f, "{}", addr),
            Self::File(path) => write!(f, "{}", path.display()),
            Self::Db(path) => write!(f, "{}", path.display()),
        }
    }
}

impl std::str::FromStr for Simulator {
    type Err = miette::Error;
    fn from_str(s: &str) -> miette::Result<Self> {
        if s.is_empty() {
            return Ok(Self::None);
        }
        if let Ok(addr) = s.parse() {
            Ok(Self::Addr(addr))
        } else {
            let path = PathBuf::from(s);
            if path.is_dir() {
                if path.join("db_state").exists() {
                    Ok(Self::Db(path))
                } else if path.join("s10.toml").is_file() {
                    Ok(Self::File(path.join("s10.toml")))
                } else if path.join("main.py").is_file() {
                    Ok(Self::File(path.join("main.py")))
                } else {
                    Err(miette!(
                        "directory {} is not an Elodin database or simulation; \
                         expected db_state, s10.toml, or main.py",
                        path.display()
                    ))
                }
            } else {
                Ok(Self::File(path))
            }
        }
    }
}

fn embedded_database(
    args: &Args,
    cancel_token: CancelToken,
) -> miette::Result<Option<super::db::DbServer>> {
    if args.read_only && !matches!(args.sim, Simulator::Db(_)) {
        return Err(miette!("--read-only requires an Elodin database directory"));
    }
    match &args.sim {
        Simulator::Db(path) => Ok(Some(super::db::serve(
            path.clone(),
            args.addr,
            args.read_only,
            cancel_token,
        )?)),
        _ => Ok(None),
    }
}

impl Cli {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn run_sim(
        &self,
        args: &Args,
        rt: Runtime,
        cancel_token: CancelToken,
        execution: elodin_editor::run::RecipeExecution,
        interactive: bool,
    ) -> miette::Result<JoinHandle<miette::Result<()>>> {
        let sim = args.sim.clone();
        let sim_addr = args.addr;
        let terrain_offline = args.offline
            || args.terrain_mode
                == Some(elodin_editor::plugins::terrain_playback::TerrainMode::Offline);
        let dirs = self.dirs().into_diagnostic()?;
        let cache_dir = dirs.cache_dir().to_owned();
        let thread = std::thread::spawn(move || {
            rt.block_on(async move {
                let stop = async {
                    match stop_signal().await {
                        Ok((name, code)) => {
                            info!("Received {name}, shutting down");
                            Some(code)
                        }
                        Err(err) => {
                            warn!(?err, "failed to listen for stop signals");
                            None
                        }
                    }
                };

                match &sim {
                    Simulator::File(path) => {
                        let mut res = None;
                        let mut recipe_fut =
                            Box::pin(elodin_editor::run::run_recipe_at_with_execution(
                                cache_dir,
                                path.clone(),
                                cancel_token.clone(),
                                sim_addr,
                                execution,
                                interactive,
                                terrain_offline,
                            ));
                        let mut interrupted = None;
                        tokio::select! {
                            r = &mut recipe_fut => res = Some(r),
                            code = stop => {
                                interrupted = code;
                                if code.is_some() {
                                    cancel_token.cancel();
                                }
                            }
                        }
                        // The recipe future is what sends SIGTERM. Exit only after it runs.
                        if let Some(code) = interrupted {
                            let _ = recipe_fut.await;
                            cancel_token.cancel();
                            std::process::exit(code);
                        }
                        if res.is_none() {
                            res = Some(recipe_fut.await);
                        }
                        cancel_token.cancel();
                        res.expect("run_recipe result missing")
                    }
                    _ => {
                        tokio::select! {
                            code = stop => {
                                if let Some(code) = code {
                                    std::process::exit(code);
                                }
                                Ok(())
                            }
                            _ = cancel_token.wait() => Ok(()),
                        }
                    }
                }
            })
        });
        Ok(thread)
    }

    #[cfg(target_os = "windows")]
    pub fn run_sim(
        &self,
        _args: &Args,
        rt: Runtime,
        cancel_token: CancelToken,
        _execution: elodin_editor::run::RecipeExecution,
        _interactive: bool,
    ) -> miette::Result<JoinHandle<miette::Result<()>>> {
        Ok(std::thread::spawn(move || {
            rt.block_on(async move {
                wait_for_shutdown(cancel_token, tokio::signal::ctrl_c()).await;
                Ok(())
            })
        }))
    }

    #[cfg_attr(target_os = "windows", allow(unused_mut))]
    pub fn editor(self, mut args: Args, rt: Runtime) -> miette::Result<()> {
        let policy = elodin_editor::plugins::terrain_playback::TerrainPlayback {
            mode: if args.offline {
                Some(elodin_editor::plugins::terrain_playback::TerrainMode::Offline)
            } else {
                args.terrain_mode
            },
        };
        #[cfg(not(target_os = "windows"))]
        use_plan_addr(&mut args)?;

        let cancel_token = CancelToken::new();
        let db_server = embedded_database(&args, cancel_token.clone())?;
        let thread = self.run_sim(
            &args,
            rt,
            cancel_token.clone(),
            elodin_editor::run::RecipeExecution::Watch,
            true,
        )?;
        let mut app = self.editor_app()?;
        app.insert_resource(policy);
        match &args.sim {
            Simulator::None => {
                app.add_plugins(
                    impeller_bevy::TcpImpellerPlugin::new(None).with_component_filtering(),
                );
            }
            Simulator::Addr(addr) => {
                app.add_plugins(
                    impeller_bevy::TcpImpellerPlugin::new(Some(*addr)).with_component_filtering(),
                );
            }
            Simulator::File(_) | Simulator::Db(_) => {
                app.add_plugins(
                    impeller_bevy::TcpImpellerPlugin::new(Some(args.addr))
                        .with_component_filtering(),
                );
            }
        };
        app.insert_resource(BevyCancelToken(cancel_token.clone()))
            .add_systems(Update, check_cancel_token);
        if args.replay {
            app.init_resource::<elodin_editor::ReplayMode>();
        }
        let generated_kdl = match prepare_initial_schematic(&args)? {
            Some(prepared) => {
                let generated = prepared.generated.then(|| prepared.path.clone());
                app.insert_resource(elodin_editor::ui::schematic::InitialKdlPath(Some(
                    prepared.path,
                )));
                generated
            }
            None => None,
        };
        let exit = app.run();
        if let Some(path) = generated_kdl {
            let _ = std::fs::remove_file(path);
        }
        cancel_token.cancel();
        let sim_result = thread
            .join()
            .map_err(|_| miette!("simulation thread panicked"))
            .and_then(|result| result);
        let db_result = match db_server {
            Some(server) => server.join(),
            None => Ok(()),
        };
        app_exit_result(exit)?;
        sim_result?;
        db_result
    }

    /// Run a simulation in headless mode. The render-server (if sensor cameras
    /// are configured) is started as a separate s10-managed process — see the
    /// auto-registered recipe in `world_builder.rs`.
    #[cfg(not(target_os = "windows"))]
    pub fn run_headless(self, mut args: Args, rt: Runtime) -> miette::Result<()> {
        use_plan_addr(&mut args)?;

        let cancel_token = CancelToken::new();
        let db_server = embedded_database(&args, cancel_token.clone())?;
        let thread = self.run_sim(
            &args,
            rt,
            cancel_token.clone(),
            elodin_editor::run::RecipeExecution::Once,
            false,
        )?;
        let result = thread
            .join()
            .map_err(|_| miette!("simulation thread panicked"))
            .and_then(|result| result);
        cancel_token.cancel();
        let db_result = match db_server {
            Some(server) => server.join(),
            None => Ok(()),
        };
        result?;
        db_result
    }

    /// Start the headless sensor camera render server. This is spawned as an
    /// s10-managed child process — not called directly by users.
    #[cfg(not(target_os = "windows"))]
    pub fn render_server(self, args: RenderServerArgs) -> miette::Result<()> {
        // The supervisor can die without stopping us (SIGKILL, crash); leave when it is gone.
        // Its PID comes from the launcher, since our parent may already be init by the time we read it.
        let supervisor = std::env::var(elodin_editor::run::RENDER_SERVER_SUPERVISOR_ENV)
            .ok()
            .and_then(|pid| pid.parse().ok())
            .unwrap_or_else(std::os::unix::process::parent_id);
        std::thread::spawn(move || {
            while std::os::unix::process::parent_id() == supervisor {
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
            std::process::exit(0);
        });
        let mut app = App::new();
        app.add_plugins(elodin_editor::headless::HeadlessEditorPlugin);
        app.add_plugins(
            impeller_bevy::TcpImpellerPlugin::new(Some(args.addr)).with_component_filtering(),
        );
        app_exit_result(app.run())
    }

    pub fn editor_app(&self) -> miette::Result<App> {
        let mut window_state_file = self.window_state_file()?;
        let mut window_state = String::new();
        window_state_file
            .read_to_string(&mut window_state)
            .into_diagnostic()?;
        let editor_plugin = if let [width, height] = window_state
            .split_whitespace()
            .collect::<Vec<_>>()
            .as_slice()
        {
            let width = width.parse::<f32>().into_diagnostic()?;
            let height = height.parse::<f32>().into_diagnostic()?;
            EditorPlugin::new(width, height)
        } else {
            EditorPlugin::default()
        };

        let mut app = App::new();
        app.insert_resource(WindowStateFile(window_state_file))
            .add_plugins(editor_plugin)
            .add_systems(Update, on_window_resize);
        Ok(app)
    }

    fn window_state_file(&self) -> miette::Result<std::fs::File> {
        use miette::Context;
        let dirs = self.dirs().into_diagnostic()?;
        let data_dir = dirs.data_dir();
        std::fs::create_dir_all(data_dir)
            .into_diagnostic()
            .context("failed to create data directory")?;
        let window_state_path = data_dir.join(".window-state");
        std::fs::File::options()
            .write(true)
            .read(true)
            .create(true)
            .truncate(false)
            .open(window_state_path)
            .into_diagnostic()
            .context("failed to open window state file")
    }
}

/// Waits for Ctrl-C, SIGTERM, or SIGHUP and returns its name and the matching 128 + signal exit code.
#[cfg(any(target_os = "macos", target_os = "linux"))]
async fn stop_signal() -> std::io::Result<(&'static str, i32)> {
    use tokio::signal::unix::{SignalKind, signal};
    let mut term = signal(SignalKind::terminate())?;
    let mut hup = signal(SignalKind::hangup())?;
    Ok(tokio::select! {
        result = tokio::signal::ctrl_c() => result.map(|()| ("Ctrl-C", 130))?,
        _ = term.recv() => ("SIGTERM", 143),
        _ = hup.recv() => ("SIGHUP", 129),
    })
}

#[cfg(any(target_os = "windows", test))]
async fn wait_for_shutdown(
    cancel_token: CancelToken,
    ctrl_c: impl std::future::Future<Output = std::io::Result<()>>,
) {
    tokio::select! {
        result = ctrl_c => {
            match result {
                Ok(()) => {
                    info!("Received Ctrl-C, shutting down");
                    cancel_token.cancel();
                }
                Err(err) => {
                    warn!(?err, "failed to listen for Ctrl-C");
                }
            }
        }
        _ = cancel_token.wait() => {}
    }
}

#[derive(Resource)]
struct BevyCancelToken(CancelToken);

fn check_cancel_token(token: Res<BevyCancelToken>, mut exit: MessageWriter<AppExit>) {
    if token.0.is_cancelled() {
        exit.write(AppExit::Success);
    }
}

fn on_window_resize(
    mut window_state_file: ResMut<WindowStateFile>,
    mut resize_reader: MessageReader<WindowResized>,
    query: Query<Entity, With<PrimaryWindow>>,
) {
    if let Some(e) = resize_reader.read().last() {
        if query.get(e.window).is_err() {
            return;
        }
        let window_state = format!("{:.1} {:.1}\n", e.width, e.height);
        if let Err(err) = window_state_file.0.rewind() {
            warn!(?err, "failed to rewind window state file");
            return;
        }
        if let Err(err) = window_state_file.0.write_all(window_state.as_bytes()) {
            warn!(?err, "failed to write window state");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use std::ffi::OsString;
    use std::str::FromStr;

    #[test]
    #[cfg(not(target_os = "windows"))]
    fn offline_is_available_for_both_editor_and_run() {
        for command in ["editor", "run"] {
            let parsed =
                Cli::try_parse_from(["elodin", command, "--offline", "examples/falcon9/main.py"])
                    .unwrap();
            let args = match parsed.command {
                Some(super::super::Commands::Editor(args)) => args,
                #[cfg(not(target_os = "windows"))]
                Some(super::super::Commands::Run(args)) => args,
                _ => panic!("expected editor or run"),
            };
            assert!(args.offline);
            assert_eq!(args.terrain_mode, None);
        }
    }

    #[test]
    fn terrain_access_defaults_to_cache_first_streaming() {
        let parsed = Cli::try_parse_from(["elodin", "editor", "dbs/f9"]).unwrap();
        let Some(super::super::Commands::Editor(args)) = parsed.command else {
            panic!("expected editor");
        };
        assert!(!args.offline);
        assert_eq!(args.terrain_mode, None);
        assert!(
            Cli::try_parse_from([
                "elodin",
                "editor",
                "--offline",
                "--terrain-mode",
                "hybrid",
                "dbs/f9",
            ])
            .is_err()
        );
    }

    #[test]
    fn parses_socket_address() {
        let addr = "127.0.0.1:2240".parse().unwrap();
        assert_eq!(
            Simulator::from_str("127.0.0.1:2240").unwrap(),
            Simulator::Addr(addr)
        );
    }

    #[test]
    fn parses_file_path() {
        assert_eq!(
            Simulator::from_str("examples/drone/main.py").unwrap(),
            Simulator::File(PathBuf::from("examples/drone/main.py"))
        );
    }

    #[test]
    fn recognizes_database_directory() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("db_state"), []).unwrap();
        assert_eq!(
            Simulator::from_str(dir.path().to_str().unwrap()).unwrap(),
            Simulator::Db(dir.path().to_path_buf())
        );
    }

    #[test]
    fn parses_read_only_with_a_database_directory() {
        #[derive(clap::Parser)]
        struct EditorArgs {
            #[command(flatten)]
            args: Args,
        }

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("db_state"), []).unwrap();
        let parsed =
            EditorArgs::try_parse_from(["elodin", "--read-only", dir.path().to_str().unwrap()])
                .unwrap();
        assert!(parsed.args.read_only);
        assert_eq!(parsed.args.sim, Simulator::Db(dir.path().to_path_buf()));
    }

    #[test]
    fn read_only_rejects_a_simulation_file() {
        let args = Args {
            sim: Simulator::File(PathBuf::from("main.py")),
            read_only: true,
            ..Args::default()
        };
        match embedded_database(&args, CancelToken::new()) {
            Err(error) => assert!(error.to_string().contains("database directory")),
            Ok(_) => panic!("expected --read-only to reject a simulation file"),
        }
    }

    #[test]
    fn resolves_plan_from_directory() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("s10.toml"), []).unwrap();
        assert_eq!(
            Simulator::from_str(dir.path().to_str().unwrap()).unwrap(),
            Simulator::File(dir.path().join("s10.toml"))
        );
    }

    #[test]
    fn resolves_python_entrypoint_from_directory() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("main.py"), []).unwrap();
        assert_eq!(
            Simulator::from_str(dir.path().to_str().unwrap()).unwrap(),
            Simulator::File(dir.path().join("main.py"))
        );
    }

    #[test]
    fn rejects_unrecognized_directory() {
        let dir = tempfile::tempdir().unwrap();
        let error = Simulator::from_str(dir.path().to_str().unwrap()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("expected db_state, s10.toml, or main.py")
        );
    }

    #[tokio::test]
    async fn shutdown_waits_for_cancellation() {
        let cancel = CancelToken::new();
        let handle = tokio::spawn(wait_for_shutdown(
            cancel.clone(),
            std::future::pending::<std::io::Result<()>>(),
        ));
        tokio::task::yield_now().await;
        assert!(!handle.is_finished());
        assert!(!cancel.is_cancelled());

        cancel.cancel();
        tokio::time::timeout(std::time::Duration::from_secs(1), handle)
            .await
            .expect("shutdown waiter did not observe cancellation")
            .expect("shutdown waiter panicked");
    }

    #[tokio::test]
    async fn shutdown_signal_cancels_token() {
        let cancel = CancelToken::new();
        wait_for_shutdown(cancel.clone(), std::future::ready(Ok(()))).await;
        assert!(cancel.is_cancelled());
    }

    #[test]
    fn schematic_arg_prefers_schematic_over_kdl_when_equal() {
        let path = PathBuf::from("main.kdl");
        let args = Args {
            schematic: Some(path.clone()),
            kdl: Some(path.clone()),
            ..Args::default()
        };
        assert_eq!(selected_schematic_arg(&args).unwrap(), Some(path));
    }

    #[test]
    fn schematic_and_kdl_conflict_when_different() {
        let args = Args {
            schematic: Some(PathBuf::from("a.py")),
            kdl: Some(PathBuf::from("b.kdl")),
            ..Args::default()
        };
        let error = selected_schematic_arg(&args).unwrap_err();
        assert!(error.to_string().contains("not both"));
    }

    #[test]
    fn kdl_flag_still_selects_a_schematic() {
        let path = PathBuf::from("legacy.kdl");
        let args = Args {
            kdl: Some(path.clone()),
            ..Args::default()
        };
        assert_eq!(selected_schematic_arg(&args).unwrap(), Some(path));
    }

    #[test]
    fn resolves_schematic_relative_to_database_directory() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("db_state"), []).unwrap();
        let nested = dir.path().join("assets/schematics");
        std::fs::create_dir_all(&nested).unwrap();
        let schematic = nested.join("main.py");
        std::fs::write(&schematic, "def build():\n    pass\n").unwrap();
        let sim = Simulator::Db(dir.path().to_path_buf());
        assert_eq!(
            resolve_schematic_path(Path::new("assets/schematics/main.py"), &sim).unwrap(),
            schematic
        );
    }

    #[test]
    fn python_schematic_detected_by_extension() {
        assert!(is_python_schematic(Path::new("schematics/main.py")));
        assert!(is_python_schematic(Path::new("Main.PY")));
        assert!(!is_python_schematic(Path::new("schematics/main.kdl")));
    }

    #[test]
    fn pathext_lists_exe_and_skips_empty_entries() {
        assert_eq!(
            pathext_suffixes(".COM;.EXE;;BAT"),
            vec![
                OsString::from(".COM"),
                OsString::from(".EXE"),
                OsString::from(".BAT"),
            ]
        );
    }

    #[test]
    fn which_bin_finds_pathext_candidate() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("python.exe"), []).unwrap();
        let suffixes = [OsString::from(".COM"), OsString::from(".exe")];
        let found = find_on_path("python", dir.path().as_os_str(), &suffixes).unwrap();
        assert_eq!(PathBuf::from(found), dir.path().join("python.exe"));
        assert!(find_on_path("python3", dir.path().as_os_str(), &suffixes).is_none());
        std::fs::write(dir.path().join("python3.exe"), []).unwrap();
        let found = find_on_path("python3", dir.path().as_os_str(), &suffixes).unwrap();
        assert_eq!(PathBuf::from(found), dir.path().join("python3.exe"));
    }

    #[test]
    fn which_bin_prefers_exact_name() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("python"), []).unwrap();
        std::fs::write(dir.path().join("python.exe"), []).unwrap();
        let suffixes = [OsString::from(".exe")];
        let found = find_on_path("python", dir.path().as_os_str(), &suffixes).unwrap();
        assert_eq!(PathBuf::from(found), dir.path().join("python"));
        assert!(find_on_path("python", dir.path().as_os_str(), &[]).is_some());
        assert!(find_on_path("python3", dir.path().as_os_str(), &[]).is_none());
    }

    #[test]
    fn which_bin_does_not_append_suffix_to_an_extension() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("python.exe.EXE"), []).unwrap();
        let suffixes = [OsString::from(".EXE")];
        assert!(find_on_path("python.exe", dir.path().as_os_str(), &suffixes).is_none());
    }

    #[test]
    fn prepare_kdl_schematic_passthrough() {
        let dir = tempfile::tempdir().unwrap();
        let kdl = dir.path().join("panel.kdl");
        std::fs::write(&kdl, "viewport {}\n").unwrap();
        let args = Args {
            schematic: Some(kdl.clone()),
            ..Args::default()
        };
        let prepared = prepare_initial_schematic(&args).unwrap().unwrap();
        assert_eq!(prepared.path, kdl);
        assert!(!prepared.generated);
    }
}
