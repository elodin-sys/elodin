#[cfg(not(target_os = "windows"))]
use bevy::prelude::*;
#[cfg(not(target_os = "windows"))]
use miette::{Context, IntoDiagnostic, miette};
#[cfg(not(target_os = "windows"))]
use std::{
    net::{Ipv6Addr, SocketAddr},
    path::{Path, PathBuf},
};
#[cfg(not(target_os = "windows"))]
use stellarator::util::CancelToken;

#[cfg(not(target_os = "windows"))]
pub use s10::cli::RecipeExecution;

// s10 is not supported on Windows, but the editor's public API and Windows
// simulation stub still use this type.
#[cfg(target_os = "windows")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RecipeExecution {
    Once,
    Watch,
}

#[cfg(not(target_os = "windows"))]
pub async fn run_recipe(
    cache_dir: PathBuf,
    path: PathBuf,
    cancel_token: CancelToken,
) -> miette::Result<()> {
    run_recipe_at(
        cache_dir,
        path,
        cancel_token,
        SocketAddr::new(Ipv6Addr::UNSPECIFIED.into(), 2240),
    )
    .await
}

#[cfg(not(target_os = "windows"))]
pub async fn run_recipe_at(
    cache_dir: PathBuf,
    path: PathBuf,
    cancel_token: CancelToken,
    addr: SocketAddr,
) -> miette::Result<()> {
    run_recipe_at_with_execution(
        cache_dir,
        path,
        cancel_token,
        addr,
        RecipeExecution::Watch,
        false,
        false,
    )
    .await
}

#[cfg(not(target_os = "windows"))]
pub async fn run_recipe_at_with_execution(
    cache_dir: PathBuf,
    path: PathBuf,
    cancel_token: CancelToken,
    addr: SocketAddr,
    execution: RecipeExecution,
    interactive: bool,
    terrain_offline: bool,
) -> miette::Result<()> {
    let mut path = if path.is_dir() {
        let toml = path.join("s10.toml");
        let py = path.join("main.py");
        if path.join("s10.toml").exists() {
            toml
        } else if py.exists() {
            py
        } else {
            return Err(miette!(
                "couldn't find a elodin config, please add either a main.py or s10.toml file to the directory"
            ));
        }
    } else {
        path.clone()
    };

    // If python file, generate s10.toml
    if path.extension().and_then(|ext| ext.to_str()) == Some("py") {
        let date_time = hifitime::Epoch::now().unwrap().to_string();
        let out_dir = cache_dir.join(date_time);
        std::fs::create_dir_all(&out_dir).into_diagnostic()?;
        let output = s10::python_command()?
            .env(
                "ELODIN_TERRAIN_OFFLINE",
                if terrain_offline { "1" } else { "0" },
            )
            .arg(path.clone())
            .arg("plan")
            .arg(&out_dir)
            .arg(addr.to_string())
            .stdout(std::process::Stdio::inherit())
            .stderr(std::process::Stdio::inherit())
            .output()
            .into_diagnostic()?;
        if output.status.code() != Some(0) {
            return Err(miette!("error generating s10 plan from python file"));
        }
        path = out_dir.join("s10.toml");
        debug!("Generated s10 plan: {}", path.display());
    }

    // If not a s10 plan file, bail out
    if path.extension().and_then(|ext| ext.to_str()) != Some("toml") {
        return Err(miette!(
            "invalid file type, must be a s10 plan or python file"
        ));
    }

    let contents = std::fs::read_to_string(&path).into_diagnostic()?;
    let mut recipe: s10::Recipe = toml::from_str(&contents)
        .into_diagnostic()
        .with_context(|| format!("failed to parse s10 recipe from file: {}", path.display()))?;
    if let Ok(exe) = std::env::current_exe() {
        pin_render_server_recipe(&mut recipe, &exe);
    }
    if interactive {
        hold_sim_for_editor(&mut recipe);
    }
    set_launch_environment(&mut recipe, interactive, terrain_offline);

    // Run the whole sim stack (sim + Betaflight/controller/render-server) inside
    // one prioritized cgroup so it is scheduled promptly under contention
    // (Linux `cpu.weight`; a no-op on macOS/Windows, which are dev-only). Every
    // spawned recipe process is added to this cgroup by s10. Best-effort:
    // priority is never allowed to fail the run.
    let cgroup = if s10::priority_enabled() {
        let created_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or_default();
        let scope =
            s10::CgroupScope::create(format!("elodin-sim-{}-{created_ns}", std::process::id()))
                .ok()
                .flatten();
        if let Some(scope) = &scope {
            scope.set_cpu_weight(s10::sim_cpu_weight());
        }
        scope
    } else {
        None
    };

    let result = s10::cli::execute_recipe_with_token_in_cgroup(
        "sim".to_string(),
        recipe,
        execution,
        false,
        cancel_token.clone(),
        cgroup.clone(),
    )
    .await;
    cancel_token.cancel();
    if let Some(scope) = cgroup {
        let _ = scope.kill();
        let _ = scope.remove();
    }
    result?;
    Ok(())
}

/// PID of the `elodin` process that launched the render server, which exits when it is gone.
pub const RENDER_SERVER_SUPERVISOR_ENV: &str = "ELODIN_RENDER_SERVER_SUPERVISOR";

#[cfg(not(target_os = "windows"))]
fn pin_render_server_recipe(recipe: &mut s10::Recipe, exe: &Path) {
    let exe = exe.to_string_lossy().into_owned();
    pin_render_server_recipe_inner(recipe, &exe);
}

#[cfg(not(target_os = "windows"))]
fn pin_render_server_recipe_inner(recipe: &mut s10::Recipe, exe: &str) {
    let s10::Recipe::Group(group) = recipe else {
        return;
    };

    if let Some(s10::Recipe::Process(process)) = group.recipes.get_mut("render-server") {
        let args = &mut process.process_args.args;
        let pinned = if args.first().is_some_and(|arg| arg == "render-server") {
            process.cmd = exe.to_string();
            true
        } else if let Some(index) = args
            .windows(2)
            .position(|args| args == ["elodin", "render-server"])
        {
            args[index] = exe.to_string();
            true
        } else {
            false
        };
        if pinned {
            process.process_args.env.insert(
                RENDER_SERVER_SUPERVISOR_ENV.to_string(),
                std::process::id().to_string(),
            );
        }
    }

    for recipe in group.recipes.values_mut() {
        pin_render_server_recipe_inner(recipe, exe);
    }
}

#[cfg(not(target_os = "windows"))]
fn set_launch_environment(recipe: &mut s10::Recipe, interactive: bool, offline: bool) {
    let value = if offline { "1" } else { "0" };
    match recipe {
        s10::Recipe::Group(group) => {
            for child in group.recipes.values_mut() {
                set_launch_environment(child, interactive, offline);
            }
        }
        s10::Recipe::Sim(sim) => {
            sim.env.insert(
                "ELODIN_INTERACTIVE".into(),
                u8::from(interactive).to_string(),
            );
            sim.env
                .insert("ELODIN_TERRAIN_OFFLINE".into(), value.into());
        }
        s10::Recipe::Process(process) => {
            process
                .process_args
                .env
                .insert("ELODIN_TERRAIN_OFFLINE".into(), value.into());
        }
        s10::Recipe::Cargo(cargo) => {
            cargo
                .process_args
                .env
                .insert("ELODIN_TERRAIN_OFFLINE".into(), value.into());
        }
    }
}

#[cfg(not(target_os = "windows"))]
fn hold_sim_for_editor(recipe: &mut s10::Recipe) {
    let s10::Recipe::Group(group) = recipe else {
        return;
    };
    let Some(s10::Recipe::Sim(sim)) = group.recipes.get_mut("sim") else {
        return;
    };
    sim.env.insert(
        impeller_wkt::EDITOR_STARTUP_GATE_ENV.to_string(),
        "1".to_string(),
    );
}

#[cfg(all(test, not(target_os = "windows")))]
mod tests {
    use std::collections::HashMap;
    use std::path::Path;

    use s10::{GroupRecipe, ProcessArgs, ProcessRecipe, Recipe, RestartPolicy};

    use super::{pin_render_server_recipe, set_launch_environment};

    #[test]
    fn simulation_receives_the_launch_mode_independently_of_terrain() {
        let sim = toml::from_str("path = 'main.py'").unwrap();
        let mut recipe = Recipe::Sim(sim);
        for (interactive, expected) in [(true, "1"), (false, "0")] {
            set_launch_environment(&mut recipe, interactive, false);
            let Recipe::Sim(sim) = &recipe else {
                unreachable!()
            };
            assert_eq!(sim.env["ELODIN_INTERACTIVE"], expected);
        }
    }

    #[test]
    fn terrain_offline_reaches_nested_render_processes_and_can_be_disabled() {
        let mut recipe = Recipe::Group(GroupRecipe {
            refs: vec!["render-server".into()],
            recipes: HashMap::from([(
                "render-server".into(),
                Recipe::Process(ProcessRecipe {
                    cmd: "elodin".into(),
                    process_args: process_args(["render-server"]),
                    no_watch: true,
                }),
            )]),
        });
        for (offline, expected) in [(true, "1"), (false, "0")] {
            set_launch_environment(&mut recipe, true, offline);
            let Recipe::Group(group) = &recipe else {
                panic!("expected group")
            };
            let Recipe::Process(process) = &group.recipes["render-server"] else {
                panic!("expected process")
            };
            assert_eq!(process.process_args.env["ELODIN_TERRAIN_OFFLINE"], expected);
        }
    }

    #[test]
    fn pins_render_server_recipe_to_current_binary() {
        let mut recipe = Recipe::Group(GroupRecipe {
            refs: vec!["sim".to_string(), "render-server".to_string()],
            recipes: HashMap::from([
                (
                    "sim".to_string(),
                    Recipe::Process(ProcessRecipe {
                        cmd: "python".to_string(),
                        process_args: empty_process_args(),
                        no_watch: false,
                    }),
                ),
                (
                    "render-server".to_string(),
                    Recipe::Process(ProcessRecipe {
                        cmd: "elodin".to_string(),
                        process_args: process_args(["render-server", "--addr", "[::]:2240"]),
                        no_watch: true,
                    }),
                ),
            ]),
        });

        pin_render_server_recipe(&mut recipe, Path::new("/tmp/current-elodin"));

        let Recipe::Group(group) = recipe else {
            panic!("expected group recipe");
        };
        let Some(Recipe::Process(render_server)) = group.recipes.get("render-server") else {
            panic!("expected render-server process");
        };
        assert_eq!(render_server.cmd, "/tmp/current-elodin");
        assert_eq!(
            render_server.process_args.env[super::RENDER_SERVER_SUPERVISOR_ENV],
            std::process::id().to_string()
        );
    }

    #[test]
    fn pins_nice_wrapped_render_server_recipe() {
        let mut recipe = Recipe::Group(GroupRecipe {
            refs: vec!["render-server".to_string()],
            recipes: HashMap::from([(
                "render-server".to_string(),
                Recipe::Process(ProcessRecipe {
                    cmd: "nice".to_string(),
                    process_args: process_args([
                        "-n",
                        "10",
                        "elodin",
                        "render-server",
                        "--addr",
                        "[::]:2240",
                    ]),
                    no_watch: true,
                }),
            )]),
        });

        pin_render_server_recipe(&mut recipe, Path::new("/tmp/current-elodin"));

        let Recipe::Group(group) = recipe else {
            panic!("expected group recipe");
        };
        let Some(Recipe::Process(render_server)) = group.recipes.get("render-server") else {
            panic!("expected render-server process");
        };
        assert_eq!(render_server.cmd, "nice");
        assert_eq!(render_server.process_args.args[2], "/tmp/current-elodin");
    }

    #[test]
    fn does_not_pin_unrelated_render_server_recipe() {
        let mut recipe = Recipe::Group(GroupRecipe {
            refs: vec!["render-server".to_string()],
            recipes: HashMap::from([(
                "render-server".to_string(),
                Recipe::Process(ProcessRecipe {
                    cmd: "custom-render-server".to_string(),
                    process_args: process_args(["serve"]),
                    no_watch: true,
                }),
            )]),
        });

        pin_render_server_recipe(&mut recipe, Path::new("/tmp/current-elodin"));

        let Recipe::Group(group) = recipe else {
            panic!("expected group recipe");
        };
        let Some(Recipe::Process(render_server)) = group.recipes.get("render-server") else {
            panic!("expected render-server process");
        };
        assert_eq!(render_server.cmd, "custom-render-server");
        assert!(render_server.process_args.env.is_empty());
    }

    fn empty_process_args() -> ProcessArgs {
        process_args([])
    }

    fn process_args(args: impl IntoIterator<Item = &'static str>) -> ProcessArgs {
        ProcessArgs {
            args: args.into_iter().map(str::to_string).collect(),
            cwd: None,
            env: HashMap::new(),
            restart_policy: RestartPolicy::Never,
            fail_on_error: false,
            log_path: None,
            silence: false,
            depends_on: Vec::new(),
            ready: None,
            ready_timeout: None,
            own_process_group: false,
        }
    }
}
