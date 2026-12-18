use crate::CancellationToken;
use std::iter;
use std::process::Stdio;
use std::sync::Arc;
#[allow(unused_imports)]
use std::{
    collections::HashMap,
    net::{Ipv4Addr, SocketAddr},
    path::PathBuf,
};
use tokio::io::AsyncBufReadExt;
use tokio::process::Command;
use tracing::debug;
use which::which;

use crate::DEFAULT_WATCH_TIMEOUT;
use crate::cgroup::CgroupScope;
use crate::probe::ReadyProbe;
use crate::{
    error::Error,
    watch::{WatchExitPolicy, python_source_changed, watch_filtered},
};
use std::time::Duration;
#[cfg(target_os = "linux")]
use std::{collections::HashSet, fs};

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
#[derive(Debug, Clone)]
pub struct SimRecipe {
    pub path: PathBuf,
    #[serde(default = "default_addr")]
    pub addr: SocketAddr,
    #[serde(default)]
    pub optimize: bool,
    #[serde(default)]
    pub env: HashMap<String, String>,
    #[serde(default)]
    pub log_path: Option<PathBuf>,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default)]
    pub ready: Option<ReadyProbe>,
    #[serde(default)]
    pub ready_timeout: Option<String>,
    /// Spawn the sim in its own process group and include a `killpg` sweep in
    /// teardown (macOS always does this; on Linux it is opt-in for
    /// orchestrated monte-carlo runs where daemonizing grandchildren escape
    /// process-tree signalling).
    #[serde(default)]
    pub own_process_group: bool,
}

fn default_addr() -> SocketAddr {
    SocketAddr::new(Ipv4Addr::new(0, 0, 0, 0).into(), 2240)
}

/// Path of the plan a sim was launched under. A sim whose own recipes differ writes them there
/// and exits with `REPLAN_EXIT_CODE`.
pub const PLAN_ENV: &str = "ELODIN_PLAN";
pub const REPLAN_EXIT_CODE: i32 = 75;

/// Created when a launcher relaunches after a replan. The next sim to check the plan removes
/// it and runs whatever its recipes are, so recipes that differ every launch cannot loop.
pub fn plan_retry_marker(plan: &std::path::Path) -> PathBuf {
    plan.with_extension("retry")
}

#[cfg(target_os = "linux")]
fn collect_process_tree(root_pid: nix::unistd::Pid) -> Vec<nix::unistd::Pid> {
    let mut stack = vec![root_pid];
    let mut seen = HashSet::new();
    let mut pids = Vec::new();

    while let Some(pid) = stack.pop() {
        if !seen.insert(pid.as_raw()) {
            continue;
        }

        pids.push(pid);
        let tasks_dir = format!("/proc/{}/task", pid.as_raw());
        let Ok(tasks) = fs::read_dir(tasks_dir) else {
            continue;
        };

        for task in tasks.flatten() {
            let children_path = task.path().join("children");
            let Ok(children) = fs::read_to_string(children_path) else {
                continue;
            };

            for child in children
                .split_whitespace()
                .filter_map(|raw| raw.parse::<i32>().ok())
            {
                stack.push(nix::unistd::Pid::from_raw(child));
            }
        }
    }

    pids
}

#[cfg(not(target_os = "linux"))]
fn collect_process_tree(root_pid: nix::unistd::Pid) -> Vec<nix::unistd::Pid> {
    vec![root_pid]
}

#[cfg(unix)]
fn signal_process_tree(root_pid: nix::unistd::Pid, signal: nix::sys::signal::Signal) {
    let pids = collect_process_tree(root_pid);
    tracing::debug!(
        root_pid = root_pid.as_raw(),
        pid_count = pids.len(),
        ?signal,
        "signalling sim process tree"
    );

    for pid in pids.into_iter().rev() {
        let _ = nix::sys::signal::kill(pid, signal);
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
fn configure_sim_command(cmd: &mut Command, _own_process_group: bool) {
    cmd.process_group(0);
}

#[cfg(target_os = "linux")]
fn configure_sim_command(cmd: &mut Command, own_process_group: bool) {
    if own_process_group {
        cmd.process_group(0);
    }
}

#[cfg(unix)]
fn signal_process_group(root_pid: nix::unistd::Pid, signal: nix::sys::signal::Signal) {
    // ESRCH when the child shares our group (Linux default): harmless no-op.
    let _ = nix::sys::signal::killpg(root_pid, signal);
}

impl SimRecipe {
    pub async fn run(
        self,
        cancel_token: CancellationToken,
        cgroup: Option<Arc<CgroupScope>>,
    ) -> Result<(), Error> {
        debug!("running sim");

        let mut cmd = python_tokio_command()?;
        configure_sim_command(&mut cmd, self.own_process_group);
        // Close stdin to prevent SIGTTIN when child is in background process group.
        // Pipe stdout/stderr so the child (in its own process group via
        // process_group(0)) writes to pipes instead of the terminal, preventing
        // SIGTTOU from stopping the process on macOS.
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        cmd.env("TRACY_PORT", "8089");
        // XLA:CPU AOT cache loads emit spurious feature-mismatch errors on Sapphire Rapids.
        if std::env::var_os("TF_CPP_MIN_LOG_LEVEL").is_none()
            && !self.env.contains_key("TF_CPP_MIN_LOG_LEVEL")
        {
            cmd.env("TF_CPP_MIN_LOG_LEVEL", "3");
        }
        cmd.envs(self.env.iter());
        let port = crate::liveness::serve_tokio().await?;
        let child = cmd
            .arg(&self.path)
            .arg("run")
            .arg(self.addr.to_string())
            .arg("--no-s10")
            .arg("--liveness-port")
            .arg(port.to_string());
        if self.optimize {
            child.arg("--optimize");
        }
        let mut child = child.spawn()?;
        let child_pid = child.id().map(|pid| nix::unistd::Pid::from_raw(pid as i32));
        if let (Some(scope), Some(pid)) = (&cgroup, child.id()) {
            scope.add_pid(pid);
        }

        if let Some(stdout) = child.stdout.take() {
            let log_path = self.log_path.clone();
            tokio::spawn(async move {
                let reader = tokio::io::BufReader::new(stdout);
                let mut lines = reader.lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if let Some(log_path) = &log_path {
                        let _ = crate::recipe::append_log_line(log_path, "sim", &line).await;
                    } else {
                        eprintln!("sim {line}");
                    }
                }
            });
        }
        if let Some(stderr) = child.stderr.take() {
            let log_path = self.log_path.clone();
            tokio::spawn(async move {
                let reader = tokio::io::BufReader::new(stderr);
                let mut lines = reader.lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if let Some(log_path) = &log_path {
                        let _ = crate::recipe::append_log_line(log_path, "sim", &line).await;
                    } else {
                        eprintln!("sim {line}");
                    }
                }
            });
        }

        tokio::select! {
            _ = cancel_token.cancelled() => {
                if let Some(pid) = child_pid {
                    signal_process_group(pid, nix::sys::signal::Signal::SIGTERM);
                    signal_process_tree(pid, nix::sys::signal::Signal::SIGTERM);
                }
                tracing::info!("Waiting for sim process tree to exit");
                match tokio::time::timeout(Duration::from_secs(2), child.wait()).await {
                    Ok(res) => {
                        let _ = res;
                    }
                    Err(_) => {
                        tracing::warn!("Sim process did not exit after SIGTERM, forcing kill");
                        if let Some(pid) = child_pid {
                            signal_process_group(pid, nix::sys::signal::Signal::SIGKILL);
                            signal_process_tree(pid, nix::sys::signal::Signal::SIGKILL);
                        }
                        let _ = child.start_kill();
                        let _ = child.wait().await;
                    }
                }
                // Reap any group members that survived the leader.
                if let Some(pid) = child_pid
                    && self.own_process_group
                {
                    signal_process_group(pid, nix::sys::signal::Signal::SIGKILL);
                }
                Ok(())
            }
            res = child.wait() => {
                let status = res?;
                if let Some(pid) = child_pid
                    && self.own_process_group
                {
                    signal_process_group(pid, nix::sys::signal::Signal::SIGKILL);
                }
                if let Some(log_path) = &self.log_path {
                    let line = if let Some(code) = status.code() {
                        format!("killed with code {code}")
                    } else {
                        "killed by signal".to_string()
                    };
                    crate::recipe::append_log_line(log_path, "sim", &line).await?;
                }
                match status.code() {
                    Some(0) => Ok(()),
                    Some(REPLAN_EXIT_CODE) => Err(Error::Replan),
                    code => Err(Error::SimBuildFailed(code)),
                }
            }
        }
    }

    pub async fn watch(
        self,
        cancel_token: CancellationToken,
        cgroup: Option<Arc<CgroupScope>>,
    ) -> Result<(), Error> {
        let dir = if self.path.is_dir() {
            self.path.clone()
        } else {
            let path = std::fs::canonicalize(&self.path)?;
            path.parent()
                .expect("path does not have a parent directory")
                .to_path_buf()
        };
        watch_filtered(
            DEFAULT_WATCH_TIMEOUT,
            |token| {
                let this = self.clone();
                let cgroup = cgroup.clone();
                async move { this.run(token, cgroup).await }
            },
            cancel_token,
            iter::once(dir),
            WatchExitPolicy::ReturnOnSuccess,
            python_source_changed,
        )
        .await
    }
}

fn python_from_venv(python: &std::path::Path) -> Option<std::process::Command> {
    if !python.exists() {
        return None;
    }
    let mut cmd = std::process::Command::new(python);
    // When built with tracy, the nox-py .so is large enough (IREE+TracyClient)
    // to exceed the default static TLS reservation. Increase the optional
    // static TLS allocation so dlopen() succeeds. Unlike LD_PRELOAD, this
    // env var is safe to inherit into child processes.
    if std::env::var("TRACY_PORT").is_ok() {
        cmd.env("GLIBC_TUNABLES", "glibc.rtld.optional_static_tls=16384");
    }
    Some(cmd)
}

pub fn python_command() -> Result<std::process::Command, Error> {
    if let Ok(python) = std::env::var("ELODIN_PYTHON") {
        return Ok(std::process::Command::new(python));
    }
    if let Ok(virtual_env) = std::env::var("VIRTUAL_ENV") {
        let venv_python = std::path::Path::new(&virtual_env).join("bin/python");
        if let Some(cmd) = python_from_venv(&venv_python) {
            return Ok(cmd);
        }
    }
    if let Some(cmd) = python_from_venv(std::path::Path::new(".venv/bin/python")) {
        return Ok(cmd);
    }
    if let Ok(uv) = which("uv") {
        let mut cmd = std::process::Command::new(uv);
        cmd.arg("run");
        Ok(cmd)
    } else if let Ok(py) = which("python3") {
        Ok(std::process::Command::new(py))
    } else {
        Err(Error::PythonNotFound)
    }
}

pub fn python_tokio_command() -> Result<Command, Error> {
    Ok(python_command()?.into())
}
