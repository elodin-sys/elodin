use crate::CancellationToken;
use async_watcher::{AsyncDebouncer, notify::RecursiveMode};
use core::time::Duration;
use futures::Future;
use std::{io, path::PathBuf};
use tokio::task::JoinSet;
use tracing::error;

use crate::error::Error;

/// Simulation outputs can live beside the script. Only source edits should
/// restart Python, not database writes or generated capture metadata.
pub fn python_source_changed(event: &async_watcher::notify::Event) -> bool {
    !event.kind.is_access()
        && event.paths.iter().any(|path| {
            path.extension().is_some_and(|extension| extension == "py")
                    // DB source snapshots are outputs too, including removal
                    // events when the next run replaces an existing recording.
                    && !path.ancestors().any(|ancestor| {
                        ancestor.ends_with("simulation_source/files")
                    })
        })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WatchExitPolicy {
    ReturnOnSuccess,
    WaitForChange,
}

pub async fn watch<F>(
    timeout: Duration,
    builder: impl Fn(CancellationToken) -> F,
    cancel_token: CancellationToken,
    dirs: impl Iterator<Item = PathBuf>,
    exit_policy: WatchExitPolicy,
) -> Result<(), Error>
where
    F: Future<Output = Result<(), Error>> + Send + Sync + 'static,
{
    watch_filtered(timeout, builder, cancel_token, dirs, exit_policy, |_| true).await
}

pub async fn watch_filtered<F>(
    timeout: Duration,
    builder: impl Fn(CancellationToken) -> F,
    cancel_token: CancellationToken,
    dirs: impl Iterator<Item = PathBuf>,
    exit_policy: WatchExitPolicy,
    accepts: impl Fn(&async_watcher::notify::Event) -> bool,
) -> Result<(), Error>
where
    F: Future<Output = Result<(), Error>> + Send + Sync + 'static,
{
    let (mut debouncer, mut file_events) = AsyncDebouncer::new_with_channel(timeout, None)
        .await
        .map_err(io::Error::other)?;
    let roots: Vec<PathBuf> = dirs.collect();
    let ignore_filter = if cfg!(target_os = "macos") {
        // FSEvents is natively recursive; notify 5 tears down and restarts its
        // stream per `.watch()` call, so watch each root once and filter events.
        for dir in &roots {
            debouncer
                .watcher()
                .watch(dir, RecursiveMode::Recursive)
                .map_err(io::Error::other)?;
        }
        Some(WatchIgnore::new(&roots))
    } else {
        for dir in &roots {
            for watch_dir in watchable_dirs(dir) {
                debouncer
                    .watcher()
                    .watch(&watch_dir, RecursiveMode::NonRecursive)
                    .map_err(io::Error::other)?;
            }
        }
        None
    };
    let accepts = |event: &async_watcher::notify::Event| {
        ignore_filter
            .as_ref()
            .is_none_or(|filter| filter.allows_event(event))
            && accepts(event)
    };
    let mut proc_cancel_token;
    while !cancel_token.is_cancelled() {
        proc_cancel_token = cancel_token.child_token();
        let mut set = JoinSet::new();
        set.spawn(builder(proc_cancel_token.clone()));
        tokio::select! {
            _ = cancel_token.cancelled() => {
                set.join_next().await;
                break;
            }
            result = set.join_next() => {
                match result {
                    Some(Ok(Ok(())))
                        if exit_policy == WatchExitPolicy::ReturnOnSuccess =>
                    {
                        return Ok(());
                    }
                    Some(Ok(Err(Error::Replan))) => return Err(Error::Replan),
                    Some(Ok(result)) => {
                        if let Err(err) = result {
                            error!(?err, "error running watched process");
                        }
                        tokio::select! {
                            _ = cancel_token.cancelled() => break,
                            res = next_change(&mut file_events, &accepts) => {
                                let Some(event) = res else {
                                    break;
                                };
                                if let Err(errors) = event {
                                    eprintln!("errors occurred while watching dir {:?}", errors);
                                }
                            }
                        }
                    }
                    Some(Err(_)) => return Err(Error::JoinError),
                    None => break,
                }
            }
            res = next_change(&mut file_events, &accepts) => {
                let Some(event) = res else {
                    break;
                };
                if let Err(errors) = event {
                    eprintln!("errors occurred while watching dir {:?}", errors);
                }
                proc_cancel_token.cancel();
                set.join_next().await;
            }
        }
    }

    Ok(())
}

/// Non-ignored directories under `root`, excluding nested git repos (e.g. submodules).
#[cfg_attr(target_os = "macos", allow(dead_code))]
fn watchable_dirs(root: &std::path::Path) -> Vec<PathBuf> {
    if !root.is_dir() {
        return root
            .exists()
            .then(|| root.to_path_buf())
            .into_iter()
            .collect();
    }
    ignore::WalkBuilder::new(root)
        .filter_entry(|entry| entry.depth() == 0 || !entry.path().join(".git").exists())
        .build()
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_some_and(|ft| ft.is_dir()))
        .map(|entry| entry.into_path())
        .collect()
}

/// Filters recursive watch events against `.gitignore` (including nested files),
/// `.git`, and nested repos.
struct WatchIgnore {
    roots: Vec<(PathBuf, ignore::gitignore::Gitignore)>,
    nested:
        std::sync::Mutex<std::collections::HashMap<PathBuf, Option<ignore::gitignore::Gitignore>>>,
}

impl WatchIgnore {
    fn new(roots: &[PathBuf]) -> Self {
        let roots = roots
            .iter()
            .map(|root| {
                let canon = std::fs::canonicalize(root).unwrap_or_else(|_| root.clone());
                let base = if canon.is_dir() {
                    canon.clone()
                } else {
                    canon.parent().unwrap_or(&canon).to_path_buf()
                };
                let mut builder = ignore::gitignore::GitignoreBuilder::new(&base);
                let mut ancestors: Vec<PathBuf> = base.ancestors().map(PathBuf::from).collect();
                ancestors.reverse();
                for dir in ancestors {
                    let gi = dir.join(".gitignore");
                    if gi.is_file() {
                        let _ = builder.add(gi);
                    }
                }
                let matcher = builder
                    .build()
                    .unwrap_or_else(|_| ignore::gitignore::Gitignore::empty());
                (canon, matcher)
            })
            .collect();
        Self {
            roots,
            nested: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    fn nested_matcher(&self, dir: &std::path::Path) -> Option<ignore::gitignore::Gitignore> {
        let mut cache = self.nested.lock().expect("watch ignore cache poisoned");
        if let Some(cached) = cache.get(dir) {
            return cached.clone();
        }
        let gi = dir.join(".gitignore");
        let matcher = if gi.is_file() {
            let mut builder = ignore::gitignore::GitignoreBuilder::new(dir);
            let _ = builder.add(gi);
            builder.build().ok()
        } else {
            None
        };
        cache.insert(dir.to_path_buf(), matcher.clone());
        matcher
    }

    fn allows_path(&self, path: &std::path::Path) -> bool {
        if path.components().any(|c| c.as_os_str() == ".git") {
            return false;
        }
        if path.file_name().is_some_and(|name| name == ".gitignore")
            && let Some(parent) = path.parent()
        {
            self.nested
                .lock()
                .expect("watch ignore cache poisoned")
                .remove(parent);
        }
        let Some((root, root_matcher)) = self
            .roots
            .iter()
            .filter(|(r, _)| path.starts_with(r))
            .max_by_key(|(r, _)| r.components().count())
        else {
            return true;
        };
        let Ok(rel) = path.strip_prefix(root) else {
            return true;
        };
        let comps: Vec<_> = rel.components().collect();
        if comps.is_empty() {
            return !root_matcher.matched(path, path.is_dir()).is_ignore();
        }
        // Check each prefix shallow-to-deep using matchers from deepest-to-shallowest:
        // matches git semantics (nested .gitignore overrides parent, and an ignored
        // parent directory prevents un-ignoring descendants).
        let mut cur = root.clone();
        let mut active: Vec<ignore::gitignore::Gitignore> = Vec::new();
        for (idx, comp) in comps.iter().enumerate() {
            cur.push(comp);
            let is_last = idx + 1 == comps.len();
            let is_dir = if is_last { cur.is_dir() } else { true };
            if is_dir && cur.join(".git").exists() {
                return false;
            }
            let decision = active
                .iter()
                .rev()
                .find_map(|m| match m.matched(&cur, is_dir) {
                    ignore::Match::None => None,
                    other => Some(other),
                })
                .unwrap_or_else(|| root_matcher.matched(&cur, is_dir));
            if decision.is_ignore() {
                return false;
            }
            if !is_last && let Some(m) = self.nested_matcher(&cur) {
                active.push(m);
            }
        }
        true
    }

    fn allows_event(&self, event: &async_watcher::notify::Event) -> bool {
        event.paths.is_empty() || event.paths.iter().any(|p| self.allows_path(p))
    }
}

type FileEvents = Result<Vec<async_watcher::DebouncedEvent>, Vec<async_watcher::notify::Error>>;

async fn next_change(
    events: &mut tokio::sync::mpsc::Receiver<FileEvents>,
    accepts: &impl Fn(&async_watcher::notify::Event) -> bool,
) -> Option<FileEvents> {
    while let Some(event) = events.recv().await {
        match &event {
            Ok(changes) if !changes.iter().any(|change| accepts(&change.event)) => continue,
            _ => return Some(event),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CancellationToken;
    use std::time::Duration;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn python_outputs_do_not_restart_but_source_edits_do() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        let dir = std::env::temp_dir().join(format!("s10-source-watch-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("db")).unwrap();
        std::fs::create_dir_all(dir.join("db/simulation_source/files")).unwrap();
        std::fs::write(
            dir.join("db/simulation_source/files/sim.py"),
            "# old snapshot",
        )
        .unwrap();
        std::fs::write(dir.join("sim.py"), "# initial\n").unwrap();
        let runs = Arc::new(AtomicUsize::new(0));
        let cancel = CancellationToken::new();
        let task = tokio::spawn({
            let dir = dir.clone();
            let runs = runs.clone();
            let cancel = cancel.clone();
            async move {
                watch_filtered(
                    Duration::from_millis(50),
                    |token| {
                        let dir = dir.clone();
                        let runs = runs.clone();
                        async move {
                            std::fs::write(dir.join("capture_view.json"), "{}").unwrap();
                            std::fs::write(dir.join("db/telemetry"), "frame").unwrap();
                            std::fs::remove_file(dir.join("db/simulation_source/files/sim.py"))
                                .unwrap();
                            std::fs::write(
                                dir.join("db/simulation_source/files/sim.py"),
                                "# snapshot",
                            )
                            .unwrap();
                            runs.fetch_add(1, Ordering::SeqCst);
                            token.cancelled().await;
                            Ok(())
                        }
                    },
                    cancel,
                    std::iter::once(dir.clone()),
                    WatchExitPolicy::ReturnOnSuccess,
                    python_source_changed,
                )
                .await
            }
        });
        tokio::time::timeout(Duration::from_secs(5), async {
            while runs.load(Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            tokio::time::sleep(Duration::from_millis(400)).await;
            assert_eq!(
                runs.load(Ordering::SeqCst),
                1,
                "generated files restarted Python"
            );
            std::fs::write(dir.join("sim.py"), "# edited\n").unwrap();
            while runs.load(Ordering::SeqCst) < 2 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("Python source edit did not restart the simulation");
        cancel.cancel();
        tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn python_filter_accepts_atomic_saves_and_deletions() {
        use async_watcher::notify::{
            Event, EventKind,
            event::{ModifyKind, RemoveKind, RenameMode},
        };
        let renamed = Event::new(EventKind::Modify(ModifyKind::Name(RenameMode::Both)))
            .add_path("sim.tmp".into())
            .add_path("sim.py".into());
        assert!(python_source_changed(&renamed));
        assert!(python_source_changed(
            &Event::new(EventKind::Remove(RemoveKind::File)).add_path("helper.py".into())
        ));
        assert!(!python_source_changed(
            &Event::new(EventKind::Any).add_path("__pycache__/sim.pyc".into())
        ));
    }

    #[test]
    fn watchable_dirs_keeps_dirs_and_skips_nested_git_repos() {
        let dir = std::env::temp_dir().join(format!("s10-watchable-dirs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("src/main.py"), "x = 1\n").unwrap();
        std::fs::create_dir_all(dir.join("submod/nested")).unwrap();
        std::fs::write(dir.join("submod/.git"), "gitdir: ../.git/modules/submod\n").unwrap();
        std::fs::write(dir.join("submod/nested/file.c"), "").unwrap();

        let watched = watchable_dirs(&dir);
        assert!(watched.contains(&dir));
        assert!(watched.contains(&dir.join("src")));
        assert!(!watched.contains(&dir.join("src/main.py")));
        assert!(!watched.iter().any(|p| p.starts_with(dir.join("submod"))));

        std::fs::write(dir.join(".gitignore"), "ignored/\n").unwrap();
        std::fs::create_dir_all(dir.join("ignored")).unwrap();
        let filter = WatchIgnore::new(std::slice::from_ref(&dir));
        let canon = std::fs::canonicalize(&dir).unwrap();
        assert!(filter.allows_path(&canon.join("src/main.py")));
        assert!(!filter.allows_path(&canon.join("submod/nested/file.c")));
        assert!(!filter.allows_path(&canon.join("ignored/out.bin")));
        assert!(!filter.allows_path(&canon.join(".git/HEAD")));

        // Nested .gitignore excludes generated subdirectories under a watched root.
        std::fs::create_dir_all(dir.join("docs/public/public")).unwrap();
        std::fs::write(dir.join("docs/public/.gitignore"), "public/\n").unwrap();
        std::fs::write(dir.join("docs/public/public/index.html"), "<html/>").unwrap();
        std::fs::write(dir.join("docs/public/index.md"), "# docs\n").unwrap();
        assert!(!filter.allows_path(&canon.join("docs/public/public/index.html")));
        assert!(filter.allows_path(&canon.join("docs/public/index.md")));

        // Nested whitelist overrides parent file ignore, while an ignored parent dir stays ignored.
        std::fs::write(dir.join(".gitignore"), "ignored/\n*.log\n").unwrap();
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("sub/.gitignore"), "!important.log\n").unwrap();
        std::fs::write(dir.join("sub/important.log"), "ok").unwrap();
        std::fs::write(dir.join("sub/debug.log"), "no").unwrap();
        std::fs::write(dir.join("ignored/.gitignore"), "!keep.txt\n").unwrap();
        std::fs::write(dir.join("ignored/keep.txt"), "no").unwrap();
        let filter2 = WatchIgnore::new(std::slice::from_ref(&dir));
        assert!(filter2.allows_path(&canon.join("sub/important.log")));
        assert!(!filter2.allows_path(&canon.join("sub/debug.log")));
        assert!(!filter2.allows_path(&canon.join("ignored/keep.txt")));

        // Editing a nested .gitignore invalidates its cached matcher.
        std::fs::write(dir.join("docs/public/.gitignore"), "").unwrap();
        assert!(filter.allows_path(&canon.join("docs/public/.gitignore")));
        assert!(filter.allows_path(&canon.join("docs/public/public/index.html")));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn returns_when_builder_completes_ok() {
        let result = tokio::time::timeout(
            Duration::from_secs(2),
            watch(
                Duration::from_millis(50),
                |_| async { Ok(()) },
                CancellationToken::new(),
                std::iter::empty(),
                WatchExitPolicy::ReturnOnSuccess,
            ),
        )
        .await;
        assert!(
            result.is_ok(),
            "watch hung after the watched process exited cleanly"
        );
        assert!(result.unwrap().is_ok());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn success_stays_in_watch_loop_when_waiting_for_change() {
        let cancel = CancellationToken::new();
        let cancel_for_watch = cancel.clone();
        let handle = tokio::spawn(async move {
            watch(
                Duration::from_millis(50),
                |_| async { Ok(()) },
                cancel_for_watch,
                std::iter::empty(),
                WatchExitPolicy::WaitForChange,
            )
            .await
        });
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(
            !handle.is_finished(),
            "watch returned after a successful sidecar exit"
        );
        cancel.cancel();
        let result = tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("watch did not exit after cancel")
            .expect("watch task panicked");
        assert!(result.is_ok());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn error_stays_in_watch_loop_until_cancel() {
        let cancel = CancellationToken::new();
        let cancel_for_watch = cancel.clone();
        let handle = tokio::spawn(async move {
            watch(
                Duration::from_millis(50),
                |_| async { Err(Error::JoinError) },
                cancel_for_watch,
                std::iter::empty(),
                WatchExitPolicy::ReturnOnSuccess,
            )
            .await
        });
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(
            !handle.is_finished(),
            "watch returned on builder error instead of waiting for reload/cancel"
        );
        cancel.cancel();
        let result = tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("watch did not exit after cancel")
            .expect("watch task panicked");
        assert!(result.is_ok());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn replan_leaves_the_watch_loop() {
        let result = tokio::time::timeout(
            Duration::from_secs(2),
            watch(
                Duration::from_millis(50),
                |_| async { Err(Error::Replan) },
                CancellationToken::new(),
                std::iter::empty(),
                WatchExitPolicy::ReturnOnSuccess,
            ),
        )
        .await
        .expect("watch waited for a change instead of returning the replan");
        assert!(matches!(result, Err(Error::Replan)));
    }
}
