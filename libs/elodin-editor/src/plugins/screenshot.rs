//! Env-var-gated screenshot harness for the editor, mirroring
//! `bevy_world_mesh`'s `EnvScreenshotPlugin`. Lets scripts capture the full
//! editor window (3D viewports + egui UI) using Bevy's native `Screenshot`
//! API, without macOS Screen Recording permissions.
//!
//! Activated when `ELODIN_SCREENSHOT=path/to/out.png` is set:
//!
//! - the system spawns a `Screenshot::primary_window()` after
//!   `ELODIN_SCREENSHOT_DELAY` seconds (default 8.0)
//! - `ELODIN_SCREENSHOT_TIME` (seconds after the recording's first sample)
//!   holds the playhead there, paused, until the capture
//! - `ELODIN_SCREENSHOT_TAB` (a named split's title) keeps that tab selected
//! - the `save_to_disk` observer writes the PNG asynchronously
//! - we poll for the file on disk before sending `AppExit::Success`,
//!   gated on `ELODIN_SCREENSHOT_EXIT=1`
//!
//! A forward-playback sequence is enabled with
//! `ELODIN_SCREENSHOT_SEQUENCE=/abs/path/schedule.json`. The schedule contains
//! a strictly increasing list of recording-relative times and output paths:
//!
//! ```json
//! {"captures":[{"time_s":5.5,"path":"/tmp/alignment.png","tab":"Main View"}]}
//! ```
//!
//! Sequence mode warms terrain while held at the recording start, then plays
//! forward once. It pauses only long enough to write each image, preserving
//! time-dependent effects such as particle trails between captures. A capture
//! past a recording end that stops advancing for 30 s exits with an error.
//!
//! Bevy's screenshot readback is asynchronous: the PNG appears a few frames
//! after the request, so we wait for the file to exist before exiting —
//! otherwise the render thread tears down mid-readback and the capture is
//! silently lost.

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::render::view::window::screenshot::{Screenshot, save_to_disk};
use bevy::window::PrimaryWindow;
use impeller::types::Timestamp;
use impeller_wkt::{CurrentTimestamp, EarliestTimestamp, LastUpdated};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::ui::Paused;
use crate::ui::tiles::{TileState, WindowState};
use crate::ui::timeline::{AutoFollowLatestState, LatestFollow};

const SEQUENCE_WRITE_TIMEOUT: Duration = Duration::from_secs(30);
const SEQUENCE_RECORDING_TIMEOUT: Duration = Duration::from_secs(30);

pub struct EnvScreenshotPlugin;

impl Plugin for EnvScreenshotPlugin {
    fn build(&self, app: &mut App) {
        if let Ok(schedule_path) = std::env::var("ELODIN_SCREENSHOT_SEQUENCE") {
            let sequence = ScreenshotSequence::load(Path::new(&schedule_path));
            app.insert_resource(super::cesium::TerrainCapture::from_env())
                .insert_resource(sequence)
                .add_systems(
                    Update,
                    (stage_screenshot_sequence, capture_screenshot_sequence)
                        .chain()
                        .after(crate::advance_playback)
                        .after(bevy_cesium::CesiumSet::Publish),
                );
        } else if std::env::var("ELODIN_SCREENSHOT").is_ok() {
            app.insert_resource(super::cesium::TerrainCapture::from_env())
                .add_systems(
                    Update,
                    (stage_screenshot, capture_screenshot)
                        .chain()
                        .after(bevy_cesium::CesiumSet::Publish),
                );
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct ScreenshotSequenceCapture {
    time_s: f64,
    path: PathBuf,
    #[serde(default)]
    tab: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ScreenshotSequenceFile {
    captures: Vec<ScreenshotSequenceCapture>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ScreenshotSequenceState {
    #[default]
    Warming,
    Playing,
    CatchingUp,
    Settling(u8),
    Queued,
    Done,
}

#[derive(Resource, Debug)]
struct ScreenshotSequence {
    captures: Vec<ScreenshotSequenceCapture>,
    index: usize,
    state: ScreenshotSequenceState,
    queued_at: Option<Instant>,
    /// Recording end while the current capture lies past it, and when it was first seen.
    recording_end: Option<(Timestamp, Instant)>,
}

impl ScreenshotSequence {
    fn load(path: &Path) -> Self {
        let bytes = std::fs::read(path).unwrap_or_else(|error| {
            panic!(
                "cannot read ELODIN_SCREENSHOT_SEQUENCE {}: {error}",
                path.display()
            )
        });
        let file: ScreenshotSequenceFile = serde_json::from_slice(&bytes).unwrap_or_else(|error| {
            panic!(
                "cannot parse ELODIN_SCREENSHOT_SEQUENCE {}: {error}",
                path.display()
            )
        });
        validate_screenshot_sequence(&file.captures).unwrap_or_else(|error| {
            panic!(
                "invalid ELODIN_SCREENSHOT_SEQUENCE {}: {error}",
                path.display()
            )
        });
        Self {
            captures: file.captures,
            index: 0,
            state: ScreenshotSequenceState::Warming,
            queued_at: None,
            recording_end: None,
        }
    }

    fn current(&self) -> Option<&ScreenshotSequenceCapture> {
        self.captures.get(self.index)
    }
}

fn validate_screenshot_sequence(
    captures: &[ScreenshotSequenceCapture],
) -> Result<(), &'static str> {
    if captures.is_empty() {
        return Err("captures must not be empty");
    }
    let mut previous = f64::NEG_INFINITY;
    for capture in captures {
        if !capture.time_s.is_finite() || capture.time_s < 0.0 {
            return Err("time_s values must be finite and non-negative");
        }
        if capture.time_s <= previous {
            return Err("time_s values must be strictly increasing");
        }
        if !capture.path.is_absolute() {
            return Err("capture paths must be absolute");
        }
        previous = capture.time_s;
    }
    Ok(())
}

#[derive(Default, PartialEq, Eq)]
enum ScreenshotState {
    #[default]
    Pending,
    Queued,
    Done,
}

#[derive(SystemParam)]
struct Playback<'w> {
    current: Option<ResMut<'w, CurrentTimestamp>>,
    earliest: Option<Res<'w, EarliestTimestamp>>,
    latest: Option<Res<'w, LastUpdated>>,
    paused: Option<ResMut<'w, Paused>>,
    latest_follow: Option<ResMut<'w, LatestFollow>>,
    auto_follow: Option<ResMut<'w, AutoFollowLatestState>>,
}

/// Holds the playhead at `ELODIN_SCREENSHOT_TIME` and the tab named by
/// `ELODIN_SCREENSHOT_TAB` every frame before the capture, so a late
/// schematic load or follow-latest cannot move them.
fn stage_screenshot(
    mut playback: Playback,
    mut windows: Query<&mut WindowState, With<PrimaryWindow>>,
) {
    let time = std::env::var("ELODIN_SCREENSHOT_TIME")
        .ok()
        .and_then(|v| v.parse::<f64>().ok());
    if let (Some(secs), Some(current), Some(earliest), Some(latest)) = (
        time,
        playback.current.as_mut(),
        playback.earliest.as_ref(),
        playback.latest.as_ref(),
    ) && let Some(target) = seek_target(secs, earliest.0, latest.0)
    {
        current.0 = target;
        if let Some(paused) = playback.paused.as_mut() {
            paused.0 = true;
        }
        if let Some(follow) = playback.latest_follow.as_mut() {
            follow.0 = false;
        }
        if let Some(auto_follow) = playback.auto_follow.as_mut() {
            auto_follow.cancel();
        }
    }
    if let Ok(tab) = std::env::var("ELODIN_SCREENSHOT_TAB") {
        for mut window in &mut windows {
            select_tab(&mut window.tile_state, &tab);
        }
    }
}

/// `secs` after the recording's first sample, kept within the recording;
/// `None` until the recording's bounds are known.
fn seek_target(secs: f64, earliest: Timestamp, latest: Timestamp) -> Option<Timestamp> {
    if earliest.0 == i64::MAX || latest.0 < earliest.0 {
        return None;
    }
    let target = earliest.0.saturating_add((secs * 1e6) as i64);
    Some(Timestamp(target.clamp(earliest.0, latest.0)))
}

/// Selects the tab titled `name`; false when no tab has that title.
fn select_tab(tile_state: &mut TileState, name: &str) -> bool {
    let Some(id) = tile_state
        .container_titles
        .iter()
        .find_map(|(id, title)| (title == name).then_some(*id))
    else {
        return false;
    };
    tile_state.tree.make_active(|tile, _| tile == id);
    true
}

/// Hold at the beginning until terrain is ready, then advance through a
/// screenshot schedule without seeking between captures.
#[allow(clippy::too_many_arguments)]
fn stage_screenshot_sequence(
    time: Res<Time>,
    mut sequence: ResMut<ScreenshotSequence>,
    mut playback: Playback,
    terrain_capture: Option<Res<super::cesium::TerrainCapture>>,
    terrain_startup: Option<Res<super::cesium::TerrainStartup>>,
    terrain_status: Option<Res<bevy_cesium::CesiumStatus>>,
    mut windows: Query<&mut WindowState, With<PrimaryWindow>>,
    mut exit: MessageWriter<AppExit>,
) {
    let (Some(current), Some(earliest), Some(latest)) = (
        playback.current.as_mut(),
        playback.earliest.as_ref(),
        playback.latest.as_ref(),
    ) else {
        return;
    };
    if earliest.0.0 == i64::MAX || latest.0 < earliest.0 {
        return;
    }
    if let Some(follow) = playback.latest_follow.as_mut() {
        follow.0 = false;
    }
    if let Some(auto_follow) = playback.auto_follow.as_mut() {
        auto_follow.cancel();
    }

    match sequence.state {
        ScreenshotSequenceState::Warming => {
            current.0 = earliest.0;
            if let Some(paused) = playback.paused.as_mut() {
                paused.0 = true;
            }
            let delay: f32 = std::env::var("ELODIN_SCREENSHOT_DELAY")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(8.0);
            if time.elapsed_secs() < delay {
                return;
            }
            match super::cesium::capture_readiness(
                terrain_startup.as_deref(),
                terrain_capture.as_deref(),
                terrain_status.as_deref(),
            ) {
                Ok(true) => {
                    sequence.state = ScreenshotSequenceState::Playing;
                    if let Some(paused) = playback.paused.as_mut() {
                        paused.0 = false;
                    }
                }
                Ok(false) => {}
                Err(message) => {
                    error!("{message}");
                    sequence.state = ScreenshotSequenceState::Done;
                    exit.write(AppExit::error());
                }
            }
        }
        ScreenshotSequenceState::Playing => {
            let Some(time_s) = sequence.current().map(|capture| capture.time_s) else {
                sequence.state = ScreenshotSequenceState::Done;
                return;
            };
            // Unclamped: `seek_target` clamps to `latest`, which would capture
            // early while the recording is still shorter than `time_s`.
            let target = Timestamp(earliest.0.0.saturating_add((time_s * 1e6) as i64));
            if latest.0 >= target && current.0 >= target {
                current.0 = target;
                sequence.recording_end = None;
                // Particle simulation advances in `First`, before the editor
                // playhead advances in `Update`. Keep playback live for one
                // more frame so effects consume this exact target timestamp.
                sequence.state = ScreenshotSequenceState::CatchingUp;
                return;
            }
            if latest.0 < target
                && recording_ended(&mut sequence.recording_end, latest.0, Instant::now())
            {
                error!(
                    time_s,
                    recording_s = (latest.0.0 - earliest.0.0) as f64 * 1e-6,
                    timeout_s = SEQUENCE_RECORDING_TIMEOUT.as_secs_f64(),
                    "recording stopped before sequential screenshot time"
                );
                sequence.state = ScreenshotSequenceState::Done;
                exit.write(AppExit::error());
                return;
            }
            if let Some(paused) = playback.paused.as_mut() {
                paused.0 = false;
            }
        }
        ScreenshotSequenceState::CatchingUp
        | ScreenshotSequenceState::Settling(_)
        | ScreenshotSequenceState::Queued => {
            let Some(capture) = sequence.current() else {
                sequence.state = ScreenshotSequenceState::Done;
                return;
            };
            if let Some(target) = seek_target(capture.time_s, earliest.0, latest.0) {
                current.0 = target;
            }
            if let Some(paused) = playback.paused.as_mut() {
                paused.0 = true;
            }
            if let Some(tab) = capture.tab.as_deref() {
                for mut window in &mut windows {
                    select_tab(&mut window.tile_state, tab);
                }
            }
            sequence.state = match sequence.state {
                // Let cached telemetry, object transforms, sensor panes, and
                // egui all observe the exact held timestamp before readback.
                ScreenshotSequenceState::CatchingUp => ScreenshotSequenceState::Settling(2),
                ScreenshotSequenceState::Settling(frames) => {
                    ScreenshotSequenceState::Settling(frames.saturating_sub(1))
                }
                state => state,
            };
        }
        ScreenshotSequenceState::Done => {}
    }
}

/// True once the recording end has held at `latest` for `SEQUENCE_RECORDING_TIMEOUT`.
fn recording_ended(
    end: &mut Option<(Timestamp, Instant)>,
    latest: Timestamp,
    now: Instant,
) -> bool {
    match *end {
        Some((seen, since)) if seen == latest => {
            now.duration_since(since) >= SEQUENCE_RECORDING_TIMEOUT
        }
        _ => {
            *end = Some((latest, now));
            false
        }
    }
}

fn capture_screenshot_sequence(
    mut commands: Commands,
    mut sequence: ResMut<ScreenshotSequence>,
    mut paused: Option<ResMut<Paused>>,
    windows: Query<&WindowState, With<PrimaryWindow>>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(capture) = sequence.current().cloned() else {
        if sequence.state != ScreenshotSequenceState::Done {
            sequence.state = ScreenshotSequenceState::Done;
            if std::env::var("ELODIN_SCREENSHOT_EXIT").is_ok() {
                exit.write(AppExit::Success);
            }
        }
        return;
    };

    match sequence.state {
        ScreenshotSequenceState::Settling(0) => {
            if let Some(tab) = capture.tab.as_deref()
                && !windows.iter().any(|window| {
                    window
                        .tile_state
                        .container_titles
                        .values()
                        .any(|title| title == tab)
                })
            {
                warn!("ELODIN_SCREENSHOT_SEQUENCE: no tab titled {tab:?}");
            }
            if let Some(parent) = capture.path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::remove_file(&capture.path);
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(capture.path.clone()));
            info!(
                index = sequence.index,
                time_s = capture.time_s,
                path = %capture.path.display(),
                "sequential screenshot queued"
            );
            sequence.queued_at = Some(Instant::now());
            sequence.state = ScreenshotSequenceState::Queued;
        }
        ScreenshotSequenceState::Queued => {
            let nonempty = std::fs::metadata(&capture.path)
                .map(|metadata| metadata.len() > 0)
                .unwrap_or(false);
            if !nonempty {
                if sequence
                    .queued_at
                    .is_some_and(|queued_at| queued_at.elapsed() >= SEQUENCE_WRITE_TIMEOUT)
                {
                    error!(
                        path = %capture.path.display(),
                        timeout_s = SEQUENCE_WRITE_TIMEOUT.as_secs_f64(),
                        "timed out waiting for sequential screenshot write"
                    );
                    sequence.state = ScreenshotSequenceState::Done;
                    exit.write(AppExit::error());
                }
                return;
            }
            info!(
                index = sequence.index,
                path = %capture.path.display(),
                "sequential screenshot written"
            );
            sequence.queued_at = None;
            sequence.index += 1;
            if sequence.index == sequence.captures.len() {
                sequence.state = ScreenshotSequenceState::Done;
                if std::env::var("ELODIN_SCREENSHOT_EXIT").is_ok() {
                    exit.write(AppExit::Success);
                }
            } else {
                sequence.state = ScreenshotSequenceState::Playing;
                if let Some(paused) = paused.as_mut() {
                    paused.0 = false;
                }
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn capture_screenshot(
    mut commands: Commands,
    time: Res<Time>,
    mut state: Local<ScreenshotState>,
    mut exit: MessageWriter<AppExit>,
    terrain_capture: Option<Res<super::cesium::TerrainCapture>>,
    terrain_startup: Option<Res<super::cesium::TerrainStartup>>,
    terrain_status: Option<Res<bevy_cesium::CesiumStatus>>,
    windows: Query<&WindowState, With<PrimaryWindow>>,
) {
    let Ok(out) = std::env::var("ELODIN_SCREENSHOT") else {
        return;
    };
    let path = PathBuf::from(out);

    match *state {
        ScreenshotState::Pending => {
            let delay: f32 = std::env::var("ELODIN_SCREENSHOT_DELAY")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8.0);
            if time.elapsed_secs() < delay {
                return;
            }
            match super::cesium::capture_readiness(
                terrain_startup.as_deref(),
                terrain_capture.as_deref(),
                terrain_status.as_deref(),
            ) {
                Ok(true) => {}
                Ok(false) => return,
                Err(message) => {
                    error!("{message}");
                    *state = ScreenshotState::Done;
                    exit.write(AppExit::error());
                    return;
                }
            }
            if let Ok(tab) = std::env::var("ELODIN_SCREENSHOT_TAB")
                && !windows
                    .iter()
                    .any(|w| w.tile_state.container_titles.values().any(|t| *t == tab))
            {
                warn!("ELODIN_SCREENSHOT_TAB: no tab titled {tab:?}");
            }
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(path.clone()));
            info!("screenshot queued for {}", path.display());
            *state = ScreenshotState::Queued;
        }
        ScreenshotState::Queued => {
            let nonempty = std::fs::metadata(&path)
                .map(|m| m.len() > 0)
                .unwrap_or(false);
            if nonempty {
                info!("screenshot written to {}", path.display());
                *state = ScreenshotState::Done;
                if std::env::var("ELODIN_SCREENSHOT_EXIT").is_ok() {
                    exit.write(AppExit::Success);
                }
            }
        }
        ScreenshotState::Done => {}
    }
}

#[cfg(test)]
mod tests {
    use super::{
        SEQUENCE_RECORDING_TIMEOUT, ScreenshotSequenceCapture, recording_ended, seek_target,
        select_tab, validate_screenshot_sequence,
    };
    use crate::ui::tiles::TileState;
    use egui_tiles::{Container, Linear, LinearDir, Tile};
    use impeller::types::Timestamp;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    #[test]
    fn a_recording_end_that_stops_advancing_times_out() {
        let start = Instant::now();
        let at = |secs| start + Duration::from_secs(secs);
        let timeout = SEQUENCE_RECORDING_TIMEOUT.as_secs();
        let mut end = None;
        assert!(!recording_ended(&mut end, Timestamp(10), start));
        assert!(!recording_ended(&mut end, Timestamp(10), at(timeout - 1)));
        assert!(!recording_ended(&mut end, Timestamp(20), at(timeout)));
        assert!(!recording_ended(
            &mut end,
            Timestamp(20),
            at(2 * timeout - 1)
        ));
        assert!(recording_ended(&mut end, Timestamp(20), at(2 * timeout)));
    }

    #[test]
    fn the_seek_waits_for_the_recording_and_stays_inside_it() {
        assert_eq!(seek_target(1.0, Timestamp(i64::MAX), Timestamp(0)), None);
        let (earliest, latest) = (Timestamp(1_000_000), Timestamp(11_000_000));
        assert_eq!(
            seek_target(2.5, earliest, latest),
            Some(Timestamp(3_500_000))
        );
        assert_eq!(seek_target(60.0, earliest, latest), Some(latest));
        assert_eq!(seek_target(-1.0, earliest, latest), Some(earliest));
    }

    #[test]
    fn a_tab_is_selected_by_its_title() {
        let mut tile_state = TileState::new(bevy_egui::egui::Id::new("screenshot_tabs"));
        let mut tab = |title: &str| {
            let linear = Tile::Container(Container::Linear(Linear::new(
                LinearDir::Horizontal,
                vec![],
            )));
            let id = tile_state.insert_tile(linear, None, false).expect("tab");
            tile_state.container_titles.insert(id, title.to_string());
            id
        };
        let (_first, second) = (tab("First"), tab("Second"));

        assert!(select_tab(&mut tile_state, "Second"));
        assert!(tile_state.tree.active_tiles().contains(&second));
        assert!(!select_tab(&mut tile_state, "Missing"));
    }

    #[test]
    fn screenshot_sequence_requires_absolute_strictly_increasing_captures() {
        let capture = |time_s, path: &str| ScreenshotSequenceCapture {
            time_s,
            path: PathBuf::from(path),
            tab: Some("Main View".to_string()),
        };
        assert!(
            validate_screenshot_sequence(&[
                capture(1.0, "/tmp/one.png"),
                capture(2.0, "/tmp/two.png")
            ])
            .is_ok()
        );
        assert!(validate_screenshot_sequence(&[]).is_err());
        assert!(validate_screenshot_sequence(&[capture(f64::NAN, "/tmp/one.png")]).is_err());
        assert!(validate_screenshot_sequence(&[capture(1.0, "relative.png")]).is_err());
        assert!(
            validate_screenshot_sequence(&[
                capture(2.0, "/tmp/one.png"),
                capture(2.0, "/tmp/two.png")
            ])
            .is_err()
        );
    }
}
