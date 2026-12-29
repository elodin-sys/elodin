# Performance playbook

What 29 past performance cases in this repo have in common:

- Most were in the editor's ingest and graph path, and most were work done per packet or per
  sample that should have been done per frame.
- About a third were caused by an earlier fix or optimization, not by a feature. Review
  "perf" and "fix" PRs the hardest.
- The trigger was usually a setting the author did not run: a higher rate, a longer
  recording, a late connect, a slower GPU.

## Risk patterns

Go through these against the diff, in order. Line up each hit with a scenario below.

| # | Pattern | Look for | Evidence |
|---|---|---|---|
| 1 | Work per packet or per sample in editor ingest | New code reachable from `sink_inner`, new packet handlers in `libs/impeller/bevy`, `ui/plot/data.rs` | [#1054], [#583], [#903] |
| 2 | Work over the whole history, per frame or per sample | Loops over `LineTree` or `TelemetryCache` ranges, `FullRebuild` fallbacks, sorting a window | [#893], [#771], [#1194] |
| 3 | A fast path with a cliff | A fixed capacity: `SERIES_REVISION_LOG_LEN` (256), `INDEX_BUFFER_LEN`, `MAX_QUEUED_REQUESTS`, `QUEUE`. Ask what happens one past it at 8 kHz | [#1194], [#1008], [#821] |
| 4 | GPU resources made per frame or per tab switch | `create_buffer`, `create_bind_group`, `write_buffer` in extract or prepare systems | [#771], [#788], [#817] |
| 5 | Change detection or a cache key that trips every frame | `ResMut` written without a guard, a key that includes the time range | [#903], [#1009] |
| 6 | One request per component, or polling | `SQLQuery` or `QueryPlot` on a timer, work on the DB connection loop | [#1063], [#861], [#1194] |
| 7 | Backfill or prefetch that repeats or has no limit | `backfill_cache`, `prefetch.rs`, the `update_series_fetch_priority` allowlist | [#1061], [#903], [#884] |
| 8 | Sim and DB exchange growing with entities x components | Per-tick loops, name lookups and allocation in `impeller_server.rs`, `step_context.rs` | [#975], [#976] |
| 9 | A task, wakeup or lock per component in the DB | `spawn` in a loop, locks in `apply_value` or `sink_table`, a lock held across a send | [#480], [#581] |
| 10 | No backpressure, or a lost wakeup | Unbounded channels, waiting after checking, writes without a timeout | [#670], [#1054] |
| 11 | Async runtime, timers, socket options | Anything in `libs/stellarator` | [#742], [#869] |
| 12 | A cache whose miss costs more than having no cache | Whole-file reads, keys built from the environment. Test the miss, and Monte Carlo | [#1059], [#1062], [#1065] |
| 13 | An OS cost multiplied by component count | Files, memory maps, file watches, asset copies | [#1025], [#1194] |
| 14 | Frame pacing and process priority | `WinitSettings`, `PresentMode`, `nice`, cgroup weight | [#771], [#932] |
| 15 | Per-camera work in the render server | `headless.rs`, `sensor_camera.rs`, GPU readback | [#567], [#1186] |
| 16 | Allocation in a per-frame system or per-tick hook | `format!`, `clone`, `collect`, `Vec::new`; see the [bevy skill](../bevy/SKILL.md) | [#567], [#1194] |
| 17 | Batch and page sizes | A bigger batch stalls the reader, a smaller one multiplies overhead | [#1031], [#581] |
| 18 | How often samples are recorded | `record_every_tick`, `recording=`, `telemetry_rate` | [#868] |
| 19 | Compiler changes judged on a warm loop | Needs cold replay numbers and an unchanged hash | [#975] |

Three that show how far the damage lands from the edit:

- **A precision fix became an FPS collapse.** [#766] moved `line_3d` to f64 strips. The new
  path re-read the whole trail every frame, and Betaflight went from 60 to 10 FPS in six
  seconds ([#892]).
- **A limit of 256 entries.** [#903] tracked changed samples in a 256-entry log. A backfill
  page holds more than that, so a late connect at 8 kHz rebuilt every line on every frame
  ([#1194]).
- **A faster commit path dropped data.** [#976] guarded commits with a counter that also
  moves when any client registers a table, so attaching a client silently lost commits
  ([#1053]).

## Usage spectrum

Pick the axis the diff touches and push it to a value that has broken before.

| Axis | Values that broke | Reproduce with |
|---|---|---|
| Telemetry rate | 8 kHz; 1 kHz; 400 components at 250 Hz | `betaflight-sitl`; `elodin-db-bench --scenario customer` |
| Entities x components | 2 x 276; 24 agents; 16 to 64 drones | `many-agents/benchmark.py`; `elodin-db-bench --scenario high-fanout` |
| Session length | 6 s, 48 s and 68.7 s into a run; 30 min and hours of history | Betaflight for 60 s; a long recording |
| Connection | Late connect; seek; playhead behind the live tip | Late-connect and sequence recipes |
| Playback speed | Sim faster than real time floods the editor | `falcon9`, `rocket` |
| GPU | Slow or shared GPU | `rc-jet`, `sensor-camera` |
| Platform | macOS, Windows, WSL2, browser each broke alone | Name the ones you did not run |
| Payload | Raw camera frames, video, very large constants | `sensor-camera`, `video-stream` |
| Extra clients | Followers; a client registering tables mid-run | `--follows`; attach a client to a running sim |
| Many graphs and windows | Tab switching exhausted GPU memory | `drone` (three windows) |
| Monte Carlo workers | Cache misses and disk at 2 and more | `examples/monte-carlo` |
| Lockstep SITL | The Betaflight tick budget is 125 us | `betaflight-sitl` |

## Method

1. **Measure the noise first.** Run base against itself as `<name>-aa`. Repeat whenever the
   machine or scenario changes.
2. **Quiet machine.** Close heavy apps, plug in, keep hands off, and leave the display on.
   `ab.py` warns about load. On macOS check `pmset -g therm`.
3. **Alternate and rest.** `ab.py` alternates the order. Raise `--cooldown` to 45 for heavy
   scenes: in the [#1193] review the sim slowed from 0.9x to 0.6x over four runs with either
   editor, purely from run order.
4. **Run past the defaults.** The 8 kHz collapse started about 50 s in; the example stops at
   15 s.
5. **Look at the series, not just the median.** `fps_tail` and `fps_worst5s` catch a late
   collapse the median hides. `ps.csv` shows memory climbing.
6. **Three pairs to look, five to conclude** anything under 10%.
7. **Compare like with like.** Same machine, same build commands, same delay. Local builds
   are not the shipped LTO builds, so report ratios, not absolute speed.

## Recipes

Set up once. The single quotes matter: `$OUT` and `$SHOT` are filled in by `ab.py`.

```bash
AB=.cursor/skills/deep-pr-review/ab.py
ab() { python3 $AB run "$1" --dir "$REPORT/runs" --base "$R/base" --head "$R/head" "${@:2}"; }
SIM='ELODIN_DB_PATH=$OUT/db ELODIN_SIM_SUMMARY_JSON=$OUT/receipt.json'
ED='ELODIN_FPS_LOG=$OUT/fps.csv ELODIN_WINIT_MODE=continuous ELODIN_PRESENT_MODE=novsync ELODIN_SCREENSHOT=$SHOT ELODIN_SCREENSHOT_EXIT=1'
```

### Editor

`novsync` shows headroom that vsync hides. `continuous` keeps an unfocused window from
slowing down. For the frame rate a user sees, or for CPU cost, run once without them.

```bash
# Primary: the editor starts the sim.
ab three-body -- "$SIM $ED ELODIN_SCREENSHOT_DELAY=45 elodin editor examples/three-body/main.py"

# 8 kHz graphs for 60 s. Needs the firmware below.
ab betaflight --cooldown 45 -- "$SIM $ED ELODIN_SCREENSHOT_DELAY=62 RACE_GUIDANCE=truth RACE_COURSE=c1_straight elodin editor examples/betaflight-sitl/main.py"

# Late connect.
ab late -- "$SIM elodin run examples/three-body/main.py > \$OUT/sim.log 2>&1 & sleep 30; $ED ELODIN_SCREENSHOT_DELAY=30 elodin editor 127.0.0.1:2240"

# Isolate the editor: the sim is always base, only the editor changes.
ab editor-only -- "(cd $R/base && $SIM nix develop --command elodin run examples/three-body/main.py) > \$OUT/sim.log 2>&1 & sleep 15; $ED ELODIN_SCREENSHOT_DELAY=30 elodin editor 127.0.0.1:2240"

# A recording made once by base, opened read-only by both.
(cd "$R/base" && ELODIN_SHELL_ID=deep-pr-review nix develop --command \
  env ELODIN_DB_PATH="$R/rec" python examples/rocket/main.py bench --ticks 5000)
ab recording -- "$ED ELODIN_SCREENSHOT_DELAY=30 elodin editor --read-only $R/rec"
```

- Seeks and tab switches: `ELODIN_SCREENSHOT_TIME`, `_TAB` and `_SEQUENCE`, described in the
  [editor skill](../elodin-editor-dev/SKILL.md). `_SEQUENCE` replaces `ELODIN_SCREENSHOT`.
- `stream_filter_updates` counts changes to the live stream. More on head means the editor
  is falling behind and asking for less data; FPS can look fine while graphs lose detail.
- Pick a scene that shows the change. On an M2 Max without vsync:
  - `three-body`: near 170 FPS. Good for the 3D view, but its only graph is in a hidden tab.
  - `rocket`: near 140 FPS with five graphs on screen. Use it for graph changes.
  - `drone`: near 10 FPS, live or recorded, so it hides small costs.
- Sensor cameras cap the editor near 24 to 30 FPS. Use another scene for editor FPS.

Betaflight firmware, built once and shared so only Elodin differs. Skip the copy when the PR
changes the firmware or its patch:

```bash
E=examples/betaflight-sitl; F=$E/betaflight/obj/main
(cd "$R/base" && git submodule update --init --depth 1 $E/betaflight && \
  ELODIN_SHELL_ID=deep-pr-review nix develop --command bash -c "$E/build.sh && python $E/init_eeprom.py")
mkdir -p "$R/head/$F" && cp "$R/base/$F/betaflight_SITL.elf" "$R/head/$F/"
cp "$R/base/$E/eeprom.bin" "$R/head/$E/"
```

### Simulation

```bash
ab drone-bench -- 'ELODIN_BACKEND=cranelift ELODIN_DB_PATH=$OUT/db python examples/drone/main.py bench --ticks 20000'
ab betaflight-headless --cooldown 45 -- "$SIM elodin run examples/betaflight-sitl/main.py"
ab serve --duration 40 -- "$SIM elodin run examples/three-body/main.py"
ab agents -- 'python examples/many-agents/benchmark.py --sizes 24 --modes lockstep --no-paced --repeats 1 --output $OUT/agents && cp $(find $OUT/agents -name summary.json | head -1) $OUT/receipt.json'
```

- `many-agents` needs its controller and hook built once per side:
  `python examples/many-agents/controller/build.py` and `.../hook/build.py`.
- One `bench` per scenario; only the last result in a log is read.
- `bench` runs the compiled tick, not the full loop. For the run loop, DB exchange or
  callbacks, use a receipt: `work_us_per_cycle` leaves out real-time pacing and is what CI's
  Betaflight gate uses. `rtf` near 1.0 only means the sim kept up.
- `cube-sat` asks for `jax-cpu`. Without `ELODIN_BACKEND=cranelift` a compiler change shows
  no difference.
- A sim that never exits needs `--duration`. Its receipt is still written.

**Compiler changes**: replay a checkpoint, cold and warm, as described in
[PERFORMANCE.md](../../../libs/cranelift-mlir/PERFORMANCE.md) section 9. `ab.py` reads the
`BENCH` lines and flags a changed output hash. Decide on the cold number (32 MB), and check
that `first_tick_mismatches` is 0.

```bash
(cd "$R/base" && ELODIN_SHELL_ID=deep-pr-review nix develop --command env ELODIN_BACKEND=cranelift \
  ELODIN_CRANELIFT_DEBUG_DIR="$R/ckpt" python examples/rocket/main.py bench --ticks 2)
ab replay -- "ELODIN_BENCH_DIR=$R/ckpt ELODIN_BENCH_TICKS=20000 ELODIN_BENCH_THRASH_MB=0,32 cargo test -p cranelift-mlir --test checkpoint_test --release -- bench_checkpoint --ignored --nocapture --exact"
```

**Startup**: `compile_s` in the receipt. `bench` always lowers, so it never tests the
caches. Measure `elodin run` with `ELODIN_LOWER_CACHE=0 ELODIN_PLAN_CACHE=0`, then again
with the caches on. Discard the first cached run on each side.

### Database

```bash
# Once per side, in its worktree:
#   ELODIN_SHELL_ID=deep-pr-review nix develop --command cargo build --release -p elodin-db --bin elodin-db-bench
ab db-bench --runs 5 -- 'for s in customer high-freq high-fanout stress; do ./target/release/elodin-db-bench --scenario $s --json; done'

# Time any command by printing an AB_METRIC line.
ab export -- "TIMEFORMAT=%R; t=\$( { time elodin-db export $R/rec --output \$OUT/export --format parquet > \$OUT/export.log 2>&1; } 2>&1 ); echo \"AB_METRIC export_s \$t\""
```

- Trust `achieved_ratio` first. A ratio below 1 on base means the test is at its limit,
  which is where a regression shows. p99 latency is noisy; judge it over five pairs.
- Followers and backfill: serve a recording, start `elodin-db run ... --follows`, and print
  the time until sample counts match as an `AB_METRIC`. DB-142 has the commands. Put the
  follower on 2243 or higher: 2240 to 2242 are the source's DB, asset and gRPC ports.
- Search the logs for `stream write timed out`, `error streaming data`, `time travel`,
  `follow connection closed`.
- Linux only: [db_perf.sh](../../../scripts/ci/db_perf.sh) adds Tracy zones.

### Browser editor

One side at a time, since both use port 8080. Serve an optimized build; `just web` is a
development build and too slow to judge.

```bash
elodin run examples/three-body/main.py          # one shell, in the worktree under test
env -u NO_COLOR TRUNK_COLOR=never ELODIN_WEB_DB=http://127.0.0.1:2241 trunk serve \
  --config apps/elodin-web/Trunk.toml --cargo-profile wasm-release      # another shell
```

Open `http://127.0.0.1:8080` with the browser tools, keep the tab visible at 1280x720, and
evaluate:

```js
// Seconds from page load to the first frame.
(window.__eloLogs.find(l => l.extra.includes("first Update")).t - performance.timeOrigin) / 1000

// Frame times over 600 frames (await the promise).
new Promise(done => { const t = []; const f = n => { t.push(n);
  if (t.length < 601) return requestAnimationFrame(f);
  const d = t.slice(1).map((v, i) => v - t[i]).sort((a, b) => a - b);
  done({ median_ms: d[300], p95_ms: d[570], worst_ms: d[599] }); }; requestAnimationFrame(f); })
```

Measure while playing, while seeking, and with graphs open. Browser frames are capped at the
display rate, so p95 and worst matter more than the median. Save `window.__eloLogs`, and
compare bundle size with `ls -l apps/elodin-web/dist/*.wasm`. For the full gallery on both
sides, use the [branch-regression skill](../branch-regression/SKILL.md) (Linux).

### Memory

`rss_peak_mb` is in every report. For growth, run at least two minutes and plot
`rss_mb` against `elapsed_s` from `ps.csv` for each side: a slope on head only is a leak.
GPU and graph memory are in the editor's status bar, so read them off the screenshot. Monte
Carlo has `--memory-probe` on Linux.

### Sensor cameras

```bash
ab cameras -- 'ELODIN_SENSOR_CAMERA_DB=$OUT/db ELODIN_SENSOR_CAMERA_MAX_TICKS=600 elodin run examples/sensor-camera/main.py'
```

The log must say `verification: PASS`, which accepts anything from 30% to 125% of the
requested rate. Compare the per-camera rates it prints as well.

## Thresholds

Starting points, kept in `RULES` in [ab.py](ab.py). Tune them after real reviews.

| Metric | Worse by | Why |
|---|---|---|
| FPS median and tail | 5% | Single A/A runs moved 0 to 7% on a busy laptop, so run the noise floor |
| FPS worst 5 s, frame p95 | 15%, 10% | Spiky |
| Work per cycle, phase p50 | 5% and 1 us | CI allows 10% |
| Bench real-time factor, tick | 5% | CI allows 30% |
| Checkpoint replay | 1% | Two copies of one binary differ by 0.2 to 0.5% |
| Build and compile time | 15% | |
| DB achieved ratio, writes/s | 2%, 5% | |
| DB p99 send latency | 25% and 50 us | Client side, noisy |
| Peak memory, CPU time | 10% | |

A change inside the threshold can still matter. Report a 4% cost on the 8 kHz path, where
the budget is 125 us per tick, even though the tool says `ok`.

## Going deeper

| Question | Tool |
|---|---|
| Which editor system or DB zone is slow? | Tracy, Linux only: [elodin-tracy](../elodin-tracy/SKILL.md) |
| Which compiled function is slow? | `ELODIN_CRANELIFT_DEBUG_DIR` and `diff_profile.py`, or `timing=el.Timing.systems()` |
| Where is CPU time going on macOS? | `sample <pid> 10`, or `samply record` |
| Which commit in the PR did it? | A third worktree, one commit at a time |
| Is the mechanism right? | Temporary counters, only after the user agrees |

[#480]: https://github.com/elodin-sys/elodin/pull/480
[#567]: https://github.com/elodin-sys/elodin/pull/567
[#581]: https://github.com/elodin-sys/elodin/pull/581
[#583]: https://github.com/elodin-sys/elodin/pull/583
[#670]: https://github.com/elodin-sys/elodin/pull/670
[#742]: https://github.com/elodin-sys/elodin/pull/742
[#766]: https://github.com/elodin-sys/elodin/pull/766
[#771]: https://github.com/elodin-sys/elodin/pull/771
[#788]: https://github.com/elodin-sys/elodin/pull/788
[#817]: https://github.com/elodin-sys/elodin/pull/817
[#821]: https://github.com/elodin-sys/elodin/pull/821
[#861]: https://github.com/elodin-sys/elodin/pull/861
[#868]: https://github.com/elodin-sys/elodin/pull/868
[#869]: https://github.com/elodin-sys/elodin/pull/869
[#884]: https://github.com/elodin-sys/elodin/pull/884
[#892]: https://github.com/elodin-sys/elodin/issues/892
[#893]: https://github.com/elodin-sys/elodin/pull/893
[#903]: https://github.com/elodin-sys/elodin/pull/903
[#932]: https://github.com/elodin-sys/elodin/pull/932
[#975]: https://github.com/elodin-sys/elodin/pull/975
[#976]: https://github.com/elodin-sys/elodin/pull/976
[#1008]: https://github.com/elodin-sys/elodin/pull/1008
[#1009]: https://github.com/elodin-sys/elodin/pull/1009
[#1025]: https://github.com/elodin-sys/elodin/pull/1025
[#1031]: https://github.com/elodin-sys/elodin/pull/1031
[#1053]: https://github.com/elodin-sys/elodin/issues/1053
[#1054]: https://github.com/elodin-sys/elodin/pull/1054
[#1059]: https://github.com/elodin-sys/elodin/pull/1059
[#1061]: https://github.com/elodin-sys/elodin/pull/1061
[#1062]: https://github.com/elodin-sys/elodin/pull/1062
[#1063]: https://github.com/elodin-sys/elodin/pull/1063
[#1065]: https://github.com/elodin-sys/elodin/pull/1065
[#1186]: https://github.com/elodin-sys/elodin/pull/1186
[#1193]: https://github.com/elodin-sys/elodin/pull/1193
[#1194]: https://github.com/elodin-sys/elodin/pull/1194
