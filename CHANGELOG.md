# Changelog

## unreleased
- **(feat)** Add `node=` to `world.thermal_tag` to give one GLB node its own LWIR temperature, and accept a negative LWIR `sun_gain` so dark ground renders hotter than bright ground. Scene luminance is now clamped to `0..=1` before the gain applies ([#1200](https://github.com/elodin-sys/elodin/pull/1200)).
- **(feat)** `frame_time_eql` on `video_stream` panels now also applies to imported videos ([#1200](https://github.com/elodin-sys/elodin/pull/1200)).
- **(perf)** `elodin terrain prepare` downloads in parallel over reused connections, about 9x faster on Falcon 9. Add `--workers` (or `ELODIN_TERRAIN_WORKERS`) and `--dry-run` ([#1200](https://github.com/elodin-sys/elodin/pull/1200)).
- **(breaking)** Flight-controller bring-up firmware moves from board revision 6 to revision 7: probe and self-test pin maps, CAN port names, the IMX-6 on UART5, and probe checks for VBUS, the Type-C lines, the hub and the option bytes. The self-test and `check.py --imx6` support boards with and without the optional IMX-6. `fsw/probe/flash.sh optbytes` is removed.
- **(feat)** Test the flight controller's ExpressLRS link from a laptop: `fsw/elrs/nomad.sh` turns a RadioMaster Nomad into a USB bench transmitter, and `fsw/elrs/link_test.py` binds the receiver and checks stick data, link quality and RSSI.
- **(breaking)** Aleph moves to the flight controller EL0002 rev 7 and carrier EL0001 v4.2.1, and no longer supports older boards. `sensor-fw` and the Orin talk over USB instead of the UART, and `serial-bridge` writes the new `mcu.*`, `aleph.*` and `imx6.*` tables.
- **(breaking)** Aleph's `imu.*` data is now in one frame: body forward-right-down, world north-east-down. The gyro axes had the wrong signs. Redo the magnetometer calibration (`mag_cal`).
- **(fix)** Aleph's attitude filter (`mekf`) takes only the heading from the magnetometer. An uncalibrated magnetometer used to tilt roll and pitch by 10 degrees and more.
- **(feat)** `sensor-fw` reads the Inertial Sense IMX-6, if fitted, and streams its IMU, attitude and barometer into Elodin-DB.
- **(feat)** `aleph-status --check` tests a whole Aleph stack: live sensor data in Elodin-DB, the USB, SPI, CAN and interrupt links between the boards, the carrier and the Orin.
- **(feat)** `fsw/bringup-stacked.sh` brings up and verifies a flight controller, alone or stacked on an Orin, in one command without options. It formats a microSD card that is not FAT32, which the firmware could not use. With a cable on USB-C3 it also sets up the carrier's USB chip and tests the Orin console. `fsw/BRINGUP.md` has the connections.
- **(feat)** New Aleph databases open in the Editor with a view of attitude, sensors, power and the STM32 log. `elodin-db run --assets` can be repeated.
- **(fix)** Flashing the STM32 from the Orin works on the new boards, whatever the STM32 is running, and no longer needs the GPIO expander.
- **(feat)** The flight controller takes USB Power Delivery up to 20 V: its debug probe negotiates the highest fixed voltage the source has.
- **(fix)** The Aleph setup wizard (`aleph-setup`) no longer quits when the WiFi card is already scanning, shows why a connection failed, and runs again at the next login if it did not finish.
- **(fix)** Aleph always uses the `rtw88` driver for RTL8822CE WiFi cards. Which of two drivers took the card was up to chance.
- **(fix)** Aleph reboots no longer hang for 90 s when `dhcpcd` ignores the stop request.
- **(perf)** The Aleph initrd flash installs the default system, flight software included, so the first deploy no longer copies all of it.
- **(fix)** The flight-controller debug probe no longer drops console bytes at high baud rates; the USART interrupt never had priority over USB.
- **(fix)** Flight-controller self-test delays could end early when SysTick wrapped during a read.
- **(perf)** Speed up headless sensor-camera rendering and Cesium terrain streaming: remove redundant 200 ms `DumpMetadata` polling and 1 kHz idle ECS updates, eliminate the duplicate thermal-mask scene depth pass by sharing `ViewDepthTexture`, split LWIR post-processing into two passes with 2× downsampled Auto-AGC readback, convert `gray8` and dispatch headless frames directly from readback workers, use metadata ETags in `assets_http`, and bump `bevy-cesium` to `v0.6.0`.
- **(breaking)** Remove file watching. `elodin editor` no longer restarts a simulation or its recipes when a file is saved, and it now closes if the simulation fails, like `elodin run`. `s10 --watch` and the `no_watch` recipe field are gone. Starting `elodin editor` is also much faster on macOS in large directories ([#1194](https://github.com/elodin-sys/elodin/pull/1194)).
- **(fix)** Keep derived graphs (such as `drone.world_vel.norm()`) and display-kernel graphs updating during live sessions; they stopped at the moment the editor connected ([#1194](https://github.com/elodin-sys/elodin/pull/1194)).
- **(perf:examples)** Speed up the `betaflight-sitl` lockstep exchange and stop its firmware from using a full CPU core while it waits. Rebuild the firmware with `build.sh` to get it ([#1194](https://github.com/elodin-sys/elodin/pull/1194)).
- **(feat)** Add declarative 2D pixel-space overlays (`overlay_marker`, `overlay_ellipse`) and `width`/`height`/`frame_time_eql` options to `video_stream` panels (KDL and `elodin.ui`), plus `elodin-db import-video --frame-timestamps` for explicit per-frame timestamps.
- **(feat)** Add `telemetry_panel` (KDL and `elodin.ui`) for multi-column boxed monospace telemetry readouts with automatic font-size fitting and empty-row hiding.
- **(feat:examples)** Add truth target pixel-space overlays to `rc-jet` sensor camera panels and a compact `telemetry_panel` flight/target readout.
- **(fix)** Auto-fit label and value font sizes inside `component_monitor` cards so long labels no longer clip across card borders, and include monitor components in visible-window prefetch.
- **(fix)** Show a signal's current value in live sessions when it changes on the first tick and then holds still; the editor kept showing its initial value.
- **(fix)** Keep `graph` and `line_3d` plots drawing during playback behind the newest sample; a live sample from outside the visible window could freeze them into a flat line ([#1193](https://github.com/elodin-sys/elodin/pull/1193)).
- **(perf)** Prevent live 8 kHz and late-connect plot FPS collapses: batch `TelemetryCache` revision recording per `GetTimeSeries` page, count strip indices in O(1) per chunk with an O(1) interior clip fast path, keep `auto_y_bounds` rate-limited during continuous live `FULL RANGE` growth, route spatial `.linear()` / `.angular()` plot expressions directly to SeriesStore component slices instead of SQL `QueryPlot` polling, pace live-tail gap prefetch, and skip already-covered spans during backfill.

## v0.23.0
- **(breaking)** Remove the unused whole-database `truncate` feature (`elodin-db truncate`, `DB::truncate()`, and `StepContext.truncate()`). Single-log `truncate_msg_log` for camera overflow is unchanged. Removing whole-DB truncate also removes `DbSync`/`WriteBehind`'s `vtable_gen` check, fixing silent commit drops and `copy_db_to_world` world-state rewinds when external clients register tables ([#1053](https://github.com/elodin-sys/elodin/issues/1053), [#1054](https://github.com/elodin-sys/elodin/pull/1054)).
- **(feat)** Add `elodin runs list`, `get`, and `rename` for inspecting and renaming cloud runs by UUID or name, plus `elodin upload --name` to set a run's display name on upload ([#1058](https://github.com/elodin-sys/elodin/pull/1058)).
- **(feat)** `elodin upload --fps` applies a strict video frame-rate cap (default 24) while preserving retained recording timestamps ([#1042](https://github.com/elodin-sys/elodin/pull/1042), [#1043](https://github.com/elodin-sys/elodin/pull/1043)).
- **(feat)** Add `elodin-db time-shift` to shift timestamps uniformly across selected components in a database ([#1046](https://github.com/elodin-sys/elodin/pull/1046)).
- **(feat)** `elodin-db import-video --fps` re-encodes at a requested frame rate. `--reencode` normalizes the video to importable H.264 without changing frame timestamps ([#1047](https://github.com/elodin-sys/elodin/pull/1047)).
- **(feat)** `libelodin_model` writes deterministic witnesses from C and C++ (`elodin_witness.h`, `elodin::WitnessWriter`) that `elodin determinism compare` checks against Elodin's; `many-agents-cpp` now uses it. Nix adds `elodin-model-packager`, an offline `package.py`, and `elodin-step-hook-headers` ([#1049](https://github.com/elodin-sys/elodin/pull/1049)).
- **(feat:examples)** Add `drone-policy`, a learned PPO throw-recovery policy with an in-graph 6-state MEKF trained in JAX and flown on Cranelift ([#930](https://github.com/elodin-sys/elodin/pull/930)).
- **(feat:examples)** Animate EDU-450 drone propellers from simulated motor RPM using animated sub-mesh node transforms in `object_3d` schematics ([#1027](https://github.com/elodin-sys/elodin/pull/1027)).
- **(perf)** Speed up browser/WASM startup and responsiveness: replace startup SQL query storms with a single `DumpTimeRanges` DB request, run `SQLQuery` off the connection loop on a shared tokio runtime, and isolate series prefetch onto the message connection with bounded per-component windows ([#1063](https://github.com/elodin-sys/elodin/pull/1063), [#1061](https://github.com/elodin-sys/elodin/pull/1061)).
- **(perf)** `elodin run` and `elodin editor` reach the first tick sooner on a repeat launch by caching JAX-compiled kernels and lowered StableHLO (`ELODIN_LOWER_CACHE=0` disables reuse), externalizing `> 1 MB` dense constants to `const-cache` references, streaming hex decoding in 64 KB chunks, and zero-copy borrowing StableHLO strings in `nox-py` ([#1059](https://github.com/elodin-sys/elodin/pull/1059), [#1062](https://github.com/elodin-sys/elodin/pull/1062), [#1065](https://github.com/elodin-sys/elodin/pull/1065)).
- **(perf)** Make the editor resilient to slow GPUs and faster-than-real-time simulations without wire changes: fast-path unsolicited `LastUpdated` pushes, isolate `NewConnection`-only handlers from per-packet dispatch, run plot line compression once per frame, and adaptively step down `SetStreamFilter.frequency` when the per-frame sink budget saturates ([#1054](https://github.com/elodin-sys/elodin/pull/1054)).
- **(fix)** Stream StableHLO cache reads and writes on key mismatch, disable StableHLO reuse by default inside Monte Carlo campaigns, exclude self-written files and `ELODIN_LOWER_CACHE_IGNORE_ENV` entries from the key, add `ELODIN_PLAN_CACHE=0` (with fallback on sidecar errors), and default `TF_CPP_MIN_LOG_LEVEL=3` for sim launches ([#1062](https://github.com/elodin-sys/elodin/pull/1062)).
- **(fix)** Live component streams (`VTableStream` and `StreamBehavior::RealTime`) track a monotonic `TimeSeries` write cursor (`next_latest`) so samples appended while sending the previous packet never lose a wakeup, and `elodin-db` closes connections on `WriteTimeout` and cleans up stream filters on idle disconnect ([#1054](https://github.com/elodin-sys/elodin/pull/1054)).
- **(fix)** `elodin-db trim` anchors `--from-start` to the earliest real sample when `time.start_timestamp` is stale or out of range and preserves auxiliary `assets/` directories ([#1045](https://github.com/elodin-sys/elodin/pull/1045)).
- **(fix)** Keep 2D graph cameras LDR and composite the UI camera transparently so 2D plot lines remain visible when `hdr=#true` is enabled ([#1056](https://github.com/elodin-sys/elodin/pull/1056)).
- **(fix)** Keep query plot errors stable while retrying with backoff and ignore stale out-of-order query replies ([#1051](https://github.com/elodin-sys/elodin/pull/1051)).
- **(fix)** Browser MP4 playback no longer resets the decoder for frames WebCodecs has already buffered; WASM plot axes fit from the selected time range, exclude non-finite samples, and clamp WebGPU bloom shaders within HDR bounds ([#1042](https://github.com/elodin-sys/elodin/pull/1042), [#1061](https://github.com/elodin-sys/elodin/pull/1061)).
- **(fix:examples)** Improve Falcon 9 LZ-1 soft touchdown and add a landing burn test, count failed runs in the Apollo lander Monte Carlo report and use Eagle's moments of inertia, separate drone sensor bias and measurement noise streams, and align the `read-video` example README ([#1028](https://github.com/elodin-sys/elodin/pull/1028), [#1030](https://github.com/elodin-sys/elodin/pull/1030), [#1048](https://github.com/elodin-sys/elodin/pull/1048), [#1057](https://github.com/elodin-sys/elodin/pull/1057), [#1067](https://github.com/elodin-sys/elodin/pull/1067)).
- **(chore)** Remove the Nix-built `elodinsink` package from the default `nix develop` shell so source edits no longer trigger full Nix rebuilds on shell entry. `just install` (and `just install elodinsink`) now builds `elodinsink` with Cargo into the shell's isolated `lib/gstreamer-1.0` directory on `GST_PLUGIN_PATH`; `nix develop .#run`, `nix build .#elodinsink`, and Aleph keep the Nix package ([#1052](https://github.com/elodin-sys/elodin/pull/1052)).

## v0.22.0
- **(breaking)** `sensor_camera` removes `camera_model` and its Boson preset. Pass `width`, `height` and all parameters for the selected effect. LWIR also requires `ev100`. The default frame rate is 30 fps. See `examples/rc-jet/boson640p.py` for the replacement profile ([#1020](https://github.com/elodin-sys/elodin/pull/1020)).
- **(feat)** `video_stream` panels play live H.264, sensor-camera frames and imported MP4s. Existing `sensor_view` schematics still work. See the new `video-sources` example ([#1026](https://github.com/elodin-sys/elodin/pull/1026)).
- **(feat)** Import H.264 MP4s with `elodin-db import-video`. `elodin upload` converts recorded camera streams to MP4, and the browser editor streams playback without a database read per frame ([#1026](https://github.com/elodin-sys/elodin/pull/1026), [#1029](https://github.com/elodin-sys/elodin/pull/1029), [#1031](https://github.com/elodin-sys/elodin/pull/1031)).
- **(feat)** LWIR cameras render thruster plumes with a thermal profile and support finer terrain temperature detail. The RC-jet Boson profile was retuned and fixed-pattern dithering removed ([#1020](https://github.com/elodin-sys/elodin/pull/1020)).
- **(feat)** Open or serve existing recordings with `elodin editor --read-only` or `elodin run --read-only` to prevent client writes and asset uploads ([#1021](https://github.com/elodin-sys/elodin/pull/1021)).
- **(fix)** Fix native Falcon 9 replay and RC-jet sensor-camera timing. Correct filtering, yaw allocation and motor reaction torque in the drone example ([#1022](https://github.com/elodin-sys/elodin/pull/1022), [#1014](https://github.com/elodin-sys/elodin/pull/1014), [#1017](https://github.com/elodin-sys/elodin/pull/1017), [#1018](https://github.com/elodin-sys/elodin/pull/1018), [#1019](https://github.com/elodin-sys/elodin/pull/1019)).
- **(feat:examples)** Add an offline gate navigator and evaluation script to the Betaflight SITL example ([#997](https://github.com/elodin-sys/elodin/pull/997)).
- **(perf)** Reduce database log creation overhead on Linux, speeding up simulation builds on WSL2 ([#1025](https://github.com/elodin-sys/elodin/pull/1025)).
- **(fix)** Install and visual-check scripts respect `CARGO_TARGET_DIR`. Opening a database no longer warns about empty component directories without schemas ([#1020](https://github.com/elodin-sys/elodin/pull/1020), [#1029](https://github.com/elodin-sys/elodin/pull/1029)).
- **(fix)** `elodin run` and `elodin editor` stop their recipes on SIGTERM and SIGHUP, as on Ctrl-C, and exit with 128 plus the signal number; the sensor-camera render server exits when the `elodin` process that started it dies; live message streams (Impeller, HTTP, and gRPC) deliver messages pushed while sending the previous one ([#1033](https://github.com/elodin-sys/elodin/pull/1033)).

## v0.21

### v0.21.1
- **(feat)** Add revision 6 flight-controller bring-up: a G0 debug probe with CMSIS-DAP and the UART3 and UART6 consoles, an H747 self-test, and ExpressLRS 4.1 flashing for the onboard ESP32-C3. Stacked factory boards use `bringup-stacked.sh`. (#1011)
- **(perf)** Speed up dense plots and cold seeks in the browser editor. A line plot keeps one envelope per pixel column, and a seek leaves in-flight prefetch for playback-only series in place. (#1009)
- **(feat)** Export a versioned passive model ABI for C++ programs that own their own loop: typed component metadata, named row interfaces, caller-owned time/reset, static and shared CMake targets, build provenance and runtime SBOM, a composition-only C++17 wrapper with typed reads and writes, and an optional caller-driven native-hook loader. `package.py --cpu native|generic` compiles the step on the machine that packages, so a model exported elsewhere builds on RHEL 8 with Rust and Python 3.11 alone. `elodin determinism inspect` exposes validated witness schemas to outside runtimes.
- **(feat)** Run a simulation from C or C++ without Python: `JaxSim.export_model` writes its step as StableHLO and as an object compiled ahead of time by the Cranelift backend, and `libs/elodin-model` packages it as a shared library with a C header and a CMake package, linking the precompiled step (`aot`) or compiling it when opened (`jit`).
- **(feat:examples)** Add a ball-cpp example: the ball simulation stepped by a standalone C++ program built with CMake, verified tick for tick against the ball example run in Elodin.
- **(feat)** `World.to_jax(workers=)` traces systems as `World.run(workers=)` runs them on the Cranelift backend, and `export_model` then compiles the step's independent calls to run on worker threads; `libs/elodin-model` starts them, with `elodin_model_set_workers` to choose the count and `elodin_model_component_rows`, `elodin_model_entity_name` and `elodin_model_entity_id` to find each row's entity.
- **(docs)** Add a Custom C++ Runtimes reference page: export a simulation as a native library, run it and its flight software from your own C++ program, and prove the program reproduces the Elodin run with deterministic witnesses. The Python API reference adds `World.to_jax`, `JaxSim` with `export_model`, and the witness file layout.
- **(feat:examples)** Add a many-agents-cpp example: the many-agents SITL as one C++ program, with C++ flight software in-process or as one UDP process per agent and Elodin's tick loop. It writes Elodin's deterministic witness format, so `elodin determinism compare` proves it identical to the Elodin run byte for byte, repeatable, independent of its thread count, and replayable through the original native hook.
- **(docs)** Add a SITL & HITL reference page: the post-step and pre-commit bridge styles, when to use each, measured costs, and SITL and HITL layouts with examples.
- **(feat:examples)** Add a many-agents example: one world steps 24 agents at 1 kHz, each with its own controller process, through prepared batches and a native `pre_commit` hook, while a sensor camera watches from above.
- **(feat)** Add `pre_commit` hooks to `World.run`. With handles from `World.prepare_component` and `World.prepare_batch`, a hook reads each tick's result and writes into the world before the commit, without going through the DB.
- **(feat)** Add `el.NativeStepHook`, a `pre_commit` hook in a shared library that runs without the GIL and can split its rows across worker threads.
- **(feat)** Let `pre_commit` hooks read committed DB history and queue writes for after the commit: `World.prepare_component_history` and `World.prepare_message_history` with `WorldStepContext.read_at` (exact or at-or-before), and `World.prepare_timestamped_writer` with `WorldStepContext.defer_write`. A failing hook stops later hooks and its cycle's commit, and the receipt names it.
- **(feat)** Add `synchronous_commits=` to `World.run`, to have each commit in the DB before the next cycle without a `post_step`.
- **(feat)** Add deterministic witnesses of lockstep runs: `World.prepare_witness` and `World.run(determinism_trace=el.DeterminismTrace(...))` record the exact bytes of chosen batches and hook channels at every tick as a BLAKE3 digest tree, and with a reference witness, report the first differing tick, stage, hook, entity and byte in the receipt. `elodin determinism compare` and `el.determinism.compare` compare two witnesses; `World.replay_pre_commit` and `elodin determinism replay-hook` replay the hooks from a witness without the simulation. Native hooks get their batch's witness channels as extra columns; the ABI stays at version 1.
- **(feat:examples)** many-agents records a witness with `ELODIN_MANY_AGENT_WITNESS_PATH`, replays it with `ELODIN_MANY_AGENT_REPLAY`, and has `bit-flip`, `completion-race` and `causal-token` fault modes; `benchmark.py` adds `--witness`, `--compare-witness`, `--replay-witness`, `--fault-mode` and `--assert-bitwise`. Controller replies now end with the controller's service time.
- **(feat)** Add `workers=` to `World.run` and `World.build`: on Cranelift, entity chunks of `@el.map` systems and the calls of `@el.map_seq` run on that many threads, with results that do not depend on the count above one.
- **(feat)** Add run receipts with exact phase percentiles, DB sync counters, and backend and hook statistics, through `on_receipt=`, `Exec.last_receipt()` and `ELODIN_SIM_SUMMARY_JSON`. `timing=el.Timing.systems()` adds the time of each compiled system without debug artifacts.
- **(feat)** Add `recording=` to `el.Component`: record every `n`th commit, on request, or once.
- **(feat)** Name systems with `@el.system(name=...)`, `@el.map(name=...)` and `@el.map_seq(name=...)`. By default a system carries its module-qualified function name in compiled code and timing.
- **(perf)** Synchronize the simulation with its database by change. A tick reads only what other writers appended and commits only the components systems or hooks wrote; commits are appended on a writer thread when no `pre_step` or `post_step` reads them back; `wait_for_write` wakes on the write instead of polling every millisecond.
- **(perf)** Compute `sin` and `cos` of large tensors with AVX2 on x86 hosts that have it, with the same results.
- **(perf)** Run Cranelift simulations faster and compile large ones sooner: repeated expressions, tiny helper functions and redundant copies are removed at compile time, small data moves run inline, and large elementwise operations, gathers and broadcasts use faster kernels.
- **(perf)** Cut the per-tick cost of exchanging components between the simulation and its database, which grew with the number of components per entity: components that did not change are no longer copied or compared, and tick outputs are no longer copied into the world.
- **(perf)** Speed up multi-entity Cranelift simulations by copying slices, broadcasts and concatenations in contiguous runs, without allocating.
- **(perf)** On Cranelift, `@el.map_seq` compiles its function once and calls it for each entity, which is faster than `@el.map` for large per-entity systems such as filter updates.
- **(fix)** Correct Cranelift loops in functions that use a tensor of more than 64 elements when the body passes one loop variable on to a later one, as in `x, x_prev = f(x), x`: `x_prev` received the updated `x`.
- **(fix)** Compile multi-entity Cranelift simulations that use `lax.cond` around a large lookup table, which exhausted memory, or `jnp.linalg.solve`, which failed to compile. An intermediate too large for the simulation thread's stack is now a compile error.
- **(fix)** Compile Cranelift systems whose helper returns the same value for more than one output.
- **(fix)** Cranelift integer division and remainder by zero (`//`, `lax.div`, `lax.rem`) return XLA's values instead of crashing the simulation. With several entities this includes lanes that a `jnp.where` discards.
- **(fix)** Cranelift compiles linear algebra across entities: `jnp.linalg` SVD, `eigh` and QR, which failed to compile or gave wrong results, and LAPACK-backed calls such as an inverse in systems with tensors over 64 elements, which failed to compile.
- **(fix)** A Cranelift lowering that produces the wrong number of values for a result is a compile error naming the op, instead of a crash or wrong values further on.
- **(fix)** Real-time simulations with a pacing lead start at wall-clock speed instead of sprinting through the lead interval.
- **(fix)** The render server no longer warns every second that a sensor camera that does not move has a stale pose. Its pose is recorded only when it changes, so its last sample stays current.
- **(feat)** A new database copies only its source `assets/` folder's schematics and the files they reference, and later schematic stores copy their own missing references, instead of copying the whole folder. A recording from the repository root no longer carries 3 GB of unused terrain.
- **(fix)** Recording looks for assets in `./assets`, then the simulation's own `assets/`, then the nearest `assets/` above it, so assets such as the Falcon 9 map overlays load when the simulation runs from the repository root. Earlier folders win when a file exists in several.
- **(doc)** Note in the quickstart that the macOS CLI needs Homebrew's `ffmpeg@8` at runtime.
- **(fix)** The editor queues database requests while all 255 request IDs are in use instead of dropping them, so a recording opened with many reads in flight no longer stays without vehicle positions or plot data. A request that cannot be sent fails like a refused one and is retried.
- **(fix)** In the browser editor, a seek drops series reads that are still waiting to be sent, so the reads for the new position go out first.
- **(fix)** In the browser editor, playback skips a gap only where every series it shows was read and found empty, so opening a recording or clicking the timeline while playing no longer jumps toward the end.
- **(feat)** The browser editor loads up to sixteen terrain tiles at once and shares one terrain-provider sign-in between them. A host page can deliver prepared terrain package files itself through `globalThis.elodinFetchPackage`; see the browser editor README.

### v0.21.0

- **(breaking:aleph)** Remove the root flake's `aleph` input; downstream flakes must declare Aleph separately with `dir=aleph`. (#950)
- **(breaking)** Include the full inertia tensor and gyroscopic term in `six_dof`, changing trajectories of spinning bodies. (#931)
- **(breaking)** Validate `SpatialInertia` inputs; invalid masses and inertia tensors now raise errors. (#931)
- **(breaking:rust)** Replace momentum with off-diagonal inertia entries in `nox::SpatialInertia`; replace `momentum()` with `inertia_off_diag()`. (#931)
- **(breaking:rust)** Replace the Rust `Rk4` integrator type with `ExplicitRk` and `Integrator::Rk4` with `Integrator::ExplicitRk(&RK4)`. (#935)
- **(breaking)** Apply ellipsoid scale along X/Y/Z with `orientation=absolute`, correcting the previous Y/Z swap. (#903)
- **(feat)** Add a WASM browser editor with WebSocket DB connections, 3D views, graphs, point trails, and interpreted display kernels. (#895)
- **(feat)** Support `video_stream` and sensor-camera views in the WASM editor, with WebCodecs H.264 playback and seeking on Chrome and Safari. (#942)
- **(feat)** Add Cloud login, logout, identity and project commands, and recording uploads with compacted log transfer. (#947)
- **(feat)** Make timeline timestamps editable and copyable, including microsecond timestamps for recording alignment. (#877)
- **(feat)** Support inline Python window layouts and automatic window arrangement across displays. (#887)
- **(feat)** Add adjustable sensor-camera frustum opacity. (#884)
- **(feat)** Add off-diagonal inertia support and `inertia_matrix()` to `SpatialInertia`. (#931)
- **(feat)** Add RK2, RK3, Verlet, RK78, and Dormand–Prince 5(4) integrators, with stage timestamps and embedded step-error estimates. (#935)
- **(feat)** Add `start_timestamp` to `World.build` and pure `JaxSim.step_fn`, `get`, and `set` functions for JAX transformations. (#936)
- **(feat)** Add outline icons, additional viewport/3D-object EQL math functions, and screenshot time/tab selection. (#903)
- **(feat:examples)** Add `dzhanibekov-effect`, with DP54 integration and step-error plots. (#931, #935)
- **(feat:examples)** Add Voyager Chapters 1 and 2; use RK78 and interpolate Jupiter's position at each integration stage. (#899, #916, #935)
- **(feat:examples)** Use Verlet in `n-body` and record reference trajectories relative to the simulated Sun, including in benchmark exports. (#935)
- **(feat:examples)** Add Betaflight truth-guided single-gate hold and a three-gate straight course with ordered crossing checks and race timing. (#894, #913, #943)
- **(feat:examples)** Add Betaflight gate-pose vision contracts, corner-order ambiguity reporting, and simulation-time FPV sample timestamps. (#891, #928)
- **(fix)** Correct EGM08's top-degree inclusion and tesseral/sectoral weights; gravity trajectories change. (#939)
- **(fix)** Honor and validate `six_dof(time_step=...)`; restore RK4's fourth-order position and orientation accuracy. (#931, #934)
- **(fix)** Prevent DB time-travel errors across repeated `Exec.run` calls and correct `JaxSim` state updates, component shapes, and read-only component handling. (#936)
- **(fix)** Preserve Python thread-local state between simulation callbacks without holding the GIL between calls. (#949)
- **(fix)** Correct Cranelift value scoping across branches and loops, and handle reductions over empty inputs. (#936, #949)
- **(fix)** Correct Cranelift table indexing, interpolation, dynamic slices, batched/per-entity lookups, and out-of-range index clamping. (#938, #944, #946)
- **(fix)** Correct Cranelift reductions, argmin/argmax, batched matrix products, scatter updates, sorting, cumulative sums, and window operations. (#938)
- **(fix)** Correct Cranelift boolean/integer/float32 operations, selection, conversions, NaN handling, and `erfc`; restore vector `log`/`log1p` precision. (#938, #940)
- **(fix)** Fix Cranelift lambda/constant compilation and loop-local dot/sum consistency. (#938)
- **(fix)** Prevent DB VTable collisions affecting LWIR cameras and stream-layout races when components gain data; update follower stream layouts correctly. (#937, #949)
- **(fix)** Preserve late-registered playback components, graphs, and metadata in interactive editors. (#884, #903)
- **(fix)** Keep live playback synchronized and avoid repeated plot-history scans, backfill gaps, and full-history trail reads. (#893, #903)
- **(fix)** Make viewport arrows inherit the schematic coordinate frame. (#908)
- **(fix)** Select tabs containing active views, honor mesh visibility ranges, and render Latin-1 vector labels. (#903)
- **(fix)** Simplify scalar monitor labels, report pose-evaluation errors, and reject display kernels in EQL-only UI fields. (#903)
- **(fix:examples)** Correct RC-jet FPV body-frame transforms and provide the Mojave terrain mesh by default. (#905, #937)
- **(fix:examples)** Correct Betaflight FPV tilt, harden GPS/magnetometer initialization settings, and avoid oversized Nix compiler flags during SITL linking. (#891, #904, #928)
- **(fix:examples)** Honor the configured simulation rate in `drone --telemetry`. (#936)
- **(fix:aleph)** Correct MEKF gyro-bias subtraction and continue attitude estimation when accelerometer or magnetometer data is missing. (#936)
- **(chore)** Update dependencies to address compromised certificate trust. (#909)
- **(chore:examples)** Replace standalone example KDL files with Python schematics, including inline drone window layouts. (#887)

## v0.20

### v0.20.0
- **(breaking:rust)** Rename the `impeller2` Rust crates, imports, and source paths to `impeller` now that the earlier protocol is gone. Update downstream Cargo dependencies and imports accordingly.
- **(breaking)** Record component samples only when their bytes change by default; use component metadata `record_every_tick="true"` to opt into dense telemetry. (#868)
- **(feat)** Define schematics in Python with typed `elodin.ui` builders, composable expressions, schemas, and JAX display kernels for graphs and viewport objects. Add `elodin schematic to-python` and `elodin ui watch`, and support KDL or Python preloads with `elodin editor --schematic`; `--kdl` remains a deprecated alias. (#846)
- **(feat)** Add transient simulation components that remain available to systems in memory without being registered with or recorded to Elodin DB. (#871)
- **(feat)** Add the `point_trails` schematic node: batched trails and cube/sphere heads for every point in one flat `3 × N` component, with status colors and an optional path-length cap. (#868)
- **(feat)** Add optional up-direction markers for viewport and sensor-camera frustums, with video-view up indicators. (#860)
- **(feat)** Add a clickable command-palette shortcut to the editor status bar. (#870)
- **(feat:examples)** Add a Betaflight SITL race course, referee, race audit, and FPV sensor-camera view. (#864, #853)
- **(fix)** Fix editor tick stepping, playback, and timeline controls for live simulations and recorded databases. (#861, #865)
- **(fix)** Stop stellarator's kqueue reactor on macOS and other non-Linux hosts from busy-spinning when its event buffer fills, remove completed operations from the reactor, and preserve concurrent reader/writer registrations on the same socket. (#869)
- **(fix)** Skip the bare timeline node when saving schematics. (#844)
- **(fix)** Reject Python component names containing whitespace with a clear error. (#870)
- **(fix:examples)** Preserve quaternion components in cube-sat-pysim plots. (#880)
- **(fix:examples)** Use DE440 gravitational parameters in Voyager and document its model limits and trajectory-error telemetry. (#862, #867)
- **(fix:examples)** Keep interactive RC-jet flights running until stopped while retaining bounded headless runs and tick overrides. (#870)
- **(chore)** Make `just install` independent of the terminal session, support named development environments, and pin maturin to avoid empty staged Python libraries. (#852)
- **(chore:examples)** Migrate example layouts to Python schematics, including Apollo lander, Falcon 9, RC-jet, n-body, and geo-frames. (#873, #874, #875, #876, #882)
- **(doc)** Add the KDL-to-Python schematic migration guide and s10 reference documentation. (#846, #881)
- **(fix:ci)** Retry documentation deployment pushes when concurrent updates race. (#866)

## v0.19

### v0.19.2
- **(feat)** Add `StepContext.read_msg_at()` to read a message at a given timestamp. (#851)
- **(feat)** Add an orientation-sense argument to EQL body-frame offsets: `.translate(x, y, z, true)`, `.translate_x/y/z(d, true)`, and `.direction(x, y, z, true)`. (#850)
- **(feat:examples)** Add manual piloting to Betaflight SITL, with a gamepad/RC controller bridge and a real-time flight audit. (#847)
- **(fix)** Restore `orientation=absolute` and glTF Y-up handling in schematics, fixing Apollo lander RCS torque axes, the Falcon 9 barge, and the rc-jet sensor camera. (#845)
- **(test:examples)** Cover Betaflight SITL packet, FDM, motor-layout, and baseline contracts, and run those tests in CI. (#840)
- **(chore)** Build release artifacts on self-hosted Linux, macOS, and Windows runners. (#854, #855, #856, #857)

### v0.19.1
- **(feat)** Add H.264 and gray8 sensor-camera outputs, with hardware-accelerated live encoding (NVENC, VideoToolbox) and an OpenH264 fallback. (#827)
- **(feat)** Add `StepContext.read_msg_latest()` and the `sensor_visible` flag on `Object3D`. (#827)
- **(fix)** Fix plot line flicker on auto-refreshing query plots. (#829)
- **(fix)** Propagate headless simulation failures to the `elodin` exit code. (#837, #838)
- **(chore)** Bump Bevy Hanabi and update the Falcon 9 effects. (#836)
- **(chore)** Add `nix run .#elodin` as an alias for `nix run .`. (#828)
- **(chore)** Install FFmpeg for release editor builds and add a post-merge release dry-run. (#831, #835, #839)
- **(doc)** Add an incremental Betaflight racing plan. (#830)

### v0.19.0
- **(feat)** Report CPU, GPU, and plot-buffer usage in the status bar, with a `Dump GPU Allocations` command. (#817)
- **(feat)** Open a recorded database directly with `elodin editor <path-to-db-folder>`. (#807)
- **(feat)** Add a native Earth environment. (#778, #795)
- **(feat)** Add heliocentric relative dynamics to Voyager. (#789)
- **(feat)** Add Voyager trajectory error telemetry. (#769)
- **(feat)** Add viewport follow-camera smoothing. (#764)
- **(feat)** Add an artificial horizon gauge. (#753)
- **(feat)** Add headless video capture. (#754, #757)
- **(feat)** Add --kdl to allow local KDL and asset development. (#763)
- **(feat:examples)** Model the RC-jet on measured BDX aero data, with WGS84 ECEF trim, a Mojave RC field scene, and an LWIR sensor camera. (#820)
- **(feat:examples)** Update Betaflight SITL to 2026.6.1 with 8 kHz real-time lockstep. (#815, #818)
- **(feat:aleph)** Add initrd-based one-shot Aleph UEFI and OS flashing over USB-C. (#748)
- **(feat:db)** Add Elodin DB gRPC. (#772)
- **(feat:db)** Add `elodin-db export --format mcap`. (#746)
- **(fix)** Fix video-stream GStreamer plugin discovery and Apollo `elodin run` exit. (#812)
- **(fix)** Fix cinematic viewport lighting and overlays leaking into regular panes. (#811)
- **(fix)** Limit viewport `far` to frustum visualization only. (#802)
- **(fix)** Scale the viewport grid from camera distance. (#800)
- **(fix)** Fix view-cube ECEF face labels, zoom in/out. (#796, #790, #758)
- **(fix)** Fix Betaflight takeoff. (#791)
- **(fix)** Fix GPU OOM and fins animation. (#788, #817)
- **(fix)** Generate schematic planes in Z-up so identity pose is ground. (#786, #793)
- **(fix)** Fix ECEF translate and add `ned_to_ecef()`. (#774)
- **(fix)** Prevent an editor crash when scrubbing with particles. (#777)
- **(fix)** Fix reconnect replay time travel. (#775)
- **(fix)** Fix the Ctrl-P command palette panic. (#770)
- **(fix)** Capture headless video on hybrid Intel + NVIDIA hosts. (#768)
- **(fix)** Fix `line_3d` f32 quantization. (#766)
- **(fix)** Make `elodin_capture.sh` work on Ubuntu. (#767)
- **(fix)** Restore minimal terrain rendering. (#761)
- **(fix:examples)** Put Apollo thruster particles in schematic Z-up. (#797)
- **(fix:impeller)** Skip and log malformed fields instead of dropping the table. (#762)
- **(perf)** Bump to Rust 1.98 and use algebraic float methods on hot paths. (#798)
- **(perf)** Improve editor FPS on DB playback. (#771)
- **(chore)** Bump Bevy Hanabi. (#773)
- **(doc)** Index the examples by domain and by Elodin object. (#819)

## v0.18

### v0.18.0
- **(breaking:db)** Require clients to consume DB responses; use a silent connection for write-only clients. (#670)
- **(breaking:db)** Reject misaligned custom VTables; add padding or order fields by descending size. (#673)
- **(feat)** Add a native `elodin.db` Python client API. (#730)
- **(feat)** Add in-process Monte Carlo campaigns and lifecycle hooks. (#684, #698, #732)
- **(feat)** Store and serve schematic assets in Elodin DB recordings. (#679, #718, #727)
- **(feat)** Add preset and AI-generated skyboxes. (#647, #692)
- **(feat)** Add NED and ECEF orientation support. (#680)
- **(feat)** Add planetary-scale world-mesh terrain rendering. (#681)
- **(feat)** Add `elodin-db compact` for archival. (#732)
- **(feat)** Add RTSP video ingest with `rtsp-streamer`. (#715)
- **(feat)** Add editor telemetry mode. (#737)
- **(feat)** Add geo-position and orientation gauges. (#739)
- **(feat)** Add covariance-driven ellipsoid visualization. (#744)
- **(feat)** Add per-segment colors to `line_3d` trails. (#706)
- **(feat)** Add GPU thruster effects, scene lighting, and viewport bloom. (#684, #689, #745)
- **(feat)** Add Apollo lander and Falcon 9 examples. (#684, #745)
- **(feat:aleph)** Deploy the Elodin CLI, simulations, and DB assets on Aleph. (#709)
- **(fix)** Prevent UI input from leaking into viewport controls. (#637)
- **(fix)** Restore graph creation and labels for saved databases. (#675)
- **(fix)** Fix vector arrows and `line_3d` at planetary scale. (#696, #710, #741)
- **(fix)** Fix relative geo rotation in the editor. (#726)
- **(fix)** Fix DB-backed skybox and asset mirroring. (#700, #718, #734)
- **(fix)** Fix manual editor-to-DB connections. (#723)
- **(fix)** Report formula execution errors only once. (#685)
- **(fix)** Fix timer-wheel freezes and live telemetry jitter. (#742)
- **(fix)** Fix editor startup on Ubuntu 22.04 and NVIDIA Quadro. (#697)
- **(perf)** Improve real-time simulation and editor playback under load. (#711, #740)
- **(chore)** Upgrade to Bevy 0.19. (#743)
- **(chore)** Replace `bbq2` with vendored `bbqueue`. (#610)
- **(chore)** Add Windows cross-build support and Linux/WSL guidance. (#667, #683, #717)
- **(test)** Add release QA plans for the editor, DB, and examples. (#733, #743)

## v0.17

### v0.17.3
- **(feat)** Add sensor camera recording export to `elodin-db export`. (#648)
- **(feat)** Simplify the sensor camera API and allow fetching past frames. (#649)
- **(fix)** Preserve component creation order in `elodin-db export`. (#645)
- **(chore)** Update to Bevy 0.18 and Big Space. (#651)
- **(chore)** Replace the vendored `muxide` fork with upstream `muxide` 0.2.5. (#655)

### v0.17.2
- **(feat)** Add `elodin-db export --join --mono-ns --csv-fast-floats`. (#630)
- **(feat)** Add frustum overlays and intersection support for sensor cameras. (#626)
- **(feat)** Add `object_3d` EQL scalar-vector scale expressions. (#629)
- **(feat)** Add read component data at a specific timestamp in StepContext. (#633)
- **(feat)** Enable Bevy debug feature when tracing. (#631)
- **(fix)** Preserve frustum sources in inactive tabs. (#622)
- **(fix)** Fix leaking entities on schematic clear. (#618)
- **(fix)** Normalize file and column names on `elodin-db export`. (#634)
- **(fix)** Add backoff to tegrastats bridge. (#613)
- **(fix)** Fix manual docs deployment from GitHub Actions. (#619)
- **(chore)** Add `embedded_lfs_asset!` to replace the `embedded_asset!` macro. (#614)
- **(refactor)** Centralize dynamic array broadcasting in `nox`. (#635)
- **(doc)** Add explainer videos. (#641)

### v0.17.1
- **(feat)** So Long, IREE. Hello, Cranelift-MLIR! (#600)
- **(feat)** Add `elodin-db query` subcommand. (#551)
- **(feat)** Support NED and ECEF coordinate frames for positions (orientations still all ENU). (#352)
- **(feat)** Add Aleph onboard sensors and optional GPS. (#582)
- **(feat)** Add Explicit EQL Cast Support, e.g., "vehicle.x.cast(f32)". (#602)
- **(feat)** Add Voyager 1 & 2 interplanetary trajectory example. (#579)
- **(fix)** Add Hamann-Chen line compression into plot and 3D line. (#604)
- **(fix)** Fix deploy.sh usage as nix run .#deploy downstream for Aleph.  (#606)
- **(fix)** Overhauled render layer allocation to fix exhaust issue. (#603)
- **(fix)** Fix bool in database schema. (#598)
- **(perf)** Sink telemetry tables in a single pass. (#583)
- **(perf)** Add batching table packets example. (#581)
- **(perf)** Change tegrastats from 200Hz to 1Hz. (#611)
- **(chore)** Add git hash suffix to Elodin Python version. (#612)
- **(refactor)** Remove `flake-utils` from nix config. (#607)
- **(refactor)** Modularize STM firmware configuration.
- **(refactor)** Make KDL documents a Bevy `Asset`. (#573)
- **(refactor)** Clarify simulation and telemetry rate API. (#572)
- **(doc)** Add Bevy cursor skill focused on performance tips. (#595)

## v0.16

### v0.16.2
- **(feat)** Enable GPU for JAX backends. (#564)
- **(feat)** Add IREE diagnostics. (#563)
- **(feat)** Add Logstream to `elodin-db` and an example. (#561)
- **(feat)** Reduce redundant frame buffer copies in the sensor camera display pipeline. (#556)
- **(feat)** Add sensor cameras and Tracy IREE. (#554)
- **(feat)** Include the git hash with the version shown on the CLI. (#553)
- **(feat)** Add a new Nix shell: `nix develop .#run`. (#552)
- **(feat)** UI: Add timeline inspector and Jump-to-Latest button. (#546)
- **(fix)** UI: Prevent `line_3d` from drawing ahead of `CurrentTimestamp`. (#545)
- **(chore)** Bump `nixpkgs` on Aleph to 25.11. (#566)
- **(chore)** Add probe-based performance instrumentation for sensor camera. (#560)
- **(test)** Add IREE test fixtures for Mac. (#559)
- **(doc)** Add README to ellipsoid example. (#544)

### v0.16.1
- **(feat)** Upgrade 3D axes widget to cube with UI affordances like reset-view button. (#456)
- **(feat)** Add real-time, performant editor playback. (#480)
- **(feat)** Add `elodin editor --kdl <file.kdl>` CLI option. (#478)
- **(feat)** Add `elodin-db --replay`. (#471)
- **(feat)** Add `elodin-db --follow`. (#489)
- **(feat)** Display replay speed. (#486)
- **(feat)** Hold `Alt/Option` to reveal zoom-in button. (#492)
- **(feat)** Animate joints on GLB files via EQL. (#461)
- **(feat)** Add `Timestamp_NS` to `db.hpp`. (#494)
- **(feat)** Improve OBS video stream and latency. (#482)
- **(fix)** Fix RC Jet flicker. (#487)
- **(fix)** Set editor default playback speed to `1x`. (#485)
- **(fix)** Make `elodin-db merge time-align` use milliseconds. (#470)

### v0.16.0
- **(feat)** Add elodin-db subcommands: `info`, `merge`, `prune`, `time-align`, `truncate`, `drop`. (#410, #437)
- **(feat)** Add `@elodin.map_seq` to preserve `cond()` behavior. (#444)
- **(feat)** Right-click on tab title shows context menu to open inspector or rename. (#440)
- **(feat)** Add `pre_step` & `ctx.truncate` to Elodin Sim. (#400)
- **(feat)** Add `StepContext.write_component()` custom timestamp. (#407)
- **(feat)** Add Component Name to Time Travel Warning. (#404)
- **(feat)** Kill recipes via the StepContext. (#413)
- **(feat)** Inspector/Hierarchy sidebars per window. (#385)
- **(feat)** Add default Data Overview Panel. (#373)
- **(feat)** Add Color Schemes UI Palette. (#372)
- **(feat)** Add Bitcraze Crazyflie Example. (#388)
- **(feat)** Add Lockstep SITL Example with Betaflight. (#375)
- **(feat)** Add Rocket Barrowman Example. (#274)
- **(feat)** Push Betaflight SITL to native 4khz. (#381)
- **(feat:aleph)** Bump jetpack-nixos dependency. (#372)
- **(fix)** Fix UDP receive reconnect. (#355)
- **(fix:aleph)** Fix b2b DT for peripheral support.
- **(fix:aleph)** Clean up aleph eth and systemd-boot.
- **(fix:aleph)** Update aleph template.
- **(chore)** Update Bevy to 0.17. (#399)
- **(chore)** Update bevy_egui to 0.36.0. (#398)
- **(chore)** Update Deepstreamer version to 7.1. (#389)
- **(doc)** Document Command Palette. (#380)
- **(doc)** Document Color Schemes. (#372)

## v0.15

### v0.15.5
- **(feat)** Hold button to multi step. (#361)
- **(feat)** Allow absolute positioning of arrow labels. (#362)
- **(feat)** Reset cameras (command palette). (#349)
- **(feat)** Emissivity support. (#349)
- **(feat)** Make arrow thickness configurable as a numeric value. (#341)
- **(fix)** Persist graph locks. (#349)
- **(fix)** Prevent unwanted drags on tab titles. (#349)
- **(chore)** Update bevy_egui to 0.35.1. (#360)
- **(doc)** Add OrbStack Qt build disk note. (#356)
- **(doc)** Add pre-release section to release.md documentation. (#359)
- **(doc)** Add Schematic KDL documentation. (#349)

### v0.15.4
- **(feat)** Persist multi-window properties: physical screen, position, dimension. (#302)
- **(feat)** Support SITL Python module. (#323)
- **(feat)** Add MSP Displayport OSD service, RC jet simulation example, and schematic 3D transform support. (#330)
- **(feat)** Add text labels, scaling, and use meshes for vector arrows. (#317)
- **(feat)** Add cargo aliases for `elodin` and `elodin-db`. (#303)
- **(feat:aleph)** Add option for alternate kernel configuration.
- **(feat:aleph)** Add i2c-tools to aleph-dev.
- **(feat:aleph)** Allow unique db save location.
- **(fix:aleph)** Fix default elodin-db boot service.
- **(fix)** Ctrl+C interrupts simulation properly. (#316, #329)
- **(fix)** The axes widget no longer spins indefinitely. (#315)
- **(fix)** Remove Bevy's "file_watcher" feature. (#311)
- **(fix)** Fix flicker associated with `bevy_editor_cam`. (#310)
- **(chore)** Remove Basilisk. (#326)

### v0.15.3
- **(feat)** Add "Clear Schematic" to command palette. (#276)
- **(feat)** Add "Create Window" to command palette. (#293)
- **(feat)** Add multiple window support from KDL. (#275)
- **(feat)** Implement `wait_for_write` functionality. (#277)
- **(feat)** Provide packet ID on no vtable error. (#287)
- **(feat)** Allow conditional systems. (#269)
- **(fix)** Avoid divide by zero on plot. (#270)
- **(fix)** Resize monitor boxes. (#286)
- **(fix)** Axes widget matches world. (#282)
- **(chore)** Switch some bevy dependencies to upstream sources. (#280)

### v0.15.2
- **(feat)** Add native DB snapshot support. (#233)
- **(feat)** ELODIN_KDL_DIR can specify schematics directory. (#244)
- **(feat)** Add `normalize` and `body_frame` to vector_arrow. (#217) (#223)
- **(feat)** Add compass mesh. (#253)
- **(feat)** Add object3d plane. (#226)
- **(feat)** Refactor EQL formulas. (#248) (#242)
- **(feat)** Make firmware log more about its state. (#215)
- **(doc)** Improve first-time developer experience. (#257)
- **(fix)** Remove component ID from inspector header. (#224)
- **(fix)** Keep viewport KDL flags consistent across schematic save and load. (#212)
- **(fix)** Validate command-palette time range input and guard runtime selection. (#252)
- **(fix)** Don't snake_case component names in editor. (#236)
- **(chore)** Consolidate examples at root. (#249)
- **(chore)** Move Aleph to repo root. (#237)
- **(chore)** Migrate Continuous Integration (CI) to AWS. (#254)
- **(chore)** Update to Rust 1.90.0 (#194)
- **(chore)** Remove 'elodin create' command. (#213)

### v0.15.1
- **(feat)** UI: Display tick count and add "Goto tick…" command. (#196)
- **(feat)** Restore vector arrow schematic support. (#210)
- **(feat)** Add 3D ellipsoid mesh and color transparency support. (#201)
- **(feat)** UI: Add custom graph line colors in KDL. (#193)
- **(feat)** Add new EQL formula `norm()`.
- **(doc)** Extend `nox-ecs` [README example][nox-ecs] with symbolic graph evaluation.
- **(doc)** Add READMEs for EQL plus HOWTO and  [`nox`][nox], [`nox-ecs`][nox-ecs], and [`nox-ecs-macros`][nox-ecs-macros]. 
- **(fix)** Do not panic on invalid KDL instead show a helpful error message. (#202)
- **(fix)** Ensure LFS file is not an LFS file pointer. (#206)
- **(fix)** Fix DB connection thread leak. (#198)
- **(fix)** UI: restore graph inspector on title click to fix regression. (#199)
- **(fix)** Fix the component monitor serialization. (#189)
- **(fix)** Fix stackoverflow when evaluating larger `noxpr` expression graphs. (#129)
- **(chore)** Update Nix development environment. (#182)

[nox]: https://github.com/elodin-sys/elodin/tree/main/libs/nox
[nox-ecs]: https://github.com/elodin-sys/elodin/tree/main/libs/nox-ecs
[nox-ecs-macros]: https://github.com/elodin-sys/elodin/tree/main/libs/nox-ecs-macros

### v0.15.0
- **(feat)** UI: Lock graphs to same x-axis zoom
- **(feat)** UI: Editable panel titles
- **(feat)** UI: Sort components alphabetically by name
- **(feat)** Add DeepStream binary to Aleph
- **(feat)** Add Rust example: Rocket Trim Client Control
- **(feat)** Allow custom save location for DB
- **(feat)** Add component discovery Python command
- **(doc)** Add READMEs for `nox/noxpr`, `nox_frames`, `nox_array`
- **(fix)** Add auto-tick advancement to JaxSim.
- **(breaking)** Handle UI and object visualization using new schematics format. See [migration guide](/reference/migration/to-0-15).
- **(fix)** Stop endlessly creating entities for packet handling.
- **(breaking)** The entity concept was removed from the DB, breaking previous saves.
- **(breaking)** Replace `set_component_name` with `set_component_metadata` in C++ API to support setting element names.
- **(breaking)** `exec.history()` now expects a component name, or a list of component names. If multiple component names are provided, they will be joined on the "time" column.
- **(fix)** Fix bug where component values for tick 0 (initial component values before simulating) and tick 1 would have the same timestamps.

## v0.14

### v0.14.2
- **(feat)** Add a new plot type called SQL plot that allows you to graph arbitrary sql expressions
- **(feat)** Add fft and fftfreq functions to elodin-db's sql dialect.
  These functions allow you to perform an fft over some time series data for example:
  ```sql
  select fftfreq(time), fft(gyro[0]) from gyro_vehicle
  ```

### v0.14.1
- **(feat)** Add new two plot types: point and bar. You can change the plot type by selecting the graph, and modifying the plot type in the inspector panel.
- **(fix)** Fix problem with Ctrl-Tab shortcut moving too fast
- **(feat)** Add right click menu to plots that sets the plot's visible time range as the editor's time range
- **(feat)** Add command palette action that sets the time range of the editor
- **(feat)** Allow user's to rename the graph's title in the inspector
- **(feat)** Add vtable builder to elodin-db's C++ API. You can find an example of its usage in libs/db/cpp/example.cpp
- **(feat)** Add ability to manually specify y axis bounds on a plot
- **(feat)** Add `UdpVTableStream` message type and `udp_vtable_stream(id, addr)` Lua function to construct it. This allows for static configuration of arbitrary VTable streams over UDP, which is useful for syncing data across instances of `elodin-db`.

### v0.14.0
- **(breaking)** Switch vtables to use a new bytecode based format. This changes makes vtables simpler and more flexible. This change also effects the Lua format. You can now formulate a vtable with the `vtable_msg` function:

  ```lua
  vtable =  vtable_msg(1, {
      field(0, 12, schema("f32", {3}, pair(1, "accel"))), # field
      field(12, 12, schema("f32", {3}, pair(1, "gyro"))),
  })

  ```
- **(feat)** Add VTableStream to elodin-db. VTableStream lets you specify a vtable for the database to populate, and have data streamed directly into it. You can also specify aggregator operations like `mean`. For example to setup a stream that calculates the mean of every 10 values:

  ```lua
  client:vtable_stream({field(0, 4, mean(10, schema("f32", {}, pair(1, "temp"))))})
  ```
- Add CSV as an archive data format. From `elodin-db lua`: `client:save_archive("path/to/dir", "csv")`.
- Don't add "Globals" entity + "Tick" component on `elodin-db` initialization. This entity and component are only required for simulation purposes, not HITL.

## v0.13

### v0.13.3
- **(fix)** Fix a bug where the db/editor's time window would be smaller than the actual data's time window.

### v0.13.2
- **(fix)** Fix a bug where the dump schema and dump metadata responses didn't include the request id.

### v0.13.1
- **(fix)** Fix a bug where the db wouldn't stream data to the editor correctly when there's a vtable that's registered but not used.

### v0.13.0
- **(breaking)** Remove `exec.write_to_dir(path)`. This is made obsolete by the new `SaveArchive` method in elodin-db.
- **(fix)** Fix an issue where the component inspector would show incorrect data for some multi-dimensional components.

## v0.12

### v0.12.3
- **(feat)** Add "presets" to the editor. Presets allow you to save your current editor layout (graphs, viewports, etc), and load them later
- **(feat)** add `SaveArchive` method to db that allows saving arrow ipc or parquet archives
  `SaveArchive` will dump the current contents of the database to the file system at the specified path. By default this uses arrow-ipc as the file format, but it can be switched to use parquet
- **(feat)** add C++ code generation to elodin-db

### v0.12.2
- **(breaking)** Make the elodin-db HTTP server optional. If an explicit `--http-addr` argument is not provided, the HTTP server will not be started.
- Add UDP unicast support to elodin-db. Configure using the `UdpUnicast` message.
- Add ability to mirror elodin-db over UDP unicast. Simply configure one db instance to stream data to another db instance's listen address.

### v0.12.1
- **(feat)** Add HTTP API to elodin-db.

### v0.12.0
- **(breaking)** Add a request_id field to `PacketHeader` and shorten `PacketId` to `[u8; 3]`. In order to support better request-reply semantics, a u8 request_id was added to `PacketHeader`.
- **(breaking)** The primitive types in the lua api have been lowercased so `F64` is now `f64` and so on.
- **(breaking)** When using `send_msg` and `send_msgs` you no longer have to call `:msg()` on every msg. See the updated `examples/db-config.lua` for the new API
- **(feat:db)** Add support for recording data at timestamps to elodin-db
elodin-db now no longer operates on the concept of "ticks". Instead each new value is recorded as a pair of timestamp and value. This essentially makes elodin-db into a timer series database. It also fixes the problem where elodin-db would record a new entry, even when the value is unchanged.
- **(feat)** Add support for SQL queries in elodin-db. These can be accessed from the CLI using the `:sql` command or through the editor using the new SQL pane. We used datafusion-sql to implement SQL support. You can find their docs here (https://datafusion.apache.org/user-guide/sql/index.html) for the syntax.
- **(feat)** Add startup screen to editor that allows connecting to elodin-db or simulations, and running sims from files
- **(feat:editor)** The component monitor UI has been redesigned to be easier to read
- **(feat)** Add touch screen support to plots
- **(fix)** Fix plotting x axis tick marks placed in the wrong position

## v0.11

### v0.11.3
- **(fix)** Fix bug where it wasn't possible to set entity or component metadata from Lua config. The following should now work:
  ```lua
  SetComponentMetadata({ component_id = time_id, name = "time", metadata = { priority = "100" } }):msg()
  ```
- **(fix)** Fix an issue where a panic could be caused when a stellarator executor was dropped from a thread local. Now the executor is manually dropped when `stellarator::run` finished.

### v0.11.2
- **(breaking)** Replace message-specific `elodin-db` Lua methods with generic `send_msg()` and `send_msgs()`.
- **(breaking)** Reduce `impeller` packet header size from 16 bytes to 8 bytes. The `len` field is now a `u32` instead of a `u64`. The `req_id` field has also been removed.
- Add a `--config` argument to `elodin-db run` to provide a custom Lua config file that can pre-configure the database with necessary vtables and metadata.

### v0.11.1
- **(fix)** Fix bug where live reload would fail with an "Address already in use" error.
- **(fix)** Fix bug where duplicate panels would be created on live reload.

### v0.11.0
- **(breaking)** Add required `component_name` and `entity_id` arguments to `Exec.history` function.
- Change playback speed in the editor using the "Set Playback Speed" command in the command palette.
- Display plot data as soon as it is available rather than waiting for the simulation playback.

## v0.10

### v0.10.1
- Add EGM2008 gravity model to the Python API.

### v0.10.0
- **(breaking)** Add "optimize" as an optional argument to `World.run` (defaults to `False`). This will enable additional optimization passes on the simulation code, which results in faster simulation run times at the cost of slower simulation startup times. This is useful for rapidly iterating on simulation code.
- **(breaking)** Replace "output_time_step" with "default_playback_speed" in `World.run`. This argument sets the default playback speed of the simulation in the editor. A value of 1.0 means that the simulation will run in real-time. A value of 0.5 means that the simulation will run at half speed, and so on.
- Expose more default arguments via type hints.

## v0.9

### v0.9.0
- **(breaking)** Remove deprecated `time_step` argument from `World.run`. Use `sim_time_step` instead.

## v0.8

### v0.8.0
- **(breaking)** Remove deprecated `from_linear`, `from_angular`, and `zero` static methods from spatial types. Use the constructor instead with optional arguments.

## v0.7

### v0.7.4
- **(fix)** Fix bug where `editor run` would fail if the simulation file was in the current directory because it would attempt to get the parent directory without canonicalizing the path.
- **(fix)** Fix `elodin login` in WSL. Previously, it would fail when attempting to open the browser. Now, it will print the URL to the console and you can copy and paste it into your browser.

### v0.7.2
- Use logical scan codes for the editor's key bindings. This means that keyboard shortcuts will respect your keyboard layout. For example, if you remap your Caps Lock key to Ctrl, the editor will treat Caps Lock as Ctrl as well.

### v0.7.1
- On Windows, use Ctrl instead of Super for launching the command palette (Ctrl + P).

### v0.7.0
- **(breaking)** Replace `--watch` option with `elodin run`.
As part of adding process supervision to Elodin, we refactored how watching a simulation works. Now instead of running `python3 sim.py run --watch`, you run `elodin run sim.py`.
- Add locking axis when panning and zooming plots.
  Now you can just move the x or y axis when panning or zooming a plot. Hold down Ctrl to only move along the x axis, and hold down Shift to only move along the y axis.
- Add ability to run processes alongside simulations.
  You can now add sidecar processes that are started alongside the main simulation. This is super useful for testing out flight software alongside your simulation.
  ```python
  world.recipe(el.s10.Recipe.Process(name = "test", cmd = "yes", args = [], cwd = None, env = {}, restart_policy = el.s10.RestartPolicy.Never, no_watch = False)) # to run an arbitrary process

  world.recipe(el.s10.Recipe.Cargo(name = "test", path = "./test-crate", args = [], cwd = None, env = {}, restart_policy = el.s10.RestartPolicy.Never, package = None, bin = None)) # to build and run a crate
  ```

## v0.6

### v0.6.2
- **(fix)** Various WASM editor bug fixes.

## v0.5

### v0.5.0
- **(fix)** Fix inconsistent axes colors in the editor. Now, +X is red, +Y is green, and +Z is blue across both the navigation widget and the grid lines.
- Respect `.gitignore` when uploading simulation artifacts for monte carlo runs. Also, ignore hidden files and directories.

## v0.4

### v0.4.1
- Add local cache for remote GLB assets to improve model load times and reduce network usage.
- Add more built-in templates for creating new simulations (`ball` and `drone`).

### v0.4.0
- **(fix)** Fix cutoff titlebar in editor on browser and windows.
- **(fix)** Fix bug in the drone example's rate controller where the derivative term wasn't filtered correctly (https://github.com/elodin-sys/elodin/issues/18). It effectively caused the integral gain to amplified and the derivative gain to be suppressed.
- **(breaking)** Replace `el.Time` and `el.advance_time` with `el.SimulationTick` and `el.SimulationTimeStep`.
  - The simulation tick is automatically advanced by a built-in system.
  - The simulation time step is set to the same value as the "sim_time_step" provided in `World.run`.
- Add a built-in `SystemGlobals` archetype that is automatically spawned for every simulation.
  - This archetype is only associated with a single managed entity and contains global variables that can be accessed by any system.
  - Currently, it contains `el.SimulationTick` and `el.SimulationTimeStep` which are automatically set to the current tick and simulation time step respectively.
- Add icon for the editor on windows.
- Add support for panning and zooming plots in the editor.
- Enable vsync on Windows and Linux.
- Don't throttle FPS when cursor is not moving on Windows and Linux.

## v0.3

### v0.3.30
- **(fix)** Fix issue where `edge_fold` would not filter out edges where the "right" entity doesn't match the "right" query.

### v0.3.29
- Support adding `el.SpatialMotion` to `el.SpatialTransform`.
- Add body-frame quaternion integration to `el.Quaternion` via `integrate_body`.

### v0.3.28
- Various bug fixes.

### v0.3.27
- **(fix)** Set the correct type information for the return value of `el.Quaternion` `__matmul__`. Previously, it would always return a `jax.BatchTracer` even if a spatial type was being multiplied.
- **(fix)** Fix issue where CLI is unable to verify the license key.

### v0.3.26
- Improve simulation startup times.

### v0.3.25
- **(breaking)** Use variable positional arguments for `el.Panel.vsplit`, `el.Panel.hsplit`, `el.Panel.graph`, and `el.GraphEntity` instead of lists. This results in much less verbose panel configuration code. To update your code, either replace the list of arguments with individual arguments separated by commas or unpack the list with `*`.
  ```python
  # before:
  world.spawn(
      el.Panel.hsplit(
          [
              el.Panel.vsplit(
                  [
                      el.Panel.graph(
                          [
                              el.GraphEntity(
                                  sat,
                                  [
                                      el.Component.index(SunRef),
                                  ],
                              )
                          ]
                      ),
                  ]
              ),
          ]
      ),
  )
  world.spawn(
      el.Panel.graph(
          [el.GraphEntity(b, el.Component.index(el.WorldPos)[4:]) for b in balls]
      ),
  )

  # after:
  world.spawn(
      el.Panel.hsplit(
          el.Panel.vsplit(
              el.Panel.graph(el.GraphEntity(sat, el.Component.index(SunRef))),
          ),
      ),
  )
  world.spawn(
      el.Panel.graph(
          *[el.GraphEntity(b, *el.Component.index(el.WorldPos)[4:]) for b in balls]
      ),
  )
  ```
- **(fix)**: Fix editor crash on Windows due to:
  > Requested alpha mode PostMultiplied is not in the list of supported alpha modes: [Opaque]
- `GraphEntity` constructor now accepts component classes directly instead of `el.Component.index(ComponentClass)`. However, `el.Component.index` is still needed for slicing and indexing into individual elements of a component.
  ```python
  # before:
  el.GraphEntity(sat, el.Component.index(SunRef))

  # after:
  el.GraphEntity(sat, SunRef)
  ```
- Add better default names for viewports and graphs. E.g. Track: "\<entity
name\>" for viewports and "\<entity name\>: \<component name\>" for graphs.
- Add basic support for 3D plots/traces in the editor.
  - Trace an entity's position by spawning in `elodin.Line3d` assets:
    ```python
    # The entity id is required as the first positional argument.
    world.spawn(el.Line3d(rocket))

    # You can specify the color and width of the line.
    w.spawn(el.Line3d(rocket, line_width=5.0, color=el.Color(1.0, 0.0, 0.0)))

    # You can enable or disable perspective rendering, which makes the line scale with distance to the camera. This is enabled by default.
    w.spawn(el.Line3d(rocket, perspective=False))
    ```

### v0.3.24
- Decouple simulation and playback running. You can now pause and rewind the editor without pausing the simulation. You can also change the playback speed by using `output_time_step` on `WorldBuilder.run`. We are deprecating the `time_step` parameter and replacing it with `sim_time_step`. This is to disambiguate it with `run_time_step`, which allows you to control the amount of time elodin waits between ticks of the simulation. Setting `run_time_step` to `0.0` effectively lets you simulate maximum speed.
- Add `max_ticks` parameter to `WorldBuilder.run`. The simulation will run until the specified number of ticks is reached.
- Add body frame visualization option.
  To try it out, either open the command palette and type `Toggle Body Axes` or add the following code to your simulation file:
  ```python
    w.spawn(el.BodyAxes(entity, scale=1.0))
  ```
- Add the ability to create graphs and viewports entirely from the command palette. Try spawning a new graph by typing `Create Graph`, to see the new workflow.
- **(fix)** If there were pytest failures in a  Monte Carlo sample, the sample would still be reported as a pass. This is now fixed.
- **(fix)** Fix line pixelation in long-running plots.
- Add `SpatialTransform()` constructor that replaces `SpatialTransform.zero()`, `SpatialTransform.from_linear(linear)`, and `SpatialTransform.from_angular(quaternion)` by making use of optional arguments. The old methods are still available but deprecated.
  ```python
  # before
  world_pos = el.SpatialTransform.from_linear(jnp.array([0.0, 0.0, 1.0])) + el.SpatialTransform.from_angular(euler_to_quat(jnp.array([0.0, 70.0, 0.0])))

  # after
  world_pos = el.SpatialTransform(linear=jnp.array([0.0, 0.0, 1.0]), angular=euler_to_quat(jnp.array([0.0, 70.0, 0.0])))

  # before
  world_pos = el.SpatialTransform.zero()

  # after
  world_pos = el.SpatialTransform()
  ```
- Add `SpatialForce()` constructor that replaces `SpatialForce.zero()`, `SpatialForce.from_linear(linear)`, and `SpatialForce.from_torque(torque)` by making use of optional arguments. The old methods are still available but deprecated.
  ```python
  # before
  force = el.SpatialForce.from_linear(jnp.array([0.0, 0.0, 1.0])) + el.SpatialForce.from_torque(jnp.array([0.0, 70.0, 0.0]))

  # after
  force = el.SpatialForce(linear=jnp.array([0.0, 0.0, 1.0]), torque=jnp.array([0.0, 70.0, 0.0]))

  # before
  force = el.SpatialForce.zero()

  # after
  force = el.SpatialForce()
  ```
- Deprecate `SpatialTransform.from_axis_angle(axis, angle)` in favor of `SpatialTransform(angular=Quaternion.from_axis_angle(axis, angle))`.
- Deprecate `SpatialMotion.from_linear(linear)` and `SpatialMotion.from_angular(angular)` in favor of `SpatialMotion(linear=linear, angular=angular)`.
- Add filtered search for entities and components.
- Always include zero as a tick in the y-axis of plots.
- Replace "Welcome" panel with a new UI for creating viewports and graphs.
- Add "Save Replay" command to command palette (Cmd + P).
- Show progress bar when executing `exec.run(ticks)` unless explicitly disabled with `exec.run(ticks, show_progress=False)`.
- Add a create command for templates to the Elodin CLI
- Allowing naming of viewports and graphs from code.
  ```python
  el.Panel.graph(
    [ el.GraphEntity(drone, [ el.Component.index(mekf.AttEstError) ]) ],
    name="Attitude Estimation Error",
  )
  ```

### v0.3.23
- **(breaking)** Render the Z-axis as up in the editor (instead of the Y-axis). This is a purely visual change and does not affect simulation results, but it's recommended to update simulations to match the new visual orientation. Typically, this requires swapping the Y and Z axes when operating on spatial positions, velocities, and forces.
- **(fix)** When a simulation file was changed, the associated pycache files would also be updated, causing the simulation to be re-built multiple times in some cases. This is now fixed.
- Add Status Bar to the editor (currently shows FPS/TPS and basic version of the connection status).
- `elodin editor <path/to/sim>` now watches the parent directory of the simulation file for changes in addition to the file itself. This is useful for multi-file projects. This is also the case when using the `--watch` flag directly. E.g. `python <path/to/sim> run --watch`.
- Export simulation data to a directory using `exec.write_to_dir(path)`.

### v0.3.22
- **(fix)** Fix errors when using `vmap` with `scan`, and non-scalar values
    - When the arguments to a scan operation were non-scalar values (i.e their rank was above 0), scan would error in various ways when combined with vmap. The core issue is that some of our logic accidentally assumed an empty shape array, and when that array was non-empty, dimensions would be inserted into the wrong place.

### v0.3.21
- **(fix)** Fix missing 1/2 factor in angular velocity integration and `Quaternion::from_axis_angle` .
    - In `nox`, the constant `Field::two` returned a `1` constant. This constant was only used in the implementation of `Add` between `SpatialMotion` and `SpatialTransform` and in `Quaternion::from_axis_angle`. Unfortunately, this caused angular velocity integration to return incorrect results. This bug caused the applied angular velocity to be multiplied by a factor of 2.
    - The most significant impact of this bug is on the stability of any attitude control system. This bug has led to an increase in small oscillations, potentially affecting the performance of PID controllers tuned to work with previous versions of Elodin. PID controllers tuned to work with earlier versions of Elodin will likely need to be re-tuned
    - We regret not catching this bug earlier. To prevent a bug like this happening ever again, we have taken the following steps:
        1. We created a set of unit tests for the 6 DOF implementation that compare Elodin's results with Simulink. They have confirmed that our implementation now matched Simulink's [6DOF Quaternion block](https://www.mathworks.com/help/aeroblks/6dofquaternion.html).
        2. We will expand our set of unit tests to have 100% coverage of our math modules. We will test each module against Simulink and other trusted implementations.
        3. We will publish documentation on our testing methodology and reports for each module.
- **(fix)** Fix incorrect angular acceleration due to mismatched coordinate frames.
    - Spatial force and motion are defined in the world frame. The inertia tensor, however, is defined in the body frame. To correctly calculate angular acceleration, torque and inertia tensor must be in the same frame. To fix this, we now transform torque from the world frame to the body frame before calculating angular acceleration. Then, we transform the angular acceleration back to the world frame.
- **(breaking)** Split `el.Pbr` into `el.Mesh`, `el.Material`, `el.Shape`, and `el.Glb`.
  - Use the `el.shape` and `el.glb` helpers instead
    ```python
    # before:
    w.spawn(el.Body(pbr = w.insert_asset( el.Pbr(el.Mesh.sphere(0.2), el.Material.color(0.0, 10.0, 10.0)))))
    w.spawn(el.Body(w.insert_asset(el.Pbr.from_url("https://assets.elodin.systems/assets/earth.glb"))))
    # after
    w.spawn([
      el.Body(),
      w.shape(el.Mesh.sphere(0.2), el.Material.color(0.0, 10.0, 10.0))
    ])
    w.spawn([
      el.Body(),
      w.glb("https://assets.elodin.systems/assets/earth.glb")
    ])
    ```
- **(breaking)** Remove `SpatialInertia.from_mass()`.
  - Use the `SpatialInertia()` constructor instead, which now accepts inertia tensor as an optional keyword argument.
    ```python
    # before:
    inertia=el.SpatialInertia.from_mass(1.0 / G),
    # after:
    inertia=el.SpatialInertia(1.0 / G),
    ```
- If a `Component` base class provides `ComponentType` information via `__metadata__`, then it can be omitted from the `Component(...)` annotation as it can be inferred from the base class instead.
  - `Quaternion`, `Handle`, `Edge`, and all spatial classes (`SpatialTransform`, `SpatialForce`, `SpatialMotion`, `SpatialInertia`) have been updated to provide `ComponentType` information directly. So, components that annotate these classes can now be defined more simply:
    ```python
    # before:
    ControlForce = Annotated[
      el.SpatialForce, el.Component("control_force", el.ComponentType.SpatialMotionF64)
    ]
    # after:
    ControlForce = Annotated[
      el.SpatialForce, el.Component("control_force")
    ]
    ```
- Add visualization of the current tick in the graph views of the editor.
- Add `TotalEdge`, an edge type that connects every entity to every other entity.
- Fix issue where stepping backwards or forwards in the editor would sometimes not work.
- Add Command Palette to the editor

### v0.3.20

- **(breaking)** Replace entity builder pattern with a more flexible `spawn` API.
  - To migrate to the new API, replace `name()` with the keyword argument:
    ```python
    # before:
    w.spawn(el.Body()).name("entity_name")
    # after:
    w.spawn(el.Body(), name="entity_name")
    ```
  - If the entity has multiple archetypes, just provide a list of archetypes as the first positional argument instead of using `insert()`:
    ```python
    # before:
    w.spawn(el.Body()).name("entity_name").insert(OtherArchetype())
    # after:
    w.spawn([el.Body(), OtherArchetype()], name="entity_name")
    ```
  - Also, `spawn` now returns `EntityId` directly instead of `Entity`. So, there's no need to call `id()` to reference the entity in an edge component or viewport.
    ```python
    a = w.spawn(...)
    b = w.spawn(...)
    # before:
    w.spawn(Rel(el.Edge(a.id(), b.id())))
    # after:
    w.spawn(Rel(el.Edge(a, b)))
    ```
- Add multi-file support for Monte Carlo runs.
- Add ability to use ranges in viewports for replay.

### v0.3.19

- **(breaking)** Allow querying different components from the left and right entities via the new `edge_fold` API.
  - To migrate to the new API, move the graph query's input components to a separate query parameter:
    ```python
    # before:
    @el.system
    def gravity(
        graph: el.GraphQuery[GravityEdge, el.WorldPos, el.Inertia],
    )

    # after:
    @el.system
    def gravity(
        graph: el.GraphQuery[GravityEdge],
        query: el.Query[el.WorldPos, el.Inertia],
    )
    ```
    And then reference it in `edge_fold`:
    ```python
    # before:
    return graph.edge_fold(el.Force, ...

    # after:
    return graph.edge_fold(query, query, el.Force, ...
    ```
  - To query different components from the left and right entities, use multiple queries:
    ```python
    @el.system
    def rw_effector(
        rw_force: el.GraphQuery[RWEdge],
        force_query: el.Query[el.Force],
        rw_query: el.Query[RWForce]
    ) -> el.Query[el.Force]:
        return rw_force.edge_fold(force_query, rw_query, el.Force, ...
    ```
- Make graph colors deterministic.
- Drop milliseconds from the x-axis in graphs.
- Prevent grid from changing origin.
- Add ranges to graphs to allow zooming + panning.
- Add support for spawning graphs and splits from code.
- Switch to GPU based plotting.
- Add configurable line width for graphs.

### v0.3.18

- **(breaking)** Make RK4 the default integrator (can still override to use semi-implicit euler).
- Add element names to graphs.
- Add component priorities.
- Components in inspector are displayed in descending order of priority.
  - Priority can be set via metadata. E.g.: `metadata={"element_names": "q0,q1,q2,q3,x,y,z", "priority": 5}`.
  - Default priority, if unset, is 10.
  - Components with priority of < 0 are hidden from the inspector.
- Increase y-axis margin in graphs to prevent axis labels from getting cut off.
- Use scientific notation for large values.
- Prevent graph cursor modal from being cut off.
- Add `interia_diag()` helper to el.SpatialInertia.
- Fix graph data interpolation issues.

### v0.3.17

- Reduce memory usage of plots.
- Add rocket example with thrust curve interpolation.
- Clear graphs on sim update.
- Have a stable ordering of components in inspector.
- Make decimal point stable in component inspector.
- Add a built-in Time component + system.
- Remember window size on restart.
- Add configurable labels for component elements.
