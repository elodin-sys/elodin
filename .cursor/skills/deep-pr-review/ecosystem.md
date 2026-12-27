# Where a change in Elodin ends up

Use this in phase 1. The full list of features is in the
[feature catalog](../qa-test-plan/feature-catalog.md).

## Blast radius

QA cases: `EX-*` are in the [examples plan](../qa-test-plan/examples/test-plan.md), `DB-*`
in the [database plan](../qa-test-plan/elodin-db/test-plan.md) and `EDITOR-*` in the
[editor plan](../qa-test-plan/elodin-editor/test-plan.md).

| Changed path | Ships into | Exercise at least | QA cases |
|---|---|---|---|
| `libs/impeller/` (core, `wkt`) | Everything: editor, browser editor, DB, SDK, flight software, C++ and Rust clients, Paracosm | Live sim with editor, follower, late connect, browser editor, C++ client | DB-140, DB-142, EX-020, EDITOR-101 |
| `libs/impeller/bevy/` | Editor, browser editor, sensor-camera render server | High-rate live stream, late connect, recorded playback with seeks | EDITOR-101, EDITOR-102, EDITOR-111 |
| `libs/impeller/kdl/`, `libs/nox-py/python/elodin/ui/` | Editor, DB (asset ingest), SDK, Paracosm viewer | Load, save and reload a schematic; an old recording's schematic | EDITOR-120, DB-141 |
| `libs/stellarator/` | DB, SDK, editor, s10, all flight software | Long run (over 70 s), idle CPU, follower, macOS **and** Linux | DB-140, DB-142, EX-017 |
| `libs/db/` | `elodin-db`, embedded DB in every simulation, `elodin` CLI, Aleph, Paracosm | Ingest, live stream, backfill, SQL, follower, export, an existing recording | DB-100 to DB-154 |
| `libs/db/eql/` | DB, editor graphs, cameras and 3D objects | Graphs, `query_plot`, viewport and object expressions | DB-121, EDITOR-111 |
| `libs/nox-py/src/` | Python SDK: every simulation, Monte Carlo, SITL | Free-running, real-time and lockstep simulation, with an external client attached | EX-001 to EX-008, EX-015 to EX-017 |
| `libs/nox/`, `libs/cranelift-mlir/` | Simulation results and speed; DB, editor and flight software also use `nox` types | Checkpoint replay with hash, LAPACK examples, jax-cpu comparison | EX-006, EX-007, EX-008, EX-012 |
| `libs/elodin-editor/src/ui/plot*/` | Every graph and trail, native and browser | betaflight-sitl at 8 kHz, a long recording, late connect | EDITOR-111, EDITOR-113 |
| `libs/elodin-editor/` (other) | Native editor, browser editor, render server | The example using that feature, then `three-body` as a control | EDITOR-110 to EDITOR-120 |
| `headless.rs`, `sensor_camera.rs` | Sensor cameras in simulations, video export | Two cameras, a loaded machine, H.264 and raw formats | EX-019, DB-103, DB-131, EDITOR-115 |
| `libs/s10/` | `elodin run`, `elodin editor`, Monte Carlo | Start, stop, Ctrl-C, sidecar exit, failing sim | EX-016, EX-017, EX-020 |
| `libs/monte-carlo/` | Campaigns | Several workers on a busy machine | EX-015, EX-016 |
| `apps/elodin-web/`, wasm `cfg` branches | Browser editor, Paracosm viewer | Browser recipe in the playbook | none yet |
| `apps/elodin/src/cli/` | The `elodin` command, Paracosm uploads and tests | Each changed command, `--help`, exit codes | EX-014, DB-120 |
| `fsw/`, `aleph/` | Flight computers | Build only; needs hardware | manual |
| `nix/`, `flake.*`, `justfile` | Dev shell, CI, Paracosm images | Fresh worktree build, `nix develop .#run` | SDK-001 |

To list what depends on a crate:

```bash
cargo tree --workspace --invert <crate> --depth 2
```

Domain skills worth loading: [bevy](../bevy/SKILL.md) and
[elodin-editor-dev](../elodin-editor-dev/SKILL.md) for the editor,
[elodin-db](../elodin-db/SKILL.md), [nox-py-dev](../nox-py-dev/SKILL.md),
[elodin-cranelift](../elodin-cranelift/SKILL.md),
[elodin-monte-carlo](../elodin-monte-carlo/SKILL.md),
[elodin-aleph](../elodin-aleph/SKILL.md) and [rust](../rust/SKILL.md).

## How Elodin is used

The same code runs in all of these. A change tested in one can break another.

| Mode | How to get there | What is different |
|---|---|---|
| Editor starts the sim | `elodin editor sim.py` | Shares the machine with the sim; sim waits for the schematic |
| Attach live | `elodin run sim.py`, then `elodin editor 127.0.0.1:2240` | No startup gate |
| Late connect | Attach after a minute of running | Backfills history while live data keeps arriving |
| Recording | `elodin editor <db>`; `--replay` reveals it over time | Seeks, long history, no live tip |
| Behind the live tip | Attach live, scrub back or pick `LAST_*` | Live samples land outside the visible window |
| Follower | `elodin-db run <addr> <path> --follows <source>` | Backfill, a second writer, indexed message logs |
| Browser | `just web <asset-url>` | WebSocket, one thread, bounded cache, request latency |
| Lockstep SITL | `examples/betaflight-sitl`, `examples/rc-jet` | External process inside every tick; microseconds matter |
| Faster than real time | `examples/falcon9`, `examples/rocket` | Floods the editor and DB |
| Monte Carlo | `elodin monte-carlo run` | Many processes; memory, disk and cache misses multiply |
| Headless cameras | `examples/sensor-camera` | Separate low-priority GPU process |
| Outside clients | C, C++, Rust, Python, gRPC | Register tables while a sim is running; some never read responses |
| On vehicle | Aleph, `--assets`, follower on a laptop | aarch64 Linux, slow links, long uptime |

## Contracts

Breaking one of these hurts people who did not change their code. The repo does not keep
backward compatibility by default, so a break can be intended. The report must still name
it and check for a CHANGELOG `(breaking)` entry.

- **Wire format**: packet IDs, postcard layouts and VTables in `libs/impeller/wkt`. An old
  client, follower or flight binary against the new DB, and the reverse.
- **gRPC**: `libs/db/proto` (`buf breaking` runs in CI).
- **On disk**: `db_state`, component directories, log headers, `msgs/`, `assets/`. Open a
  recording made by base with head.
- **Ports**: DB, assets and WebSocket on +1, gRPC on +2.
- **CLI**: commands, flags, exit codes, and output that scripts parse.
- **Environment variables**: names and defaults.
- **Python API**: signatures, defaults, component names, and how often samples are recorded.
- **Schematics**: KDL nodes, `elodin.ui` builders, EQL functions.
- **Simulation results**: outputs should be bit-identical unless the PR says otherwise.
- **Flake outputs**: `elodin-cli`, `elodin-db`, `elodin-web`, `elodin-py` and the rest.

## What CI already covers

PR builds run on Linux x86, plus ARM for Aleph images. Skip these unless you doubt them.

| Covered | How far it goes |
|---|---|
| Simulation results | `regress.sh`: CSV baselines on Cranelift and jax-cpu |
| Simulation speed | `regress.sh`: fails at 30% lower real-time factor. 100 ticks, so noisy for fast examples; skipped when the base wheel is not cached |
| 8 kHz lockstep | `betaflight_perf.sh`: fails at 10% more work per cycle. Headless only |
| Sensor camera | Tracy span limits of 5 ms and 10 ms. A missing span is skipped, and `sensor_camera_poll_wait` no longer exists in the code |
| Correctness | clippy, workspace, DB and SDK tests, example tests |

**Not gated. This is where to spend the time:**

- Native editor FPS and frame time
- Graphs and trails under high rates, late connect, seeks
- The browser editor at run time (CI only type-checks it)
- Memory growth, GPU memory
- Database throughput and latency: `perf-elodin-db` prints numbers and never fails
- Follower and export speed
- Startup time on a repeat launch
- Monte Carlo scaling
- macOS and Windows

## Platforms

| Platform | Ships as | What differs |
|---|---|---|
| macOS arm64 | CLI, wheel | `polling` reactor instead of io_uring, VideoToolbox, no Tracy |
| Linux x86_64 | CLI, `.deb`, wheel | io_uring, OpenH264 |
| Linux aarch64 | Aleph images | io_uring, flight software |
| Windows | Editor MSI; sims run in WSL | No `elodin run`; WSL2 has very large read-ahead. Checked only after merge to main |
| Browser | `elodin-web` | WebCodecs, WebGPU or WebGL, no threads |
| RHEL 8 | `libelodin_model` | glibc 2.28 |

State which of these you ran on. A `cfg(target_os)`, `cfg(target_arch)` or
`stellarator` change needs a named plan for the ones you did not.

## Paracosm (Elodin Cloud)

[elodin-sys/paracosm](https://github.com/elodin-sys/paracosm) is private and usually
checked out at `../paracosm`. It pins **one** Elodin commit for the flake outputs
`elodin-cli`, `elodin-db` and `elodin-web` and for the crates `impeller` and
`impeller-wkt`. Nothing breaks there until the pin moves, so the report should say what the
next bump will hit.

| Elodin surface | How Paracosm uses it | Watch for |
|---|---|---|
| `impeller`, `impeller-wkt` | `viewer-runtime`, `viewer-service`, `upload-worker` | API, packet ID or postcard changes; `FollowStreamV2` |
| Editor requests | `viewer-service` allows only listed packet types and limits, and denies SQL and writes | **A new request type sent by the editor is refused until the allowlist is updated** |
| `elodin-db run --follows --no-grpc` | One private follower per viewer session, 8 sessions per worker | Follow protocol, open and backfill time, memory |
| `elodin-web` | Embedded viewer | `elodin-web-db` meta tag, `elodin-ready`, WebSocket paths, bundle size, startup time |
| Asset HTTP server | Re-implemented by its asset service | `/assets/__index__`, range requests |
| On-disk layout | Validated at upload and stored for good | Any layout change, and reading old recordings |
| `elodin-db export --format parquet --include-private` | Upload worker | Output columns, speed (15 min limit) |
| `elodin upload`, `login`, `projects` | Every upload and end-to-end test | Flags, output, MP4 conversion time |

When a change touches the first two rows, check that Paracosm still compiles. This works on
a copy, so its checkout and lockfile stay untouched:

```bash
mkdir -p "$R/paracosm" && git -C ../paracosm archive HEAD | tar -x -C "$R/paracosm"
cd "$R/paracosm"
sed -i.bak -e "s#^impeller = .*#impeller = { path = \"$R/head/libs/impeller\" }#" \
  -e "s#^impeller-wkt = .*#impeller-wkt = { path = \"$R/head/libs/impeller/wkt\" }#" Cargo.toml
cargo check -p viewer-runtime -p viewer-service -p upload-worker
```

The output must say `Checking impeller ... ($R/head/libs/impeller)`. A Cargo `[patch]` does not
work here: it is skipped with only a warning when the versions differ.

On an error, repeat with `$R/base`: Paracosm's pin can be older than the
merge-base, so an error on both sides is not the PR's. The allowlist is in
`crates/viewer-service/src/policy.rs`. Full end-to-end tests need its local cluster and are
out of scope; recommend them when a row above changed behavior.
