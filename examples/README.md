# Examples

These examples show how to use Elodin — physics, vehicles, editor objects, and
integrations. An example can appear in more than one section.

Run from the repository root, inside `nix develop` (after `just install`):

```sh
elodin editor examples/<name>/main.py   # 3D editor
elodin run examples/<name>/main.py      # headless
```

Some folders have their own `README.md` with extra setup (SITL binaries, terrain
atlases, Monte Carlo campaigns). A few are headless checks, not editor scenes:
`frames`, `linalg`, `stablehlo`, `cube-sat-pysim`. `ball-cpp` and `many-agents-cpp` also build
C++ programs. [rc-jet-unreal](./rc-jet-unreal) adds a standalone native flight
host and an Unreal Engine project for Linux and macOS. See its README for build commands.

---

## Table of Contents

- [Start here](#start-here)
- [By domain](#by-domain)
  - [Drones & aircraft](#drones--aircraft)
  - [Rockets & launch vehicles](#rockets--launch-vehicles)
  - [Spacecraft & landers](#spacecraft--landers)
  - [Orbital & n-body dynamics](#orbital--n-body-dynamics)
  - [Physics fundamentals](#physics-fundamentals)
  - [Coordinate frames & geodesy](#coordinate-frames--geodesy)
  - [Software-in-the-loop](#software-in-the-loop)
  - [Editor scenes & visualization](#editor-scenes--visualization)
  - [Telemetry & external clients](#telemetry--external-clients)
  - [Compiler & numerics](#compiler--numerics)
  - [Performance & scaling](#performance--scaling)
- [By Elodin object](#by-elodin-object)
  - [World, Body, six_dof](#world-body-six_dof)
  - [Component / Archetype](#component--archetype)
  - [GraphQuery / Edge](#graphquery--edge)
  - [StepContext](#stepcontext)
  - [Pre-commit hooks](#pre-commit-hooks)
  - [s10 recipes](#s10-recipes)
  - [Monte Carlo](#monte-carlo)
  - [Coordinate frames](#coordinate-frames)
  - [Gravity models](#gravity-models)
  - [Execution modes & entry points](#execution-modes--entry-points)
  - [KDL: viewport](#kdl-viewport)
  - [KDL: object_3d / glb](#kdl-object_3d--glb)
  - [KDL: graph](#kdl-graph)
  - [KDL: line_3d](#kdl-line_3d)
  - [KDL: vector_arrow](#kdl-vector_arrow)
  - [KDL: thruster](#kdl-thruster)
  - [KDL: world_mesh](#kdl-world_mesh)
  - [KDL: ellipsoid](#kdl-ellipsoid)
  - [sensor_camera / video_stream](#sensor_camera--video_stream)
  - [Gauges / monitors](#gauges--monitors)
  - [Video / logs](#video--logs)
  - [Truth-replay ghosts](#truth-replay-ghosts)
  - [Cranelift / compiler internals](#cranelift--compiler-internals)

---

## Start here

| Example | Description |
| --- | --- |
| [ball](./ball) | Gravity, wind, bounce — the smallest full `six_dof` sim |
| [rotating-cube](./rotating-cube) | One spinning `Body` plus editor gauges |

---

## By domain

### Drones & aircraft

| Example | Description |
| --- | --- |
| [drone](./drone) | Quadcopter / quadplane, motor mixing, cascaded PID, MEKF |
| [drone-policy](./drone-policy) | PPO throw-recovery policy trained via `World.to_jax` and deployed in-graph on Cranelift |
| [rc-jet](./rc-jet) | BDX turbine jet over Mojave with stock ArduPlane SITL, RGB and thermal cameras |
| [rc-jet-unreal](./rc-jet-unreal) | Fly the exported BDX with the same ArduPlane and pilot in Unreal |
| [betaflight-sitl](./betaflight-sitl) | Real Betaflight PID loop in lockstep over UDP |
| [crazyflie-edu](./crazyflie-edu) | Crazyflie labs — same C controller in SITL and HITL |
| [db-client](./db-client) | Synthetic Crazyflie written with the standalone `elodin.db` client |
| [ellipsoid](./ellipsoid) | Drone GLB flying inside an ellipsoid (frustum coverage) |

### Rockets & launch vehicles

| Example | Description |
| --- | --- |
| [rocket](./rocket) | 6DOF model rocket: thrust curve, aero tables, PID fins |
| [rocket-barrowman](./rocket-barrowman) | Barrowman stability + Streamlit design UI |
| [falcon9](./falcon9) | Falcon 9 RTLS in ECEF, Rust FSW, truth ghost, Monte Carlo |

### Spacecraft & landers

| Example | Description |
| --- | --- |
| [apollo-lander](./apollo-lander) | Apollo 11 powered descent (P63/P64/P66), LGC-style SITL |
| [cube-sat](./cube-sat) | CubeSat ADCS: CSS, mag, gyro, MEKF, LQR, reaction wheels, EGM08 |
| [cube-sat-pysim](./cube-sat-pysim) | Lighter CubeSat via `World.to_jax` + Matplotlib |
| [voyager](./voyager) | Voyager 1/2 under planetary gravity vs SPICE truth |

### Orbital & n-body dynamics

| Example | Description |
| --- | --- |
| [three-body](./three-body) | Periodic three-body orbit via `GraphQuery` gravity edges |
| [n-body](./n-body) | Solar-system all-pairs gravity + CSV truth overlay |
| [voyager](./voyager) | Probes + planets; SPICE truth vs integrated trajectories |

### Physics fundamentals

| Example | Description |
| --- | --- |
| [ball](./ball) | Gravity, drag, wind, bounce — canonical single-entity physics |
| [rotating-cube](./rotating-cube) | One `Body` spinning at constant angular velocity |
| [dzhanibekov-effect](./dzhanibekov-effect) | Tennis-racket theorem: a body rotating about its intermediate axis flips periodically |

### Coordinate frames & geodesy

| Example | Description |
| --- | --- |
| [frames](./frames) | Headless invariance checks: ENU vs NED, ECI vs GCRF |
| [geo-frames](./geo-frames) | ECEF / NED / ENU markers, trails, and axis arrows at Earth scale |
| [f32-quant-repro](./f32-quant-repro) | ECEF vs local ENU trails at Earth radius (display-side f32 cast) |

### Software-in-the-loop

An external flight-software process driven over UDP, alongside the sim.

| Example | Description |
| --- | --- |
| [betaflight-sitl](./betaflight-sitl) | Betaflight binary, lockstep at flight-controller rate |
| [crazyflie-edu](./crazyflie-edu) | C control code in SITL, then the same code on hardware (HITL) |
| [apollo-lander](./apollo-lander) | Rust LGC flying the descent, scored by a Monte Carlo campaign |
| [falcon9](./falcon9) | Rust FSW flying the full RTLS mission |
| [rc-jet](./rc-jet) | Rust pilot and stock ArduPlane in a 300 Hz JSON loop |
| [monte-carlo](./monte-carlo) | Minimal plant ↔ controller campaign with per-run scoring |
| [many-agents](./many-agents) | 24 controller processes in lockstep at 1 kHz through `pre_commit` hooks |

### Editor scenes & visualization

| Example | Description |
| --- | --- |
| [terrain](./terrain) | Planar `world_mesh` (Brienz atlas) |
| [sensor-camera](./sensor-camera) | Bouncing balls carrying onboard RGB / thermal cameras |
| [ellipsoid](./ellipsoid) | Frustum ∩ ellipsoid coverage and far-plane projection |
| [covariance-ellipsoids](./covariance-ellipsoids) | Cholesky factor vs direct `P` covariance |
| [display-kernels](./display-kernels) | Python schematic + `@ui.kernel` ellipsoid / graph |

### Telemetry & external clients

| Example | Description |
| --- | --- |
| [video-stream](./video-stream) | GStreamer H.264 into Elodin DB + editor overlay |
| [video-sources](./video-sources) | One video panel fed by a sim camera, a live stream, or an imported MP4 |
| [read-video](./read-video) | `read_video_at` on an imported MP4 and a sensor-camera message |
| [logstream](./logstream) | C++ log client → editor log panel |
| [db-client](./db-client) | Standalone `elodin.db`: embedded server, writers, live replay |

### Compiler & numerics

| Example | Description |
| --- | --- |
| [linalg](./linalg) | LAPACK-backed `jnp.linalg` through Cranelift |
| [stablehlo](./stablehlo) | StableHLO / CHLO op coverage through the JIT |
| [ball-cpp](./ball-cpp) | The ball compiled ahead of time into a shared library and stepped from C++ |

### Performance & scaling

| Example | Description |
| --- | --- |
| [many-agents](./many-agents) | 24 agents at 1 kHz, each with its own controller process, watched by an overhead sensor camera: `workers=`, prepared batches, `pre_commit` and native hooks, history reads, run receipts, deterministic witnesses and hook replay |
| [many-agents-cpp](./many-agents-cpp) | many-agents as one C++ program with C++ flight software, proven identical to the Elodin run by its deterministic witness |

---

## By Elodin object

### World, Body, six_dof

`el.World`, `el.Body` (`WorldPos` / `WorldVel` / `Inertia` / `Force`), and
`el.six_dof(...)`.

| Example | Description |
| --- | --- |
| [ball](./ball) | Smallest complete `six_dof` pipeline |
| [drone](./drone) | Thrust / drag effectors inside `six_dof`, motor mixing |
| [rocket](./rocket) | RK4 6DOF with aero + thrust effectors |
| [falcon9](./falcon9) | ECEF 6DOF booster, SemiImplicit integrator |
| [apollo-lander](./apollo-lander) | Lunar-gravity 6DOF + throttle / RCS effectors |
| [rotating-cube](./rotating-cube) | One `Body` with constant angular velocity |
| [dzhanibekov-effect](./dzhanibekov-effect) | Demo of the tennis-racket theorem on a rigid body, Dormand-Prince 5(4) 6DOF with its step error |

### Component / Archetype

Custom `el.Component` + `@el.dataclass` archetypes beyond `el.Body`.

| Example | Description |
| --- | --- |
| [rocket](./rocket) | Thrust curve, fin deflection, aero coefficients |
| [cube-sat](./cube-sat) | Sensors, MEKF state, reaction-wheel archetypes |
| [drone](./drone) | Motor PWM/RPM, gyro / accel / mag sensors, MEKF estimate |
| [falcon9](./falcon9) | Propellant, TVC, grid fins, FSW phase |
| [apollo-lander](./apollo-lander) | Throttle, RCS, landed flags, derived nav |

### GraphQuery / Edge

`el.Edge`, `el.GraphQuery`, `edge_fold`, optional `el.RevEdge`.

| Example | Description |
| --- | --- |
| [three-body](./three-body) | Bidirectional gravity edges, `edge_fold` |
| [n-body](./n-body) | All-pairs solar-system gravity |
| [voyager](./voyager) | Gravity graph + SPICE-driven planet forces |
| [cube-sat](./cube-sat) | CSS sensors and reaction wheels attached by edges |

### StepContext

`pre_step` / `post_step` with `el.StepContext` (read/write components, lockstep).

| Example | Description |
| --- | --- |
| [betaflight-sitl](./betaflight-sitl) | Sensor out / motor in at flight-controller rate |
| [apollo-lander](./apollo-lander) | UDP bridge to the LGC-style controller |
| [falcon9](./falcon9) | Closed-loop SITL boundary with Rust FSW |
| [monte-carlo](./monte-carlo) | Plant ↔ controller over UDP, campaign ports |
| [voyager](./voyager) | SPICE kernel updates each tick |
| [n-body](./n-body) | Truth-index advance in `post_step` |

### Pre-commit hooks

`pre_commit` hooks with `el.WorldStepContext` and `el.NativeStepHook` (prepared rows, written before the commit).

| Example | Description |
| --- | --- |
| [rc-jet](./rc-jet) | One native hook for ArduPlane and the Rust pilot in Elodin and the exported game |
| [many-agents](./many-agents) | Native exchange hook, camera history reads, deferred writes, witness channels and replay |

### s10 recipes

`el.s10.PyRecipe` — spawn an external process next to the sim.

| Example | Description |
| --- | --- |
| [apollo-lander](./apollo-lander) | Rust LGC controller (`process` / `cargo`) |
| [falcon9](./falcon9) | Rust FSW controller |
| [betaflight-sitl](./betaflight-sitl) | Betaflight SITL binary |
| [video-stream](./video-stream) | GStreamer + OBS / RTSP receivers |
| [logstream](./logstream) | C++ `log-client` into the DB |
| [monte-carlo](./monte-carlo) | `world.recipe(...)` + campaign worker ports |
| [many-agents](./many-agents) | One supervised compiled controller process per agent |

### Monte Carlo

`el.monte_carlo.params_spec`, `params`, `result`, `port`, campaign TOML.

| Example | Description |
| --- | --- |
| [monte-carlo](./monte-carlo) | Canonical native campaign (hooks, scoring, shared constants) |
| [apollo-lander](./apollo-lander) | Descent-parameter campaign vs Apollo 11 truth |
| [falcon9](./falcon9) | LHS calibration vs recorded CRS flights |

### Coordinate frames

`coordinate frame=…` in KDL, ECEF / ENU / NED poses, geodetic gauges.

| Example | Description |
| --- | --- |
| [frames](./frames) | Physics invariance: ENU vs NED gravity, ECI vs GCRF n-body |
| [geo-frames](./geo-frames) | Same markers drawn in ECEF, NED, and ENU |
| [falcon9](./falcon9) | Full mission in ECEF + geodetic derived components |
| [rotating-cube](./rotating-cube) | ENU origin + NED / ECEF attitude gauges |
| [f32-quant-repro](./f32-quant-repro) | ECEF vs local ENU trails at Earth radius |

### Gravity models

| Example | Description |
| --- | --- |
| [cube-sat](./cube-sat) | `elodin.egm08.EGM08` spherical harmonics |
| [three-body](./three-body) / [n-body](./n-body) / [voyager](./voyager) | Inverse-square via `GraphQuery` |
| [apollo-lander](./apollo-lander) | Constant lunar g with orbital centrifugal relief |
| [ball](./ball) / [drone](./drone) / [rocket](./rocket) | Flat-world `−9.81` effector |

### Execution modes & entry points

Alternatives to the default `World.run(...)` on the Cranelift backend.

| Example | Description |
| --- | --- |
| [cube-sat-pysim](./cube-sat-pysim) | `World.to_jax` — pure JAX step loop + Matplotlib (RL-friendly) |
| [ball-cpp](./ball-cpp) | `JaxSim.export_model` — a native library with a C header and CMake package, stepped by a C++ host |
| [rc-jet-unreal](./rc-jet-unreal) | Export the BDX, compare flight traces in C++ and run the shared simulation in Unreal |
| [many-agents-cpp](./many-agents-cpp) | `World.to_jax(workers=)` and `export_model` — a multi-threaded step in a C++ SITL host that writes Elodin's witness format |
| [db-client](./db-client) | Standalone `elodin.db`: embedded server, `table_writer`, no tick loop |
| [n-body](./n-body) | `ELODIN_BACKEND` switch: `cranelift` / `jax-cpu` / `jax-gpu` |

### KDL: viewport

| Example | Description |
| --- | --- |
| [rotating-cube](./rotating-cube) | Single `look_at` viewport on the cube |
| [falcon9](./falcon9) | Cinematic chase (mission), landing / night-sky in `visual_check.kdl` |
| [rc-jet](./rc-jet) | Chase, FPV, top-down, target intercept |
| [geo-frames](./geo-frames) | ECEF equator + NED local views |
| [ellipsoid](./ellipsoid) | Dual viewports + frustum overlays |

### KDL: object_3d / glb

| Example | Description |
| --- | --- |
| [drone](./drone) / [betaflight-sitl](./betaflight-sitl) | Quad GLB |
| [rc-jet](./rc-jet) | Aircraft GLB |
| [falcon9](./falcon9) | Booster + pad + LZ-1 |
| [apollo-lander](./apollo-lander) | LM + Moon + Earth |
| [cube-sat](./cube-sat) | OreSat mesh |
| [n-body](./n-body) / [voyager](./voyager) | Procedural spheres for bodies |
| [dzhanibekov-effect](./dzhanibekov-effect) | Two procedural cylinders posed from derived body-frame offsets |

### KDL: graph

| Example | Description |
| --- | --- |
| [apollo-lander](./apollo-lander) | Altitude, rates, pitch, throttle vs truth |
| [falcon9](./falcon9) | Speed, Mach, tanks, fins, TVC vs recorded |
| [cube-sat](./cube-sat) | CSS values + attitude estimate |
| [rc-jet](./rc-jet) | α, β, CL/CD, surfaces, spool |
| [rocket](./rocket) | EQL `query_plot` for angle of attack and speed |
| [voyager](./voyager) | Position / velocity error vs SPICE |
| [display-kernels](./display-kernels) | Kernel `det(P)` / `trace(P)` vs plain EQL covariance |

### KDL: line_3d

| Example | Description |
| --- | --- |
| [apollo-lander](./apollo-lander) | Blue sim trail + green truth trail |
| [falcon9](./falcon9) | Booster vs recorded trajectory |
| [n-body](./n-body) / [voyager](./voyager) | Orbital trails |
| [f32-quant-repro](./f32-quant-repro) | ECEF staircase vs smooth ENU |
| [geo-frames](./geo-frames) | Per-frame trails at Earth scale |
| [rc-jet](./rc-jet) | Flight-path ribbon |

### KDL: vector_arrow

| Example | Description |
| --- | --- |
| [rc-jet](./rc-jet) | Body-frame X/Y/Z axes |
| [n-body](./n-body) | Tiny arrows used as body labels |
| [geo-frames](./geo-frames) | NED / ENU / ECEF Y-axis arrows |

### KDL: thruster

| Example | Description |
| --- | --- |
| [apollo-lander](./apollo-lander) | DPS plume + 16 RCS puffs + ground dust |
| [falcon9](./falcon9) | Merlin core, exhaust smoke, 8 RCS darts, pad / LZ smoke |

### KDL: world_mesh

| Example | Description |
| --- | --- |
| [terrain](./terrain) | Brienz planar atlas (`world_mesh "brienz"`) |
| [rc-jet](./rc-jet) | Optional Mojave field terrain atlas |

### KDL: ellipsoid

| Example | Description |
| --- | --- |
| [covariance-ellipsoids](./covariance-ellipsoids) | `error_covariance` vs `error_covariance_cholesky` |
| [display-kernels](./display-kernels) | Kernel-driven `error_covariance_cholesky` ellipsoid |
| [ellipsoid](./ellipsoid) | Frustum ∩ ellipsoid coverage + far-plane projection |

### sensor_camera / video_stream

`world.sensor_camera(...)` in Python, a `video_stream` panel with the camera's name in KDL.

| Example | Description |
| --- | --- |
| [sensor-camera](./sensor-camera) | Onboard camera, FPS / latency knobs |
| [ellipsoid](./ellipsoid) | Frustum creation + `video_stream` next to 3D |
| [rc-jet](./rc-jet) | FPV camera (`create_frustum=False`) |
| [many-agents](./many-agents) | Overhead camera whose frames a `pre_commit` hook reads back by capture time |
| [video-sources](./video-sources) | Same `video_stream` panel for a sensor camera and a real camera's H.264 |
| [read-video](./read-video) | `read_video_at` for an imported MP4 and a sensor-camera message |

### Gauges / monitors

| Example | Description |
| --- | --- |
| [rotating-cube](./rotating-cube) | `geo_position_gauge`, `orientation_gauge`, `component_monitor` |
| [rc-jet](./rc-jet) | `horizon_gauge` ADI on `bdx.world_pos` (rotating ECEF world) |

### Video / logs

| Example | Description |
| --- | --- |
| [video-stream](./video-stream) | H.264 Annex-B into the DB, viewport overlay |
| [video-sources](./video-sources) | `elodin-db import-video` places an MP4 on a recording's timeline |
| [read-video](./read-video) | `read_video_at` returns imported frames as RGBA or Annex-B, and a camera message as stored |
| [logstream](./logstream) | MSG log stream in the editor log panel |

### Truth-replay ghosts

Kinematic entity (often no `el.Body`) driven by recorded / ephemeris data.

| Example | Description |
| --- | --- |
| [apollo-lander](./apollo-lander) | `lander_truth` from reconstructed Apollo 11 descent |
| [falcon9](./falcon9) | `booster_truth` from CRS telemetry |
| [n-body](./n-body) | `truth_*` bodies from CSV ephemerides |
| [voyager](./voyager) | SPICE kernels for planets and real Voyagers |

### Cranelift / compiler internals

| Example | Description |
| --- | --- |
| [stablehlo](./stablehlo) | Every implemented StableHLO/CHLO op through the JIT |
| [linalg](./linalg) | Cholesky, solve, SVD, eigh, … on Cranelift |
| [ball-cpp](./ball-cpp) | Cranelift object emission (AOT) and the JIT behind one C interface |
| [many-agents-cpp](./many-agents-cpp) | An AOT object whose parallel call groups run on the loader's worker pool |
| [f32-quant-repro](./f32-quant-repro) | Display-path f32 cast at ECEF magnitude |
