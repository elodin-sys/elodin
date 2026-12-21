# Falcon 9 Launch-to-Landing SITL (ECEF)

> **Status: built and calibrated (first pass).** The full stack is
> implemented — 1000 Hz ECEF plant, Rust flight software over UDP, truth
> replay, Monte Carlo calibration — and flies the complete CRS-12 RTLS
> mission autonomously to a propulsive touchdown near LZ-1. Achieved-parity
> numbers and the remaining gaps are in
> [Calibration Results](#calibration-results).

A faithful reproduction of a real Falcon 9 return-to-launch-site (RTLS)
mission — liftoff, ascent, MECO, stage separation, flip, boostback burn,
entry burn, aerodynamic descent, and landing burn to a precision touchdown —
flown autonomously by an external flight-software process in closed loop with
an Elodin 6-DOF plant, simulated end-to-end in the WGS84 **ECEF frame**.
Structure and workflow follow
[`examples/apollo-lander`](../apollo-lander/README.md).

The vehicle model is built entirely from public Falcon 9 data. Where a
parameter is not published (and many are not), it is an explicit calibration
parameter — never a made-up constant disguised as fact.

> For the full math and physics foundation — frames and geodesy, the
> rotating-frame equations of motion, every effector and sensor model, the
> guidance laws, and the calibration methodology with derivations and
> references — see [`WHITEPAPER.md`](WHITEPAPER.md).

## Project Goal

Reproduce a recorded Falcon 9 booster flight, not just a plausible one:

1. **Build** a 6-DOF plant from public Falcon 9 characteristics and an
   external flight-software process that flies the full mission closed-loop.
2. **Run** the SITL simulation and collect telemetry in Elodin-DB.
3. **Compare** simulated telemetry against the recorded flight — trajectory
   profiles, event timing, and touchdown state — through an observation model
   (compare like-for-like observables, not raw truth vs. filtered display).
4. **Calibrate** with `elodin monte-carlo`: score every run against the real
   flight, then iteratively narrow the unpublished dynamics and control
   parameters until the simulation reproduces the recorded mission.

## Reference Mission

The calibration target is **CRS-12** (2017-08-14, booster B1039): the
surveyed mission class with complete public stage-1 telemetry from liftoff
through touchdown *and* a known payload mass. **CRS-11** (2017-06-03, B1035)
— same pads, same profile — is vendored as a held-out validation flight: a
calibrated model should reproduce it without retuning. Sources, quality
notes, and selection rationale live in [`data/README.md`](data/README.md).

- **Launch:** Kennedy Space Center LC-39A (28.6084 N, −80.6043 E)
- **Landing:** Landing Zone 1 (28.485738 N, -80.542948 E), ~15 km south

Open these reference videos alongside the simulation:

- [CRS-12 — launch and landing](https://www.youtube.com/watch?v=9LeQepvdrbc)
  ([landing around 08:00](https://www.youtube.com/watch?v=9LeQepvdrbc&t=480s)).
- [CRS-11 — launch and landing](https://www.youtube.com/watch?v=GrP3jHuLQ9o),
  the held-out reference flight.

## Mission Profile (RTLS)

| # | Phase | Primary control |
|---|---|---|
| 1 | Liftoff / vertical ascent | 9 engines + TVC |
| 2 | Pitchover and gravity turn | TVC |
| 3 | Ascent through Max-Q to MECO | TVC (throttle bucket at Max-Q) |
| 4 | MECO + stage separation | Valve sequencing; stage-2 mass departs |
| 5 | Flip to retrograde | Cold-gas RCS |
| 6 | Boostback burn (3 engines) | TVC + RCS roll |
| 7 | Ballistic coast to apogee and descent | RCS attitude hold |
| 8 | Entry burn (3 engines) | TVC + RCS |
| 9 | Aerodynamic descent | Grid fins + RCS |
| 10 | Landing burn (1 engine, hoverslam) | TVC + grid fins |
| 11 | Touchdown at LZ-1 | Ground contact, shutdown + purge |

Recorded CRS-12 event times (webcast-observed, seconds after liftoff):
Max-Q 64, MECO 147, boostback 166–212, apogee 250 (118 km), entry burn
370–384, landing burn 433, touchdown 466.

Every burn requires a relight (TEA-TEB ignition) and ends with a cutoff and
engine purge, so ignition/shutdown sequencing is exercised four times per
flight.

## Closed-Loop SITL Boundary

The flight software sees only simulated sensor interfaces, commands only
simulated actuators and valves, and is never bypassed by the plant. The
external flight-software process owns:

- 6-DOF state estimation (IMU + GPS + radar altimeter fusion)
- Mission phase management and burn sequencing
- Guidance: ascent profile, boostback targeting, entry-burn timing, landing
  guidance to LZ-1
- TVC, throttle, grid-fin, and RCS command generation
- Propulsion valve sequencing, ignition/cutoff logic, post-cutoff purge
- Tank pressure monitoring

The plant owns physics and devices: rigid-body dynamics, gravity, atmosphere
and aerodynamics, engine thrust and propellant depletion, actuator and valve
dynamics, sensor models, and ground contact.

## Vehicle Model (public characteristics)

The model targets the **2017-era vehicle actually flown**: CRS-12 was the
maiden full Block 4, CRS-11 a Full Thrust "Block 3" — engine thrust and
propellant load sit *below* the Block 5 figures most spec sheets quote.
Values marked *est.* are public estimates or explicit calibration parameters
(priors in `spec.toml`); the rest are published figures.

### Stage 1 mass properties

| Parameter | Value |
|---|---:|
| Propellant load (LOX + RP-1) | ~395,000–400,000 kg *est.* (Block 5: 411,000) |
| Dry mass with legs and fins | ~23,000–27,000 kg *est.* |
| Stage 2 + payload departing at separation | ~116,000 kg + Dragon *est.* |
| CG / inertia vs. propellant state | calibration model |

### Main propulsion — 9 × Merlin 1D (sea level)

| Parameter | Value |
|---|---:|
| Thrust per engine, sea level | ~760–780 kN *est.* (Block 5: 845) |
| Vacuum/SL thrust ratio | ~1.08 |
| Specific impulse | ~282 s SL / ~311 s vac |
| Throttle floor | ~57% *est.* |
| Ignition | TEA-TEB (relights limited to 3 engines) |
| Burn usage | 9 ascent / 3 boostback / 3 entry / 1 landing |
| Tank pressurization | heated helium |

Single-engine minimum throttle still exceeds the empty booster's weight —
the landing burn is a hoverslam (no hover authority).

### TVC

| Parameter | Value |
|---|---:|
| Gimbal | per-engine, 2-axis |
| Gimbal range | ~±5 deg *est.* |
| Slew rate / bandwidth | calibration parameter |

### Cold-gas RCS (nitrogen)

| Parameter | Value |
|---|---:|
| Thruster pods | interstage-mounted, used for flip, coast attitude, roll |
| Count / thrust / layout | calibration parameters *est.* |
| Valve open/close response | ~ms-class, calibration parameter |

### Grid fins

| Parameter | Value |
|---|---:|
| Count | 4, titanium |
| Role | pitch/yaw/roll authority during aerodynamic descent |
| Aero model, actuator rate | calibration parameters |

### Feed system and valve sequencing (representative)

Pump-fed engines with helium tank pressurization and nitrogen purge. The
flight software sequences a representative valve set: helium pressurant
infill/vent per tank, main propellant valves, TEA-TEB igniter isolation, and
nitrogen purge. After every engine cutoff the purge is commanded open for a
fixed duration (*est.* 5 s). Tank pressures (pump-fed, low-pressure tanks,
~3–4 bar *est.*) are simulated, monitored by the flight software, and flagged
on excursion.

### Sensors available to the flight software

- **IMU** — primary input for state estimation, realistic rate/noise model
- **GPS** — position/velocity aiding
- **Radar altimeter** — terminal descent altitude
- **Tank / engine-inlet pressures** — simulated feedback

Sensor outputs are produced at realistic sample rates through realistic
interfaces rather than handing the flight software truth state.

## Truth Data and Calibration

The `data/` folder vendors the selected truth sources (see
[`data/README.md`](data/README.md)). Each Monte Carlo run scores the
simulation against the recorded flight:

- **Trajectory RMSE** — altitude and speed vs. the webcast telemetry profile,
  compared through an observation model that reproduces the display's
  filtering and quantization
- **Event timing** — MECO, boostback start/end, entry start/end, landing
  start, touchdown vs. recorded mission times
- **Touchdown state** — position error at LZ-1, vertical/horizontal speed,
  tilt, propellant remaining
- **Physics plausibility** — entry-burn duration and deceleration profile
  consistent with published supersonic-retropropulsion analyses

The calibration loop is apollo-lander's: run a campaign, read the report,
narrow the unpublished-parameter ranges in `spec.toml`, repeat until the
recorded flight is reproduced within thresholds.

## Acceptance Criteria

- One autonomous end-to-end SITL run: liftoff through touchdown at LZ-1 with
  the flight software never reading truth state.
- Simulated trajectory, event times, and touchdown state match the reference
  mission within thresholds set from truth-data uncertainty.
- Ignition, cutoff, and purge sequencing observed on all four burns; tank
  pressures held in band.
- Monte Carlo campaign reports (success rate, dispersion, best-fit run) and
  per-run logs, as in apollo-lander.

## ECEF Design Constraints

- **Rotating ECEF end-to-end (decided).** The world frame *is* WGS84 ECEF,
  rotating with the Earth: the plant integrates with explicit Coriolis and
  centrifugal terms, the landing target and atmosphere are frame-fixed, and
  state velocity is directly the ground-relative speed the webcast displays.
  Earth GLB at the origin, geodetic launch/landing sites, KDL
  `coordinate frame="ECEF"` (see [`examples/geo-frames`](../geo-frames/main.py)).
  Derivation and magnitudes in [`WHITEPAPER.md`](WHITEPAPER.md) §4–5.
  Close-up rendering at ECEF magnitudes is handled by the editor's
  floating-origin system (`big_space`: entities are rebased into grid cells
  and rendered camera-relative), so f64 world coordinates never hit f32
  precision limits in the viewport.
- **Architecture (per apollo-lander):** JAX systems composed into
  `el.six_dof`; `post_step` only ferries telemetry and commands; external
  flight software as a Rust process in `controller/` closed over UDP,
  launched via an `s10` recipe; KDL schematic with trails, phase display, and
  telemetry graphs; Monte Carlo campaign + CI smoke test.

## Open Items

- Aerodynamic model across ascent, retropropulsion, and descent (drag,
  normal force, grid-fin effectiveness)
- RCS layout, thrust, and moment arms (unpublished — calibration)
- Engine transient model (ignition ramp, shutdown, throttle response)
- Flight-computer interface definition (message set, rates, units)
- Launch-day atmosphere (standard atmosphere vs. sounding data)
- Independent second-stage trajectory after separation
- Touchdown envelope thresholds (derive from truth-data uncertainty)
- Booster GLB is included; Cesium provides the launch and landing scenery.

## Cinematic Visuals (pyrotechnique port)

The upper stage detaches visually with a 1 m/s axial push and follows a simple
ballistic drift, retaining its orientation. Gravity and rotating-frame terms
keep the motion continuous; propulsion and drag are not modeled. This is scenery,
not reconstructed second-stage telemetry. Its pose is recorded for replay;
chase and infrared views stay attached to the booster.
At separation the booster CoM reference is rebased to preserve the positions
and velocities of its material points when the attached upper-stage mass is removed.
Grid fins open over two seconds after boostback (a visual timing assumption),
then follow the simulated actuator positions. Deployment is recorded as
`booster.fin_deploy`; the aerodynamic model is unchanged.

The scene renders the pyrotechnique-authored falcon9 effects live from sim
telemetry (design record: `docs/design-thruster-effects-port.md` §10):

- **Merlin cluster plume** — `merlin_core` + `merlin_flame` layers on one
  `thruster` node (bell-exit emitter at −1.2 m), intensity from
  `booster.plume_viz`. Tuned in pyrotechnique against `ascent.jpeg` for a
  near-parallel body-aligned column. Particle births are distributed within
  each frame to avoid a gap at the nozzle at low frame rates.
- **Persistent exhaust trail** — `exhaust_smoke` uses the anchored-trail
  contract (`spawn_origin`/`spawn_axis` on a world-fixed anchor).
- **Pad + landing clouds** — world-fixed `pad_smoke` at LC-39A / LZ-1.
- **RCS darts** — falcon9 `rcs_dart` (8 jets from `booster.rcs_levels`).
- **Environment** — sun + the editor's built-in cinematic Earth
  (`environment { earth }` + Chase `cinematic=#true`: true-scale WGS84 globe,
  camera-driven raymarched atmosphere, stars, night city lights, airglow —
  all embedded in the editor binary). Regular viewports can sit beside Chase
  without seeing Earth visuals. With Cesium, the streamed surface replaces
  the embedded globe; no substitute platform or place-name overlay is added.

Wall-clock pacing is on by default. Monte Carlo sets `ELODIN_MONTE_CARLO_CONTEXT`
and runs flat out. Particle integration follows the editor playhead when
replaying (`Time<EffectSimulation>`).

```sh
elodin editor examples/falcon9/main.py

# Lean kinematic visual checks (no FSW); screenshots under /tmp.
# Delay must be on the editor process; scenarios start at mission t0.
ELODIN_VIZCHECK_SCENARIO=plume-close ELODIN_SCREENSHOT_DELAY=10 \
  elodin editor examples/falcon9/visual_check.py
ELODIN_VIZCHECK_SCENARIO=rcs-flip ELODIN_SCREENSHOT_DELAY=8 \
  elodin editor examples/falcon9/visual_check.py
ELODIN_VIZCHECK_SCENARIO=barge ELODIN_SCREENSHOT_DELAY=10 \
  elodin editor examples/falcon9/visual_check.py
ELODIN_VIZCHECK_SCENARIO=apogee ELODIN_SCREENSHOT_DELAY=10 \
  elodin editor examples/falcon9/visual_check.py
ELODIN_VIZCHECK_SCENARIO=night-sky ELODIN_SCREENSHOT_DELAY=12 \
  elodin editor examples/falcon9/visual_check.py
# Night-phase sweep at the same SoCal slot: twilight is sun-on-limb
# (mid-transition); sunrise is clean day (stars gone). night-sky is max density.
ELODIN_VIZCHECK_SCENARIO=night-sky-twilight ELODIN_SCREENSHOT_DELAY=12 \
  elodin editor examples/falcon9/visual_check.py
ELODIN_VIZCHECK_SCENARIO=night-sky-sunrise ELODIN_SCREENSHOT_DELAY=12 \
  elodin editor examples/falcon9/visual_check.py
```

## Layout

The schematic also declares the geographic JSON files in `assets/overlays/`.
They travel with the recording and display place names, roads and airport surfaces.
Use **Overlays on/off** in the viewport to toggle them; the button's tooltip links
to their sources. These overlays are independent of the terrain provider.

The **Infrared** pane follows the booster beside the color Chase view. It is an
LWIR sensor camera rendered locally, including in WebGL browsers; its particles
need desktop or WebGPU. The Merlin plume and the exhaust, pad and landing smoke
carry apparent-temperature `thermal` profiles: the plume saturates, while the
smoke reads cooler than the plume but warmer than the booster. Auto AGC fits the
rest of the scene. Every sensor value (scene temperatures, detector, AGC) is in
`IR_CAM_EFFECT_PARAMS` in `sim.py`; terrain clutter is off. This is not a
calibrated plume-temperature measurement. The DB stores the camera
configuration; this preview does not add recorded video frames.

```text
examples/falcon9/
  README.md          # this file
  WHITEPAPER.md      # math & physics foundation (frames, dynamics, effectors, guidance)
  main.py            # entry point: params, SITL bridge, result emission
  sim.py             # Elodin plant: components + JAX systems, truth ghost, scoring
  constants.py       # every shared constant (WGS84, vehicle, mission, rates)
  frames.py          # WGS84 geodesy + rotating-frame terms (pure JAX)
  atmosphere.py      # U.S. Standard Atmosphere 1976 (pure JAX)
  propulsion.py      # engine/tank/actuator/mass-stack physics (pure JAX)
  aero.py            # aero tables, plume dominance, grid fins (pure JAX)
  rcs.py             # cold-gas thruster geometry + allocation (pure JAX)
  reference.py       # truth profiles from data/ (stdlib only; sanity_check)
  sensors.py         # IMU/GPS/altimeter/pressure + webcast display model
  controller/        # flight software (Rust): estimator, phases, guidance
  falcon9.kdl        # cinematic ECEF schematic (GLB booster, effects, built-in earth, graphs)
  visual_check.py    # lean kinematic visual checks (plume / rcs / barge / apogee / night-sky)
  visual_check.kdl   # schematic for visual_check.py
  spec.toml          # calibration priors     campaign.toml   # campaign config
  spec.ci.toml       # CI single sample       campaign.ci.toml
  calibrate.py       # rank / narrow / best-json calibration loop tooling
  hooks/             # score, report, ci_score, ci_gate, shared mc_metrics
  test_*.py          # frames, ladder, propulsion, aero, sensors
  data/              # vendored truth data + provenance README
```

## Run

From the repository root inside `nix develop` (`just install` first):

```sh
# Watch the calibrated mission in the editor (ECEF scene, truth ghost, graphs)
elodin editor examples/falcon9/main.py

# Headless single run (prints the scored result)
uv run python examples/falcon9/main.py run

# Fly the CRS-11 holdout with the frozen CRS-12-calibrated vehicle
ELODIN_FALCON9_MISSION=crs11 uv run python examples/falcon9/main.py run

# Monte Carlo calibration campaign (24 LHS samples)
elodin monte-carlo run examples/falcon9/main.py \
  --campaign examples/falcon9/campaign.toml \
  --spec examples/falcon9/spec.toml \
  --out dbs/falcon9-campaign

# Calibration loop tooling
python examples/falcon9/calibrate.py rank dbs/falcon9-campaign
python examples/falcon9/calibrate.py narrow dbs/falcon9-campaign \
  examples/falcon9/spec.toml /tmp/spec-next.toml

# Unit + physics-ladder tests
uv run python -m pytest -q examples/falcon9/

# CI smoke (one truncated deterministic campaign)
scripts/test-falcon9-monte-carlo.sh
```

Set `TERRAIN_MODE` in [`constants.py`](constants.py) to `"legacy"`, `"aerial"`
or `"photo3d"` (the default). The schematic, plant and flight software use
the same mode and matching ground heights.
Run inside `nix develop`:

```sh
elodin editor examples/falcon9/main.py
```

The editor uses prepared assets and cached tiles first, then streams missing
Photo 3D tiles. No terrain option is needed for normal use.

For a recording that can replay without a terrain-provider connection:

```sh
elodin terrain prepare examples/falcon9/main.py
ELODIN_DB_PATH=dbs/f9 elodin run --offline examples/falcon9/main.py
elodin editor --offline dbs/f9
```

- `terrain prepare` downloads the declared region without starting the simulation or flight software.
- `run --offline` records the flight and its prepared assets to a new DB.
- `editor --offline` opens that recording without terrain-provider requests.

[`terrain_coverage.py`](terrain_coverage.py) declares the full nominal corridor
with a 20 km margin and finer detail around launch and landing. Large zoom-outs
can show gaps outside the prepared region. Assets are written to
`examples/falcon9/assets/terrain/Falcon9/` and selected automatically.

Unchanged coverage is reused; changed coverage replaces the package. Record to
a new DB after preparation. Temporary download failures are retried; rerunning
the command reuses cached geometry. Provider detail limits are reported.

The same DB assets are used by native and WASM editors. Ground heights still
follow `TERRAIN_MODE`; preparing scenery does not change the flight model.
See the [terrain guide](../../docs/public/content/reference/terrain.md) for
coverage declarations, versioning and replay.

In the native editor, the streamed modes keep the existing atmosphere and
cinematic lighting. Legacy uses the original globe.
See [Terrain](../../docs/public/content/reference/terrain.md)
for schematic configuration and height queries without the editor.
The vehicle model, reference data, graphs and particle effects are retained.
The landing target is the measured center of the LZ-1 concrete circle.
The previous coordinate identified the old launch-complex slab, about 140 m west
of the pad. The launch location is unchanged. Cesium supplies the real
landing-pad surface; no offshore barge or synthetic landing-pad surface is added.

The launch and landing coordinates and ground heights for each mode are stored
in [`data/sites.json`](data/sites.json), shared by the plant and flight software.
The aerial and Photo 3D heights were sampled from their respective datasets,
in WGS84 ellipsoid meters. The file also records the georeferenced imagery used
to locate the concrete-circle center.
Terminal guidance keeps braking lateral motion until touchdown.

The checked CRS-12 terrain run finishes 4.2 m from the pad center. Contact is
still too fast to meet the existing soft-landing criterion (4.7 m/s vertical).
The calibration results below predate these target and guidance corrections.

Stale `falcon9-fsw` processes hold the campaign UDP ports; `pkill -f
falcon9-fsw` if a campaign refuses to start.

## Calibration Results

Vehicle physics were calibrated over seventeen 24-run LHS rounds (fixed seed,
`calibrate.py` narrow-around-best) against CRS-12. Landing precision then
added ZEM/ZEV terminal guidance, commit-to-vertical, TVC-accurate plume viz,
and 2 m/s leg-impact gates (see `docs/falcon9-final-landing-improvements.md`).
Defaults in `main.py` fly that vehicle. Nominal run vs targets:

| Metric | Target | Achieved (calibrated nominal) |
|---|---:|---:|
| Event: MECO | ±3 s | **+0.2 s** |
| Event: entry-burn ignition | ±3 s | **+2.7 s** |
| Event: landing-burn ignition | ±3 s | **~+1 s** |
| Event: touchdown | ±3 s | **~+1 s** |
| Speed RMSE (display space) | ≤ 15 m/s | ~48 m/s (display-lag ascent still dominates residual) |
| Altitude RMSE (display space) | ≤ 150 m | ~1,410 m |
| Touchdown vertical / lateral / impact | ≤ 2 / ≤ 1.5 / ≤ 2 m/s | **0.57 / 0.22 / 0.61 m/s** (`soft_landing: true`) |
| Touchdown tilt / \|ω\| | ≤ 2° / ≤ 1°/s | **~0.6° / ~0.4°/s** |
| Touchdown position error | ≤ 5 m (bullseye) | **~4.9 m** |
| Descent max \|ω_yz\| / AoA (aero, &lt;30 km) | &lt; 10°/s / &lt; 12° | **~4.2°/s / ~12°** |
| Purge after every cutoff | 4 | **4** |
| Descent q̄ peak (recon ~60 kPa) | 40–120 kPa | **~78 kPa** |

Terminal guidance is ZEM/ZEV with a 150 m waypoint and commit-to-vertical
below ~50 m; 4-pad spring-damper legs settle the booster flat on the deck;
nav uses complementary GPS + radar `h` below 500 m; NED wind/gusts feed
`WindEcef` with FSW aim-point bias. Merlin thruster intensity is the
gimbaled `plume_viz` vector. Focused landing campaigns:
`spec.landing.toml` + `calibrate.py rank` (includes wind variables).
