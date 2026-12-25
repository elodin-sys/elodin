# Betaflight SITL Drone Simulation

This is the reference SITL (Software-In-The-Loop) example: an Elodin physics
simulation driving a real Betaflight flight controller in lockstep, recorded to
a portable Elodin DB. The same integration pattern (`post_step` + `StepContext`)
scales to HITL on the Aleph flight computer, where the on-board `elodin-db`
service produces the same kind of self-contained recording.

## Overview

The simulation provides:
- **6-DOF Physics**: Rigid body dynamics with motor thrust, drag, and gravity
- **Betaflight Integration**: Real Betaflight flight controller running as SITL
- **UDP Communication**: Bidirectional sensor/motor data exchange
- **8kHz Lockstep Loop**: Real-time physics and Betaflight PID updates by default
- **Multi-Rate Sensors**: Requested sensor rates are capped by the simulation rate
- **Opt-in FPV**: `RACE_CAMERA=1` records a 640×360 forward camera independently of guidance
- **Opt-in Truth Hold**: `RACE_GUIDANCE=truth RACE_COURSE=single` holds 4 m before one gate
- **Truth Guidance Cadence**: The truth three-gate course defaults to 100 Hz outer guidance; physics/IMU/Betaflight stay at 8 kHz
- **Opt-in Truth Course**: `RACE_GUIDANCE=truth RACE_COURSE=c1_straight` runs the qualified headless three-gate race profile
- **Opt-in Vision Hold**: `RACE_GUIDANCE=vision RACE_CAMERA=1 RACE_COURSE=single` holds 4 m before one gate from camera, IMU, barometer, and magnetometer

```
┌─────────────────────┐        UDP        ┌─────────────────────┐
│   Elodin Physics    │◄─────────────────►│   Betaflight SITL   │
│                     │                   │                     │
│  • Rigid Body Sim   │   Port 9003: FDM  │  • Flight Control   │
│  • Motor Thrust     │   Port 9004: RC   │  • PID Loops        │
│  • Sensor Output    │   Port 9002: PWM  │  • Attitude Est.    │
│  • 3D Visualization │   Port 9001: RAW  │  • Motor Mixing     │
└─────────────────────┘                   └─────────────────────┘
```

## Truth guidance cadence

```bash
# Three-gate C1: 100 Hz outer guidance by default, 8 kHz physics/IMU/Betaflight.
RACE_GUIDANCE=truth RACE_COURSE=c1_straight RACE_CAMERA=0 \
  elodin run examples/betaflight-sitl/main.py
# Set RACE_GUIDANCE_HZ=8000 for the full-rate comparison, or e.g. 60 / 120.
```

The normal scripted takeoff and truth `single` hold keep full-rate guidance.
Only `RACE_GUIDANCE=truth RACE_COURSE=c1_straight` defaults to 100 Hz.
An explicit `RACE_GUIDANCE_HZ` always overrides that default, including `8000`.
It is truth-only; positive finite rates up to the physics rate are accepted.
Malformed, zero, negative, excessive, or non-truth uses fail before recipes start.

Only outer truth input construction, navigation/mission/PD updates, and resulting
command changes are scheduled. Tick 0 is due; 100 Hz at 8 kHz is exactly every
80 ticks. Other rates use integer ceil deadlines with less than one physics tick
of phase delay and no drift. Missed deadlines sample current state once, never a
stale backlog. RC commands are held between updates and new commands retain the
existing one-physics-tick latch.

Physics, IMU, Betaflight gyro/PID, telemetry, packet timestamps/exchanges, motor
writes, referee crossings, grading and its sample-gap limits stay unchanged.
Invalid raw truth/gyro and hold/uncommitted gate crossings force FAULT handling
at physics rate, including persistent FAULT feedback. The existing potentially
**armed position-hold fault policy** is preserved, not changed into disarm;
invalid samples use the latest healthy physics state for the fault target.
Bridge timeout/motor evidence keeps its existing per-tick handling/grader policy.
Ordinary phases/timeouts and PD/braking react on guidance ticks using actual
simulation timestamps; gains and safety limits are unchanged, but trajectories
and qualification can differ at reduced rates.

Camera polling, recorder observation and shutdown remain independent of guidance.
The opt-in camera keeps its default 30 FPS; this cadence does not simulate camera
latency, inference, noise or dropped observations. A final `[GUIDANCE_RATE]` line
reports scheduled updates, additional off-grid forced FAULT updates, their sum,
callback ticks, duration and effective Hz. Healthy 60 s C1 runs at 100 Hz have
6000 scheduled updates; persistent faults can raise the effective rate.

## Quick Start

### Prerequisites 

(*from repo root*)
1. Nix development environment:
   ```bash
   nix develop
   ```

2. Python virtual environment with Elodin:
   ```bash
   just install
   ```

3. Betaflight submodule (from repo root):
   ```bash
   git submodule update --init --recursive --depth 1
   ```

### Build Betaflight SITL

```bash
cd examples/betaflight-sitl
./build.sh
```

This compiles the Betaflight firmware for SITL mode. The binary will be at:
`betaflight/obj/main/betaflight_SITL.elf`

### First-Time Setup: Configure Arming and ANGLE Mode

**IMPORTANT**: Before running the simulation, configure the ARM switch on AUX1
and ANGLE mode on AUX2, disable GPS, and keep `trust_mag = OFF`. Rerun the
initialization script when upgrading from a pre-G1 EEPROM; the config is saved
to `eeprom.bin` and applies to every guidance mode.

Run the initialization script from the repository root:

```bash
./examples/betaflight-sitl/init_eeprom.py
```

It starts SITL, sends the CLI commands, saves `eeprom.bin`, then restarts SITL
and verifies the persisted settings. To do the same setup manually:

1. **Start SITL** (in terminal 1):
   ```bash
   ./betaflight/obj/main/betaflight_SITL.elf
   ```
   Wait for `bind port 5761 for UART1` to appear.

2. **Connect to CLI** (in terminal 2):
   ```bash
   # Create virtual serial port
   socat -d -d pty,raw,echo=0,link=/tmp/bf tcp:localhost:5761 & sleep 2
   
   # Connect with screen
   screen /tmp/bf
   ```

3. **Configure arming and full-rate PID processing** (in screen session):
   ```
   #
   status
   
   # Configure ARM on AUX1 and ANGLE on AUX2 (both active above 1700)
   aux 0 0 0 1700 2100 0 0
   aux 1 1 1 1700 2100 0 0
   
   # Process every available gyro/PID update
   set gyro_hardware_lpf = NORMAL
   set pid_process_denom = 1
   set rc_smoothing = OFF

   # No truth-derived GPS or magnetic heading aid inside Betaflight
   feature -GPS
   set trust_mag = OFF
   
   save
   ```
   
   This configures ARM/ANGLE, processes every lockstep update, and removes
   truth-derived heading aids. Run the initialization script to verify all
   persisted settings. The actual lockstep rate is set by `simulation_rate`
   (8kHz by default).

4. **Exit screen**: Press `Ctrl+A` then `K` then `Y`

### Run the Simulation

**With 3D Editor (s10 manages Betaflight):**
```bash
elodin editor examples/betaflight-sitl/main.py
```

**Headless with s10:**
```bash
elodin run examples/betaflight-sitl/main.py
```

**Direct Python:**
```bash
python3 examples/betaflight-sitl/main.py run
```

### Manual Piloting

Manual input is opt-in; the no-environment-variable default remains the Package
A scripted takeoff. Start the editor and s10-managed controller with:

```bash
RACE_GUIDANCE=manual elodin editor examples/betaflight-sitl/main.py
```

The controller polls at approximately 100 Hz and supports a gamepad or global X11
keyboard input. Mode 2 is the default. Set `RACE_STICK_MODE=1` for Mode 1.

| Input | Keyboard | Gamepad |
|---|---|---|
| Throttle | W / S (incremental) | Mode 2 left Y; Mode 1 right Y |
| Yaw left / right | Q / E or A / D | Left X |
| Pitch forward / back | Up / Down | Mode 2 right Y; Mode 1 left Y |
| Roll left / right | Left / Right | Right X |
| Arm | Shift+R, only at minimum throttle | A/South, only at minimum throttle |
| Disarm | F | B/East |
| Toggle ANGLE | M | Y/North |

ANGLE mode starts enabled. Throttle never implicitly arms the vehicle. Gamepad
disconnection immediately resets arm, throttle, and axes. If the controller
process exits or its heartbeat stops for 250 ms, the simulation sends centered
axes, minimum throttle, and disarm. A host with neither a reachable X display
nor a gamepad continuously sends that same safe input rather than panicking.
Raw `[roll,pitch,throttle,yaw,armed,angle_mode,heartbeat]` input is recorded as
`drone.manual_control`; the six resulting PWM channels are recorded as
`drone.rc_command`.

The measured semantic signs are: positive roll = right wing down, positive pitch
= nose down/forward, and positive yaw = nose right/clockwise from above. Roll
and pitch map directly above RC center. Right yaw maps below RC center because
the verified SITL yaw RC sign is inverted. `controls.py` is the single tested
semantic-to-RC conversion path.

Run the deterministic physical sign/ANGLE audit headlessly with:

```bash
RACE_GUIDANCE=manual RACE_MANUAL_AUDIT=1 \
  elodin run examples/betaflight-sitl/main.py
```

The simulation-side `AuditGuidance` source injects bounded roll, pitch, yaw,
and throttle commands from `GuidanceUpdate.sim_time`; host load therefore cannot
shift its phase boundaries or shorten its five-simulated-second boot grace. The
external manual controller is not started for this run. Audit commands still
follow the ordinary `SemanticControl` → `semantic_to_rc` → one-tick RC latch →
Betaflight path before `AxisAudit` observes the physical response. A successful
run emits a `[D-AUDIT] ... status=PASS` line and exits nonzero if an axis responds
with the wrong sign, throttle has no motor response, or ANGLE was not requested.

### FPV Camera

`RACE_CAMERA=0` (the default) registers no camera and does not start the render
server. `RACE_CAMERA=1` registers `drone.fpv`: 640×360 RGBA, 30 frames per
simulation second, read with 33 ms of latency. Any other value fails at startup.
The camera is independent of `RACE_GUIDANCE` and `RACE_COURSE`. The frustum is off
by default; turn it on with CREATE in the FPV camera inspector, then SHOW
FRUSTUMS in the viewport inspector. The drone model is drawn at 10× physical
size so it stays easy to see from the chase camera, and it is hidden from the
FPV image so the camera shows the world ahead instead of the model interior.

```bash
RACE_CAMERA=1 elodin run examples/betaflight-sitl/main.py
RACE_CAMERA=1 RACE_GUIDANCE=truth RACE_COURSE=single \
  elodin run examples/betaflight-sitl/main.py
RACE_CAMERA=1 elodin editor examples/betaflight-sitl/main.py
elodin-db export-videos <db> --output /tmp/bf_fpv --fps 30
```

`<db>` is the database path printed at the end of the run. A camera-enabled run
prints one shutdown line:

```text
[FPV] total_frames=... window_frames=... observed_fps=... status=PASS|FAIL reason=...
```

`status=FAIL` exits 1. `GuidanceUpdate.frame_time` is selected image-message T
converted by integer timestamp delta to simulation seconds on `sim_time`:
**nominal image/render time, not verified exact pose/exposure time**.
`GateCandidate.sample_time` carries the same value. A newly selected timestamp
is fresh; held frames keep their time with `frame_fresh=False`. Missing/pre-first
frames have frame/time `None`; copying is unchanged.

Scene-time alignment is approximate; renderer cache phase and backlog can add
variable delay. There is no guaranteed sub-frame bound or fixed offset to apply.
Sparse state's last-change T is not actual image time. See
[RACING_PLAN.md §7.4](RACING_PLAN.md#74-camera) for the timing contract and revisit
criteria; future fusion must not assume exact alignment.

The exported video can be one frame ahead of `total_frames`, because the render
server may write one more frame while it shuts down after the final tick.

### Vision geometry

Package G proves the camera and detection geometry without reading rendered
pixels. The camera frame is OpenCV: +Z forward, +X image-right, +Y image-down.
Body axes stay FLU. Image-right maps to body −Y, image-down to body −Z, and the
optical axis to body +X. Positive `TILT_DEG` pitches that axis up (nose-up).
Positive `sensor_camera` pitch is nose-down, a right-handed turn about body +Y,
so `sensor_rot_offset` registers the tilt as a negative pitch. Inner-opening
corners are ordered top-left, top-right, bottom-right, bottom-left. In the gate
frame those points are `(0, +h, +h)`, `(0, −h, +h)`, `(0, −h, −h)`,
`(0, +h, −h)` with `h = 1.25` m.

`order_corners` labels corners with a midline heuristic. `corner_order_ambiguous`
is a heuristic warning, set when the two best labellings are within 10°. An unset
flag does not guarantee the gate-frame orientation: perspective can still mislabel
corners. Gate position, bearing, range, and the crossing normal are unaffected by
a cyclic relabelling. The in-plane gate orientation is not reliable.
`candidate_from_ordered_corners` is the path for corners that are already TL, TR,
BR, BL; it does not reorder.

Noise-free projection followed by planar PnP recovers bearing within 0.25° and
translation within `1e-6·range + 1e-6` m. A half-pixel quantizer is allowed a
depth error of `Z²/(f·S)` metres (`f = 320`, `S = 2.5`), twice the first-order
single-corner estimate because all four corners quantize together.

```bash
python3 -m pytest examples/betaflight-sitl/tests -q
python3 examples/betaflight-sitl/synthetic_vision.py
```

The fixture command prints the canonical centered, translated, yawed, and ranged
poses as JSON. `synthetic_vision.py` is for tests and offline fixtures.
Production vision code does not import it.

### Gate detector

`gate_detector.py` is the classical orange-gate detector and the only module
that imports OpenCV. It returns `GateCandidate` values from `vision.py`. It is
not wired into live guidance. CI installs OpenCV through the `.#run` Nix shell
(`python3Packages.opencv4`). A local uv environment needs the matching wheel:

```bash
uv pip install opencv-python-headless
```

8-bit HSV hue stays on OpenCV's 0–180 scale. The default threshold is hue 5–25,
saturation at least 120, and value at least 50, for gate RGB `(255, 128, 0)`.

`RACE_RECORD=<directory>` on a camera run writes a replay bundle and does not
change the command sent to Betaflight. The directory must be missing or empty.
Without `RACE_CAMERA=1` the process exits 2. If a frame or bundle write fails,
the run prints `[RACE_RECORD] FAILED` with the directory and the error, then
exits 1. The bundle is incomplete and is not repaired; record the run again.
Result lines are printed before that failure line. The bundle is:

- `meta.json` — rates, intrinsics, mount, tilt, and the public inner size
- `sensors.npz` — 500 Hz means of gyro and specific force, plus barometer and
  magnetometer samples
- `frames/chunk_NNNNN.npz` — fresh RGBA frames and their nominal `frame_time`,
  30 per chunk, compressed on a writer thread during the run
- `truth.npz` — `world_pos` / `world_vel` at the 500 Hz times and at
  `frame_time`, plus the course gates. The sensor loader never opens this file.

```bash
RACE_CAMERA=1 RACE_RECORD=/tmp/race-record \
  elodin run examples/betaflight-sitl/main.py
python3 examples/betaflight-sitl/evaluate_detector.py --synthetic --check
python3 examples/betaflight-sitl/evaluate_detector.py --fixture --check
python3 examples/betaflight-sitl/evaluate_detector.py --bundle /tmp/race-record
```

`--check` requires at least 90% detection and a median bearing error of 2° on
frames from 4–20 m. Bundle mode reads the camera intrinsics, mount, and tilt
from `meta.json`. It scores the nearest fully visible gate against the
detection whose corners match that gate's projected opening, so a smaller gate
seen through a nearer one is not counted as the nearer gate. Frames with no
visible gate are skipped. `first_candidate_is_target` reports how often the largest
detection is that gate; it does not affect `--check`. Processing time is
printed against a 5 ms target and does not fail the command. `bearing_body` is the direction from the body origin;
navigation should use `position_body`.

### Gate navigator

`navigation.py` estimates vehicle motion and the target gate in a local frame
whose origin is the body origin at the end of the pad interval. It reads IMU,
barometer, magnetometer, detector candidates, the on-pad flag, and
`next_gate_index`. It does not see pixels, truth, or the simulation context.
`relative_body()` is the body-FLU gate position and velocity that vision
guidance flies. Shadow and vision runs write `drone.nav_est`, `drone.nav_gate`,
`drone.nav_diag`, `drone.gate_det`, and `drone.gate_rel_est`.

Bearing noise is `0.08°`. Depth noise is `0.012 · (range / 4 m)²` metres,
floored at 1 cm and capped at 8 m. A candidate is associated when its
Mahalanobis distance satisfies `d² < 16.3`. The track confirms with 3 hits in
0.5 s, coasts after 0.25 s without an update, and is LOST after 2.5 s. Ten
rejected frames reset the track only while the predicted gate is fully in
view; closer than 2 m does not count.

```bash
python3 examples/betaflight-sitl/evaluate_navigator.py
python3 examples/betaflight-sitl/evaluate_navigator.py --bundle /tmp/race-record
```

With no bundle the command exits 0. A bundle is scored from sensor data and
detector candidates; truth is used only for the printed position error,
bearing error, track time, and coast time.

### Vision-guided single-gate hold

Vision results are labeled by sensor set: "camera, IMU, barometer, and
magnetometer on the companion; referee pass events used for gate sequencing".
Truth stays in the independent grader.

```bash
# Shadow observer: truth still flies; the navigator only publishes telemetry.
RACE_GUIDANCE=truth RACE_CAMERA=1 RACE_COURSE=single RACE_SHADOW=1 \
  elodin run examples/betaflight-sitl/main.py

# Closed-loop hold. Camera off, course none, and c1_straight exit 2.
RACE_GUIDANCE=vision RACE_CAMERA=1 RACE_COURSE=single \
  elodin run examples/betaflight-sitl/main.py
```

The pipeline averages IMU samples over 16 ticks, runs the detector only on a
fresh frame, and steps the navigator and mission controller at 500 Hz.
`RACE_SHADOW=1` requires truth guidance, the camera, and a course. It prints
`[J-SHADOW]` and does not change the truth command. Vision prints `[J-HOLD]`:
PASS means a continuous 10 s window at or under 0.50 m 3D RMS with the track
TRACKING for at least 90% of that window. Arming waits until the gate is
TRACKING. A cleared pad track before takeoff returns to that wait. After
takeoff, LOST or a cleared gate enters FAULT, descends to the pad plane, and
disarms. The vision race profile is Package K.

### Race Course and Referee

Course selection is independent of the command source:

```bash
# No course (default): preserves the C0 scripted takeoff.
elodin run examples/betaflight-sitl/main.py

# One static training gate plus truth-based scoring.
RACE_COURSE=single elodin run examples/betaflight-sitl/main.py

# Render the same course in the editor.
RACE_COURSE=single elodin editor examples/betaflight-sitl/main.py
```

`RACE_COURSE` accepts `none` (default), `single`, and `c1_straight`; every other
value is rejected at startup. Course parsing does not select or alter
`RACE_GUIDANCE`, so the no-environment default remains the scripted C0 run.

The single gate is centered at ENU `(10, 0, 1.8)` metres with yaw `0` and an
exact `2.5 m` square inner opening. Yaw is about world +Z; yaw zero gives a
plane normal along world +X. A pass approaches from negative gate-local X and
crosses toward positive local X. Four static `0.2 m` saturated-orange matte
bars render the frame as constant-pose schematic boxes generated from the same
immutable `Course` used by the referee and truth guidance. They add no simulation
entities or `WorldPos` rows and have no collision physics. `c1_straight` uses three gates
at `(10, 0, 1.8)`, `(20, 0, 1.8)`, and `(30, 0, 1.8)` m with that same yaw
and opening. With the camera enabled, its observational ground plane is
80 × 80 m so the ground extends past the last gate; other courses keep 40 × 40 m.

The referee scores simulation truth after command selection, independently of
guidance mode. It interpolates each sampled segment at the next ordered gate
plane, checks the interpolated local Y/Z point against the inclusive opening
bounds, and records each gate once. The pass timestamp is interpolated between
the segment endpoints in simulation time (never wall-clock time); lap time runs
from simulation time zero through the final gate crossing. Guidance receives
the resulting ordered progress on the next physics tick and only public course
rules through the base update; truth mode separately receives copied truth
state and gate poses through its truth-only update. Referee crossing coordinates
are never exposed to guidance.

An enabled course emits exactly one final machine-readable line, including on
an incomplete or interrupted run. The default vertical script does not steer
through the gate, so `single` normally reports:

```text
[RACE] course=single gates_passed=0/1 lap_time=na status=INCOMPLETE pass_times=[]
```

A completed synthetic or future guided run uses seconds with six decimal
places, for example `lap_time=2.125000 pass_times=[2.125000]`. Referee-owned
telemetry is recorded as:

- `drone.last_gate_passed`: ordered gate index, initially `-1`;
- `drone.gate_pass_times`: fixed three-entry simulation-seconds array, with
  unpassed slots set to `-1.0` (reserved for the three-gate core course).

#### Truth-guided single-gate hold (Package E)

From the repository root, after building SITL and initializing EEPROM as above:

```bash
RACE_GUIDANCE=truth RACE_COURSE=single \
  elodin run examples/betaflight-sitl/main.py
```

This opt-in mode uses copied vehicle/gate truth to command Betaflight through
the same one-tick-latched RC boundary in ANGLE mode. It takes off, acquires and
holds the ENU target `(6, 0, 1.8)` m, four metres before the gate at
`(10, 0, 1.8)` m. The phases are ARM → TAKEOFF → HOVER → ACQUIRE → HOLD; a
failure transitions to FAULT. `drone.guidance_mode` records numeric phase codes:
`0` disabled (other modes), `1` ARM, `2` TAKEOFF, `3` HOVER, `4` ACQUIRE,
`5` HOLD, `6` FAULT. `drone.rc_command` records the next tick's six AETR/AUX
PWM values. The run caps at **45 simulated seconds**; fixed controller gains,
including `takeoff_climb_rate_mps=0.20` and `hover_rc_trim=0.13`, live in
`guidance.py`'s `TruthGuidanceConfig`, not environment-variable overrides.
No camera or GPU is required. Set `RACE_CAMERA=1` to additionally record FPV
frames in truth mode: the same timestamp/freshness fields are offered in its
immutable update, but pixels are never used as a truth-control shortcut. The
camera result remains an independent pass/fail check; both `[FPV]` and
`[E-HOLD]` must pass for the combined command to exit zero. This mode does
**not** attempt gate passage, vision guidance, or a multi-gate race.

A separate truth-based host grader emits exactly one `[E-HOLD]` line: `PASS`
means an eligible continuous 10-simulated-second window at ≤0.30 m
*time-weighted 3D RMS* error while armed in ANGLE with lockstep and motor
response, no forward crossing and no guidance fault. `FAIL` (for example no
qualified window, fault, or crossing) exits nonzero in headless mode. An E hold
PASS still accompanies one **expected** incomplete `[RACE]` result with
`course=single`, `gates_passed=0/1`, and `status=INCOMPLETE`; incomplete race
status does not fail Package E. See [RACING_PLAN.md](RACING_PLAN.md) for the
controller design, operating envelope, and acceptance criteria.

#### Truth-guided straight course (Package F)

**Headless truth qualification passed on 2026-11-02** with E1's shared
controller and G1's GPS-disabled/`trust_mag = OFF` configuration: three consecutive flights
completed all gates in 41.28–41.32 simulated seconds, then maintained over
9 s of independently verified terminal safety inside the 60 s cap. Historical
pre-E1/G1 F runs used a different controller/configuration and FINISH code 8;
they are not acceptance evidence for this implementation. The current codes
are `7` COMMIT, `8` reserved SEARCH (vision only), and `9` FINISH.

```bash
RACE_GUIDANCE=truth RACE_COURSE=c1_straight \
  elodin run examples/betaflight-sitl/main.py
```

The course selects the shared mission controller's race profile via
`TruthGuidanceConfig.for_course`, leaving `single` hold gains and behavior
unchanged. Repeated ACQUIRE/HOLD/COMMIT cycles advance only on the independent
referee's ordered pass events. The explicitly approved FINISH policy is to brake
and descend at 0.4 m/s **under power through touchdown before disarming**, not
to drop from a suspended pad+0.15 m hover. It freezes the settled pre-arm
navigation altitude as the pad reference, permits a below-pad control target
without changing ground physics, and requests disarm only after altitude
≤pad+0.01 m and total speed ≤0.18 m/s persist for 0.5 s. A broken low/slow dwell
resets the timer. The shared controller uses unchanged frame-neutral inputs;
it makes no tilt guarantee. The independent physical grader retains all its
tilt and flight-safety checks; see the current three-run qualification and
unchanged-grader evidence in [RACING_PLAN.md](RACING_PLAN.md).
Truth guidance never uses camera pixels; no camera or GPU is required. The cap
is **60 simulated seconds** at the unchanged 8 kHz physics/PID rate. The six
PWM values retain the same one-tick command latch.

One final `[RACE]` line reports ordered progress. An independent host grader
also emits `[F-COURSE] status=PASS|FAIL ... reason=...`; `[F-GUIDANCE]` reports
final phase and failure reason. COMPLETE alone cannot pass: the grader uses
physical truth and the command actually exchanged with Betaflight, not a
controller completion flag. It requires healthy post-boot lockstep/truth/motor
samples, a bounded whole-flight envelope, and at least one continuous final
second after completion at altitude ≤0.15 m, speed ≤0.20 m/s, tilt ≤10°, with
centered, minimum-throttle, disarmed exchanged RC and all motors ≤0.02.
Callback failures are sticky even if the SDK logs and swallows them; skipped,
truncated, or unsuccessfully cleaned-up callback sequences cannot pass.
Incomplete, interrupted, unsafe, or faulted truth C1 runs fail nonzero. Ordinary
scripted/manual course incompletion remains observational; E hold retains its
separate acceptance. Camera acceptance, if enabled, is an additional check.
See [RACING_PLAN.md](RACING_PLAN.md) for the current qualification status and
remaining limitations. Vision-guided single-gate hold is implemented; vision
racing is Package K.

#### Package C referee qualification

The expensive live positive-path check is opt-in and separate from the pure
pytest suite:

```bash
# Headless pass/fail qualification.
RACE_COURSE=single RACE_REFEREE_AUDIT=1 \
  elodin run examples/betaflight-sitl/main.py

# The same fixture with audit-specific course framing and referee graphs.
RACE_COURSE=single RACE_REFEREE_AUDIT=1 \
  elodin editor examples/betaflight-sitl/main.py
```

The audit requires `RACE_COURSE=single` and the default
`RACE_GUIDANCE=scripted`; invalid combinations fail at startup. It starts the
disarmed drone at `(5.0, 0.0, 4.9)` m with world velocity
`(10.0, 0.0, 0.0)` m/s and runs for 2.5 simulated seconds. The run ends before
the scripted source leaves its safe boot phase, so no steering or motor command
causes the pass. Ordinary six-DOF gravity and drag carry the drone through the
unchanged vertical 2.5 m gate, then leave it visible beyond the plane.

The audit requires a crossing in the `0.9–1.3 s` simulation-time interval and
at least X=10.5 m departure. It reads referee telemetry on a later
callback tick and requires exactly one gate-0 event, `last_gate_passed == 0`,
matching pass time, untouched `-1.0` slots, and a complete `1/1` `RaceResult`.
Success emits exactly one line of each contract and exits zero:

```text
[RACE] course=single gates_passed=1/1 lap_time=... status=COMPLETE pass_times=[...]
[C-REFEREE-AUDIT] gate=0 passes=1 telemetry=true result=COMPLETE pass_time=... status=PASS
```

A convenient visual record starts capture as soon as Gamescope publishes its
PipeWire source, so the two-second Betaflight initialization remains in the
recording before the short flight. Follow the repository headless-capture skill;
on a standard development shell use its `target-object` serial workflow. On a
host whose PipeWire plugin rejects that serial but supports its deprecated node
path, the tested fallback is:

```bash
# Terminal 1, after confirming the selected GPU is idle:
RACE_COURSE=single RACE_REFEREE_AUDIT=1 \
  gamescope --backend headless -w 1280 -h 720 -W 1280 -H 720 -r 30 -- \
  ./target/release/elodin editor examples/betaflight-sitl/main.py

# Terminal 2: resolve the sole live Gamescope node immediately, then record.
NODE_ID="$(pw-dump | jq -r '[.[] | select(.type == "PipeWire:Interface:Node")
  | select(.info.props["media.name"] == "gamescope")] | last | .id')"
gst-launch-1.0 -e pipewiresrc path="$NODE_ID" do-timestamp=true \
  ! video/x-raw,format=BGRx ! queue ! videoconvert \
  ! video/x-raw,format=I420 \
  ! x264enc bitrate=8000 speed-preset=veryfast \
  ! video/x-h264,profile=main ! h264parse config-interval=-1 \
  ! mpegtsmux ! filesink location=/tmp/package-c-referee-audit.ts
ffmpeg -fflags +genpts -i /tmp/package-c-referee-audit.ts -c copy \
  -movflags +faststart /tmp/package-c-referee-audit.mp4
```

MPEG-TS is intentional in the fallback: it remains recoverable if the short
editor run removes the PipeWire source before GStreamer receives EOS. This
qualification proves the production truth extraction, referee, telemetry write
and later readback, and final-result path. It does **not** prove autonomous
control, powered level flight, collision handling, or future truth/vision
guidance.


### Recorded Database

Each run records to an auto-numbered `betaflight_dbXXX` directory. The schematic
and its assets (the drone GLB) are ingested under `{db}/assets/`, so the
directory is a complete, portable record — copy it anywhere and replay it:

```bash
elodin-db run 127.0.0.1:2240 betaflight_db000
elodin editor 127.0.0.1:2240          # add --replay for live-style playback
```

On the Aleph flight computer the on-board `elodin-db` service applies the same
ingest to each fresh boot database, so a HITL recording pulled off the vehicle
replays the same way. See [DB Asset Server](https://docs.elodin.systems/reference/db-asset-server/).

### Baseline Verification

Activate the Elodin Python environment, then run the pure protocol and
conversion tests from the repository root:

```bash
source .venv/bin/activate
python3 -m pytest examples/betaflight-sitl/tests -q
```

Run the default scripted integration scenario with no racing environment
variables:

```bash
elodin run examples/betaflight-sitl/main.py
```

A successful run prints one machine-readable C0 result in addition to the human
diagnostics:

```text
[C0] lockstep_steps=... motor_response=... max_motor=... takeoff_delta_m=... status=PASS|FAIL
```

C0 requires at least one
successful simulation-loop lockstep response, motor output greater than 0.06,
and a peak altitude at least 0.1 m above the configured initial altitude. If any
criterion is unmet, the result reports `status=FAIL` and the command exits
nonzero.

## Project Structure

```
examples/betaflight-sitl/
├── audit.py           # Simulation-time audit guidance and physical assessment
├── baseline.py        # Default C0 scenario pass/fail assessment
├── controls.py        # Guidance, semantic input, RC conversion, and failsafe
├── course.py          # Pure gate/course geometry and KDL bar generation
├── fpv_camera.py      # FPV sampling, freshness, frame accounting, and acceptance
├── race_options.py    # Pure guidance/course/camera startup selection
├── exit_status.py     # Independent scenario exits and sticky callback evidence
├── referee.py         # Pure ordered crossing scorer and race result
├── hold_referee.py    # Independent truth-based single-gate hold grader
├── course_referee.py  # Independent physical truth-course completion/safety grader
├── guidance.py        # Shared frame-neutral hold/race controller and truth adapter
├── referee_audit.py   # Pure opt-in live-audit config and acceptance evaluator
├── race_runtime.py    # Static scene entities and referee telemetry adapters
├── controller/        # s10-managed Rust gamepad/keyboard input provider
├── build.sh           # Build script for Betaflight SITL
├── init_eeprom.py     # Create and configure eeprom.bin
├── main.py            # Main simulation entry point
├── config.py          # Drone physical parameters
├── sim.py             # Physics simulation systems
├── sensors.py         # IMU sensor simulation
├── comms.py           # UDP packets, conversions, and communication bridge
├── tests/             # Pure protocol, control, course, and referee tests
├── RACING_PLAN.md     # Incremental vision-guided racing plan
├── eeprom.bin         # Betaflight saved config (created on first run)
├── betaflight/        # Betaflight submodule
│   └── obj/main/
│       └── betaflight_SITL.elf  # Built binary
└── README.md          # This file
```

## Communication Protocol

### Simulator → Betaflight

**FDM Packet (Port 9003)**: Flight Dynamics Model data
- Timestamp (seconds)
- IMU angular velocity (rad/s, FRD body frame)
- IMU linear acceleration (m/s², FRD body frame)
- Orientation quaternion (w, x, y, z)
- Velocity (m/s, ENU world frame)
- Position (m, ENU world frame)
- Barometric pressure (Pa)

**RC Packet (Port 9004)**: Remote Control channels
- Timestamp
- 16 RC channels (PWM microseconds, 1000-2000)
- Channel mapping: [0]=Roll, [1]=Pitch, [2]=Throttle, [3]=Yaw, [4-15]=AUX1-12

### Betaflight → Simulator

**Servo Packet (Port 9002)**: Normalized motor outputs
- 4 motor values [0.0, 1.0]

**Servo Raw Packet (Port 9001)**: Raw PWM outputs
- Motor count
- 16 PWM values (1000-2000 microseconds)

## Arming Requirements

For the drone to ARM, Betaflight requires:

1. **BOOTGRACE period expired** (~5 seconds after boot)
2. **Not in CLI mode** (don't have screen/nc connected)
3. **ARM switch configured** (AUX1 in range 1700-2100)
4. **Throttle low** (< 1050)
5. **Gyro calibrated** (automatic after stable sensor data)

Check arming status via CLI:
```
# status
...
Arming disable flags: BOOTGRACE CLI  # These must clear before arming
```

## Coordinate Systems

The simulation handles complex coordinate frame conversions:

- **Elodin Physics**: ENU world frame with FLU (Forward-Left-Up) body frame
- **Betaflight Sensors**: FRD (Forward-Right-Down) body frame
- **FDM position/velocity**: ENU metres and metres/second; GPS is disabled.
  These are not valid longitude/latitude inputs for Betaflight's virtual GPS.

### Body Frame Conversion (FLU → FRD)

The simulation sends IMU data in the FRD sensor frame, mirroring the Gazebo
BetaflightPlugin whose IMU sensor frame is FRD (Rx(π) relative to the FLU body
link). Both quantities use the same FLU → FRD conversion (negate Y and Z):

- **Accelerometer**: specific force in FRD, e.g. `[0, 0, -1g]` at rest
- **Gyroscope**: body rates in FRD

Betaflight's SITL (sitl.c) then maps these onto its internal axes:
- **Accelerometer**: Negates all axes, so at rest the attitude estimator sees
  acc_z = +1g (up) and the Mahony filter converges to a level attitude
- **Gyroscope** (2026.6.1+, default `ENABLE_GAZEBO_BRIDGE=1`): Keeps X and Z,
  negates Y (X, -Y, +Z) — see `sitlGyroBodyFromSim()` in `sitl_gyro.h` —
  yielding Betaflight's (roll right, pitch nose-down, yaw CW) sign convention

The attitude quaternion is sent in the Gazebo BetaflightPlugin convention
(conjugated by Rx(π), i.e. qy/qz negated). SITL undoes the conjugation and rotates
the world frame from ENU to NWU internally and synthesizes a virtual
magnetometer. `init_eeprom.py` verifies `trust_mag = OFF` and GPS disabled, so
neither this truth-derived field nor virtual GPS course-over-ground corrects
Betaflight's heading estimate. The truth-altitude barometer remains unused;
no altitude or position mode is configured.

Note: 2026.6.1+ SITL runs the real Mahony attitude estimator using the simulated
gyro/accelerometer in this configuration. The legacy behavior of setting
attitude directly from the FDM quaternion is available with
`-DSITL_ATTITUDE_DIRECT`, which this example does not enable. Future vision
results use the sensor-set label "camera, IMU, barometer, and magnetometer on
the companion; referee pass events used for gate sequencing"; they are not
sensor-only autonomy.

### Motor Mapping (Betaflight Quad-X, Native Order)

Betaflight 2026.6.1+ SITL sends motor outputs in native Betaflight order
(the old Gazebo ArduCopterPlugin remapping was removed from
`pwmCompleteMotorUpdate()`):

```
Standard Betaflight Quad-X Layout (looking down):
         FRONT
    4 (FL, CW)    2 (FR, CCW)
           \\    /
            \\  /
             \\/
             /\\
            /  \\
           /    \\
    3 (BL, CCW)    1 (BR, CW)
         BACK

What we receive (native Betaflight motor indices):
  motor[0] = BF Motor 0 = BR (Back Right, CW)
  motor[1] = BF Motor 1 = FR (Front Right, CCW)
  motor[2] = BF Motor 2 = BL (Back Left, CCW)
  motor[3] = BF Motor 3 = FL (Front Left, CW)
```

See `config.py` for motor positions and spin directions matching this mapping.

## Configuration

Edit `config.py` to modify drone parameters:

```python
DroneConfig(
    mass=0.8,                    # kg
    arm_length=0.12,             # meters
    motor_max_thrust=15.0,       # Newtons per motor
    motor_time_constant=0.02,    # seconds
    simulation_rate=8000.0,      # 8kHz physics/PID lockstep
    sensor_noise=True,           # Enable realistic sensor noise
    # Requested sensor rates (capped by the simulation rate)
    gyro_rate=8000.0,            # Effective rate is 8kHz by default
    accel_rate=4800.0,           # Effective rate is 4kHz after tick rounding
    baro_rate=480.0,             # 480Hz (BMP581)
    mag_rate=200.0,              # 200Hz (BMM350)
)
```

Pre-configured drone types:
- `create_5inch_racing_quad()` - 5" racing quadcopter
- `create_3inch_cinewhoop()` - 3" cinewhoop
- `create_7inch_long_range()` - 7" long range quad

### Sensor Noise

The simulation includes a realistic sensor noise model based on the proven drone example:
- **Gyroscope**: Gaussian noise + bias drift (random walk)
- **Accelerometer**: Gaussian noise
- **Barometer**: Gaussian noise (σ = 0.1 m; variance 0.01 m²)

The gyro uses `1e-7 (rad/s)²` measurement covariance and `1e-8` bias-drift
covariance. The measurement covariance corresponds to approximately
`0.000316 rad/s` (`0.018 deg/s`) RMS noise per sample. This matches the
original example's recommended stable SITL setting while keeping sensor noise
enabled. Higher gyro noise can produce motor imbalance or destabilize liftoff.

### Ground Physics

The ground constraint includes angular damping to simulate landing gear friction:
- At ground level: 95% angular velocity damping prevents tipping
- Smooth transition: Damping gradually decreases from 0.01m to 0.5m altitude
- Above 0.5m: No artificial damping, normal flight physics    


## Betaflight SITL Elodin Integration Strategy

### Architecture Overview

The wrapper leverages Betaflight's native `ENABLE_SIMULATOR_GYROPID_SYNC` mechanism.

```mermaid
sequenceDiagram
    participant Sim as Elodin Physics
    participant PS as post_step callback
    participant Bridge as BetaflightBridge
    participant BF as Betaflight SITL
    participant DB as Elodin-DB

    loop Each Physics Tick
        Sim->>Sim: Run physics (JAX)
        Sim->>DB: Commit world state
        Sim->>PS: Call post_step(tick)

        PS->>DB: Batch-read current sensors/state
        PS->>Bridge: Send FDM + RC retained on tick N-1
        Bridge->>BF: UDP 9003/9004
        Note over BF: GYROPID_SYNC unblocks
        BF->>BF: Run 1 PID iteration
        BF->>Bridge: Send motor output (UDP 9002)
        Bridge->>PS: Return motor values
        PS->>DB: Write motor_command
        PS->>PS: Run selected command source
        PS->>DB: Record RC command retained for tick N+1
        PS->>Sim: Return from post_step
    end
```



### Key Components

#### 1. Betaflight Build with GYROPID_SYNC

[build.sh](build.sh) enables lockstep mode through Betaflight's `OPTIONS`
make variable:

```bash
make TARGET=SITL OPTIONS="ENABLE_SIMULATOR_GYROPID_SYNC=1 VIRTUAL_GYRO_SAMPLE_RATE_HZ=8000 RUN_LOOP_DELAY_US=0"
```

(2026.6.1 renamed the option to an `ENABLE_*` boolean macro; `OPTIONS` entries
become `-D` flags, so this yields `-DENABLE_SIMULATOR_GYROPID_SYNC=1`.
`VIRTUAL_GYRO_SAMPLE_RATE_HZ` is Betaflight's compile-time assumption about the
virtual gyro/acc rate — it drives filter/Nyquist setup and PID dt, so it must
match `simulation_rate` in `config.py`.)

The build also applies [patches/sitl-lockstep-event.patch](patches/sitl-lockstep-event.patch)
to the submodule (idempotently). In lockstep mode a fully published FDM packet
is the trigger for one gyro/filter/PID/mixer iteration — one packet in, one
iteration, one motor response out:

- **scheduler.c**: the realtime gyro/filter/PID group runs once per FDM packet,
  gated on `lockMainPID()` — the stock `mainLoopLock` token that the UDP receive
  thread releases at the end of `updateState()` once a full packet is published —
  instead of on the simulated-clock boundary. Stock SITL paces that boundary by
  a free-running `simRate` estimate (`micros64() = realtime × simRate`), so a
  slow patch (warmup, CPU contention) lowers `simRate`, which delays the gyro
  task, which slows the loop further — the rate never recovers.
- **core.c**: the now-redundant per-task PID mutex gate is dropped; the whole
  realtime group is gated at the boundary.
- **platform.h**: `RUN_LOOP_DELAY_US` becomes overridable. The 8 kHz default
  build sets it to `0`, making the main loop busy-wait for the lowest possible
  packet→motor latency. This consumes approximately one CPU core. Set a nonzero
  value to trade lockstep performance for lower CPU usage; host scheduler wakeup
  latency is paid on every iteration and may prevent the loop from sustaining
  8 kHz.

Asynchronous SITL (lockstep disabled) is unchanged.

The build also applies [patches/sitl-uart-setup-race.patch](patches/sitl-uart-setup-race.patch).
Stock SITL opens its TCP UARTs on the main thread while the TCP thread runs
`dyad_update()`, which frees every stream that is not yet listening. A UART
set up during that window was lost or crashed the firmware at boot, more often
on a loaded host. The patch sets each UART up under a lock that the TCP thread
takes around `dyad_update()`.

#### 2. External Control Component for Motor Commands

Update [sim.py](examples/betaflight-sitl/sim.py) to mark `MotorCommand` as `external_control`:

```python
MotorCommand = ty.Annotated[
    jax.Array,
    el.Component(
        "motor_command",
        el.ComponentType(el.PrimitiveType.F64, (4,)),
        metadata={
            "element_names": "m0,m1,m2,m3",
            "external_control": "true",  # NEW: allows external writes
        },
    ),
]
```



#### 3. Synchronous Bridge Class

Create a new `BetaflightSyncBridge` class in [comms.py](examples/betaflight-sitl/comms.py) that:

- Sends FDM packet
- Blocks waiting for motor response (with timeout)
- Returns motor values for DB write
```python
class BetaflightSyncBridge:
    def step(self, fdm: FDMPacket, rc: RCPacket, timeout_ms: int = 100) -> np.ndarray:
        """
        Perform one synchronized SITL step.
        
        1. Send FDM + RC packets to Betaflight
        2. Wait for motor response (blocking)
        3. Return motor values
        
        This works because ENABLE_SIMULATOR_GYROPID_SYNC makes Betaflight
        block until FDM arrives, then immediately send motor output.
        """
```




#### 4. Post-Step Integration

Update [main.py](examples/betaflight-sitl/main.py) to use the `post_step` pattern from the SITL example:

```python
def create_sitl_step_callback(bridge: BetaflightSyncBridge, client: Impeller):
    """Create the post_step callback for SITL synchronization."""
    
    def sitl_step(tick: int):
        # 1. Read current sensor state from DB
        sensor_data = read_sensor_state_from_db(client)
        
        # 2. Build and send packets, wait for response
        fdm = build_fdm_packet(sensor_data, tick)
        rc = build_rc_packet(rc_state)
        motors = bridge.step(fdm, rc)
        
        # 3. Write motor commands back to DB
        write_motor_command_to_db(client, motors)
    
    return sitl_step
```



#### 5. Sensor Data Extraction

Create helper to extract sensor data from Elodin components:

```python
def extract_sensor_data(world_pos, world_vel, inertia) -> FDMPacket:
    """
    Extract sensor readings from physics state.
    
    - Gyro: world_vel.angular (body frame angular velocity)
    - Accel: specific_force = (forces/mass) - gravity_rotated_to_body
    - Quaternion: world_pos.angular
    - Position/Velocity: world_pos.linear, world_vel.linear (ENU)
    """
```



### Data Flow Diagram

```mermaid
flowchart TB
    subgraph Elodin [Elodin Simulation]
        Physics[Physics Engine<br/>JAX/nox-ecs]
        DB[(Elodin-DB)]
        Physics -->|write state| DB
    end
    
    subgraph PostStep [post_step Callback]
        ReadSensors[Read Sensors<br/>world_pos, world_vel]
        BuildFDM[Build FDM Packet<br/>gyro, accel, quat]
        WriteMotors[Write motor_command<br/>external_control]
    end
    
    subgraph Betaflight [Betaflight SITL]
        UDP_RX[UDP Receive<br/>Port 9003/9004]
        PID[PID Controller<br/>GYROPID_SYNC]
        UDP_TX[UDP Send<br/>Port 9002]
    end
    
    DB -->|sensor data| ReadSensors
    ReadSensors --> BuildFDM
    BuildFDM -->|FDM + RC| UDP_RX
    UDP_RX -->|unlock| PID
    PID -->|motor values| UDP_TX
    UDP_TX -->|normalized motors| WriteMotors
    WriteMotors -->|motor_command| DB
    DB -->|next tick input| Physics
```


## Troubleshooting

### Build Failures

**`-fuse-linker-plugin not supported`**: The build script automatically handles
this macOS compatibility issue.

**Missing symbols**: The build includes stub implementations for SITL-specific
functions not available on macOS.

### SITL Crashes

**`malloc: pointer being freed was not allocated`**: Delete `eeprom.bin` and restart:
```bash
rm -f examples/betaflight-sitl/eeprom.bin
pkill -f betaflight_SITL
./betaflight/obj/main/betaflight_SITL.elf
```

**`bind port 5761 failed`**: Another SITL instance is running:
```bash
pkill -f betaflight_SITL
lsof -i :5761  # Should show nothing
```

### Motors Always Zero (Not Arming)

1. **Check SITL is receiving data**: Look for `[SITL] new fdm` and `[SITL] new rc` in output
2. **Verify AUX1 value**: Should show `AUX1-4: 1800 ...` when arming
3. **Wait for BOOTGRACE**: First 5 seconds after boot, arming is blocked
4. **Check CLI status**: Connect with socat/screen and run `status` to see disable flags
5. **Re-configure ARM switch**:
   ```
   aux 0 0 0 1700 2100 0 0
   save
   ```

### Connection Issues

**Betaflight not receiving data**: Check that ports 9001-9004 are not in use:
```bash
lsof -i :9003
```

**CLI won't connect**: Make sure SITL is running and port 5761 is bound:
```bash
lsof -i :5761
```

### Performance

**Simulation too slow**: The default `simulation_rate = 8000.0` gives the
Python/UDP lockstep bridge a 125µs budget per tick and requires Betaflight's
busy-waiting `RUN_LOOP_DELAY_US=0` build to hold real time. This consumes
approximately one CPU core on the Betaflight side. Lower rates or a nonzero
run-loop delay reduce CPU usage, but a sleeping Betaflight loop may not sustain
8kHz because every tick includes DB access and a synchronous UDP round trip.
The default 15-second run produces 120,000 simulation ticks.

## Development

### Adding New Sensors

1. Define component type in `sensors.py`
2. Create computation system
3. Add to `create_sensor_system()`
4. Update `comms.py` to send sensor data

### Modifying Physics

1. Edit systems in `sim.py`
2. Adjust parameters in `config.py`
3. Test with `sim.py` standalone

### Betaflight Configuration

For custom Betaflight setups:
1. Connect via CLI (socat + screen method above)
2. Use CLI commands for settings
3. Save configuration (persists to eeprom.bin)

**Note**: The Betaflight Configurator GUI (10.10.0+) doesn't support direct TCP
connections on macOS. Use the CLI method described above.

## Sensor Simulation Rates

This simulation models realistic sensor update rates based on the Elodin Aleph flight
controller hardware. Different sensors update at different frequencies within the
high-rate physics/PID loop.

### Configured and Effective Rates

Configured sensor rates represent hardware targets. A sensor cannot update more
than once per physics tick, so its effective rate is capped by the 8kHz default
simulation rate and rounded to a whole number of ticks.

| Sensor | Hardware | Configured rate | Effective default rate | Datasheet |
|--------|----------|-----------------|------------------------|-----------|
| Gyroscope | BMI270 (3x with timing offset) | 8 kHz | 8 kHz | [bst-bmi270-ds000.pdf](https://www.mouser.com/datasheet/3/1046/1/bst-bmi270-ds000.pdf) |
| Accelerometer | BMI270 (3x with timing offset) | 4.8 kHz | 4 kHz | [bst-bmi270-ds000.pdf](https://www.mouser.com/datasheet/3/1046/1/bst-bmi270-ds000.pdf) |
| Barometer | BMP581 | 480 Hz | ~471 Hz | [bst_bmp581_ds004.pdf](https://www.mouser.com/datasheet/3/1046/1/bst_bmp581_ds004.pdf) |
| Magnetometer | BMM350 | 200 Hz | 200 Hz | [bst-bmm350-ds001.pdf](https://www.mouser.com/datasheet/3/1046/1/bst-bmm350-ds001.pdf) |

### Why Multi-Rate?

Real sensors don't all sample at the same frequency. The physics/PID lockstep
runs at 8kHz by default. The gyroscope updates every physics tick, while slower
sensors update less frequently:

- **Gyroscope (8 kHz)**: Drives the PID loop. The BMI270 supports up to 6.4 kHz per
  sensor; with 3 IMUs running with timing offsets, effective rate exceeds 8 kHz.
- **Accelerometer (4.8 kHz)**: Used for attitude estimation. BMI270 accelerometer
  tops out at 1.6 kHz per sensor; 3x IMUs give ~4.8 kHz effective.
- **Barometer (480 Hz)**: Used for altitude hold. BMP581 supports up to 480 Hz in
  continuous mode.
- **Magnetometer (200 Hz)**: Used for heading reference. BMM350 operates at ~200 Hz.

### How It Works

The simulation uses tick decimation with `jax.lax.cond` to approximate requested
sensor rates using whole physics ticks:

```python
tick_interval = max(1, round(PID_RATE / SENSOR_RATE))

# Sensor updates only when tick is divisible by interval
sensor_out = jax.lax.cond(
    tick % tick_interval == 0,
    lambda _: new_reading,
    lambda _: previous_reading,
    None,
)
```

For example, with the default 8kHz PID rate and a 200Hz magnetometer,
`tick_interval = 40` (the magnetometer updates every fortieth physics tick).

### Customizing for Different Hardware

To simulate different sensor hardware, modify the rate constants in `config.py`:

```python
DroneConfig(
    # ... other parameters ...
    
    # Sensor update rates (Hz)
    gyro_rate=8000.0,    # Requested rate; capped by the PID rate
    accel_rate=4800.0,   # BMI270: 1.6kHz × 3 IMUs
    baro_rate=480.0,     # BMP581 continuous mode
    mag_rate=200.0,      # BMM350
)
```

The simulation automatically calculates tick decimation from these rates. You can
verify the computed intervals by running:

```bash
python3 examples/betaflight-sitl/config.py
```

## References

- [Betaflight Documentation](https://www.betaflight.com/docs)
- [Elodin Documentation](../../docs)
- [Betaflight SITL Wiki](https://betaflight.com/docs/wiki/guides/SITL)
