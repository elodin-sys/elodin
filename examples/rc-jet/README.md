# BDX RC Jet

Fly a 2.65 m Elite Aerosports BDX over the Mojave RC field with **stock
ArduPlane 4.7.1 SITL**. Start in FBWA, then press **F6** or the **right
shoulder** to cycle through ACRO, MANUAL and back to FBWA. The shared
[controller](#control-mapping) also accepts an EdgeTX USB transmitter.
ArduPlane commands the servos in all three modes. Elodin
integrates the aircraft at 300 Hz, records the flight and supplies the editor's
RGB and thermal camera views.

The [Unreal example](../rc-jet-unreal/) exports this same aircraft and runs the
same pilot, native step hook, ArduPlane executable and parameter file in a
standalone C++ host or Unreal. Use this directory to inspect the physics and
flight software before packaging the game.

The [open-air](https://github.com/elodin-sys/open-air) package supplies the
geometry, longitudinal aerodynamics, propulsion map and render mesh. Its
aerodynamic estimates come from OpenVSP, OpenAeroStruct and a VSPAERO
cross-check. The model is **analysis-correlated**. Real flight validation,
inertia measurements and identification of lateral derivatives remain open.

## Where the numbers come from

Aircraft data has exactly two sources, and every constant belongs to one of
them:

1. **The generated aero package** at `model/elodin_package/` — produced by
   the [open-air](https://github.com/elodin-sys/open-air) aero-design
   pipeline from a traced reconstruction of the 2.65 m BDX (OpenVSP geometry,
   OpenAeroStruct VLM + wingbox analysis, VSPAERO cross-check).
   `elodin_model.json` is the schema-versioned entry point and SHA-256
   manifest; `bdx_model.py` validates all of it before the world is created
   and refuses to run on any mismatch. Reference geometry (S 1.332 m²,
   MAC 0.518 m), mass and fuel state, the longitudinal linearization and
   drag polar, the propulsion map, trim rows, and the render mesh all come
   from here. Evidence classes and allowances: `model/elodin_package/provenance.md`.
2. **Class-D fallbacks** at `class_d_fallbacks.py` — whitepaper-estimate
   placeholders for what the package deliberately publishes as null: the
   lateral-directional/rate/control derivatives, the inertia tensor, servo
   limits, and the spool time constant. Scenarios opt in explicitly and every
   selected fallback is logged at startup. These are **not** BDX truth; they
   are replaced by regenerating the package once measured data exists
   (see `model/elodin_package/integration_guide.md` §6).

Do not restate aircraft constants in Python — the loader is the single
source (guide §9.1).

## The world

The simulation runs in a **rotating ECEF frame** (WGS84): gravity is
point-mass gravitation plus centrifugal and Coriolis terms, the atmosphere
and ground contact key off geodetic altitude, and the aircraft spawns at a
real location — the Mojave RC field (35.350664 N, 117.809027 W, field
elevation 589.274 m), the center of the `mojave_rc_field` terrain region.

The Python schematic (`bdx_schematic.py`) keeps editor 3D panes as normal viewports
(aircraft + static Mojave terrain, drone-like lighting). Cinematic Earth — globe,
atmosphere, and the 100 klx sun — is owned by `world.sensor_camera(...,
cinematic=True)` and rendered only in the sibling render-server. The
`video_stream` tile displays those DB frames; it does not load Earth in
the editor.

`bdx.ir_cam` emulates the customer's Boson+ 640 `22640A018-6IARX`: 640×512
at 60 Hz with an 18° horizontal f/1.0 lens, white-hot AGC, DDE, optical
softening, detector noise, and world-anchored terrain clutter for ground
detail finer than the terrain texture. Every value lives in `boson640p.py`
(`BOSON_640P`), shared by `main.py`, `visual_check.py` and the maneuver sim;
Elodin hard-codes none of it. It uses a final render-server sensor-output
pass over the normal terrain camera. The target drone is tagged at 18 °C,
so its mask renders as the cold dark silhouette seen in the reference
flight recording. `bdx.fpv_cam` remains the independent cinematic RGB
camera.

The default terrain is `assets/mojave_rc_field.glb`, the curvature-baked
static mesh used by Revere FSW at this same pad. It is committed with Git LFS,
works in a fresh clone without preprocessing, and is anchored 2 m below the
ECEF pad position.

The package GLB is already Elodin body (X forward, Y left, Z up), so
`bdx_schematic.py` declares it `orientation="absolute"` with no rotation — an absolute
identity maps those axes straight onto ECEF. The Y-up drone GLB next to it
does carry `rotate="(90, 0, 0)"`. The hashed package GLB is not rewritten.

For the higher-detail planar `world_mesh`, generate the terrain atlas and opt
in with `ELODIN_RC_JET_TERRAIN=atlas`:

```bash
./scripts/prepare_editor_terrain_region.sh mojave_rc_field
ELODIN_RC_JET_TERRAIN=atlas elodin editor examples/rc-jet/main.py
```

The same variable selects the atlas for `run_visual_check.sh`. The generated
mesh is shifted by 528 m in local ENU so its 621.5 m orthometric surface meets
the 589.274 m ellipsoid pad. Cinematic Earth for FPV remains embedded in the
render-server.

This example ships binary geometry under `assets/` and
`model/elodin_package/` via Git LFS — run `git lfs pull` if geometry is missing
or the loader reports manifest hash mismatches.

## Quick start

Use Linux x86-64 or Apple silicon macOS and a checkout with Git LFS assets.
Build and fly in the same `nix develop` shell. In a new terminal, run
`nix develop` and `just install` again from the repository root.
The SITL build initializes the pinned `examples/rc-jet/sitl/ardupilot` git
submodule (plus its SITL sub-submodules) and creates an isolated Python
environment for `waf`.

```bash
nix develop
just install
bash examples/rc-jet/sitl/build.sh
elodin editor examples/rc-jet/main.py
```

The build stages `bin/arduplane`, `bin/rc-jet-controller`,
`lib/librc_jet_hook.so` (`.dylib` on macOS) and `bdx.parm` in
`~/.cache/rc-jet-flight/sitl`.
Set `RC_JET_RUNTIME` before both build and launch to use a different absolute
path. Rerun the build after editing the pilot, hook or SITL profile.
The gains in `sitl/bdx.parm` travel with the ArduPlane executable. The exported
aircraft contains the physics. ArduPlane reads its profile at launch, so a
change to a gain alone only requires updating the staged profile in each host.

Each flight starts in a fresh temporary directory. Set `ELODIN_RC_JET_LOG_DIR`
to retain the child-process logs and SITL files under a directory of your choice.

Run from the repository root. The simulation builds its default layout from
`bdx_schematic.py`; `visual_check.py` uses `visual_check_schematic.py`.
To explicitly select the Python layout and update it while the editor runs:

```bash
elodin editor examples/rc-jet/main.py --schematic examples/rc-jet/bdx_schematic.py
# In another terminal, using the database address printed at startup:
elodin ui watch examples/rc-jet/bdx_schematic.py --db 127.0.0.1:2240
```

Save Layout writes a KDL overlay, not the Python source. The saved-layout names
remain `bdx.kdl` and `visual_check.kdl`. The original KDL files beside the Python
modules are retained as migration references (and, for `bdx.kdl`, a Rust parser
fixture); tests compare their parsed models with the Python-generated layouts.

### Handover and telemetry

The jet starts **in the air and moving** on the scenario's trim commands.
While disarmed, ArduPlane receives a new sensor sample every physics tick
and aligns its estimator. The hook moves the mode switch from MANUAL to
FBWA after 23 simulated seconds and starts normal arm requests at 25 s.
Wait for `ArduPlane armed in FBWA, controller ready`. Only an accepted arm
request and an armed FBWA heartbeat release the sticks. Failure to arm by
45 s, disarming in flight, an unexpected mode or loss of communication stops
the simulation. After handover the pilot can change modes without restarting.
ArduPlane debounces RC8, so wait for the confirmed mode before maneuvering.
A stable request that goes unconfirmed for three simulated seconds stops the flight.

The native `pre_commit` hook starts and owns both child processes. For each
completed physics step it sends updated motion and RC inputs to ArduPlane's
stock JSON interface over loopback. The returned PWM values become the next
step's actuator commands. The simulation runs at 300 Hz and the ArduPlane
scheduler at 100 Hz. The DB records the exchange. Neither the pilot nor
ArduPlane needs a DB connection.

- `bdx.pilot` holds normalized roll, pitch, throttle and yaw. The positive
  directions are right bank, nose up, more throttle and yaw right.
- `bdx.status` reports armed, FBWA, controls live and the zero-based live tick.
- `bdx.flight_mode` reports the requested mode, the last mode confirmed by
  ArduPlane and a pending flag. In the main view the mode monitor uses
  **5 FBWA**, **4 ACRO** and **0 MANUAL**. Before the first heartbeat the
  confirmed value is −1. The mode history shows requests and acknowledgements.
- `bdx.control_commands` contains elevator, aileron and rudder in radians,
  then throttle. `bdx.control_surfaces` shows the rate-limited servo response.
- `bdx.specific_force` and `bdx.gyro` are ideal body-forward/left/up samples
  in m/s² and rad/s. Rates are relative to rotating ECEF. `bdx.airspeed` is
  the wind-relative speed in m/s. `bdx.instruments` records height above
  the flat field, the live tick index, sticks and mode fields from the preceding hook.

Interactive flights continue until stopped. A headless run defaults to 180 s.
For a repeatable 40 s session, including startup and a one-second right-bank
request two seconds after handover, run the following command.

```bash
ELODIN_NON_INTERACTIVE=1 ELODIN_MAX_TICKS=12000 ELODIN_RC_JET_SCRIPT=roll \
  elodin run examples/rc-jet/main.py
```

Scripts use live physics ticks and ignore input devices. Select `neutral`,
`roll`, `pitch`, `throttle`, `yaw`, `flyby`, `modes` or `aerobatics`. Each single-axis script adds
0.20 to its stick from 2 s up to 3 s after handover, then returns to the
demo's cruise settings. The flyby turns right, levels out and
descends gently. `modes` exercises all directed transitions, rapid cycling
and both servo stops. `aerobatics` flies an ACRO roll, recovers, rolls
inverted in MANUAL and selects FBWA again. Allow 15,000 ticks (50 simulated
seconds) for each of these longer sequences.
Set `ELODIN_RC_JET_WITNESS` to a fresh output path to record raw `flight`
samples after integration and after the hook for comparison with the
[exported model](../rc-jet-unreal/).

### LWIR reference validation

The customer Boson recording can be reduced to reproducible reference frames
and metrics without extra Python packages:

```bash
uv run python scripts/boson_ref/extract_frames.py ai-context/bdx/mnt/cvapp/data
uv run python scripts/boson_ref/compare_rgba.py /tmp/bdx.ir_cam.rgba
```

The second command expects one raw 640×512 RGBA frame exported from
`bdx.ir_cam`. The same acceptance ranges run in pytest when
`ELODIN_LWIR_FRAME` points to that file.

### Tuning the LWIR profile

Edit `boson640p.py`, then record and replay. The maneuver sim flies a fixed
level, sky, loop and straight-down sequence over the atlas terrain (generate
it first, as above) and writes
native frames, `report.json` metrics and `montage.png`. Its 300 m
straight-down `loop_down` frame is the view to compare with
`tests/data/boson_reference_metrics.json`:

```bash
D=/tmp/lwir-tune
ELODIN_LWIR_MANEUVER_OUT=$D ELODIN_DB_PATH=$D/db \
  elodin run scripts/boson_ref/lwir_maneuver_sim.py
```

Judge the look by replaying either recording in the editor, holding the
playhead for a screenshot. Delete the PNG first; the capture waits for it to
appear. The maneuver layout has an `LWIR` tab; for `main.py` record with
`ELODIN_NON_INTERACTIVE=1 ELODIN_MAX_TICKS=12000 ELODIN_RC_JET_SCRIPT=roll ELODIN_DB_PATH=...` and use
the Main View's LWIR pane.

```bash
ELODIN_SCREENSHOT=$D/loop_down.png ELODIN_SCREENSHOT_TIME=16 \
ELODIN_SCREENSHOT_DELAY=12 ELODIN_SCREENSHOT_EXIT=1 elodin editor $D/db
```

### Control mapping

Press **F6** or tap the gamepad's **right shoulder (RB/R1)** once per
selection. Both hosts start with **FBWA → ACRO → MANUAL → FBWA**.
The controller sends the selected mode with the four sticks. The shared
[bridge](sitl/README.md) translates it to ArduPlane's RC8 selector.

- **[FBWA](https://ardupilot.org/plane/docs/fbwa-mode.html)** requests bank
  and pitch angles. Centering the sticks brings the jet toward level. Bank
  is limited to 45° and pitch to −20° through +25°. Stall prevention can
  reduce available bank at low speed.
- **[ACRO](https://ardupilot.org/plane/docs/acro-mode.html)** commands roll
  and pitch rates up to 180°/s. Hold roll through a full revolution. With
  attitude locking off, centered sticks damp rotation.
- **[MANUAL](https://ardupilot.org/plane/docs/manual-mode.html)** passes
  pilot commands through ArduPlane's servo mapping. Releasing the sticks
  returns the surfaces toward trim. The pilot must recover the attitude.
  The physical travel and rate limits, engine spool, gravity and ground
  contact still apply. Throttle stays under pilot control in every mode.

Use **Left/Right** to roll, **Down/Up** for nose up/down, **A/D** or
**Q/E** for left/right rudder and **W/S** for more/less throttle. A tap
gives a fine correction. Directional keys ramp to full input over about
400 ms and smooth back to neutral on release. Throttle holds when released.
The keyboard uses X11 on Linux.

On a gamepad the right stick controls roll and pitch, the left throttle
and yaw. Set `ELODIN_RC_JET_MODE=1` to swap vertical sticks. This only
changes stick layout. To pick up throttle, move the stick within five
percentage points of the current setting (about 21% at handover).
The gamepad works without a display. In [Unreal](../rc-jet-unreal/) **C**
cycles horizon chase, aircraft chase and FPV. **R** restarts the flight.

**Watch the aero accuracy indicator.** When `bdx.aero_valid` is zero,
the aircraft keeps flying outside the model's supported envelope.
Unreal shows **OUTSIDE AERO MODEL**. Treat extreme and post-stall motion
as illustrative. The flag is separate from numerical or SITL failure.

### RadioMaster TX16S and EdgeTX USB

1. Create a simulator model with RF modules off. Set up outputs CH1
   aileron, CH2 elevator, CH3 throttle, CH4 rudder and CH5 a three-position
   switch such as SA. Use the full −100%, 0%, +100% range for the switch.
   Connect the USB data port and select
   [USB Joystick](https://manual.edgetx.org/color-radios/model-settings/model-setup/usb-joystick).
   Expose CH1–CH5 as **axes**, including the switch. In advanced joystick
   mode use X, Y, Z, rotX and rotY respectively. A button-only switch
   mapping will leave the controller waiting for axis five.
2. Find the Linux joystick node. Prefer a stable `by-id` link ending in
   `-joystick` that resolves to `jsN`, skipping `event-joystick` links.
   From the same terminal you will use to start the simulation, run

   ```bash
   ls -l /dev/input/by-id/*joystick /dev/input/js*
   export ELODIN_RC_JET_RADIO=/dev/input/js0
   export ELODIN_RC_JET_AXES=1,2,3,4,5
   "${RC_JET_RUNTIME:-${RC_JET_CACHE:-$HOME/.cache/rc-jet-flight}/sitl}/bin/rc-jet-controller" --monitor
   ```

3. Verify one control at a time. Roll right, pull back and yaw right must
   each approach +1 on their own field and center near 0. Check both ends
   of each axis. Throttle must run from 0 to 1. Switch low, middle and high
   must read FBWA, ACRO and MANUAL. Axis numbers are **one-based Linux
   joystick axes** in roll, pitch, throttle, yaw, switch order. Reorder
   them to match the monitor and negate any reversed axis. For example
   `export ELODIN_RC_JET_AXES=1,-2,3,4,-5` reverses pitch and the switch.
   Restart the monitor after changing the mapping.
4. Exit with **Ctrl+C** and start either host with the same environment.
   The radio takes priority once all five initial positions arrive. After
   FBWA arming its switch applies even if never moved. Match the current
   throttle to pick it up. Unplugging centers the directions, holds
   throttle, requests FBWA and restores keyboard/gamepad control.
   Reconnecting reads the switch afresh. Unset `ELODIN_RC_JET_RADIO`
   to disable this reader.

The tests cover simulated Linux joystick initialization, signed remapping,
priority, disconnection and reconnection. Physical TX16S validation is pending.

### Scenarios

Selected via `ELODIN_RC_JET_SCENARIO` (default `demo`):

| | `validation` | `demo` |
|---|---|---|
| Purpose | Regression anchors; CI | Interactive flying |
| Site | Death Valley floor (−60 m) so the package cruise row stays above ground | Mojave RC field (589.274 m), the `mojave_rc_field` mesh center |
| Condition | Package cruise trim row verbatim: 300 m MSL, 37.83 m/s, α 2.67°, throttle 0.2125 | ~300 m AGL over the pad (889 m MSL) at the same TAS; `ELODIN_RC_JET_ALTITUDE_M` / `ELODIN_RC_JET_SPEED_MPS` re-solve the equilibrium |

The demo solves for equilibrium at the chosen speed and altitude. Validation
retains the package cruise row and solves for the balancing elevator. Both
require a valid equilibrium. `ELODIN_RC_JET_HEADING_DEG` sets the
initial heading (default 350°). `validation` stays on the Death Valley pad
because the package cruise altitude is 300 m MSL — underground at the
Mojave field.

## Expected behavior (package anchors, not marketing)

From `elodin_model.json .performance_anchors` — the test suite reads these
from the package rather than repeating them:

- **Cruise:** ~37.8 m/s at ~21% throttle, α ≈ 2.7° (300 m).
- **Dash:** ~85 m/s level at full throttle (100 m) — note this is *below*
  the manufacturer's ">200 mph" (89.4 m/s) claim with the provisional 200 N
  engine model; treat max speed as unvalidated.
- **Stall:** ~15 m/s under the documented section-CLmax assumption
  (class C — a consequence of stated assumptions, not a validated figure).
- Validity envelope (guide §5): attached flow |α| ≤ 12°, tabulated α
  −2° to 8°, M ≤ 0.3, and Re/m near the single tabulated condition
  (2.53×10⁶). Outside any bound the physics keeps integrating unclamped
  and the `bdx.aero_valid` telemetry flag drops to 0
  (`flag_invalid_do_not_clamp`).

Fuel burns per the package propulsion map (2.21 kg aboard at spawn), total
mass updates as it burns, and an empty tank is a flameout. Thrust acts
0.044 m above the CG, so full throttle pitches the nose down slightly.

## Module architecture

```
examples/rc-jet/
├── main.py              # scenario select, ECEF world, builds the Python schematic
├── boson640p.py         # Boson+ 640 LWIR sensor-camera profile
├── bdx_schematic.py     # editor layout (terrain + GLB + sensor views)
├── terrain_schematic.py # static default / generated-atlas terrain selector
├── visual_check_schematic.py # layout for the RGBA/gray8 LWIR parity check
├── bdx.kdl              # retained migration reference and Rust parser fixture
├── visual_check.kdl     # retained migration reference for the LWIR check
├── bdx_model.py         # package loader: schema/identity/frames/SHA-256 validation
├── class_d_fallbacks.py # labeled class-D placeholder set (opt-in, logged)
├── scenario.py          # site + scenario + numerics (no aircraft data)
├── trim.py              # level-flight equilibrium solver
├── frames.py            # WGS84 geodesy + rotating-frame helpers
├── atmosphere.py        # ISA troposphere (geodetic altitude)
├── aero.py              # package aero evaluation + the one frame adapter
├── propulsion.py        # map interpolation, spool, fuel, thrust line
├── actuators.py         # rate-limited servo dynamics
├── ground.py            # geodetic ground contact
├── telemetry.py         # lat/lon/alt + local-ENU derived components
├── sim.py               # shared aircraft factory, sensors and flight batch
├── model/elodin_package/  # vendored open-air package (hash-verified unit)
├── tests/               # loader, sign-battery, trim, and closed-loop tests
├── controller/          # Rust keyboard, gamepad, EdgeTX and scripted RC input
└── sitl/                # stock ArduPlane build, simulation profile and native hook
```

Integration uses the semi-implicit integrator at 300 Hz (documented as such;
the earlier README claimed RK4 in error).

### Frame conventions

Coefficients are evaluated in the **standard aerospace frame** (X fwd,
Y right, Z down; +δe TE-down, +δa roll-right, +δr TE-left) and converted to
Elodin body axes (X fwd, Y left, Z up) in exactly one place
(`aero.adapter_body_wrench`): β, q̂, r̂ negate on the way in; F_y, τ_y, τ_z
negate on the way out. The sign battery in `tests/test_physics.py` pins
the force and moment directions. The separate SITL boundary converts the
integrated ECEF pose and velocity to local north/east/down and body vectors
to forward/right/down before encoding the JSON sample.

## Tests

```bash
uv run python -m pytest examples/rc-jet/tests -o 'pythonpath='
cargo test --locked --release -p rc-jet-controller
bash examples/rc-jet-unreal/build.sh verify
```

The first two commands exercise the plant and pilot without SITL. The last
builds the native host and runs the flight-software comparison without Unreal.

For an editor screenshot of the scripted right bank, build SITL first and
pass the pilot and capture time to the gallery command for this example only.

```bash
ELODIN_RC_JET_SCRIPT=flyby ELODIN_SCREENSHOT_TIME=34 ELODIN_SCREENSHOT_DELAY=35 \
    bash scripts/ci/screenshot_examples.sh /tmp/rc-jet-shots rc-jet
```

Both 15,000-tick scripts matched exactly between Elodin and the native
host, including repeated native runs. ArduPlane confirmed all six directed
mode transitions and the repeated selections in 0.29–0.41 s. Two 100 ms
intermediate requests were debounced. The on-board RC log showed 1213 µs
throttle through the switches. MANUAL reached both signed command limits
on each axis (25° elevator and aileron, 30° rudder). Actual surfaces reached
at least 97% of each stop during the short input pulses.

The aerobatic flight rolled 459.2° in ACRO and stayed within 5° of
inverted for 0.8 s with centered sticks in MANUAL. FBWA recovered to
0.29° bank. The simulated aircraft dropped from about 302 m to 222 m
above the field during the sequence. The check reports out-of-envelope
samples separately and rejects any nonfinite dynamics.

Python coverage includes loader rejection rules (schema/identity/frames/hash/path/symlink),
GLB contract, the sign battery, no-clamp/no-floor guards, wind invariance,
trim and dash reproduction against package anchors, propulsion monotonicity,
fuel-flow integration, thrust-line moment sign, validity flagging, ECEF
altitude hold, ground rest, post-step FLU sensor timing and KDL/Python
schematic parity (including the standalone Python entry points).

## Fidelity roadmap

The package format is stable while evidence improves (handoff §17): measured
weight/CG, bifilar inertia, hinge geometry + throws (enables the open-air
`flight_dynamics` stage to publish measured lateral/control derivatives),
and an identified engine deck each land as *regenerate package → re-vendor*,
with no loader changes. Until then this example is **analysis-correlated**,
not flight-correlated, and describes itself accordingly.

## References

- `BDX_Simulation_Whitepaper.md` — original model-structure design document
  (numeric sections superseded by the generated package; see banner within)
- `model/elodin_package/integration_guide.md` — the package's own contract
- `ai-context/bdx/Elodin_RC_Jet_Improvement_Guide.md` — the campaign guide
- [Elodin Documentation](https://docs.elodin.systems)
