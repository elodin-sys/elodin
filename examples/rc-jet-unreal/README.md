# RC Jet in Unreal Engine

Fly the [Elodin BDX](../rc-jet/) in chase or FPV over the Mojave RC
field. Press **F6** to change flight mode and **C** to change camera.
This example takes the next step after [many-agents-cpp](../many-agents-cpp/).
It compiles a Python-authored aircraft into a Linux game and keeps stock
ArduPlane, the pilot and the parameter profile identical to the editor's.

![A BDX in level flight over the Mojave RC field](screenshots/level.png)

*Packaged Linux game, 1920 × 1080. Both screenshots use the editor's terrain
mesh in Cesium with streamed [USGS National Map imagery](https://www.usgs.gov/faqs/what-are-base-map-services-or-urls-used-national-map).
The default game streams Cesium World Terrain and Bing Maps Aerial.*

## Build the simulation

Supported hosts are Linux x86-64 (recent kernel, CMake, native C++ compiler,
system X11 and udev development libraries) and Apple silicon macOS (Xcode,
CMake), with Git LFS and the Elodin development shell.
Run these commands from the repository root. The first build initializes the
pinned [ArduPilot git submodule](../rc-jet/sitl/build.sh).

```bash
git lfs pull --include="examples/rc-jet/model/**,assets/mojave_rc_field.glb"
nix develop
just install
bash examples/rc-jet-unreal/build.sh verify
```

Use `build.sh native` to build without flying the comparisons. If using the
repository's preinstalled run shell, set `ELODIN_PYTHON` to its Python executable.
`RC_JET_CACHE` defaults to `~/.cache/rc-jet-flight`. Set it to an absolute,
dedicated build directory to relocate the generated files. Use the same value
throughout. `RC_JET_RUNTIME` can select an existing SITL directory, and
`RC_JET_PREBUILT=1` skips the firmware, controller and hook build.

Run the editor and headless demo in the same `nix develop` shell as
`just install`. In a new terminal, repeat those two steps from the repository
root. The headless trace records 40 simulated seconds including alignment.

```bash
elodin editor examples/rc-jet/main.py
cache=${RC_JET_CACHE:-$HOME/.cache/rc-jet-flight}
RC_JET_RUNTIME="$cache/sitl" ELODIN_RC_JET_SCRIPT=roll \
    "$cache/host/bin/rc-jet" 12000 "$cache/roll.csv"
```

## Package (Linux x86-64 and Apple silicon macOS)

Install Unreal Engine 5.9 outside the checkout. `build.sh` defaults `UE` to
`$HOME/.local/share/UnrealEngine-5.9.0` on Linux and
`/Users/Shared/Epic Games/UE_5.9` on macOS (set `UE` to override). Run the
packaging step in a regular terminal outside Nix, with the same `RC_JET_CACHE`
and `RC_JET_RUNTIME` if you set them. It needs rsync, unzip, curl and network
access. The [plugin bootstrap](build-cesium.sh) checks out Cesium for Unreal at
[`b91a4b1`](https://github.com/CesiumGS/cesium-unreal/commit/b91a4b1bd56ccad86a610043736c72f52f79b9ea)
and extracts the matching prebuilt native headers and static libraries
(`Linux-x86_64-Release` or `Darwin-universal-Release`) from the checksum-pinned
2.32.0 archive, then Unreal compiles both plugin modules from source.

```bash
bash examples/rc-jet-unreal/build.sh game
```

The generated project lives under `$cache/RcJet`. Edit the files in
[Unreal](Unreal/) here. Running the build again refreshes the cached sources.
The material commandlet [paint.py](paint.py) authors a two-sided paint and
canopy material for the original four BDX mesh parts. The cooker packages
that material, the sky and Cesium assets with the game.

## Launch on Linux x86-64

For real-world scenery, create a project-scoped, read-only
[Cesium ion access token](https://ion.cesium.com/tokens) with access to
Cesium World Terrain (asset 1) and Bing Maps Aerial imagery (asset 2).
Save just the token in `~/.config/rc-jet/cesium-ion-token` with permissions
`0600`, or symlink that path to a private token file outside the checkout.
The game reads it at launch. Never put credentials in the project, on the
command line or in the packaged files. Streaming needs Internet access.
Keep the Cesium credit display visible.

Use Unreal's generated `RcJet.sh` on the machine that runs the game. The
following Bash function keeps signed requests in a private directory, disables
raw log files and clears any scripted pilot left over from testing. If you
copied the package, set `game` to the directory containing `RcJet.sh`.

```bash
cache=${RC_JET_CACHE:-$HOME/.cache/rc-jet-flight}
game="$cache/package/Linux"
fly_mojave() (
    umask 077
    unset ELODIN_RC_JET_SCRIPT
    mkdir -p "$cache/unreal-user" || exit 1
    "$game/RcJet.sh" -NoDefaultLog "-UserDir=$cache/unreal-user" "$@"
)
fly_mojave
```

The default uses Unreal's display settings. The Linux package includes Vulkan
SM5 shaders. On a modern NVIDIA card, use the same command with a working
Vulkan driver. Choose a window size if you want to compare machines, for
example `fly_mojave -windowed -ResX=1920 -ResY=1080` on a modern desktop or
`fly_mojave -windowed -ResX=1280 -ResY=720` on a smaller GPU. Use an X11
session for keyboard input. Keep `$cache/unreal-user` private.

**Copying the package to another Linux machine?** The default development
shell can link `rc-jet-controller` to a loader in `/nix/store`. If the target
lacks that exact path, the controller can fail to start even when the binary
is present. To use the system loader, run
`export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=/usr/bin/cc` inside
`nix develop` before `build.sh verify`, then package outside the shell as usual.

The game launches both child processes. Python, JAX, the editor and the
database stay on the build machine. Keep the entire Linux directory together.
Use a machine compatible with the export CPU, Linux loader, GPU driver and
system libraries. This is a local Development package. Before redistributing,
review the engine, aircraft, imagery and third-party terms, including the
source and notice obligations for the separately launched GPL firmware.

### Launch on Apple silicon macOS

Packaging produces `$cache/package/Mac/RcJet.app` (Metal, arm64). Launch it with
either streamed Cesium terrain (`~/.config/rc-jet/cesium-ion-token`) or the
offline/USGS local survey fixture:

```bash
cache=${RC_JET_CACHE:-$HOME/.cache/rc-jet-flight}
"$cache/package/Mac/RcJet.app/Contents/MacOS/RcJet" -windowed -ResX=1920 -ResY=1080 \
    -NoDefaultLog "-UserDir=$cache/unreal-user"
```

Pass `"-JetFixture=$cache/fixture/tileset.json" -JetUSGS` to fly over the
local Mojave survey with streamed USGS imagery without an ion token.
On macOS, `review.py` automatically launches `Mac/RcJet.app/Contents/MacOS/RcJet`.

## Flying the jet

The jet starts airborne at trim. The game accelerates the first 23 simulated
seconds of disarmed alignment, then selects FBWA and arms normally. Wait
for the instrument strip. The orange mode label is the mode ArduPlane
**confirmed**. A separate message shows a pending request. In the scripted switch test
ArduPlane confirmed stable requests in 0.29–0.41 s.

Press **F6** or the gamepad **right shoulder (RB/R1)** to cycle in flight.

- **FBWA** commands bank and pitch with limits of 45° and −20° to +25°.
  Release the sticks for level recovery. Allow enough altitude for it.
- **ACRO** commands angular rates up to 180°/s. Hold roll for a complete
  revolution. Center the sticks to damp rotation. Attitude locking is off.
- **MANUAL** commands surfaces through ArduPlane. Centering the sticks
  returns them to trim. You can remain inverted or lose control. Throttle
  stays with the pilot through every change.

The model still applies actuator travel, slew rates, turbine spool, gravity
and ground contact. **OUTSIDE AERO MODEL** means the jet has left the
supported aerodynamic envelope. The simulation continues, but extreme and
post-stall behavior is illustrative.

Use **Left/Right** for roll, **Down/Up** for nose up/down, **W/S** for
throttle and **A/D** or **Q/E** for yaw. Tap for small corrections or hold a
direction for about 400 ms to reach full input. On a gamepad use right stick
for roll and pitch, left stick for throttle and yaw. Move the throttle through
the current setting (initially about 21%) to pick it up. **R** starts a fresh
simulation, controller and ArduPlane session, including after ground contact.
Close the game window to exit.

### Views

Press **C** to cycle independently of flight mode. **HORIZON** damps
the chase view and follows only a little of the bank. **AIRCRAFT** rotates
the entire chase camera with the airframe. **FPV** follows the body directly
from 1.2 m forward and 0.1 m above the origin with a 90° horizontal field of
view, matching the editor's RGB sensor. Only the aircraft mesh is hidden.
The instruments and Cesium credits stay visible in all three views.

### EdgeTX USB transmitter

On a TX16S use USB Joystick with CH1–CH4 mapped to aileron, elevator,
throttle and rudder. CH5 must be an axis driven by a three-position switch.
Follow the [EdgeTX setup and polarity checks](../rc-jet/#radiomaster-tx16s-and-edgetx-usb)
before flying. In the [launch shell](#launch-on-linux-x86-64) with the joystick on `js0`, run

```bash
export ELODIN_RC_JET_RADIO=/dev/input/js0
export ELODIN_RC_JET_AXES=1,2,3,4,5
"$game/RcJet/Binaries/Linux/Flight/bin/rc-jet-controller" --monitor
# After checking the five channels, exit the monitor with Ctrl+C.
fly_mojave
```

Reorder the one-based axes or use negative numbers for reversed directions.
The connected transmitter takes priority after FBWA initialization and
uses the actual low/middle/high switch position for FBWA/ACRO/MANUAL.
Unplugging centers the directional controls, keeps throttle, requests FBWA
and returns control to the keyboard and gamepad. Reconnecting reads the
current switch again. Tests used simulated joystick events. Verification
with a physical TX16S is still pending.

## How the two hosts stay in sync

[export.py](export.py) imports the [same factory and named flight batch](../rc-jet/sim.py)
as the editor. `World.export_model` emits the step and initial state.
`libelodin_model` packages them into a static library, linked into
[the flight session](cpp/flight.cpp). A small C interface separates the
game's libc++ from the host toolchain. Both the CSV runner and Unreal call
`rcjet_open`, `rcjet_step` and `rcjet_close`.

Each tick advances the model, reads the flight fields, calls the original
[native hook](../rc-jet/sitl/hook.cpp) and copies its writable columns back.
The [shared profile](../rc-jet/sitl/bdx.parm) travels with ArduPlane as
`RcJet/Binaries/Linux/Flight/bdx.parm`. A gain change needs a fresh session
with the updated profile. Re-export after aircraft or physics changes.

[The flight worker](Unreal/Source/RcJet/JetWorker.h) publishes two complete
poses for the game thread to interpolate. The camera and instruments read
that snapshot. Chaos does not integrate the aircraft. The engine tone follows
the simulated spool. At 300 Hz a physics tick is about 3.33 ms. A new frame
of rendered imagery is never a prerequisite for the next live physics tick.

[The game mode](Unreal/Source/RcJet/JetGameMode.cpp) sets the Cesium origin
from `flight.site`, uses double-precision ECEF metres, and converts body
forward and up separately. At the default site the field is 589.274 m above
the ellipsoid. The aircraft starts 300 m higher at heading 350° and about
38 m/s. Its position advances throughout alignment. The HUD height is above
the simulation's flat field. A single, asynchronous detailed terrain sample
adjusts the visual offset at the pad. Changing tile detail never changes
the physical ground surface. Distant hills are scenery, so the example
does not model hillside collisions.

![Sunlit wing reflection and Mojave ridges in the packaged game](screenshots/sun.png)

## Reproduce the checks

[verify.py](verify.py) checks both witness stages on every tick, repeats a
fresh native session and changes just `RLL_RATE_FF` in a temporary profile.
It also tests neutral flight, four pilot inputs, recovery, actuator limits
and child-process failure. On the development workstation the 12,000-tick
witnesses matched exactly in the baseline and reduced-gain pairs. Peak
aileron demand fell from 2.80° to 1.15°. The baseline bank reached 8.29°
and ended at −0.14°. See the [DataFlash measurements](../rc-jet/sitl/README.md)
for IMU, controller, airspeed and estimator timing.

The two [mode and aerobatic scripts](../rc-jet/controller/src/scenarios.rs)
also matched exactly over 15,000 ticks each and on repeated native runs.
All six directed transitions were confirmed, including a change under
stick input. Brief selections were debounced. ArduPlane held the same
throttle through the changes. ACRO produced 459.2° of continuous rotation.
With centered sticks in MANUAL, the jet stayed within 5° of inverted for
0.8 s. FBWA recovered to 0.29° bank. See the
[shared checks](../rc-jet/#tests) for travel and altitude measurements.

Run `bash examples/rc-jet-unreal/build.sh verify` locally for native parity.
The packaged checks also run locally, on a Linux machine with a Vulkan GPU
and the game package. Each invocation writes a new directory under the cache.

```bash
uv run examples/rc-jet-unreal/review.py --fps 30 --restart
uv run examples/rc-jet-unreal/review.py --fps 60
uv run examples/rc-jet-unreal/review.py --aerobatics --fps 60 --restart
uv run examples/rc-jet-unreal/review.py --fps 15 --http-delay-ms 200
```

[review.py](review.py) runs the packaged game with the shared scripted
pilot, checks the child processes, pose, terrain load and image files and
retains the original PNGs, numeric events and a JSON report. The scripted
review waits for the initial view to load before starting its flyby. It
records the simulation poses at 3, 9, 13, 19 and 23 seconds of
pilot control. The `--aerobatics` pass instead saves `fbwa`, `horizon`,
`acro`, `manual`, `aircraft` and `fpv`. It checks the actual mode and pending
flag, bank, camera roll and field of view for each pose. If a view streams slowly, the camera holds its recorded pose
until the tiles load. Physics and timing reports keep advancing. Interactive
flight always uses live poses. Inspect `level`, `bank`, `sun`, `descent` and
`gameplay` in three passes. Check geography and framing first, then shadows,
sky, paint and exposure, then the HUD, aliasing and tile transitions in motion.

The aerobatic restart check flies through the first roll and inversion before
restarting. The six images come from the fresh flight. Each pose is saved on
the simulation thread, so a slow screenshot cannot skip the next maneuver.

The frame-rate argument is a cap. Compare measured FPS and simulation
seconds per wall second between runs. The review fails if a reporting interval
deviates from real time by more than 5%. `late_pct` counts worker steps more
than one period late. `input_to_frame_ms` measures the worst delay in each
reporting interval from a changed pilot sample reaching the worker to the
game thread reading it. Device polling and display scanout add latency.
GPU memory is total device usage, including the desktop. The target is
60 fps at 1920 × 1080 on suitable hardware.

For a separate offline rendering check, [fixture.py](fixture.py) wraps the
editor's textured Mojave survey in one local 3D Tile. The generated tile
covers 46.30 × 28.52 km and lies 2.17 m below the physics pad at the origin,
including the editor's deliberate 2 m drop. This explicit test exercises the
Cesium renderer and ECEF transform. It cannot verify ion access, streamed
height, imagery attribution or level-of-detail transitions.

```bash
uv run --no-project --python "${ELODIN_PYTHON:-$(command -v python3)}" examples/rc-jet-unreal/fixture.py
uv run examples/rc-jet-unreal/review.py --fixture "$cache/fixture/tileset.json" --restart
```

For a networked test without an ion account, add `--usgs` to the fixture
review. This streams the [USGS National Map Imagery Only](https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer)
layer through a Cesium raster overlay on the local terrain. The camera and
flight software are identical. The scene shows a USGS credit. This is also
a way to fly interactively while provisioning the two ion assets.

```bash
fly_mojave "-JetFixture=$cache/fixture/tileset.json" -JetUSGS
```

## Workstation results

The packaged game ran on Linux with Unreal 5.9.0, Vulkan SM5 and a 4 GiB
Quadro K2200. Both scenery configurations were tested at 1920 × 1080.

### Cesium World Terrain and Bing Maps Aerial

The six-view aerobatics review restarted at −175.87° bank in MANUAL.
The fresh session armed in FBWA, and all six 1080p captures had confirmed
modes, visible attribution and 99.1–100% tile load. The horizon camera
rolled 7.01° during a 70.81° bank. At −175.93° bank the aircraft-relative
camera rolled −176.02°. FPV matched the body within 0.01° and used a 90°
field of view. A separate two-revolution camera sweep around each body
axis showed continuous orientation through vertical and inverted poses.

With a 60 fps cap, this run measured **20.5 fps median** (18.1–23.6),
1766 MiB peak device memory and 0.9983–1.0003× simulation speed.
The worst reporting interval had 0.066% of steps more than one tick late.
The longest observed delay from changed input sample to game-thread read
was 33.11 ms. These measurements include screenshot holds and streaming.
The Quadro did not meet the 60 fps target.

The earlier five-view scenic review also passed with visible Cesium
credits, 99–99.9% tile load, two successful FBWA handovers and
no engine errors. The pad sampled at 590.516 m above the ellipsoid,
so the game raised the rendered aircraft by 1.242 m. Physics retained its
589.274 m field elevation. The bank capture recorded 19.81° of roll.

That scenic review took 150 seconds including streaming waits, with a median
22.8 fps, 2736 MiB peak device memory use and 0.9995–1.0007× simulation
speed. These figures include held camera views and screenshot capture.

### Packaged input checks

In a separate local-terrain session, synthetic X11 key presses went through
the packaged controller. F6 selected FBWA → ACRO → MANUAL → FBWA.
ArduPlane logged RC8 at 1500 → 1900 → 1000 → 1500 µs. Holding Right
reached 2000 µs. A windowed test on a private X11 display with Mesa
software rendering verified three **C** presses selected aircraft chase,
FPV and horizon chase in order. **R** launched a second ArduPlane process
and restored FBWA after normal arming.

A simulated transmitter set to MANUAL took over after FBWA arming.
Unplugging it centered the roll input, held the current throttle and
restored FBWA. Reconnecting at the middle position selected ACRO,
and moving to the low position restored FBWA.

### Local survey with streamed USGS imagery

To reproduce the fixture results, run the following commands after
generating the survey tile.

```bash
uv run examples/rc-jet-unreal/review.py --fixture "$cache/fixture/tileset.json" --usgs --fps 60 --restart
uv run examples/rc-jet-unreal/review.py --fixture "$cache/fixture/tileset.json" --usgs --fps 30
uv run examples/rc-jet-unreal/review.py --fixture "$cache/fixture/tileset.json" --usgs --fps 15 --http-delay-ms 200
```

- **Screenshots and restart.** With a 60 fps cap the game achieved a median
  24.95 fps, with 2036 MiB peak total GPU memory use. Both sessions armed
  in FBWA and exited cleanly. With a 30 fps cap the median was 25.25 fps.
  Saving full-resolution PNGs caused visible hitches, with up to 518 ms
  between a changed pilot sample and the game thread reading it.
- **Streaming stress.** Starting with an empty Cesium cache, a 200 ms minimum
  HTTP request duration and a 15 fps cap gave a median 13.9 fps. Simulation
  speed stayed at 0.9995–1.0004×. All five captures reported 100% tile load.

The K2200 fell short of the 60 fps target. The survey's edge can be visible
near the horizon and the imagery softens on descent. A physical gamepad
disconnect and 60 fps on a faster GPU remain unverified.
