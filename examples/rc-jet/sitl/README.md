# BDX and stock ArduPlane SITL

Both the [editor example](../main.py) and the [exported host](../../rc-jet-unreal/cpp/flight.cpp)
load the same C++ step hook (`librc_jet_hook.so` on Linux x86-64, `librc_jet_hook.dylib` on
macOS arm64). ArduPlane is a separate autopilot process. The Rust controller is a separate
source of pilot requests. The hook starts both, exchanges samples, and terminates them when
the world closes.

## Build and check

Run from the Elodin repository root in the default development shell. The first
build initializes the `examples/rc-jet/sitl/ardupilot` git submodule (pinned to
[Plane-4.7.1](https://github.com/ArduPilot/ardupilot/tree/dbe792162d06cab66c3475fd5556bf7a120f119e)),
requiring GitHub, Python package index access and a Rust toolchain. Linux needs
a native GCC toolchain, X11, udev and kernel 5.9+ for process descriptors and
`close_range`. Before copying the controller to another machine, see the
[Linux linker note](../../rc-jet-unreal/README.md#launch-on-linux-x86-64).
On macOS the hook uses Xcode's Clang toolchain, `posix_spawn` and `kqueue`.

```sh
nix develop
bash examples/rc-jet/sitl/build.sh
elodin editor examples/rc-jet/main.py
```

The submodule is configured with `update = none` in `.gitmodules` so unrelated
checkouts skip ArduPilot and its MCU sub-submodules; [build.sh](build.sh) checks
out the exact pinned commit and its 7 SITL sub-submodules on demand and compiles
out-of-tree with scripting disabled. The hook includes the matching generated
MAVLink headers. The output directory defaults to `~/.cache/rc-jet-flight/sitl`.
Set `RC_JET_RUNTIME` at build and run time to select another directory. Only
`bin/arduplane`, `bin/rc-jet-controller`, `lib/librc_jet_hook.{so,dylib}` and
`bdx.parm` are needed at run time. The `waf` build directory and tool environments
under `build/` stay on the build machine.

The lifecycle check runs the exported host to a normal FBWA handover, then
interrupts each child in turn on separate runs. It verifies that both children
exit in every case, including when the host ignores SIGCHLD. The
[cross-host test](../../rc-jet-unreal/verify.py) separately checks the effect
of changing the roll rate feed-forward gain.

```sh
bash examples/rc-jet-unreal/build.sh native
uv run --no-project examples/rc-jet/sitl/verify.py
```

The optional DataFlash check uses pymavlink from the firmware build. It enables
raw IMU and full-rate attitude logs in a temporary copy of the profile. The
installed files are unchanged.

```sh
runtime=${RC_JET_RUNTIME:-${RC_JET_CACHE:-$HOME/.cache/rc-jet-flight}/sitl}
uv run --no-project --python "$runtime/build/waf-venv/bin/python" examples/rc-jet/sitl/verify.py --dataflash
```

To retain the ArduPlane console and DataFlash flight logs, set
`ELODIN_RC_JET_LOG_DIR` to a writable directory. Each run gets its own
subdirectory, parameter storage and loopback UDP ports. The default temporary
working directory is removed on normal close.

## What happens in flight

1. The 300 Hz aircraft begins at the demo scenario's solved cruising trim. It
   moves throughout startup while the stock simulated sensors and EKF3 align.
   The aircraft uses its solved commands until the flight software is ready.
   Logging starts during alignment to keep file creation out of the arm command.
2. While disarmed the autopilot initially selects MANUAL. Enabling FBWA during
   alignment lets the rate integrators accumulate error while the plant is
   still holding trim. In the demo that caused nearly 10 degrees of unwanted
   bank at handover. The hook moves RC channel 8 to FBWA after 23 simulated
   seconds. At 25 seconds it starts requesting normal MAVLink arming once per
   second, only after an FBWA heartbeat. ArduPlane retains its pre-arm checks.
3. An accepted arm command and an armed FBWA heartbeat enable the pilot. The
   first controller request has elapsed tick zero. From that point the hook
   sends roll, pitch, throttle and yaw on channels 1–4 and the pilot's mode
   selection on channel 8 of the JSON FDM receiver. ArduPlane samples this
   receiver at 50 Hz and its control loop runs at 100 Hz. Repeated servo values
   between updates are expected.
4. Every hook call takes the just-integrated ECEF world state and body FLU
   specific force and angular velocity. It converts these inputs to local
   north/east/down and body forward/right/down for stock SITL. The field's
   ellipsoid height supplies the simulation datum. No geoid correction is
   applied. Each JSON reply advances one firmware frame. The four returned
   servo PWMs become the **next** physics tick's elevator, aileron, rudder
   (radians) and throttle (0–1), upstream of the model's servo and spool delays.

The [profile](bdx.parm) belongs to this simulated BDX model and startup method.
The roll and pitch limits, channel mapping, surface signs, scaling speed,
known simulated pitot offset and solved trim all affect the result. This
example exercises stock flight software and simulated sensors. It does not
qualify real-aircraft settings or reproduce a separate embedded sensor stack.

## Mode selection and confirmation

**F6** or the gamepad's **right shoulder** cycles FBWA → ACRO → MANUAL → FBWA.
A connected [EdgeTX transmitter](../README.md) selects the mode with its
three-position switch. Its fifth joystick channel is a controller input.
The bridge always sends the resulting selection to ArduPlane on RC8.

| Selection | ArduPlane ID | RC8 pulse | Profile slot | Roll and pitch |
| --- | ---: | ---: | --- | --- |
| FBWA | 5 | 1500 µs | `FLTMODE4` | Bank up to 45°, pitch from −20° to +25°. Releasing the sticks commands level flight. |
| ACRO | 4 | 1900 µs | `FLTMODE6` | Rate targets up to 180°/s on each axis. Centered sticks request zero rates with attitude locking off. |
| MANUAL | 0 | 1000 µs | `FLTMODE1` | Direct surface commands through ArduPlane. The actuator limits and dynamics still apply. |

ArduPlane [checks the mode switch at 7 Hz](https://github.com/ArduPilot/ardupilot/blob/dbe792162d06cab66c3475fd5556bf7a120f119e/ArduPlane/Plane.cpp#L72)
and [debounces changes for 200 ms](https://github.com/ArduPilot/ardupilot/blob/dbe792162d06cab66c3475fd5556bf7a120f119e/libraries/RC_Channel/RC_Channel.cpp#L625-L656).
Rapid taps can skip an intermediate mode. Wait for **confirmed** before
starting a maneuver. A successful change queues a MAVLink heartbeat. The
hook reads its `custom_mode` from the autopilot and never infers the active
mode from stick position or servo values.

The controller and hook communicate on a private socket. For each little-endian
`u64` elapsed control tick, the controller returns 33 bytes in order, four
little-endian `f64` values (roll, pitch, throttle, yaw) followed by the one-byte
ArduPlane mode ID. Rebuild and stage both binaries together when updating.

- `bdx.flight_mode` contains **requested**, **confirmed** (−1 until the first
  heartbeat) and **pending** (1 while the two differ). During alignment the
  request reflects the startup sequence.
- `bdx.status` retains armed, FBWA, controls live and elapsed control ticks.
  Its FBWA flag clears in ACRO and MANUAL while controls remain live.
- `bdx.instruments` appends the three mode values to height, elapsed control
  ticks and the four sticks. This records the input used by the preceding
  integration step, before the hook publishes its next command.
- `bdx.aero_valid` falling to zero warns that the model is outside its
  validated envelope. The simulation continues, with illustrative accuracy.

Unplugging a transmitter returns control to the keyboard or gamepad with
centered directional inputs, retained throttle and an FBWA request. Loss of
the controller **process**, a failed JSON exchange, disarming in flight, or
an unexpected mode ends the session with an error. Once live, the hook also
fails if a steady selection remains unconfirmed or the autopilot heartbeat
is absent for more than three simulated seconds.

## Measured demo handover

In a 10,300-tick native roll test, the primary raw gyro and accelerometer
timestamps advanced by 3,333 µs over the 24–32 s window. Roll and pitch PID
records advanced by 9,999 µs. The scheduler reported 100 Hz with no long
loops in that interval. These are firmware simulation times. Stock SITL
accumulates integer microseconds, which accounts for the small difference
from the model's 300 Hz timestep. The `IMU.GHz` and `IMU.AHz` fields are
filtered rate estimates that were still settling at handover.

EKF3 began using GPS at 20.55 s. The arm record at 25.01 s showed checks
enabled and no force flag. At pilot handover the indicated airspeed was
36.21 m/s. The model's 37.79 m/s true airspeed divided by ArduPlane's
1.0441 equivalent-to-true conversion predicted 36.20 m/s. The check allows
0.5 m/s for sensor noise, filtering and differing sample times. This is a
steady-trim comparison at handover. It does not establish calibration across
the flight envelope.
