# Quadcopter / Quadplane Simulation

## Simulation Coordinate System

This simulation uses a local geodetic world frame and the ["default" Elodin coordinate systems](https://docs.elodin.systems/reference/coords/) for both the body frame and the world frame:
- In body frame, (+X, +Y, +Z) axes correspond to (forward, left, up) respectively
- In world frame, (+X, +Y, +Z) axes correspond to (East, North, Up) respectively

![Coordinate System](./coordinates.png)

## Run simulation

```
elodin editor main.py
```

## Run INDI analysis notebook

```
uv run ipython kernel install --user --name=drone
uvx --from jupyter-core --with jupyter jupyter lab --notebook-dir=analysis/
```

## Estimate INDI gains

1. First the run the simulation with cascaded PID control and write relevant telemetry data (gyro, motor RPMs) to a CSV file.

```
./main.py --telemetry
```

2. Run the `estimate_indi_gains.py` script to estimate the INDI gains.

```
./analysis/estimate_indi_gains.py
```

## EDU-450 rotor animation

From the repository root, in the development shell:

```sh
elodin editor examples/drone/main.py
```

The example uses the EDU-450 quadrotor. Its asset has four named rotor nodes;
each follows its own simulated motor RPM and the frame's spin direction.
The display-only `motor_rotation` component accumulates degrees at the existing
900 Hz motor update rate (`RPM * 6` degrees/second), using the updated RPM for
each step. It does not feed back into thrust or control.

Use the editor's 0.01x playback speed to inspect blade motion. Complete turns
are retained in the recorded phase, and each joint binding defaults to linear
interpolation between covered telemetry samples without increasing the simulation
or telemetry rate. Pause and seek use the selected simulation time, not a
wall-clock animation. Normal-speed video can still alias fast-spinning blades.

Wrapping phase alone does not smooth sample-and-hold playback. At 15,600 RPM,
100 Hz telemetry advances 936 degrees per sample. For example, interpolating
modulo-360 samples at 2.5 ms produces 54 degrees instead of 234 degrees.
Modulo 36,000 postpones the discontinuity: across the 380–390 ms wrap, ordinary
interpolation at 381.25 ms is also 180 degrees off. Period-aware unwrapping at
36,000 degrees recovers this test trajectory, but still requires an interpolation
rule; storing unwrapped phase avoids that additional wrap policy.

The opt-in display metadata supports F32/F64 values of matching shape. Other
components retain sample-and-hold behavior. Missing cache coverage, absent
neighbors, unsupported types or nonfinite interpolation fall back to the held
sample. Raw data and plot histories are unchanged. Use unwrapped angles, not
values reduced modulo 360, for rotor phase interpolation. The phase also sets
`record_every_tick: true` so stopped intervals remain stationary instead of
interpolating toward a later restart.

`rig_edu450.py` reproduces the asset from the original model whose SHA-256 is
`6531909459bb28f739a97d7eaa59420429ffa59a5d112f28faeaba6af1b8bcd0`.
It partitions complete connected propeller surfaces into named nodes, preserving
the original geometry and materials. With that original file saved separately:

```sh
uv run --with numpy --with scipy examples/drone/rig_edu450.py /tmp/edu-450-original.glb assets/edu-450-v2-drone.glb
uv run --active pytest examples/drone/test_rotors.py examples/drone/test_rotor_asset.py
```

Fetch the LFS asset before running the asset test. All RPM values are simulated;
this example does not validate a physical aircraft.
