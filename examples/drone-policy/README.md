# Drone policy

A PPO policy that catches a thrown quadcopter and holds it at a hover target, trained in pure JAX
via `World.to_jax` and deployed in-graph as an `el.System` in Elodin. Each episode throws the
quadcopter from a random attitude, angular rate, velocity and offset; the controller has 5 s to
reach the target and stay inside the success tolerances for the final 1 s
([env.py](env.py), [dr.py](dr.py)). Plant, sensor and latency parameters are randomized per episode
(domain randomization, DR). The policy sees onboard-style observations: an in-graph 6-state MEKF
attitude estimate, filtered gyro, and a 30 Hz VIO stream.

Sections 1 to 6 walk through setup, defining a new drone profile, training a policy from scratch,
evaluating it, and flying it in Elodin. [Shipped Talon benchmark](#shipped-talon-benchmark) covers
the reference results, figures, and reproduce commands for the shipped Talon policy in
[policy/](policy).

## 1. Environment setup

From the repository root, enter the Nix development shell and install `elodin`, `elodin-db` and the
Python SDK:

```sh
nix develop
just install
```

Pull Git LFS assets so the 3D editor loads `assets/edu-450-v2-drone.glb`:

```sh
git lfs pull
```

All Python dependencies (`jax==0.10.0`, `numpy`, `polars`, `pytest`, `matplotlib`) are declared in
[libs/nox-py/pyproject.toml](../../libs/nox-py/pyproject.toml); no extra packages are needed.

Run the shipped Talon policy (`policy/`) to check the install:

```sh
# 3D editor: 4 thrown drones on Cranelift
DRONE_N=4 elodin editor examples/drone-policy/main.py

# Headless step-timing check (Cranelift)
DRONE_N=2 python examples/drone-policy/main.py bench --ticks 9

# Fast test suite (add --runslow for the eval harness and long parity runs)
pytest examples/drone-policy/tests
```

## 2. Layout and architecture

### Simulation loop, frames and motor order

This example builds on the rigid-body plant, mixer, rate PID and IMU models in
[examples/drone](../drone) (added to `sys.path` by [_drone_path.py](_drone_path.py)).

- **Coordinate frames:** World frame is ENU (`+X` East, `+Y` North, `+Z` Up). Body frame is FLU
  (`+X` forward, `+Y` left, `+Z` up).
- **Motor order (`Frame.QUAD_X` in [examples/drone/config.py](../drone/config.py)):** ArduPilot
  Quad-X order, 4 motors:
  - Index 0 (Motor 1): front-right (`+X, -Y`), CCW (`yaw_factor < 0`)
  - Index 1 (Motor 2): rear-left (`-X, +Y`), CCW (`yaw_factor < 0`)
  - Index 2 (Motor 3): front-left (`+X, +Y`), CW (`yaw_factor > 0`)
  - Index 3 (Motor 4): rear-right (`-X, -Y`), CW (`yaw_factor > 0`)
- **Multi-rate execution ([policy_world.py](policy_world.py)):**
  - **100 Hz policy:** runs every `TICKS_PER_STEP = 3` ticks and holds its action in between, with
    0 to 2 ticks of randomized action delay.
  - **300 Hz control and estimation:** `[policy] | estimator (mekf6) | action_apply | rate_pid_dmeas | rate_control_collective | motors.output`, followed at tick end by VIO and observation builders.
  - **900 Hz physics and IMU:** 3 inner substeps per 300 Hz tick (`fast_loop_time_step = 1/900`), running `el.six_dof(..., plant_dr.effectors, integrator=el.Integrator.SemiImplicit) | sensors.imu | telemetry.telemetry`.
  - **30 Hz VIO ([vio.py](vio.py)):** samples position, velocity and yaw every 10 ticks with
    per-episode position bias (up to 2 cm per axis), white noise (sigma up to 2 cm and 5 cm/s),
    0.5 deg yaw noise, and 0 to 6 ticks of buffer delay.
- **Observations and actions ([policy_io.py](policy_io.py)):**
  - **Actor (`PolicyObs`, 19 floats):** estimated body-frame up vector from `mekf6` (3), biased and
    40 Hz biquad-filtered gyro in rad/s body FLU (3), heading-frame VIO position error (3),
    heading-frame VIO velocity (3), clipped position-error integral `p_int` (3), previous action (4).
  - **Critic (`CriticObs`, 61 floats):** the 19 actor floats, 12 truth state values (body up vector,
    body angular velocity, heading-frame position error and velocity), and 30 normalized DR
    parameters. Truth and DR parameters never enter the actor.
  - **Action (`PolicyAction`, 4 floats in `[-1, 1]`):** body-rate setpoints `ACT_SCALE * a[0:3]`
    (`3.0, 3.0, 1.5` rad/s in body FLU) and collective
    `clip(HOVER_COLLECTIVE + COLLECTIVE_SCALE * a[3], 0.1, 1.0)`.

### Reusable Elodin RL pattern

The same train-in-JAX / deploy-in-graph architecture applies to other Elodin vehicles and control
tasks (fixed-wing, rocket TVC, rovers, manipulators) without changing the trainer:

- **Compile once with `World.to_jax` ([env.py](env.py)):** Build a 1-entity Elodin `World`, lower
  its system once via `w.to_jax(system, simulation_rate=...)`, and index component slots from
  `jax_sim.map`. `reset()` overwrites slot arrays in `state.sim` without rebuilding the world, and
  `step()` runs `TICKS_PER_STEP` inside `jax.lax.scan`, so `jit`, `vmap`, and `pmap` scale to
  thousands of parallel environments.
- **Per-entity domain randomization without re-tracing ([plant_dr.py](plant_dr.py)):** Store
  randomized physical parameters in a `transient: true` component (`DroneParams`) read inside
  `@el.map` effectors rather than baking Python constants at trace time. Mark training-only state
  `transient: true` to keep `elodin-db` logs lean during deployment.
- **In-graph multi-rate deployment ([policy_system.py](policy_system.py)):** Load exported `.npz`
  weights as `jnp` constants inside an `@el.map_seq` system and gate the forward pass behind
  `jax.lax.cond` on a phase counter so hold ticks skip inference. Using `el.map_seq` avoids
  per-entity unrolling in Cranelift (faster and avoids stack overflow at high entity counts).
- **Task vs. trainer boundary:** [ppo.py](ppo.py) and [nn.py](nn.py) are task-agnostic — they only
  require `obs_dim`, `critic_dim`, `act_dim`, `reset`, and `step`. To port to another task, replace
  the observation/action seam ([policy_io.py](policy_io.py)), reward and termination
  ([env.py](env.py)), and initial-state / DR samplers ([dr.py](dr.py)), then verify Cranelift vs.
  JAX training-env parity as in [tests/test_deploy.py](tests/test_deploy.py) (`evaluate.py e6`).

### Files

| Path | Role |
| --- | --- |
| [vehicles.py](vehicles.py) | Quadcopter `Config` profiles (`TALON_QUAD_CONFIG`) |
| [main.py](main.py) | Entry point for `elodin editor` and `bench` (`DRONE_*` env vars) |
| [policy/](policy) | Shipped Talon policy (`policy.npz` and `config.json`) |
| [policy_world.py](policy_world.py) | Activates `Config.GLOBAL`; builds the 300/900 Hz world and reset state |
| [policy_system.py](policy_system.py) | Wraps a policy or baseline as an `el.System` and builds the editor schematic |
| [policy_io.py](policy_io.py) | Action FIFO, hover collective/trim scaling, `rate_pid_dmeas`, actor/critic obs |
| [plant_dr.py](plant_dr.py) | Per-drone DR effectors, thrust-curve fit (`kT`, `kQ`) and `hover_trim()` |
| [dr.py](dr.py) | Domain randomization and randomized throw samplers |
| [mekf6.py](mekf6.py) | 6-state MEKF attitude estimator (`el.map_seq`) |
| [vio.py](vio.py) | 30 Hz delayed VIO position/velocity/yaw stream |
| [env.py](env.py) | Pure-JAX `DroneEnv` (`reset`, `step`, reward, termination, success window) |
| [nn.py](nn.py), [ppo.py](ppo.py) | Float32 MLPs, running observation normalization, and sharded asymmetric PPO |
| [train.py](train.py), [train_grid.sh](train_grid.sh) | Single training run CLI and multi-seed grid runner |
| [evaluate.py](evaluate.py), [eval_runs.py](eval_runs.py) | Evaluation suite, plots, `NumpyPolicy` export, and grid summaries |
| [cascade_b0.py](cascade_b0.py), [residual.py](residual.py) | Classical B0/B1 cascade baselines, gain tuner, and residual-policy wrapper |
| [bench.py](bench.py) | `DroneEnv` rollout throughput and multi-drone Cranelift vs `jax-cpu` timing |
| [_drone_path.py](_drone_path.py) | Puts [examples/drone](../drone) on `sys.path` |
| [tests/](tests) | pytest suite (`--runslow` adds eval-suite and long parity tests) |
| [docs/](docs) | Figures embedded in the benchmark section below |

## 3. Define a new drone profile from scratch

Vehicle physics use `Config` and `Control` from [examples/drone/config.py](../drone/config.py) with
`Frame.QUAD_X` (4 motors), `simulation_rate=300.0`, and `fast_loop_time_step=1.0 / 900.0` (3
physics substeps per 300 Hz tick). `plant_dr.motor_constants()` and `plant_dr.hover_trim()` derive
motor thrust/torque constants (`kT`, `kQ`), torque-free hover RPMs, hover thrust axis and trim
attitude automatically from `Config.GLOBAL`.

Follow the five steps below to add a new quadcopter profile and calibrate its hover and DR
constants.

### Step 3a: Prepare a motor thrust curve CSV

If your drone uses different motors or propellers than the stock curve, create a CSV matching
[examples/drone/motor_thrust_curve.csv](../drone/motor_thrust_curve.csv) with 1 header line and 4
comma-separated numeric columns:

```text
ESC signal (µs),Thrust (N),Torque (N·m),Motor Optical Speed (RPM)
1154.23,0.1504,-0.00033,3414
...
1853.36,9.1852,0.09330,29215
```

- `Config.thrust_curve()` resolves `motor_thrust_curve_path` relative to `examples/drone/` unless
  given an absolute path (for a file in `examples/drone-policy/`, use
  `"../drone-policy/my_thrust_curve.csv"`).
- `motors.motor_input_to_pwm` maps normalized actuator output `[0, 1]` to
  `[MOT_PWM_THST_MIN, MOT_PWM_THST_MAX]` from [examples/drone/params.py](../drone/params.py)
  (`1152.0` to `1857.5` us by default). Span that PWM range in your CSV, or update `params.py`.

### Step 3b: Add the profile in `vehicles.py`

As a worked example, add a 1.0 kg symmetric flat Quad-X profile (`EDU_450_QUAD_CONFIG`, adapted
from `EDU_450_CONFIG` in [examples/drone/main.py](../drone/main.py)) alongside `TALON_QUAD_CONFIG`
in [vehicles.py](vehicles.py):

```python
import util

EDU_450_QUAD_CONFIG = Config(
    control=Control(
        rate_pid_gains=np.array(
            [
                [0.40, 0.40, 2.50],  # P (roll, pitch, yaw)
                [0.02, 0.02, 0.02],  # I
                [0.05, 0.05, 0.01],  # D
            ]
        ),
        angle_p_gains=np.array([4.0, 4.0, 1.0]),
        motor_thrust_exponent=0.65,
        motor_thrust_hover=0.279,
        attitude_control_input_tc=0.1,
        pilot_yaw_rate_tc=0.1,
    ),
    mass=1.0,
    inertia_diagonal=np.array([0.1, 0.1, 0.2]),
    start_pos=np.array([0.0, 0.0, 2.0]),
    start_euler_angles=np.array([0.0, 0.0, 0.0]),
    motor_positions=util.motor_positions(np.pi * np.array([0.25, -0.75, 0.75, -0.25]), 0.24),
    motor_thrust_directions=np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ]
    ),
    motor_thrust_curve_path="./motor_thrust_curve.csv",
    simulation_rate=300.0,
    frame=Frame.QUAD_X,
    fast_loop_time_step=(1.0 / 900.0),
    simulation_time=30.0,
    sensor_noise=True,
)
```

`Config` and `Control` fields (`examples/drone/config.py`):

| Field | Units / Shape | Used by `drone-policy` |
| --- | --- | --- |
| `mass` | kg | Rigid-body mass (scaled by `dr.mass_scale`) |
| `inertia_diagonal` | kg m^2, `(3,)` `[Ixx, Iyy, Izz]` | Principal inertia diagonal (`Izz` clipped to `Ixx + Iyy` under DR) |
| `motor_positions` | m, `(4, 3)` body FLU | Moment arms `r` in ArduPilot `QUAD_X` order (FR, RL, FL, RR) |
| `motor_thrust_directions` | unit `(4, 3)` body FLU | Thrust/reaction-torque axes (canted motors supported via `hover_trim()`) |
| `motor_thrust_curve_path` | path relative to `examples/drone/` | Fitted for `kT`, `kQ` and interpolated for `rpm(pwm)` |
| `frame` | `Frame.QUAD_X` | Mixer allocation matrix and rotor spin signs |
| `control.rate_pid_gains` | `(3, 3)` rows `[P, I, D]`, cols `[r, p, y]` | Inner 300 Hz rate PID (`policy_io.rate_control_collective`) |
| `control.motor_thrust_exponent` | scalar in `(0, 1]` | Mixer thrust-curve linearization `y = a x^2 + (1 - a) x` |
| `control.motor_thrust_hover` | scalar in `(0, 1)` | Mixer RPY headroom calculation (`motors.motor_input_to_pwm`) |
| `control.angle_p_gains`, `attitude_control_input_tc`, `pilot_yaw_rate_tc` | `(3,)`, scalar, scalar | Required by `Control`, unused by `policy_world.system()` |
| `start_pos`, `start_euler_angles` | m `(3,)`, deg `(3,)` | Default spawn pose (overridden per episode by `dr.TARGET` and `Throw`) |
| `simulation_rate`, `fast_loop_time_step`, `simulation_time` | Hz, s, s | Keep `300.0` and `1.0 / 900.0` (`n_inner == 3`); `simulation_time` unused by `env.py` |
| `sensor_noise` | `bool` | Enables gyro/accel/mag noise in `examples/drone/sensors.py` |

### Step 3c: Select the active profile in `policy_world.py`

In [policy_world.py](policy_world.py), set your profile as the active global config at import time:

```python
vehicles.EDU_450_QUAD_CONFIG.set_as_global()
```

### Step 3d: Calibrate `HOVER_COLLECTIVE`, `COLLECTIVE_SCALE` and `HOVER_RATE_I`

Compute the hover RPM, thrust-to-weight ratio (T/W), and equilibrium hover collective for the
active profile from the repository root:

```sh
python -c '
import sys
sys.path.insert(0, "examples/drone-policy")
import numpy as np, policy_world, plant_dr, params
from config import Config

cfg = Config.GLOBAL
kt, kq = plant_dr.motor_constants()
trim = plant_dr.hover_trim()
pwm_ref, _, _, rpm_ref = cfg.thrust_curve()
max_rpm = float(np.interp(params.MOT_PWM_THST_MAX, pwm_ref, rpm_ref))
tw = 4.0 * kt * max_rpm**2 / (cfg.mass * 9.81)
order = np.argsort(rpm_ref)
hover_pwm = float(np.interp(trim.rpm.mean(), rpm_ref[order], pwm_ref[order]))
act = (hover_pwm - params.MOT_PWM_THST_MIN) / (params.MOT_PWM_THST_MAX - params.MOT_PWM_THST_MIN)
a = cfg.control.motor_thrust_exponent
hover_col = a * act**2 + (1.0 - a) * act
print(f"trim_rpm={trim.rpm.round(1)}, T/W={tw:.2f}, HOVER_COLLECTIVE={hover_col:.6f}")
'
```

For `EDU_450_QUAD_CONFIG` with the stock thrust curve, this prints:

```text
trim_rpm=[15733.9 15733.9 15733.9 15733.9], T/W=3.45, HOVER_COLLECTIVE=0.278774
```

Update the action and hover constants at the top of [policy_io.py](policy_io.py):

- `HOVER_COLLECTIVE`: set to the computed hover collective (`0.278774` for `EDU_450_QUAD_CONFIG`, vs
  `0.689509` for Talon). Set `control.motor_thrust_hover` in `vehicles.py` to match (`0.279`).
- `COLLECTIVE_SCALE`: controls collective authority per unit `a[3]`, clipped to `[0.1, 1.0]`. Set
  `1.0 - HOVER_COLLECTIVE` (`0.721`) for full throttle at `a[3] = +1`, or a smaller value (for
  example `0.35`) if a high-T/W quad is too sensitive near hover.
- `HOVER_RATE_I`: rate-PID integrator seeded at reset. Set `np.array([0.0, 0.0, 0.0])` for flat
  uncanted motors (Talon uses `[0.0, 0.1067, 0.0]` because its rear motors are canted 3.75 deg
  back).
- `ACT_SCALE`: defaults to `np.array([3.0, 3.0, 1.5])` rad/s for roll, pitch, yaw; adjust for
  higher or lower maximum angular rates.

### Step 3e: Review DR bounds, 3D mesh and baselines

- **Domain randomization ([dr.py](dr.py)):** Check two ranges for your vehicle:
  1. *Thrust margin:* Talon's full-throttle T/W is 1.33, so `dr_sample()` uses `mass_scale` in
     `U(0.9, 1.1)` and `thrust_scale` in `U(0.95, 1.05)` to keep worst-case T/W near 1.15. Higher
     T/W frames (such as `EDU_450_QUAD_CONFIG` at 3.45) support wider ranges; if you widen them,
     also update the matching `/ 0.1` (`mass_scale`) and `/ 0.05` (`thrust_scale`) divisors in
     `policy_io.dr_features()`.
  2. *Absolute disturbances:* `force` (`U(-1.0, 1.0)` N), `torque` (`U(-0.05, 0.05)` N m) and
     `drag_coeff` (`U(0.05, 0.2)`) are in absolute SI units. Scale them down for a sub-500 g micro
     quad or up for a heavy-lift frame, and update their matching normalization divisors in
     `policy_io.dr_features()`.
- **3D visual mesh ([policy_system.py](policy_system.py)):** `build_schematic()` renders
  `assets/edu-450-v2-drone.glb` with animated `Rotor_1`..`Rotor_4` joints. To use a custom `.glb`
  placed in `assets/`, change `ui.glb("edu-450-v2-drone.glb")` (and drop `animate=[...]` if the
  mesh does not define those rotor joint names).
- **Classical baselines and residual training ([cascade_b0.py](cascade_b0.py), optional):**
  `B0_GAINS` and `B0_DR_GAINS` are tuned for Talon. Pass `--baselines ""` to `evaluate.py` when
  evaluating a from-scratch PPO policy on a new vehicle. To build a tuned classical reference or
  train with `--residual dr`, run the B0 tuner on your profile:
  ```sh
  XLA_FLAGS=--xla_force_host_platform_device_count=8 \
      python examples/drone-policy/cascade_b0.py tune --estimator mekf6 --dr 1 --log /tmp/b0_dr.jsonl
  python examples/drone-policy/cascade_b0.py select /tmp/b0_dr.jsonl --dr 1
  ```

## 4. Train a new policy

Run all commands below from the repository root.

### Smoke check

Run a 2-iteration smoke test (about 11 s on CPU) to check that your profile compiles, steps with
zero non-finite states, and writes checkpoints:

```sh
python examples/drone-policy/train.py --estimator mekf6 \
    --iters 2 --num-envs 64 --steps 8 --devices 1 \
    --final-eval 1,1 0,1 --final-eval-envs 64 \
    --out examples/drone-policy/runs/my_drone_smoke
```

Confirm `"nonfinite_steps": 0` in the printed JSON lines and that
`examples/drone-policy/runs/my_drone_smoke/` contains `policy.npz`, `config.json`, `log.jsonl` and
`final_eval.json`.

### Fast iteration (`--quick`) and full training

For a quick learning check (500 iterations, 100-iteration curriculum):

```sh
python examples/drone-policy/train.py --quick --devices 8 \
    --eval-every 100 --eval-envs 512 \
    --out examples/drone-policy/runs/my_drone_quick
```

For a full 8000-iteration run (the recipe behind the shipped Talon policy; about 40 min on a
16-core x86 host at 120k to 130k env steps/s):

```sh
python examples/drone-policy/train.py --estimator mekf6 --dr curriculum --throw curriculum \
    --curriculum-iters 300 --iters 8000 --num-envs 1024 --steps 32 --devices 8 \
    --eval-every 100 --eval-envs 1024 --final-eval 1,1 0.5,1 0,1 --final-eval-envs 4096 \
    --final-eval-seed 20011 --lr 1.5e-4 --lr-end 3e-5 --ent-coef 1e-3 \
    --init-std 0.1,0.1,0.1,0.2 --in-tol-weight 0.25 --critic-head-gain 0.01 \
    --actor-warmup 20 --seed 0 --out examples/drone-policy/runs/my_drone_s0
```

### Key `train.py` flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `--estimator` | `mekf6` | Attitude source for actor: `mekf6`, `truth`, or `mekf18` |
| `--iters` | `1500` (`500` with `--quick`) | Total PPO iterations (`num_envs * steps` env steps each) |
| `--num-envs`, `--steps` | `1024`, `32` | Parallel envs and rollout horizon per iteration (32,768 env steps/iter) |
| `--devices` | `1` | XLA host CPU devices to shard rollouts across (`num_envs % devices == 0`) |
| `--dr`, `--throw` | `curriculum`, `curriculum` | `curriculum` (ramps `0 -> 1` over `--curriculum-iters`) or `0` |
| `--curriculum-iters` | `300` (`100` with `--quick`) | Iterations over which DR and throw scales ramp from 0 to 1 |
| `--nominal` | off | Shortcut for `--dr 0 --throw curriculum` |
| `--lr`, `--lr-end` | `3e-4`, `3e-5` | Linear learning-rate decay over `--iters` (`1.5e-4` in the 8000-iter recipe) |
| `--ent-coef` | `1e-3` | Gaussian policy entropy bonus weight |
| `--init-std` | `0.1,0.1,0.1,0.2` | Initial action std (`p,q,r,collective`) or one scalar |
| `--in-tol-weight` | `0.25` (`env.IN_TOL_BONUS`) | Per-step reward bonus while inside all 4 success tolerances |
| `--actor-head-gain`, `--critic-head-gain` | `0.01`, `1.0` | Orthogonal output-layer init gains (`0.01` critic gain in the 8000-iter recipe) |
| `--actor-warmup` | `0` | Initial iterations with actor frozen while critic trains (`20` in the 8000-iter recipe) |
| `--eval-every`, `--eval-envs` | `0`, `1024` | Run deterministic eval every N iterations and log `eval_*` fields |
| `--final-eval`, `--final-eval-envs`, `--final-eval-seed` | `1,1 0,1`, `2048`, `10007` | Deterministic end-of-run evaluation pairs `(dr, throw)` |
| `--residual`, `--residual-scale` | off, `0.3` | Train residual over `cascade_b0` (`dr` or `nominal` gains) |
| `--seed`, `--out` | `0`, `examples/drone-policy/runs/<tag>_s<seed>` | PRNG seed and output directory |

### Outputs and checkpoints

By default, runs write to `examples/drone-policy/runs/` (git-ignored) unless `--out` is set. Each
run directory contains:

- `policy.npz`: actor MLP weights (`actor_w*`, `actor_b*`), `log_std`, and frozen observation
  normalization (`obs_mean`, `obs_std`, `obs_clip`), plus base-controller arrays for `--residual`
  runs. Saved atomically every 100 iterations (`CHECKPOINT_EVERY = 100`) and at completion.
- `config.json`: full `PPOConfig`, estimator name, curriculum settings, iteration count and env
  steps. `policy_system.load()` reads `estimator` from this file automatically.
- `log.jsonl`: one JSON line per iteration with `mean_return`, `success_rate`, `terminated_rate`,
  `approx_kl`, `entropy`, `value_loss`, `explained_var`, `nonfinite_steps`, `steps_per_s` and any
  periodic `eval_*` metrics.
- `final_eval.json`: deterministic evaluation summary at each `--final-eval` `(dr, throw)` pair.

To run multiple seeds or configs in parallel, see [train_grid.sh](train_grid.sh) and
[eval_runs.py](eval_runs.py).

## 5. Test, evaluate, fly and visualize

### Evaluate offline and plot (`evaluate.py`)

Run a quick evaluation and generate plots for a single run (pass `--baselines ""` when skipping the
Talon cascade baselines):

```sh
python examples/drone-policy/evaluate.py e1 plots --quick --devices 1 \
    --runs examples/drone-policy/runs/my_drone_smoke \
    --baselines "" \
    --out examples/drone-policy/results/my_drone_smoke
```

For a full held-out evaluation (4096 deterministic episodes at `(1, 1)`, `(0.5, 1)` and `(0, 1)`),
drop `--quick` and set `--devices 8`; replace `e1 plots` with `all` to run every section:

- `e1`: held-out success, crash rate, return and termination causes across `(1, 1)`, `(0.5, 1)`, `(0, 1)`.
- `e3`: nominal hover RMS position and tilt error at `(0, 0)` over the last 2 s.
- `e9`: control smoothness (PWM diff std and mean squared action change) at `(1, 1)`.
- `e2`: out-of-distribution slices (action delay, VIO delay, `motor_tau`, thrust spread).
- `e4`: unseen severe perturbations (`motor_tau` 0.2 s, thrust spread +-15%, `kq_scale` 2.5, wind 4 m/s, alone and combined).
- `e5`: cross-estimator gap (`mekf6` vs `truth`).
- `e8`: standalone `NumpyPolicy` parity vs JAX float64 and single-call latency.
- `e6`: in-graph deploy parity on Cranelift and `jax-cpu` against the JAX training env, plus world step timing.
- `e10`: training rollout throughput (env steps/s and simulated flight hours per wall minute).
- `plots`: writes `heldout_bars.png`, `e2_ood.png`, `e4_unseen.png` and `learning_curves.png`.

`evaluate.py` writes `summary.md` (Markdown tables), `results.json` (raw numbers and protocols),
`heldout_episodes.npz` (per-episode outcomes) and the PNGs into `--out`.

**Episode metrics ([env.py](env.py)):**

- **Episode length:** 500 policy steps (5.0 s at 100 Hz).
- **Success:** no early termination, and on every one of the final 100 policy steps (the last 1.0 s)
  all four criteria hold: position error `< 0.15 m`, speed `< 0.25 m/s`, tilt `< 10 deg`, and
  angular rate `< 0.5 rad/s`.
- **Termination (crash):** triggered if tilt `> 80 deg`, position error `> 4.0 m`, altitude
  `z < 0.3 m`, angular rate `> 15.0 rad/s`, or any state becomes non-finite. `evaluate.py` breaks
  terminations down by first cause (`nonfinite`, `tilt`, `omega`, `z_low`, `pos_far`).
- **Intervals:** single runs report Wilson 95% intervals (episode noise only); multi-seed groups
  report t 95% intervals across training seeds.

### Fly in the Elodin sim and 3D editor (`main.py`)

Point `DRONE_POLICY` at your run directory (or a `policy.npz` path, or a baseline id such as
`b0-dr` or `b1-dr`) and launch the 3D editor:

```sh
# 3D editor: animated rotors plus world_pos and policy_action graphs
DRONE_N=4 DRONE_POLICY=examples/drone-policy/runs/my_drone_s0 \
    elodin editor examples/drone-policy/main.py
```

Run the same in-graph world headlessly to check compilation and step speed:

```sh
DRONE_N=2 DRONE_POLICY=examples/drone-policy/runs/my_drone_s0 \
    python examples/drone-policy/main.py bench --ticks 1500
```

Environment variables read by [main.py](main.py):

| Variable | Default | Meaning |
| --- | --- | --- |
| `DRONE_POLICY` | `examples/drone-policy/policy` | Run directory, `policy.npz` path, or baseline (`b0-nominal`, `b0-dr`, `b1-nominal`, `b1-dr`) |
| `DRONE_N` | `16` | Number of thrown drones spawned in one world |
| `DRONE_SEED` | `0` | PRNG seed for episode DR draws and throws |
| `DRONE_DR` | `1` | Plant/sensor/latency DR scale (`0` = nominal plant, `1` = full DR) |
| `DRONE_THROW` | `1` | Initial throw scale (`0` = hover trim at target, `1` = full throws) |
| `DRONE_ESTIMATOR` | policy's `config.json` (`mekf6` fallback) | Override estimator (`mekf6`, `truth`, `mekf18`) |
| `ELODIN_BACKEND` | `cranelift` | Simulation backend (`cranelift` or `jax-cpu`) |
| `ELODIN_INTERACTIVE` | unset (`0`) | Set automatically to `1` by `elodin editor` (keeps the editor open at tick 1500) and `0` by `elodin run` |

In the editor, [policy_system.py](policy_system.py) opens a 3D viewport aimed at the hover target
`(0, 0, 2)` m alongside live `world_pos` and `policy_action` plots, with each drone rendered using
`edu-450-v2-drone.glb` and rotor joints animated from `motor_rotation`.

### Standalone NumPy inference and benchmarks

To run a trained `policy.npz` without JAX or Elodin (for example in an external Python harness):

```python
import sys

sys.path.insert(0, "examples/drone-policy")

import numpy as np
from evaluate import NumpyPolicy

policy = NumpyPolicy(np.load("examples/drone-policy/runs/my_drone_s0/policy.npz"))
action = policy(obs_19)  # float64[4] in [-1, 1]
```

To benchmark training rollout speed or multi-drone in-graph world speed:

```sh
python examples/drone-policy/bench.py --batch 256,1024 --devices 8
python examples/drone-policy/bench.py --world 1,4,16 --ticks 1500 \
    --policy examples/drone-policy/runs/my_drone_s0
```

### Automated tests

```sh
pytest examples/drone-policy/tests            # fast suite
pytest examples/drone-policy/tests --runslow  # adds eval-suite harness and long parity checks
```

## 6. Troubleshooting

- **New drone shoots straight up or drops immediately at hover:** `policy_io.HOVER_COLLECTIVE` and
  `control.motor_thrust_hover` are still set for Talon (`0.689509`). Run the calibration command in
  [Step 3d](#step-3d-calibrate-hover_collective-collective_scale-and-hover_rate_i) and update
  `policy_io.py` and `vehicles.py`. Set `HOVER_RATE_I` to zeros for uncanted motors.
- **`FileNotFoundError` loading a custom thrust curve CSV:** `Config.thrust_curve()` resolves
  relative paths from `examples/drone/`, not `examples/drone-policy/`. Use
  `"../drone-policy/<file>.csv"` or an absolute path.
- **Motor thrust saturates early or stays flat:** Check that your CSV's `ESC signal (µs)` column
  covers `params.MOT_PWM_THST_MIN` to `params.MOT_PWM_THST_MAX` (`1152.0` to `1857.5` us in
  `examples/drone/params.py`).
- **`hover_trim()` or `motor_constants()` returns values from the wrong vehicle:** Both functions
  use `@functools.cache` over `Config.GLOBAL`. Set the active config once at import time in
  `policy_world.py`, or call `.cache_clear()` in interactive scripts after `set_as_global()`.
- **`AssertionError: num_envs must divide over devices`:** `--num-envs` must be a multiple of
  `--devices`, and `num_envs * steps` must be divisible by `minibatches` (4).
- **`cascade_b0.py` only uses 1 CPU device:** Unlike `train.py` and `evaluate.py`, `cascade_b0.py`
  reads `jax.local_device_count()` directly; prefix it with
  `XLA_FLAGS=--xla_force_host_platform_device_count=8`.
- **3D editor shows no drone mesh:** Run `git lfs pull` from the repository root to download
  `assets/edu-450-v2-drone.glb`.
- **`World.build` fails with `db Cannot allocate memory (os error 12)` or slows down across many
  runs:** `elodin-db` maps 8 GiB of virtual address space per log (70 logs per drone here), so a
  single world fits up to 230 drones. Each `World.build` with no explicit `db_path` leaves a temp
  DB under `/tmp/.tmp*/db` (or `$TMPDIR/.tmp*/db`); remove old `.tmp*/db` directories when running
  repeated builds.
- **`pytest` fails after switching `policy_world.py` to a custom drone:** Tests in
  [tests/test_env.py](tests/test_env.py), [tests/test_deploy.py](tests/test_deploy.py) and
  [tests/test_mekf6.py](tests/test_mekf6.py) assert Talon constants and the shipped Talon
  checkpoint. Keep custom vehicle edits on a separate branch or switch `policy_world.py` and
  `policy_io.py` back to `TALON_QUAD_CONFIG` when running the regression suite.
- **`UserWarning: No artists with labels found` from `evaluate.py plots`:** Emitted when a short
  run uses `--eval-every 0` (no periodic eval curves) together with `--baselines ""`.

---

## Shipped Talon benchmark

Reference evaluation of the shipped Talon policy ([policy/](policy), S-main8k seed 2) against the
tuned B0/B1 cascade baselines. The tables and figures below were recorded on the pre-`#1027` Talon
plant (`7bfa4493` / `f2c307d0`, before `plant_dr.py` matched `examples/drone/sim.py`'s
`sign(yaw_factor)` reaction-torque scaling), so re-running [Reproduce](#reproduce) on current `main`
gives slightly different numbers.

### Results

4096 held-out episodes per scale, deterministic, with the same reset keys for every row so
controller differences are paired per episode. `(1, 1)` is full DR and throws; `(0, 1)` is the
nominal plant with full throws. [Reproduce](#reproduce) has the commands.

| controller | success at (1, 1) | crashed | vs B0-DR, paired | (0.5, 1) | (0, 1) |
| --- | --- | --- | --- | --- | --- |
| PPO, 3 seeds (S-main8k) | 0.825 [0.761, 0.889] | 0.034 | +0.099 [+0.035, +0.163] | 0.949 | 0.961 |
| PPO, shipped seed (S-main8k_s2) | 0.841 [0.830, 0.852] | 0.038 | +0.115 +- 0.007 | 0.955 | 0.966 |
| B1-DR: B0-DR fed true state | 0.810 [0.798, 0.822] | 0.081 | +0.084 +- 0.005 | 0.953 | 0.975 |
| B0-DR: cascade tuned under DR | 0.727 [0.713, 0.740] | 0.106 | reference | 0.912 | 0.939 |
| B0 nominal: tuned on the nominal plant | 0.577 [0.562, 0.592] | 0.080 | -0.150 +- 0.007 | 0.880 | 0.962 |

The 3-seed row gives t 95% intervals over seeds (seed SD 0.026). Single runs give Wilson 95%
intervals (episode noise only), and `+-` is the standard error of the paired difference. Crashed
means terminated at `(1, 1)`: the drone fell too low or flew too far.

- Each seed beats B0-DR at `(1, 1)` by 0.069 to 0.115 on the same episodes. The learned policy
  crashes in 3.4% of episodes against 10.6%, under a third as often. Its other misses survive
  without holding the final window: 0.121 to 0.174 of episodes, against 0.167 for B0-DR.
- At `(0.5, 1)` the lead over B0-DR is 0.037 [0.015, 0.060]. On the nominal plant it is 0.022
  [0.000, 0.043] (0.015 [-0.004, +0.034] on fresh episodes), where B0 nominal scores 0.962, level
  with the seed mean (0.961; seeds 0.951 to 0.966).
- B1-DR runs the B0-DR gains on true attitude, rates, position and velocity. At `(1, 1)` the policy
  is within noise of B1-DR (+0.015 [-0.049, +0.079]; two seeds above, one below), and 0.005 to
  0.014 below it at the lower scales (0.013 to 0.017 on fresh episodes).
- On 4096 fresh held-out episodes (seed 31337), the 3-seed mean scores 0.822 against 0.727 for
  B0-DR (+0.096 [0.024, 0.167]), and the shipped seed scores 0.840.

![Held-out success per run at the three scales](docs/heldout.png)

### Ablations

S-main is the S-main8k recipe at 4000 iterations (0.695 at `(1, 1)`, seed SD 0.043). S-A1 and S-A2
each change one setting at the same 4000-iteration budget.

- **DR:** Trained on the nominal plant (S-A1, throws still random), the policy reaches 0.432 at
  `(1, 1)`, 0.263 below S-main [0.044, 0.481], or 0.364, 0.215 and 0.209 per seed. Every seed is
  also worse on the nominal plant it trained on, by 0.031 to 0.077.
- **Estimator in the loop:** S-A2 trains on true attitude. Flown on `mekf6` it reaches 0.320 (seeds
  0.477, 0.292, 0.190), 0.215 to 0.548 below S-main per seed. Swapping its observations from truth
  to `mekf6` alone costs 0.091 [0.026, 0.156] at `(1, 1)` and about 0.3 at the lower scales. Flown
  on truth, S-A2 still trails S-main (0.411 against 0.695). S-main8k flown on true attitude gains
  0.029 [0.018, 0.039] at `(1, 1)`, 0.013 [0.001, 0.024] at `(0.5, 1)` and 0.010 [-0.007, +0.027]
  on the nominal plant.
- **Budget:** 8000 iterations, with the learning-rate decay stretched to match, took S-main from
  0.695 to 0.825: +0.131 [0.069, 0.192] paired, 0.102 to 0.147 per seed, +0.124 on fresh episodes.
- **Residual:** A residual over B0-DR trained for 1500 iterations (R-main) scores 0.686 at `(1, 1)`
  (-0.040 [-0.118, +0.038] vs B0-DR).

![In-training success per config, 1024 episodes per point](docs/learning_curves.png)

### Robustness

E2 and E4 run at full DR on the first 1024 held-out episodes (B0-DR scores 0.741 there). The
S-main8k numbers are seed means.

- **E2, one parameter past its training range:** At 6 ticks (20 ms) of extra action delay, against
  0 to 2 in training, S-main8k drops from 0.840 at 0 ticks to 0.795 and B0-DR from 0.747 to 0.721.
  At 12 ticks (40 ms) of VIO delay (training 0 to 6), S-main8k falls from 0.848 to 0.669 (seeds
  0.605 to 0.723), level with B0-DR (0.659), while B1-DR on true position holds 0.827. At a motor
  time constant of 0.3 s (training 0.04 to 0.15 s), S-main8k scores 0.081 and B0-DR scores 0.040.
- **E4, four parameters past their training ranges, alone and together:** motor tau 0.2 s, thrust
  spread +-15%, reaction torque x2.5 and wind 4 m/s (training stops at 0.15 s, +-5%, x2 and 2 m/s).
  At 4 m/s wind, S-main8k scores 0.283 against 0.314 for B0-DR (seeds 0.242 to 0.320; B1-DR 0.348).
  With all four combined: S-main8k 0.135, B0-DR 0.131, B1-DR 0.175.

![E2: one randomized parameter pushed past its training range](docs/ood.png)

![E4: four parameters past their training ranges, alone and together](docs/unseen.png)

### Deploy parity and speed

Sim-to-sim parity of [policy_system.py](policy_system.py) against the JAX training env
(`evaluate.py e6`):

- 1 drone on Cranelift: max position difference 1.4e-5 m over 300 ticks. Over 256 held-out episodes
  of 1500 ticks, success and crash labels agree on 256 of 256 (226 successes each side), and the max
  position difference has median 8.9e-7 m, p90 3.3e-4 m and max 4.3e-3 m.
- 16 drones in one Cranelift world against 16 vectorized env episodes: 16 of 16 labels agree, median
  1.2e-6 m. The same world on `jax-cpu` stays within 7.4e-5 m of the Cranelift run.

Speed with `bench.py --world 1,2,4,8,16 --ticks 1500`: median 3-tick step (10 ms of flight) from
Elodin's profiler, without elodin-db commits (median of 3 runs):

| drones | 1 | 2 | 4 | 8 | 16 |
| --- | --- | --- | --- | --- | --- |
| Cranelift | 0.021 ms | 0.039 ms | 0.072 ms | 0.23 ms | 0.64 ms |
| jax-cpu | 1.42 ms | 1.51 ms | 1.47 ms | 1.51 ms | 1.65 ms |

1 drone runs at 467x real time on Cranelift (66x faster than `jax-cpu`), and 16 drones at 15.6x real
time (2.6x faster). With elodin-db commits, Cranelift runs at 361x and 12.5x real time.

`mekf6_update` and the policy run under `el.map_seq`, and the policy forward pass sits in a
`lax.cond` so the 2 hold ticks skip inference. Switching `el.map_seq` to `el.map` makes Cranelift
1.6 to 1.8x slower from 16 to 224 drones and overflows the default 8 MB stack at 160 drones or
more. Past 16 drones (600 ticks, DB on `/dev/shm`), Cranelift takes 1.32, 2.46, 6.94 and 8.2 ms per
step at 32, 64, 128 and 224 drones (224 with a 64 MB stack), and `jax-cpu` takes 2.02, 2.61, 4.01
and 5.75 ms: Cranelift leads up to 32 drones, the two tie at 64, and `jax-cpu` leads from 128.

`evaluate.NumpyPolicy` matches the JAX float64 forward pass to 1.0e-15 in a median 5.8 us per call
(p99 10.7 us, `evaluate.py e8`). Training rollout throughput (`evaluate.py e10`): 476,897 env
steps/s in a 1024-env rollout, 79.5 simulated flight hours per wall minute.

### Reproduce

Timings below are from a 16-core (32-thread) x86 machine with 8 XLA host devices per job, run from
the repository root.

**1. Shipped policy, no training (62 s):** rows 2 to 5 of the results table (`policy/` plus the 3
baselines on 4096 held-out episodes).

```sh
python examples/drone-policy/evaluate.py e1 --runs examples/drone-policy/policy \
    --out examples/drone-policy/results/shipped
```

**2. Full suite on the shipped policy (18 min):** E2, E4, E6 deploy parity and bench, E8 numpy
export, E10 throughput and plots.

```sh
python examples/drone-policy/evaluate.py all --runs examples/drone-policy/policy \
    --out examples/drone-policy/results/shipped
```

**3. Full training grids and replicate:**

```sh
# Shipped policy recipe (S-main8k seed 2): ~40 min
python examples/drone-policy/train.py --estimator mekf6 --dr curriculum --throw curriculum \
    --curriculum-iters 300 --iters 8000 --num-envs 1024 --steps 32 --devices 8 \
    --eval-every 100 --eval-envs 1024 --final-eval 1,1 0.5,1 0,1 --final-eval-envs 4096 \
    --final-eval-seed 20011 --lr 1.5e-4 --lr-end 3e-5 --ent-coef 1e-3 \
    --init-std 0.1,0.1,0.1,0.2 --in-tol-weight 0.25 --critic-head-gain 0.01 \
    --actor-warmup 20 --seed 2 --out examples/drone-policy/runs/policy_s2

# Multi-seed grids, two runs at a time ($PYTHON picks the interpreter)
GRID=t3 examples/drone-policy/train_grid.sh   # S-main, R-main: 37 min, ~/drone-policy-runs/t3
GRID=t4 examples/drone-policy/train_grid.sh   # S-main8k*, S-A1, S-A2: 2 h 10 min

# Every section and figure over all runs (~22 min)
python examples/drone-policy/evaluate.py all --runs ~/drone-policy-runs/t4 ~/drone-policy-runs/t3 \
    --e6 S-main8k_s2

# Fresh-episode replicate (259 s)
python examples/drone-policy/evaluate.py e1 --seed 31337 \
    --runs ~/drone-policy-runs/t4 ~/drone-policy-runs/t3 \
    --out examples/drone-policy/results/replicate_seed31337
```
