import importlib.util
from pathlib import Path

import elodin as el
import jax.numpy as jnp
import numpy as np
import pytest
from elodin import egm08

DURATION = 10.0
# The semi-implicit integrator's momentum error is first order in the time step, so run finer
# than the example's 120 Hz to keep it well below the missing-torque error.
TIME_STEP = 1.0 / 960.0


@pytest.fixture
def cube_sat(monkeypatch, tmp_path):
    # main.py loads the gravity model and starts the simulation on import; skip both.
    monkeypatch.setenv("ELODIN_ASSETS", str(tmp_path))
    monkeypatch.setattr(egm08, "EGM08", lambda *args, **kwargs: None)
    monkeypatch.setattr(el.World, "run", lambda *args, **kwargs: None)
    path = Path(__file__).with_name("main.py")
    spec = importlib.util.spec_from_file_location("cube_sat_main", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "SIM_TIME_STEP", TIME_STEP)
    return module


def rotate(q, v):
    """Rotate v by the [x, y, z, w] quaternions q."""
    t = 2.0 * np.cross(q[:, :3], v)
    return v + q[:, 3:] * t + np.cross(q[:, :3], t)


def simulate(cube_sat):
    """World-frame momentum of the body and body-frame momentum of the wheels at each tick."""

    @el.system
    def command(
        tick: el.Query[el.SimulationTick], q: el.Query[cube_sat.ControlForce]
    ) -> el.Query[cube_sat.ControlForce]:
        t = tick[0] * TIME_STEP
        torque = 0.0015 * jnp.sin(jnp.array([0.5, 0.8, 1.1]) * t + jnp.array([0.0, 1.0, 2.0]))
        return q.map(cube_sat.ControlForce, lambda _: el.SpatialForce(torque=torque))

    w = el.World()
    sat = w.spawn(
        [
            el.Body(
                world_vel=el.SpatialMotion(angular=cube_sat.initial_angular_vel),
                inertia=el.SpatialInertia(2825.2 / 1000.0, cube_sat.j),
            ),
            el.C(cube_sat.ControlForce, el.SpatialForce()),
        ],
        name="sat",
    )
    wheels = [f"rw_{i}" for i in range(3)]
    for name, axis in zip(wheels, np.eye(3)):
        wheel = w.spawn(cube_sat.ReactionWheel(axis=axis), name=name)
        w.spawn(cube_sat.RWRel(el.Edge(sat, wheel)), name=f"sat_to_{name}")

    # The example's wheel systems, without gravity, so every torque on the body is internal.
    effectors = (
        command
        | cube_sat.actuator_allocator
        | cube_sat.rw_drag
        | cube_sat.saturate_force
        | cube_sat.calculate_speed
        | cube_sat.rw_effector
    )
    sys = el.six_dof(sys=effectors, integrator=el.Integrator.SemiImplicit)
    exec = w.build(sys, simulation_rate=1.0 / TIME_STEP, backend="jax-cpu")
    exec.run(round(DURATION / TIME_STEP), show_progress=False)
    df = exec.history(
        ["sat.world_pos", "sat.world_vel"] + [f"{name}.rw_ang_momentum" for name in wheels]
    )

    att = df["sat.world_pos"].to_numpy()[:, :4]
    omega = df["sat.world_vel"].to_numpy()[:, :3]
    omega_body = rotate(att * [-1.0, -1.0, -1.0, 1.0], omega)
    body = rotate(att, omega_body * np.asarray(cube_sat.j))
    # rw_ang_momentum integrates the torque on the body, so the wheels hold the opposite.
    wheels_body = -sum(df[f"{name}.rw_ang_momentum"].to_numpy() for name in wheels)
    return att, body, wheels_body


def test_wheels_conserve_angular_momentum(cube_sat):
    att, body, wheels_body = simulate(cube_sat)
    total = body + rotate(att, wheels_body)
    initial = np.linalg.norm(total[0])

    # Every wheel has to trade a good share of the momentum for the check to mean anything.
    assert np.all(np.ptp(wheels_body, axis=0) > 0.2 * initial)

    drift = np.max(np.linalg.norm(total - total[0], axis=1)) / initial
    assert drift < 0.02
