import importlib.util
from pathlib import Path

import elodin as el
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from elodin import egm08

DURATION = 10.0
# The semi-implicit integrator's momentum error is first order in the time step, so run finer
# than the example's 20 Hz to keep it well below the missing-torque error.
TIME_STEP = 1.0 / 960.0


class SetupDone(Exception):
    pass


@pytest.fixture
def cube_sat(monkeypatch):
    def stop(*args, **kwargs):
        raise SetupDone

    path = Path(__file__).with_name("main.py")
    spec = importlib.util.spec_from_file_location("cube_sat_pysim_main", path)
    module = importlib.util.module_from_spec(spec)
    # main.py loads the gravity model, then steps and plots on import. Skip the gravity model
    # and stop at to_jax, when all the systems are defined.
    with monkeypatch.context() as m:
        m.setattr(egm08, "EGM08", lambda *args, **kwargs: None)
        m.setattr(el.World, "to_jax", stop)
        with pytest.raises(SetupDone):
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
    for i, axis in enumerate(np.eye(3)):
        wheel = w.spawn(cube_sat.ReactionWheel(axis=axis), name=f"rw_{i}")
        w.spawn(cube_sat.RWRel(el.Edge(sat, wheel)), name=f"sat_to_rw_{i}")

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
    sim = w.to_jax(sys, simulation_rate=1.0 / TIME_STEP)

    def step(state, _):
        state = sim.step_fn(state)
        names = ("world_pos", "world_vel", "rw_ang_momentum")
        return state, [sim.get(state, name) for name in names]

    _, history = jax.lax.scan(step, sim.state, length=round(DURATION / TIME_STEP))
    pos, vel, ang_momentum = map(np.asarray, history)

    att = pos[:, :4]
    omega_body = rotate(att * [-1.0, -1.0, -1.0, 1.0], vel[:, :3])
    body = rotate(att, omega_body * np.asarray(cube_sat.j))
    # rw_ang_momentum integrates the torque on the body, so the wheels hold the opposite.
    wheels_body = -ang_momentum.sum(axis=1)
    return att, body, wheels_body


def test_wheels_conserve_angular_momentum(cube_sat):
    att, body, wheels_body = simulate(cube_sat)
    total = body + rotate(att, wheels_body)
    initial = np.linalg.norm(total[0])

    # Every wheel has to trade a good share of the momentum for the check to mean anything.
    assert np.all(np.ptp(wheels_body, axis=0) > 0.2 * initial)

    drift = np.max(np.linalg.norm(total - total[0], axis=1)) / initial
    assert drift < 0.02
