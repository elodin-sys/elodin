import jax.numpy as jnp
import numpy as np
from motors import integrate_rotation
from schematic import build


def test_real_rpm_unwrapped_phase_and_opposite_spin():
    # 15,600 RPM is 260 revolutions per second, including at low telemetry rates.
    result = integrate_rotation(
        jnp.zeros(4), jnp.full(4, 15600.0), 0.01, jnp.array([-0.5, -0.5, 0.5, 0.5])
    )
    np.testing.assert_allclose(result, [936, 936, -936, -936])


def test_stopped_motor_holds_phase_and_each_motor_uses_its_own_rpm():
    phase = jnp.array([900.0, -30.0, 720.0, -900.0])
    result = integrate_rotation(
        phase, jnp.array([0.0, 600, 1200, 1800]), 0.1, jnp.array([-0.5, -0.5, 0.5, 0.5])
    )
    np.testing.assert_allclose(result, [900, 330, 0, -1980], atol=1e-12)


def test_only_edu_asset_binds_rotor_joints():
    edu = build(drone_glb="edu-450-v2-drone.glb").emit_kdl()
    talon = build().emit_kdl()
    for i in range(4):
        assert f"Rotor_{i + 1}" in edu
        assert f"drone.motor_rotation[{i}]" in edu
        assert f"Rotor_{i + 1}" not in talon


def test_stopped_phase_is_recorded_every_tick(monkeypatch, tmp_path):
    # Sparse zero samples would interpolate through a stopped interval on restart.
    from types import SimpleNamespace

    import elodin as el
    import motors
    from config import Config, Frame

    monkeypatch.setattr(
        Config,
        "_GLOBAL",
        SimpleNamespace(
            fast_loop_time_step=1.0 / 900.0,
            frame=Frame.QUAD_X,
        ),
    )
    world = el.World()
    world.spawn(motors.Motors(), name="drone")
    executor = world.build(
        motors.update_rotation, simulation_rate=300.0, db_path=str(tmp_path / "stopped-phase")
    )
    executor.run(3)
    recorded = executor.history(["drone.motor_rotation"])
    assert len(recorded) == 4
    np.testing.assert_array_equal(
        np.array(recorded["drone.motor_rotation"].to_list()), np.zeros((4, 4))
    )
