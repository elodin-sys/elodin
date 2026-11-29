from types import SimpleNamespace

import elodin as el
import jax.numpy as jnp
import motors
import numpy as np
import params
import pytest
from config import Config, Frame


@pytest.mark.parametrize(
    "yaw, expected_thrust",
    [
        (0.8, [0.0, 0.3, 0.45, 0.35]),
        (-0.8, [0.35, 0.65, 0.1, 0.0]),
        (0.0, [0.05, 0.35, 0.25, 0.15]),
    ],
)
def test_yaw_headroom_preserves_roll_pitch(monkeypatch, yaw, expected_thrust):
    # At low throttle, decreasing thrust is limited by the lower motor bound,
    # while increasing thrust is limited by the upper bound. Excess yaw must
    # be clipped before it forces the roll/pitch mix to be scaled down.
    monkeypatch.setattr(
        Config,
        "_GLOBAL",
        SimpleNamespace(
            frame=Frame.QUAD_X,
            control=SimpleNamespace(motor_thrust_hover=0.35, motor_thrust_exponent=0.65),
        ),
    )
    world = el.World()
    world.spawn(motors.Motors(motor_input=jnp.array([0.2, 0.1, yaw, 0.2])), name="motors")
    sim = world.build(motors.motor_input_to_pwm, simulation_rate=300.0, backend="jax-cpu")
    sim.run(1)
    pwm = np.asarray(sim.history(["motors.motor_pwm"])["motors.motor_pwm"].to_list())[-1]
    actuator = (pwm - params.MOT_PWM_THST_MIN) / (
        params.MOT_PWM_THST_MAX - params.MOT_PWM_THST_MIN
    )
    # Undo the thrust linearization so expected values express motor authority.
    thrust = 0.65 * actuator**2 + 0.35 * actuator
    np.testing.assert_allclose(thrust, expected_thrust, atol=1e-6)
    roll_factor, pitch_factor, _, _ = Frame.QUAD_X.motor_matrix
    np.testing.assert_allclose(thrust @ roll_factor, 0.2, atol=1e-6)
    np.testing.assert_allclose(thrust @ pitch_factor, 0.1, atol=1e-6)
    assert np.all(pwm >= params.MOT_PWM_THST_MIN - 1e-6)
    assert np.all(pwm <= params.MOT_PWM_THST_MAX + 1e-6)
