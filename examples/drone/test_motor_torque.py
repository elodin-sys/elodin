"""Regression for torque units in the original examples/drone physics."""

from pathlib import Path
from types import SimpleNamespace

import elodin as el
import jax.numpy as jnp
import motors
import numpy as np
import params
import pytest
import sim
from config import Config, Frame


@pytest.mark.parametrize("spinning", [False, True])
def test_motor_response_preserves_fitted_reaction_torque(monkeypatch, spinning):
    curve = np.loadtxt(
        Path(sim.__file__).with_name("motor_thrust_curve.csv"),
        delimiter=",",
        skiprows=1,
    ).T
    pwm_ref, thrust_ref, torque_ref, rpm_ref = curve
    pwm = np.array([1300.0, 1450.0, 1600.0, 1750.0])
    target_rpm = np.interp(pwm, pwm_ref, rpm_ref)
    previous_rpm = target_rpm if spinning else np.zeros(4)
    dt = 1.0 / 900.0
    monkeypatch.setattr(
        Config,
        "_GLOBAL",
        SimpleNamespace(
            frame=Frame.QUAD_X,
            fast_loop_time_step=dt,
            thrust_curve=lambda: curve,
        ),
    )
    world = el.World()
    world.spawn(
        [
            motors.Motors(motor_pwm=jnp.array(pwm), motor_rpm=jnp.array(previous_rpm)),
            sim.Drone(),
        ],
        name="motors",
    )
    model = world.to_jax(sim.motor_thrust_response)
    state = model.step_fn(model.state)
    actual_rpm = np.asarray(model.get(state, "motor_rpm", "motors"))
    expected_rpm = previous_rpm + dt / (dt + params.MOT_TIME_CONST) * (target_rpm - previous_rpm)
    np.testing.assert_allclose(actual_rpm, expected_rpm, rtol=1e-6)
    k_thrust = np.linalg.lstsq(rpm_ref[:, None] ** 2, thrust_ref, rcond=None)[0][0]
    k_torque = np.linalg.lstsq(rpm_ref[:, None] ** 2, torque_ref, rcond=None)[0][0]
    np.testing.assert_allclose(
        model.get(state, "thrust", "motors"), expected_rpm**2 * k_thrust, rtol=1e-6
    )
    # The CSV is a single motor's measured N*m. Quad-X allocation weights
    # encode both direction and controller normalization; only the sign applies
    # to physical rotor reaction torque. Motors 1/2 oppose motors 3/4.
    expected_torque = expected_rpm**2 * k_torque * np.array([-1.0, -1.0, 1.0, 1.0])
    np.testing.assert_allclose(model.get(state, "torque", "motors"), expected_torque, rtol=1e-6)
