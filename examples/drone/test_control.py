from types import SimpleNamespace

import control
import elodin as el
import jax.numpy as jnp
import numpy as np
import params
import pytest
import sensors
from config import Config


@pytest.mark.parametrize("sample_rate", [60.0, 300.0, 900.0])
@pytest.mark.parametrize("cutoffs", [(20.0, 20.0, 20.0), (0.0, 10.0, 30.0)])
def test_attitude_target_filter_uses_control_sample_rate(monkeypatch, sample_rate, cutoffs):
    dt = 1.0 / sample_rate
    monkeypatch.setattr(
        Config,
        "_GLOBAL",
        SimpleNamespace(
            dt=dt,
            attitude=el.Quaternion.identity(),
            control=SimpleNamespace(angle_p_gains=jnp.array([4.0, 4.0, 1.0])),
        ),
    )
    for name, cutoff in zip(["ATC_RAT_RLL_FLTT", "ATC_RAT_PIT_FLTT", "ATC_RAT_YAW_FLTT"], cutoffs):
        monkeypatch.setattr(params, name, cutoff)

    # Aligned, stationary body and attitude target isolate the target filter:
    # the unfiltered body-rate command equals the fixed feedforward rate.
    target = np.array([0.2, -0.3, 0.4])
    previous = np.array([-0.2, 0.1, -0.1])
    world = el.World()
    world.spawn(
        [
            el.Body(world_pos=el.SpatialTransform(angular=el.Quaternion.identity())),
            sensors.IMU(),
            control.AttitudeController(
                euler_rate_target=jnp.asarray(target), ang_vel_sp=jnp.asarray(previous)
            ),
        ],
        name="drone",
    )
    sim = world.build(control.attitude_control, simulation_rate=sample_rate, backend="jax-cpu")
    sim.run(4)
    actual = np.asarray(
        sim.history(["drone.ang_vel_setpoint"])["drone.ang_vel_setpoint"].to_list()
    )[-4:]

    # Independently evaluate the first-order step response, including state
    # retention and the documented 0 Hz bypass, rather than reusing filter.LPF.
    alpha = np.array([dt / (dt + 1.0 / (2.0 * np.pi * f)) if f else 1.0 for f in cutoffs])
    steps = np.arange(1, 5)[:, None]
    expected = target + (previous - target) * (1.0 - alpha) ** steps
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
