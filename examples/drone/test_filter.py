import filter
import jax
import jax.numpy as jnp
import numpy as np
import pytest


def measured_response(lpf, frequencies, sample_rate):
    # Drive the real recurrence with an impulse, then evaluate its Fourier sum.
    # 2048 samples cover the slowest pole used below, without an FFT-bin constraint.
    impulse = jnp.zeros(2048).at[0].set(1.0)

    def step(previous, value):
        output = lpf.apply(previous, value)
        return output, output

    _, response = jax.lax.scan(step, jnp.zeros_like(lpf.alpha), impulse)
    response = np.asarray(response)
    phase = np.exp(-2j * np.pi * np.asarray(frequencies)[:, None] * np.arange(2048) / sample_rate)
    return np.abs(phase @ response)


@pytest.mark.parametrize("sample_rate", [300.0, 900.0])
@pytest.mark.parametrize("cutoff", [5.0, 20.0, 60.0])
def test_lpf_frequency_response_matches_impulse(cutoff, sample_rate):
    lpf = filter.LPF(cutoff, sample_rate)
    frequencies = sample_rate * np.array([0.0, 0.02, 0.1, 0.25, 0.5])
    measured = measured_response(lpf, frequencies, sample_rate)
    reported = np.asarray(lpf.freq_response(jnp.asarray(frequencies), sample_rate))
    np.testing.assert_allclose(reported, measured, rtol=2e-5, atol=2e-6)


def test_lpf_zero_cutoff_has_unit_response():
    lpf = filter.LPF(0.0, 300.0)
    frequencies = jnp.linspace(0.0, 150.0, 17)
    np.testing.assert_allclose(lpf.freq_response(frequencies, 300.0), 1.0, atol=1e-6)
    np.testing.assert_allclose(measured_response(lpf, frequencies, 300.0), 1.0, atol=1e-6)


def test_lpf_frequency_response_supports_per_axis_cutoffs():
    lpf = filter.LPF(jnp.array([0.0, 20.0, 60.0]), 300.0)
    frequencies = np.array([0.0, 20.0, 100.0, 150.0])
    reported = np.asarray(lpf.freq_response(jnp.asarray(frequencies[:, None]), 300.0))
    np.testing.assert_allclose(
        reported, measured_response(lpf, frequencies, 300.0), rtol=2e-5, atol=2e-6
    )
