import jax
import jax.numpy as jnp
import jax.random as rng
import numpy as np
import pytest
from sensors import Noise


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_bias_innovations_are_independent_of_measurement_noise(dtype):
    noise = Noise(314, 0, 0.001, 0.001)
    zero = jnp.zeros(3, dtype=dtype)
    dt = 1.0 / 900.0

    @jax.jit
    @jax.vmap
    def draws(tick):
        return noise.sample(zero, zero, tick), noise.drift_bias(zero, tick, dt)

    measurement, drift = draws(jnp.arange(4096, dtype=jnp.uint32))
    # Compare standardized innovations, not the accumulated bias. Reusing the
    # same normal draw gives correlation 1 even though the drift is dt-scaled.
    standardized = np.stack(
        [
            np.asarray(measurement).ravel() / np.sqrt(0.001),
            np.asarray(drift).ravel() / (np.sqrt(0.001) * dt),
        ]
    )
    np.testing.assert_allclose(standardized.mean(axis=1), 0.0, atol=0.04)
    np.testing.assert_allclose(np.cov(standardized), np.eye(2), atol=0.04)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_measurement_noise_preserves_existing_seeded_sequence(dtype):
    seed, device, tick = 123, 2, 17
    measurement = jnp.array([1.0, -2.0, 0.5], dtype=dtype)
    bias = jnp.array([0.1, 0.2, -0.1], dtype=dtype)
    key = rng.fold_in(rng.fold_in(rng.key(seed), device), tick)
    expected = measurement + jnp.sqrt(0.001) * rng.normal(key, (3,), dtype=dtype) + bias
    actual = Noise(seed, device, 0.001, 0.001).sample(measurement, bias, tick)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_noise_streams_are_repeatable_and_vary_with_seed_device_and_tick(dtype):
    zero = jnp.zeros(3, dtype=dtype)

    @jax.jit
    def draws(seed, device, tick):
        noise = Noise(seed, device, 0.001, 0.001)
        return noise.sample(zero, zero, tick), noise.drift_bias(zero, tick, 1.0 / 900.0)

    first = draws(123, 0, 17)
    for expected, repeated in zip(first, draws(123, 0, 17)):
        np.testing.assert_array_equal(expected, repeated)
    for args in [(124, 0, 17), (123, 1, 17), (123, 0, 18)]:
        for previous, changed in zip(first, draws(*args)):
            assert not np.array_equal(previous, changed)
