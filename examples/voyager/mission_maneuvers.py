"""Estimate and apply Voyager maneuvers from short SPICE velocity windows."""

from itertools import pairwise

import numpy as np
import spiceypy as spice
from mission_dynamics import BODIES, GIANT_HARMONICS, state

# Dates from the NASA/JPL Saturn encounter reports and mission histories.
MANEUVERS = {
    -31: [
        ("TCM-5", "1979-04-09"),
        ("TCM-7", "1979-12-13"),
        ("TCM-8", "1980-10-10"),
        ("TCM-9", "1980-11-06"),
    ],
    -32: [("B-5", "1979-07-10"), ("B-8", "1981-07-19"), ("B-9", "1981-08-18")],
}


def velocity_residuals(probe, edges, acceleration, mass, sun, bodies, harmonics):
    middle = (edges[:-1] + edges[1:]) / 2
    reference = np.array([state(probe, epoch)[3:] for epoch in edges])
    prediction = []
    for et in middle:
        position = state(probe, et)[:3]
        sources = np.array([state(body, et)[:3] for body in bodies])
        poles = np.array(
            [spice.pxform(frame, "ECLIPJ2000", et)[:, 2] for _, frame, *_ in harmonics]
        )
        prediction.append(np.asarray(acceleration(position, sources, poles, mass, sun)))
    return np.diff(reference, axis=0) - np.diff(edges)[:, None] * np.asarray(prediction)


def same_segment_intervals(probe, edges):
    segments = [spice.spksfs(probe, epoch, 100) for epoch in edges]
    return np.array(
        [
            left[0] == right[0] and np.array_equal(left[1], right[1])
            for left, right in pairwise(segments)
        ]
    )


def estimate_event(
    probe,
    date,
    acceleration,
    mass,
    sun,
    *,
    skip_segment_boundaries=False,
    bodies=BODIES,
    harmonics=GIANT_HARMONICS,
    half_window_seconds=None,
    minimum_peak_mps=0.01,
    sample_seconds=120,
):
    anchor = spice.utc2et(date)
    left, right = (-6 * 3600, 36 * 3600)
    if half_window_seconds is not None:
        left, right = -half_window_seconds, half_window_seconds
    edges = anchor + np.arange(left, right + 1, sample_seconds)
    middle = (edges[:-1] + edges[1:]) / 2
    residual = velocity_residuals(probe, edges, acceleration, mass, sun, bodies, harmonics)
    norms = np.linalg.norm(residual, axis=1)
    if skip_segment_boundaries:
        norms[~same_segment_intervals(probe, edges)] = 0
    peak = np.argmax(norms)
    if norms[peak] < minimum_peak_mps:
        return None
    # Keep the samples around the strongest local signature. Omit background drift.
    threshold = max(min(0.001, minimum_peak_mps), 0.015 * norms[peak])
    first, last = peak, peak + 1
    while first > 0 and norms[first - 1] >= threshold:
        first -= 1
    while last < len(norms) and norms[last] >= threshold:
        last += 1
    weights = norms[first:last]
    return {
        "epoch": float(np.average(middle[first:last], weights=weights)),
        "interval_utc": [spice.et2utc(edges[i], "ISOC", 0) for i in (first, last)],
        "delta_v": residual[first:last].sum(axis=0).tolist(),
        "peak_residual_mps_per_sample": float(norms[peak]),
    }


def impulse(y, dv):
    return y + np.r_[np.zeros(3), dv]


def fit_transfer(
    advance,
    initial,
    start,
    times,
    target,
    goal,
    initial_delta=None,
    *,
    position_tolerance_m=25,
    velocity_tolerance_mps=0.001,
    epsilon=0.1,
    max_iterations=5,
):
    """Use two velocity changes to match a target position and velocity."""
    first, second = times
    at_first = advance({"probe": initial}, start, first)["probe"][-1][1]
    delta = np.zeros(6) if initial_delta is None else np.asarray(initial_delta).reshape(6).copy()

    def propagate(trials):
        to_second = advance(
            {f"trial{i}": impulse(at_first, dv[:3]) for i, dv in enumerate(trials)},
            first,
            second,
        )
        at_goal = advance(
            {
                name: impulse(path[-1][1], dv[3:])
                for (name, path), dv in zip(to_second.items(), trials, strict=True)
            },
            second,
            goal,
        )
        return np.array([path[-1][1] for path in at_goal.values()])

    for _ in range(max_iterations):
        final = propagate(delta[None, :])[0]
        residual = target - final
        if (
            np.linalg.norm(residual[:3]) < position_tolerance_m
            and np.linalg.norm(residual[3:]) < velocity_tolerance_mps
        ):
            return final, [
                {"utc": spice.et2utc(t, "ISOC", 0), "delta_v_eclipj2000_mps": dv.tolist()}
                for t, dv in zip(times, delta.reshape(2, 3), strict=True)
            ]
        endpoints = propagate(delta + epsilon * np.eye(6))
        jacobian = ((endpoints - final) / epsilon).T
        delta += np.linalg.solve(jacobian, residual)
    position_error = np.linalg.norm(residual[:3])
    velocity_error = np.linalg.norm(residual[3:])
    raise RuntimeError(
        f"Cruise correction did not converge ({position_error:.6f} m, {velocity_error:.6g} m/s)"
    )
