"""Run the Voyager flybys in Elodin from the first SPICE state after launch."""

import argparse
import json
from bisect import bisect_left
from functools import partial
from itertools import pairwise
from os import environ
from pathlib import Path

import jax
import matplotlib
import numpy as np
import spiceypy as spice
from mission_dynamics import (
    BODIES,
    CASES,
    DAY,
    GIANT_HARMONICS,
    angle_deg,
    distance_km,
    gm,
    gravity_acceleration,
    run_arc,
    state,
)
from mission_maneuvers import (
    MANEUVERS,
    estimate_event,
    fit_transfer,
    impulse,
    same_segment_intervals,
    velocity_residuals,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTER_ENCOUNTERS = (
    (799, "1986-01-24T17:59:47"),
    (899, "1989-08-25T03:56:36"),
)

# Reference radii and zonal coefficients from Jacobson, tabulated in
# https://doi.org/10.1088/0004-637X/726/1/15. Ephemerides come from the encounter kernels.
OUTER_GRAVITY = {
    799: ((701, 702, 703, 704, 705), "IAU_URANUS", 26_200_000.0, 0.00334129, -0.00003044),
    899: ((801,), "IAU_NEPTUNE", 25_225_000.0, 0.00340843, -0.00003340),
}


SPACECRAFT_KERNELS = {
    -31: "Voyager_1.a54206u_V0.2_merged.bsp",
    -32: "Voyager_2.m05016u.merged.bsp",
}
CRUISE_BODIES = tuple(body for body in BODIES if body != 3) + (399, 301)
DEPARTURE_BODIES = tuple(body for body in CRUISE_BODIES if body != 399) + (10,)
EARTH_HARMONIC = (399, "IAU_EARTH", 6_378_136.3, 0.00108262668, 0.0)
# Juno solution with its reference radius: https://doi.org/10.1029/2019GL086572
CRUISE_HARMONICS = (
    (599, "IAU_JUPITER", 71_492_000.0, 0.0146965063, -0.0005866085),
    GIANT_HARMONICS[1],
)
# https://naif.jpl.nasa.gov/pub/naif/VOYAGER/kernels/spk/sat337.cmt
SAT337_HARMONIC = (
    699,
    "IAU_SATURN",
    60_330_000.0,
    1.629077510246374e-2,
    -9.346909067039116e-4,
    8.990999096480436e-5,
    -1.0e-5,
)
SAT337_GM = {
    601: 2.502634343245008e9,
    602: 7.210708082152470e9,
    603: 4.122325359642318e10,
    604: 7.311565091900354e10,
    605: 1.539436457548578e11,
    606: 8.978139732536853e12,
    607: 3.713494586984268e8,
    608: 1.205100217318103e11,
    609: 5.528816816630203e8,
    699: 3.793120755506754e16,
}
# Titan's unnormalized degree-two field from Cassini tracking, in body coordinates.
# https://doi.org/10.1038/s41586-025-09818-x
TITAN_QUADRUPOLE = (
    606,
    "IAU_TITAN",
    2_575_000.0,
    1e-6
    * np.array(
        [
            [47.0765, 0.159, 0.7245],
            [0.159, -13.5655, 1.0425],
            [0.7245, 1.0425, -33.511],
        ]
    ),
)
# NEP097 reference radius and unnormalized zonal coefficients from the SPK comments.
NEPTUNE_REFERENCE_HARMONICS = (
    899,
    "IAU_NEPTUNE",
    24_764_000.0,
    3.536297303482466e-3,
    -3.595236402334314e-5,
    5.461372305640038e-7,
)
NEPTUNE_POLE_PHASES_DEG = np.array([357.7357930223, 359.9197241416, 354.8854352364, 351.9315830088])
NEPTUNE_POLE_RATES_DEG = np.array([52.41350615071, 19.49605450032, 119.2685055586, 168.6559329027])
NEPTUNE_POLE_RA_AMPLITUDES = np.array(
    [0.541673753333, -0.005651676906, -0.001080624839, 0.000093908111]
)
NEPTUNE_POLE_DEC_AMPLITUDES = np.array(
    [-0.395118858737, 0.01018167737, 0.000346585177, -0.000021984686]
)
# Satellite GMs in km³/s² from the URA182 and NEP097 SPK comments.
OUTER_MOON_GM = {
    799: {
        701: 83.43074677282458,
        702: 85.40300422326412,
        703: 222.8006351879754,
        704: 214.2098399407347,
        705: 4.105527241181560,
        715: 0.1275,
    },
    899: {
        801: 1428.495462910464,
        803: 0.008530281246540886,
        804: 0.0235887319799217,
        805: 0.1167318403814998,
        806: 0.189898503906069,
        807: 0.2548437405693583,
        808: 2.583422379120727,
    },
}

# NASA/JPL Earth-to-Jupiter maneuver dates, including candidates initially reported as planned.
# https://ntrs.nasa.gov/api/citations/19790009610/downloads/19790009610.pdf#page=13
EARLY_DATES = {
    -31: ("1977-09-11", "1977-09-13", "1977-10-29", "1979-01-29", "1979-02-20"),
    -32: ("1977-10-11", "1978-05-03", "1979-05-26", "1979-06-27"),
}
# Attitude maneuvers identified in JPL's Voyager 1 Doppler reanalysis (Table 1).
# https://ipnpr.jpl.nasa.gov/progress_report/42-121/121F.pdf#page=3
VOYAGER_1_ATTITUDE_MANEUVERS = (
    "1979-02-04T00:00",
    "1979-02-05T12:00",
    "1979-02-09T04:02",
    "1979-02-17T00:00",
    "1979-02-18T18:00",
    "1979-02-19T00:00",
    "1979-03-01T23:00",
    "1979-03-03T20:00",
)
# Millimeter-per-second signatures present in both JUP204 and JUP230.
VOYAGER_1_JUPITER_SMALL_TURNS = (
    "1979-02-16T00:00",
    "1979-02-19T05:00",
)
# Localized velocity changes in SAT337. JPL 83-53 describes the scan and pointing activities.
VOYAGER_2_SATURN_TURNS = (
    "1981-07-31T23:58",
    "1981-08-13T07:58",
    "1981-08-15T09:30",
    "1981-08-24T07:50",
    "1981-08-25T12:38",
)
# Short Saturn encounter signatures near body turns in the attitude kernel.
VOYAGER_2_SATURN_ENCOUNTER_TURNS = (
    "1981-08-26T02:38:18",
    "1981-08-26T02:46:38",
    "1981-08-26T03:07:53",
    "1981-08-26T03:25:13",
    "1981-08-26T05:24:48",
)
# Short velocity changes resolved at two sampling rates in the Voyager 2 SPKs.
# The additional January 24 and August 1/25 events also appear in URA111 or NEP081.
VOYAGER_2_OUTER_TURNS = {
    799: (
        "1986-01-07T14:52:47",
        "1986-01-22T12:08:47",
        "1986-01-24T08:41:57",
        "1986-01-24T08:54:27",
        "1986-01-24T09:02:47",
        "1986-01-24T09:15:07",
        "1986-01-24T09:22:57",
        "1986-01-24T11:48:47",
        "1986-01-24T14:08:37",
        "1986-01-24T14:54:47",
        "1986-01-24T16:34:17",
        "1986-01-24T16:53:37",
    ),
    899: (
        "1989-08-01T14:54:26",
        "1989-08-07T06:43:36",
        "1989-08-15T16:21:36",
        "1989-08-25T03:03:26",
    ),
}
# Localized velocity changes shared by URA182 and at least one earlier Uranus solution.
VOYAGER_2_URANUS_SHORT_TURNS = (
    "1986-01-24T15:07:10",
    "1986-01-24T16:13:35",
    "1986-01-24T16:16:00",
    "1986-01-24T18:08:05",
    "1986-01-25T00:07:25",
    "1986-01-25T13:00:30",
    "1986-01-26T11:58:05",
)
# Dates from encounter reports and additional candidates visible in the cruise ephemeris.
OUTER_DATES = (
    "1981-09-29",
    "1984-11-13",
    "1985-12-23",
    "1986-02-14",
    "1987-03-13",
    "1989-04-20",
    "1989-08-01",
    "1989-08-21",
)
HOLDOUT_DAYS = 30


@jax.jit
def cruise_gravity(position, sources, poles, mass, sun):
    return gravity_acceleration(
        position, sources, poles, mass, sun, CRUISE_BODIES, CRUISE_HARMONICS
    )


def cruise_maneuvers(probe):
    mass = np.array([gm(body) for body in CRUISE_BODIES])
    sun = gm(10)
    dates = (*EARLY_DATES[probe], *(date for _, date in MANEUVERS[probe]))
    if probe == -32:
        dates += OUTER_DATES
    estimates = {
        date: estimate_event(
            probe,
            date,
            cruise_gravity,
            mass,
            sun,
            skip_segment_boundaries=True,
            bodies=CRUISE_BODIES,
            harmonics=CRUISE_HARMONICS,
        )
        for date in dates
    }
    if probe == -31:
        for utc in VOYAGER_1_ATTITUDE_MANEUVERS:
            estimates[utc] = estimate_event(
                probe,
                utc,
                cruise_gravity,
                mass,
                sun,
                skip_segment_boundaries=True,
                bodies=CRUISE_BODIES,
                harmonics=CRUISE_HARMONICS,
                half_window_seconds=3600,
                minimum_peak_mps=0.0015,
            )
        for utc in VOYAGER_1_JUPITER_SMALL_TURNS:
            estimates[utc] = estimate_event(
                probe,
                utc,
                cruise_gravity,
                mass,
                sun,
                skip_segment_boundaries=True,
                bodies=CRUISE_BODIES,
                harmonics=CRUISE_HARMONICS,
                half_window_seconds=900,
                minimum_peak_mps=0.00003,
                sample_seconds=20,
            )
    else:
        for utc in VOYAGER_2_SATURN_TURNS:
            estimates[utc] = estimate_event(
                probe,
                utc,
                cruise_gravity,
                mass,
                sun,
                skip_segment_boundaries=True,
                bodies=CRUISE_BODIES,
                harmonics=CRUISE_HARMONICS,
                half_window_seconds=900,
                minimum_peak_mps=0.001,
                sample_seconds=20,
            )
        for utc in VOYAGER_2_SATURN_ENCOUNTER_TURNS:
            estimates[utc] = estimate_event(
                probe,
                utc,
                cruise_gravity,
                mass,
                sun,
                skip_segment_boundaries=True,
                bodies=CRUISE_BODIES,
                harmonics=CRUISE_HARMONICS,
                half_window_seconds=70,
                minimum_peak_mps=0.001,
                sample_seconds=5,
            )
        for body, flyby_utc in OUTER_ENCOUNTERS:
            near = spice.utc2et(flyby_utc) - 3 * DAY
            model = encounter_gravity(body, CRUISE_BODIES, CRUISE_HARMONICS)
            encounter_bodies, encounter_harmonics = model["bodies"], model["harmonics"]
            encounter_mass = np.array([gm(source) for source in encounter_bodies])
            encounter_acceleration = jax.jit(
                partial(
                    gravity_acceleration, bodies=encounter_bodies, harmonics=encounter_harmonics
                )
            )
            for utc in VOYAGER_2_OUTER_TURNS[body]:
                detailed = spice.utc2et(utc) >= near
                acceleration, masses, bodies, harmonics = (
                    (encounter_acceleration, encounter_mass, encounter_bodies, encounter_harmonics)
                    if detailed
                    else (cruise_gravity, mass, CRUISE_BODIES, CRUISE_HARMONICS)
                )
                estimates[utc] = estimate_event(
                    probe,
                    utc,
                    acceleration,
                    masses,
                    sun,
                    skip_segment_boundaries=True,
                    bodies=bodies,
                    harmonics=harmonics,
                    # The encounter turns can be only a few minutes apart.
                    half_window_seconds=180,
                    minimum_peak_mps=0.001,
                    sample_seconds=20,
                )
            if body == 799:
                for utc in VOYAGER_2_URANUS_SHORT_TURNS:
                    estimates[utc] = estimate_event(
                        probe,
                        utc,
                        encounter_acceleration,
                        encounter_mass,
                        sun,
                        skip_segment_boundaries=True,
                        bodies=encounter_bodies,
                        harmonics=encounter_harmonics,
                        half_window_seconds=70,
                        minimum_peak_mps=0.00003,
                        sample_seconds=5,
                    )
    return estimates


def estimate_cruise_acceleration(probe, cutoff):
    """Estimate steady drift using only the five days before cutoff."""
    step = 600
    edges = cutoff + np.arange(-5 * DAY, 1, step)
    mass = np.array([gm(body) for body in CRUISE_BODIES])
    residuals = velocity_residuals(
        probe, edges, cruise_gravity, mass, gm(10), CRUISE_BODIES, CRUISE_HARMONICS
    )
    valid = residuals[same_segment_intervals(probe, edges)]
    if not len(valid):
        raise RuntimeError("No continuous SPICE samples before the cruise cutoff")
    return tuple(np.median(valid, axis=0) / step)


def fit_cruise_arc(advance, probe, cutoff, burns):
    """Estimate the cutoff state and acceleration from one continuous coast."""
    start = max(
        cutoff - 5 * DAY,
        max((epoch + 3600 for epoch in burns if epoch < cutoff), default=cutoff - 5 * DAY),
    )
    handle, segment, _ = spice.spksfs(probe, cutoff, 100)
    while start <= cutoff - DAY:
        trial_handle, trial_segment, _ = spice.spksfs(probe, start, 100)
        if trial_handle == handle and np.array_equal(trial_segment, segment):
            break
        start += 3600
    if start > cutoff - DAY:
        return None
    if not np.all(same_segment_intervals(probe, np.r_[np.arange(start, cutoff, 1800), cutoff])):
        return None

    initial = state(probe, start)
    state_scale = np.array([100.0] * 3 + [0.001] * 3)
    acceleration_scale = 1e-8

    def model(states, acceleration=(0.0, 0.0, 0.0)):
        return advance(
            states,
            start,
            cutoff,
            180,
            sample_interval=1800,
            bodies=CRUISE_BODIES,
            harmonics=CRUISE_HARMONICS,
            acceleration_bias=acceleration,
        )

    state_trials = {f"state{i}": initial + delta for i, delta in enumerate(np.diag(state_scale))}
    paths = model({"base": initial, **state_trials})
    samples = np.array([value for _, value in paths["base"]])
    observed = np.array([state(probe, epoch) for epoch, _ in paths["base"]])
    responses = [np.array([value for _, value in paths[name]]) - samples for name in state_trials]
    for acceleration in acceleration_scale * np.eye(3):
        trial = model({"base": initial}, acceleration)["base"]
        responses.append(np.array([value for _, value in trial]) - samples)

    # Scale position by 20 m and velocity by 0.1 mm/s before applying Huber weights.
    weight = np.array([1 / 20] * 3 + [1e4] * 3)
    design = (np.stack(responses, axis=-1) * weight[:, None]).reshape(-1, 9)
    target = ((observed - samples) * weight).ravel()
    parameters = np.linalg.lstsq(design, target, rcond=None)[0]
    for _ in range(12):
        residual = np.abs(design @ parameters - target)
        robust_weight = 1 / np.sqrt(np.maximum(1, residual))
        parameters = np.linalg.lstsq(
            design * robust_weight[:, None], target * robust_weight, rcond=None
        )[0]

    acceleration = acceleration_scale * parameters[6:]
    fitted = model({"base": initial + state_scale * parameters[:6]}, acceleration)["base"]
    fitted_states = np.array([value for _, value in fitted])
    errors = np.linalg.norm(fitted_states[:, :3] - observed[:, :3], axis=1)
    return (
        fitted_states[-1],
        acceleration,
        {
            "acceleration_fit_start_utc": spice.et2utc(start, "ISOC", 3),
            "median_fit_position_residual_m": float(np.median(errors)),
            "cutoff_position_difference_m": distance_km(fitted_states[-1], observed[-1]) * 1000,
            "cutoff_velocity_difference_mps": float(
                np.linalg.norm(fitted_states[-1, 3:] - observed[-1, 3:])
            ),
        },
    )


def reference_closest_approach(probe, body, epoch):
    """Find where the archived planet-relative distance stops decreasing."""

    def radial_motion(time):
        relative = state(probe, time, body)
        return relative[:3] @ relative[3:]

    left, right = epoch - 3 * 3600, epoch + 3 * 3600
    if radial_motion(left) > 0 or radial_motion(right) < 0:
        return None
    while right - left > 1e-5:
        middle = (left + right) / 2
        if radial_motion(middle) < 0:
            left = middle
        else:
            right = middle
    return (left + right) / 2


def interpolated_position(path, epoch):
    """Interpolate the simulated position using the bracketing positions and velocities."""
    index = bisect_left(path, epoch, key=lambda record: record[0])
    if index == len(path):
        return None
    right, end = path[index]
    if right == epoch:
        return end[:3]
    if index == 0:
        return None
    left, start = path[index - 1]
    duration = right - left
    fraction = (epoch - left) / duration
    position_change = end[:3] - start[:3]
    # Use local displacements to avoid subtracting large heliocentric coordinates.
    return start[:3] + fraction * (
        fraction * (3 - 2 * fraction) * position_change
        + duration * (1 - fraction) * ((1 - fraction) * start[3:] - fraction * end[3:])
    )


def score_encounter(path, probe, body, epoch):
    et_before, before = next((t, y) for t, y in path if t == epoch - 3 * DAY)
    at_epoch = next(y for t, y in path if t == epoch)
    et_after, after = next((t, y) for t, y in path if t == epoch + 3 * DAY)
    reference = state(probe, epoch)
    closest_et, closest_range = min(
        ((t, distance_km(y, state(body, t))) for t, y in path), key=lambda sample: sample[1]
    )
    score = {
        "reference_epoch_utc": spice.et2utc(epoch, "ISOC", 3),
        "position_error_three_days_before_km": distance_km(before, state(probe, et_before)),
        "position_error_at_reference_epoch_km": distance_km(at_epoch, reference),
        "velocity_error_at_reference_epoch_mps": float(
            np.linalg.norm(at_epoch[3:] - reference[3:])
        ),
        "distance_to_planet_at_reference_epoch_km": distance_km(at_epoch, state(body, epoch)),
        "reference_distance_to_planet_km": distance_km(state(probe, epoch), state(body, epoch)),
        "closest_sample_in_10_day_window_km": closest_range,
        "closest_sample_in_10_day_window_utc": spice.et2utc(closest_et, "ISOC", 3),
        "closest_sample_on_window_boundary": closest_et in (path[0][0], path[-1][0]),
        "outgoing_heliocentric_error_deg": angle_deg(after[3:], state(probe, et_after)[3:]),
    }
    reference_minimum = reference_closest_approach(probe, body, epoch)
    if reference_minimum is not None:
        position = interpolated_position(path, reference_minimum)
        if position is not None:
            score["reference_closest_approach_utc"] = spice.et2utc(reference_minimum, "ISOC", 3)
            score["position_error_at_reference_closest_approach_km"] = distance_km(
                position, state(probe, reference_minimum)
            )
    return score


def propagate(
    advance,
    current,
    start,
    epochs,
    burns_by_mode,
    *,
    acceleration_bias=(0.0, 0.0, 0.0),
):
    end = epochs[-1][1] + 10 * DAY
    windows = {t + d * DAY for _, t in epochs for d in (-10, -3, 0, 3, 10)}
    checkpoints = sorted(
        {start, end}
        | {t for burns in burns_by_mode.values() for t in burns if start < t < end}
        | {t for t in windows if start < t < end}
    )
    paths = {body: {mode: [] for mode in current} for body, _ in epochs}
    for left, right in pairwise(checkpoints):
        middle = (left + right) / 2
        body, epoch = min(epochs, key=lambda encounter: abs(middle - encounter[1]))
        days_to_encounter = abs(middle - epoch) / DAY
        for mode, burns in burns_by_mode.items():
            if left in burns:
                current[mode] = impulse(current[mode], burns[left])
        step = 15 if days_to_encounter < 3 else 120 if days_to_encounter < 10 else 3600
        model = encounter_gravity(
            body if days_to_encounter < 3 else None, CRUISE_BODIES, CRUISE_HARMONICS
        )
        record = days_to_encounter < 10
        arc = advance(
            current,
            left,
            right,
            step,
            epoch if record else None,
            acceleration_bias=acceleration_bias,
            **model,
        )
        current = {mode: path[-1][1] for mode, path in arc.items()}
        if record:
            for mode, path in arc.items():
                paths[body][mode].extend(path)
    return end, current, paths


def calibration_times(start, cutoff, burns):
    prior_burns = sorted(t for t in burns if start < t < cutoff)
    if len(prior_burns) >= 2:
        return prior_burns[0], prior_burns[-1]
    length = cutoff - start
    return start + 0.25 * length, start + 0.75 * length


def neptune_reference_pole(epoch):
    """Evaluate the pole used by NEP097, independently of the default SPICE frame."""
    centuries = epoch / (36525 * DAY)
    phase = np.deg2rad(NEPTUNE_POLE_PHASES_DEG + centuries * NEPTUNE_POLE_RATES_DEG)
    ra = np.deg2rad(299.4129156863023 + np.sin(phase) @ NEPTUNE_POLE_RA_AMPLITUDES)
    dec = np.deg2rad(43.35186141539896 + np.cos(phase) @ NEPTUNE_POLE_DEC_AMPLITUDES)
    pole = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    return spice.pxform("J2000", "ECLIPJ2000", epoch) @ pole


def sat337_pole(epoch):
    centuries = epoch / (36525 * DAY)
    ra = np.deg2rad(40.58241546083615 - 0.02873337483805195 * centuries)
    dec = np.deg2rad(83.53760546600776 - 0.00594833465926385 * centuries)
    pole = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    return spice.pxform("J2000", "ECLIPJ2000", epoch) @ pole


def advance_saturn_centered(advance, relative, start, end, step, epoch=None, **options):
    bodies = tuple(body for body in CRUISE_BODIES if body != 699) + (609, 10)
    options.update(
        bodies=bodies,
        harmonics=(CRUISE_HARMONICS[0], SAT337_HARMONIC),
        origin=699,
        source_gm=SAT337_GM,
        pole_models={699: sat337_pole},
        quadrupole=TITAN_QUADRUPOLE,
    )
    return advance(relative, start, end, step, epoch, **options)


def advance_saturn_reference(advance, kernel, initial, start, end, step, epoch=None, **options):
    """Integrate in Saturn-centered coordinates and return heliocentric states."""
    center = state(699, start)
    relative = {name: value - center for name, value in initial.items()}
    spice.furnsh(str(kernel))
    try:
        paths = advance_saturn_centered(advance, relative, start, end, step, epoch, **options)
    finally:
        spice.unload(str(kernel))
    return {name: [(t, value + state(699, t)) for t, value in path] for name, path in paths.items()}


def fit_saturn_reference(advance, kernel, probe, cutoff, burns):
    """Fit in the ephemeris that generated the Saturn encounter reference."""
    center = state(699, cutoff)

    def native_arc(initial, start, end, step, **options):
        origin = state(699, start)
        relative = {name: value - origin for name, value in initial.items()}
        paths = advance_saturn_centered(advance, relative, start, end, step, **options)
        return {
            name: [(t, value + state(699, t)) for t, value in path] for name, path in paths.items()
        }

    spice.furnsh(str(kernel))
    try:
        fit = fit_cruise_arc(native_arc, probe, cutoff, burns)
        if fit is None:
            return None
        cutoff_state, bias, diagnostics = fit
        return cutoff_state + (center - state(699, cutoff)), bias, diagnostics
    finally:
        spice.unload(str(kernel))


def calibrate_cruise(
    advance,
    probe,
    mode,
    start,
    initial,
    epochs,
    burns,
    scores,
    *,
    fit_arc=False,
    saturn_reference_gravity,
    encounter_paths,
):
    def coast_arc(current, left, right):
        return advance(current, left, right, 3600, bodies=CRUISE_BODIES, harmonics=CRUISE_HARMONICS)

    def coast(current, left, right):
        start = left
        for epoch in sorted(t for t in burns if left <= t < right):
            if epoch > start:
                arc = coast_arc(current, start, epoch)
                current = {name: path[-1][1] for name, path in arc.items()}
            current = {name: impulse(state, burns[epoch]) for name, state in current.items()}
            start = epoch
        return coast_arc(current, start, right)

    for body, epoch in epochs:
        planet = spice.bodc2n(body).title()
        print(f"Voyager {-probe - 30}: calibrating cruise to {planet}", flush=True)
        cutoff = epoch - HOLDOUT_DAYS * DAY
        times = calibration_times(start, cutoff, burns)
        approach = advance
        gravity = {}
        if body in OUTER_MOON_GM:
            satellite_gm = {moon: value * 1e9 for moon, value in OUTER_MOON_GM[body].items()}
            barycenter = body // 100
            individual_gm = {body: gm(barycenter) - sum(satellite_gm.values()), **satellite_gm}
            gravity = encounter_gravity(body, CRUISE_BODIES, CRUISE_HARMONICS)
            gravity["bodies"] = tuple(b for b in CRUISE_BODIES if b != barycenter) + (
                body,
                *satellite_gm,
            )
            gravity["source_gm"] = individual_gm

        use_neptune_reference = body == 899
        use_saturn_reference = body == 699
        if use_saturn_reference:
            approach = partial(advance_saturn_reference, advance, saturn_reference_gravity)
        elif gravity or use_neptune_reference:

            def approach(
                current,
                left,
                right,
                step,
                reference=None,
                *,
                gravity=gravity,
                use_neptune_reference=use_neptune_reference,
                **options,
            ):
                options.update(gravity)
                if use_neptune_reference and 899 in options["bodies"]:
                    options["harmonics"] = tuple(
                        NEPTUNE_REFERENCE_HARMONICS if item[0] == 899 else item
                        for item in options["harmonics"]
                    )
                    options["pole_models"] = {899: neptune_reference_pole}
                return advance(current, left, right, step, reference, **options)

        if use_saturn_reference:
            fit = fit_saturn_reference(advance, saturn_reference_gravity, probe, cutoff, burns)
        else:
            fit = fit_cruise_arc(approach, probe, cutoff, burns) if fit_arc else None
        if fit is not None:
            cutoff_state, bias, diagnostics = fit
        else:
            cutoff_state = state(probe, cutoff)
            bias = (0.0, 0.0, 0.0)
            diagnostics = {}
            if body in (699, 799, 899):
                bias = estimate_cruise_acceleration(probe, cutoff)
                diagnostics["acceleration_fit_start_utc"] = spice.et2utc(
                    cutoff - 5 * DAY, "ISOC", 3
                )
        at_cutoff, corrections = fit_transfer(coast, initial, start, times, cutoff_state, cutoff)
        end, current, paths = propagate(
            approach,
            {mode: at_cutoff},
            cutoff,
            [(body, epoch)],
            {mode: burns},
            acceleration_bias=bias,
        )
        path = paths[body][mode]
        encounter_paths.append((probe, body, epoch, path))
        result = score_encounter(path, probe, body, epoch)
        result.update(
            {
                "position_fit_cutoff_utc": spice.et2utc(cutoff, "ISOC", 3),
                "calibrated_impulses": corrections,
            }
        )
        if diagnostics:
            result.update(diagnostics)
            result["pre_cutoff_acceleration_mps2"] = list(bias)
        scores[planet][mode] = result
        start, initial = end, current[mode]
        error = result["position_error_at_reference_closest_approach_km"]
        print(f"{planet}: {error:.2f} km off at closest approach", flush=True)


def encounter_gravity(center, bodies=BODIES, harmonics=GIANT_HARMONICS):
    if center in OUTER_GRAVITY:
        moons, frame, radius, j2, j4 = OUTER_GRAVITY[center]
        barycenter = center // 100
        return {
            "bodies": tuple(body for body in bodies if body != barycenter) + (center, *moons),
            "harmonics": harmonics + ((center, frame, radius, j2, j4),),
        }
    return {"bodies": bodies, "harmonics": harmonics}


def plot_flyby(ax, path, probe, center, epoch):
    name = spice.bodc2n(center).title()
    hours = 15
    path = [(et, y) for et, y in path if abs(et - epoch) <= hours * 3600]
    times, simulated = zip(*path)
    planets = np.array([state(center, et) for et in times])
    reference = np.array([state(probe, et) for et in times]) - planets
    relative = np.asarray(simulated) - planets
    truth = state(probe, epoch) - state(center, epoch)
    radial = truth[:3] / np.linalg.norm(truth[:3])
    tangent = truth[3:] - (truth[3:] @ radial) * radial
    axes = np.array([radial, tangent / np.linalg.norm(tangent)])
    for series, coordinates, style in (("SPICE", reference, "-"), ("Elodin", relative, "--")):
        xy = coordinates[:, :3] @ axes.T / 1e6
        (line,) = ax.plot(xy[:, 0], xy[:, 1], style, label=series, linewidth=2)
        i = len(xy) * 4 // 5
        ax.annotate(
            "", xy[i], xy[i - 4], arrowprops={"arrowstyle": "->", "color": line.get_color()}
        )
    radius_km = spice.bodvcd(center, "RADII", 3)[1][0]
    ax.add_patch(
        plt.Circle(
            (0, 0), radius_km / 1000, color="#c29150", alpha=0.7, label=spice.bodc2n(center).title()
        )
    )
    ax.set(
        title=f"Voyager {-probe - 30} at {name}",
        xlabel="Radial axis (1,000 km)",
        ylabel="Along-track axis (1,000 km)",
    )
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.legend(loc="best")


def load_kernels(directory):
    # The last applicable kernel has priority. Keep DE440 as the planetary reference.
    filenames = (
        "nep050.bsp",
        "naif0012.tls",
        *SPACECRAFT_KERNELS.values(),
        "vgr1_jup230.bsp",
        "vgr2_jup230.bsp",
        "vgr1_sat337.bsp",
        "vgr2_sat337.bsp",
        "pck00011.tpc",
        "jup365.bsp",
        "sat441.bsp",
        "gm_de440.tpc",
        "vgr2.ura182.bsp",
        "vgr2_nep097.bsp",
        "de440.bsp",
    )
    missing = [name for name in (*filenames, "sat337.bsp") if not (directory / name).is_file()]
    if missing:
        raise SystemExit(
            f"Missing kernels in {directory}: {', '.join(missing)}. "
            "Run examples/voyager/download_spice_data.sh --mission."
        )
    for name in filenames:
        spice.furnsh(str(directory / name))


def write_results(output, report, encounter_paths):
    output.mkdir(parents=True, exist_ok=True)
    (output / "voyager-mission.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    rows = (len(encounter_paths) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(10, rows * 5), squeeze=False, layout="constrained")
    for ax, (probe, body, epoch, path) in zip(axes.flat, encounter_paths, strict=False):
        plot_flyby(ax, path, probe, body, epoch)
    fig.savefig(output / "voyager-flybys.png", dpi=150)
    plt.close(fig)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernels",
        type=Path,
        default=Path(environ.get("VOYAGER_SPICE_DIR", here / "nasa_spice_data")),
    )
    parser.add_argument("--output", type=Path, default=Path("voyager-demo"))
    parser.add_argument("--probe", type=int, choices=(1, 2), help="run a single Voyager")
    parser.add_argument("--step-scale", type=float, default=1.0, help="scale all simulation steps")
    args = parser.parse_args()
    if not np.isfinite(args.step_scale) or args.step_scale <= 0:
        parser.error("--step-scale must be positive and finite")
    load_kernels(args.kernels)
    port = 5700

    def advance(initial, start, end, step, epoch=None, **model):
        nonlocal port
        path = run_arc(initial, start, end, step * args.step_scale, port, epoch, **model)
        port += 3
        return path

    report = {
        "method": "Continuous Elodin integration from the first SPICE state after launch. "
        "Three cases compare gravity only, locally estimated burns, and burns with cruise fits. "
        "Each cruise fit applies velocity corrections against SPICE tracking through the cutoff. "
        "Individual burns use local SPICE velocity windows, including after the cutoff. "
        "The archived positions at each flyby are used for scoring.",
        "position_fit_cutoff_days_before_flyby": HOLDOUT_DAYS,
        "step_scale": args.step_scale,
    }
    encounter_paths = []
    cases = CASES if args.probe is None else CASES[args.probe - 1 : args.probe]
    for probe, jupiter, saturn in cases:
        name = f"Voyager {-probe - 30}"
        print(f"{name}: Earth departure", flush=True)
        kernel = args.kernels / SPACECRAFT_KERNELS[probe]
        first, _ = spice.wnfetd(spice.spkcov(str(kernel), probe), 0)
        initial = state(probe, first, 399)
        departure = {
            "initial_state_utc": spice.et2utc(first, "ISOC", 3),
            "initial_distance_from_earth_center_km": float(np.linalg.norm(initial[:3]) / 1000),
            "kernel": kernel.name,
        }
        start = first
        for seconds, step in ((3600, 2), (DAY, 10), (3 * DAY, 60)):
            end = first + seconds
            initial = advance(
                {"probe": initial},
                start,
                end,
                step,
                origin=399,
                bodies=DEPARTURE_BODIES,
                harmonics=CRUISE_HARMONICS + (EARTH_HARMONIC,),
            )["probe"][-1][1]
            departure[f"position_error_after_{seconds}_seconds_km"] = distance_km(
                initial, state(probe, end, 399)
            )
            start = end
        initial = initial + state(399, start)
        current = {"gravity_only": initial, "maneuver_replay": initial}
        events = cruise_maneuvers(probe)
        burns = {event["epoch"]: event["delta_v"] for event in events.values() if event is not None}
        encounters = [(599, jupiter), (699, saturn)]
        if probe == -32:
            encounters.extend(OUTER_ENCOUNTERS)
        epochs = [(body, spice.utc2et(utc)) for body, utc in encounters]
        _, _, paths = propagate(advance, current, start, epochs, {"maneuver_replay": burns})
        scores = {
            spice.bodc2n(body).title(): {
                mode: score_encounter(path, probe, body, epoch)
                for mode, path in paths[body].items()
            }
            for body, epoch in epochs
        }
        calibrate_cruise(
            advance,
            probe,
            "cruise_calibrated",
            start,
            initial,
            epochs,
            burns,
            scores,
            fit_arc=probe == -32,
            saturn_reference_gravity=args.kernels / "sat337.bsp",
            encounter_paths=encounter_paths,
        )
        report[name] = {
            "departure": departure,
            "maneuver_estimates": events,
            "encounters": scores,
        }
    write_results(args.output, report, encounter_paths)


if __name__ == "__main__":
    main()
