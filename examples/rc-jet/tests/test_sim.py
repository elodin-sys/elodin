"""Closed-loop simulation acceptance tests (guide §7, §9.7).

These build the same world main.py flies (minus visualization and the RC
controller) and step it headless with the compiled backend.
"""

import math
from dataclasses import replace

import elodin as el
import numpy as np
import pytest

import bdx_model
from class_d_fallbacks import FALLBACKS
from frames import ecef_to_geodetic, frame_accel, gravity_accel
from scenario import (
    DEATH_VALLEY_FLOOR,
    MOJAVE_RC_FIELD,
    Numerics,
    Scenario,
    Site,
    _initial_state,
    load_scenario,
)
from sim import build
from trim import elevator_for_pitch_balance

MODEL = bdx_model.load()
NUMERICS = Numerics()


def build_exec(scenario: Scenario) -> el.Exec:
    world, system, _jet = build(MODEL, FALLBACKS, scenario, NUMERICS)
    return world.build(system, simulation_rate=1.0 / NUMERICS.dt)


def column(df, name) -> np.ndarray:
    series = df[name]
    return np.stack([np.asarray(row.to_numpy()) for row in series])


def scalar_column(df, name) -> np.ndarray:
    return np.asarray(df[name].to_numpy(), dtype=np.float64)


def test_validation_spawn_uses_package_cruise_pitch_elevator():
    """Guide §9.5: validation pins the cruise row; elevator balances that pair."""
    scenario = load_scenario(MODEL, FALLBACKS, name="validation")
    cruise = MODEL.trim_rows["cruise"]
    assert scenario.initial.alpha_rad == pytest.approx(math.radians(cruise.alpha_deg))
    assert scenario.initial.throttle == pytest.approx(cruise.throttle)
    expected = elevator_for_pitch_balance(
        MODEL,
        FALLBACKS,
        scenario.altitude_m,
        scenario.tas_mps,
        scenario.initial.alpha_rad,
        scenario.initial.throttle,
    )
    assert scenario.initial.elevator_rad == pytest.approx(expected)
    assert scenario.trim is not None
    assert scenario.initial.elevator_rad != pytest.approx(scenario.trim.elevator_rad)


def test_validation_scenario_holds_trim():
    """T7/T13: the trim-row initialization flies level for 30 s."""
    scenario = load_scenario(MODEL, FALLBACKS, name="validation")
    exec = build_exec(scenario)
    exec.run(30 * 300, show_progress=False)
    df = exec.history(["bdx.geodetic", "bdx.alpha", "bdx.aero_valid", "bdx.velocity_body"])

    # Row 0 is the archetype default (pre-step); derived telemetry starts at tick 1.
    altitude = column(df, "bdx.geodetic")[1:, 2]
    anchor = MODEL.performance_anchors["cruise"]
    assert np.all(np.abs(altitude - anchor["altitude_m"]) < 5.0), (
        f"altitude drifted to [{altitude.min():.1f}, {altitude.max():.1f}]"
    )

    alpha_deg = np.degrees(scalar_column(df, "bdx.alpha"))
    assert abs(alpha_deg[-1] - anchor["alpha_deg"]) < 0.5

    assert np.all(scalar_column(df, "bdx.aero_valid") == 1.0)

    speed = np.linalg.norm(column(df, "bdx.velocity_body"), axis=1)
    assert abs(speed[-1] - anchor["tas_mps"]) < 2.0


def test_wind_invariance():
    """T6: matched airspeed state in steady wind leaves alpha/beta/qbar
    unchanged (rate terms now use wind-relative velocity, guide §9)."""
    calm = load_scenario(MODEL, FALLBACKS, name="validation")
    windy = load_scenario(MODEL, FALLBACKS, name="validation", wind_enu=(5.0, 3.0, 0.0))

    exec_calm = build_exec(calm)
    exec_windy = build_exec(windy)
    ticks = 300
    exec_calm.run(ticks, show_progress=False)
    exec_windy.run(ticks, show_progress=False)

    names = ["bdx.alpha", "bdx.beta", "bdx.dynamic_pressure"]
    df_calm = exec_calm.history(names)
    df_windy = exec_windy.history(names)
    # Tolerances absorb the Coriolis difference of the wind-carried ground
    # velocity (~1e-3 m/s^2 over one second).
    assert np.allclose(
        scalar_column(df_calm, "bdx.alpha"), scalar_column(df_windy, "bdx.alpha"), atol=2e-4
    )
    assert np.allclose(
        scalar_column(df_calm, "bdx.beta"), scalar_column(df_windy, "bdx.beta"), atol=2e-4
    )
    assert np.allclose(
        scalar_column(df_calm, "bdx.dynamic_pressure"),
        scalar_column(df_windy, "bdx.dynamic_pressure"),
        rtol=2e-4,
    )


def test_fuel_integrates_map_flow():
    """T10: fuel decreases exactly by the integrated map fuel flow."""
    scenario = load_scenario(MODEL, FALLBACKS, name="validation")
    exec = build_exec(scenario)
    ticks = 3000
    exec.run(ticks, show_progress=False)
    df = exec.history(["bdx.fuel_mass", "bdx.fuel_flow"])
    fuel = scalar_column(df, "bdx.fuel_mass")
    flow = scalar_column(df, "bdx.fuel_flow")
    burned = fuel[0] - fuel[-1]
    integrated = float(np.sum(flow[1:]) * NUMERICS.dt)
    assert burned == pytest.approx(integrated, abs=1e-4)
    assert burned > 0.01, "cruise for 10 s must burn measurable fuel"


def test_ground_rest():
    """T13: a dead-stick aircraft settles on the field surface without
    bouncing or sinking (contact normal along the geodetic up)."""
    site = MOJAVE_RC_FIELD
    from ground import GEAR_HEIGHT_M

    altitude_m = site.field_elevation_m + GEAR_HEIGHT_M + 0.3
    init = _initial_state(
        MODEL,
        site,
        altitude_m=altitude_m,
        tas_mps=0.0,
        heading_deg=350.0,
        alpha_rad=0.0,
        elevator_rad=0.0,
        throttle=0.0,
        wind_enu=(0.0, 0.0, 0.0),
    )
    # Dead stick: no fuel means flameout, so idle thrust cannot drag the
    # airframe across the pad during the settling check.
    init = type(init)(**{**init.__dict__, "fuel_kg": 0.0})
    scenario = Scenario(
        name="ground-rest",
        site=site,
        altitude_m=altitude_m,
        tas_mps=0.0,
        heading_deg=350.0,
        wind_enu=(0.0, 0.0, 0.0),
        initial=init,
        trim=None,
    )
    exec = build_exec(scenario)
    exec.run(1500, show_progress=False)
    df = exec.history(["bdx.geodetic", "bdx.velocity_body", "bdx.thrust"])
    altitude = column(df, "bdx.geodetic")[1:, 2]
    assert np.all(np.isfinite(altitude))
    rest_altitude = site.field_elevation_m + GEAR_HEIGHT_M
    assert altitude[-1] == pytest.approx(rest_altitude, abs=0.1)
    speed = np.linalg.norm(column(df, "bdx.velocity_body"), axis=1)
    assert speed[-1] < 0.1
    assert np.all(scalar_column(df, "bdx.thrust") == 0.0), "flameout must zero thrust"


def test_demo_scenario_solves_equilibrium():
    """The demo scenario refuses to spawn off-equilibrium and its solved trim
    stays inside the validity envelope."""
    scenario = load_scenario(MODEL, FALLBACKS, name="demo")
    assert scenario.trim is not None
    assert scenario.trim.valid
    assert math.degrees(scenario.trim.alpha_rad) < MODEL.validity.attached_flow_alpha_deg[1]


def test_site_latlon_uses_signed_hemisphere():
    assert MOJAVE_RC_FIELD.format_latlon() == "35.3507 N, 117.8090 W"
    assert DEATH_VALLEY_FLOOR.format_latlon() == "36.2300 N, 116.9700 W"
    south_east = Site("test", lat_deg=-12.5, lon_deg=45.25, field_elevation_m=0.0)
    assert south_east.format_latlon() == "12.5000 S, 45.2500 E"


def test_post_step_flight_sample(monkeypatch):
    """Cross-check the hook's FLU sensors against motion, independent of the force graph."""
    monkeypatch.setenv("ELODIN_RC_JET_HEADING_DEG", "121")
    scenario = load_scenario(MODEL, FALLBACKS, name="demo", wind_enu=(4.5, -3.0, 0.8))
    # A non-trim control makes pre/post-step gyro or airspeed mix-ups visible.
    init = replace(scenario.initial, elevator_rad=-0.075)
    sim = build_exec(replace(scenario, initial=init))
    sim.run(25, show_progress=False)
    df = sim.history(
        [
            "bdx.world_pos",
            "bdx.world_vel",
            "bdx.specific_force",
            "bdx.gyro",
            "bdx.airspeed",
            "bdx.geodetic",
            "bdx.instruments",
            "bdx.flight_mode",
            "bdx.control_commands",
        ]
    )
    pose = column(df, "bdx.world_pos")
    motion = column(df, "bdx.world_vel")
    # With no hook attached, RC8 stays at its alignment position and there
    # is no confirming heartbeat. Derived instruments start on the first tick.
    mode = column(df, "bdx.flight_mode")
    np.testing.assert_array_equal(mode[0], [0, -1, 1])
    np.testing.assert_array_equal(column(df, "bdx.instruments")[1:, 6:], mode[1:])
    np.testing.assert_allclose(
        column(df, "bdx.control_commands")[0], [init.elevator_rad, 0, 0, init.throttle]
    )
    assert np.linalg.norm(motion[-1, :3]) > 0.01
    for i in (1, 10, 25):
        angular, velocity = motion[i, :3], motion[i, 3:]
        q, w = -pose[i, :3], pose[i, 3]

        def body(vector):
            return vector + 2.0 * np.cross(q, np.cross(q, vector) + w * vector)

        prev_pos = pose[i - 1, 4:]
        prev_vel = motion[i - 1, 3:]
        acceleration = (velocity - prev_vel) / NUMERICS.dt
        free_fall = np.asarray(gravity_accel(prev_pos) + frame_accel(prev_pos, prev_vel))
        np.testing.assert_allclose(column(df, "bdx.gyro")[i], body(angular), atol=1e-10)
        np.testing.assert_allclose(
            column(df, "bdx.specific_force")[i], body(acceleration - free_fall), atol=1e-9
        )
        assert scalar_column(df, "bdx.airspeed")[i] == pytest.approx(
            np.linalg.norm(velocity - init.wind_ecef), abs=1e-10
        )
        lat, lon, alt = ecef_to_geodetic(pose[i, 4:])
        np.testing.assert_allclose(
            column(df, "bdx.geodetic")[i],
            [np.degrees(lat), np.degrees(lon), alt],
            rtol=0,
            atol=1e-7,
        )
        assert column(df, "bdx.instruments")[i, 0] == pytest.approx(
            float(alt) - scenario.site.field_elevation_m, abs=1e-7
        )


def test_target_camera_overlay_projection():
    scenario = load_scenario(MODEL, FALLBACKS, name="demo")
    sim = build_exec(scenario)
    sim.run(5, show_progress=False)
    df = sim.history(
        [
            "bdx.ir_target_pixel",
            "bdx.ir_target_in_view",
            "bdx.fpv_target_pixel",
            "bdx.fpv_target_in_view",
            "bdx.target_range",
        ]
    )
    assert scalar_column(df, "bdx.ir_target_in_view")[1] == 1.0
    assert scalar_column(df, "bdx.fpv_target_in_view")[1] == 1.0
    ir_u, ir_v = column(df, "bdx.ir_target_pixel")[1]
    fpv_u, fpv_v = column(df, "bdx.fpv_target_pixel")[1]
    assert 200.0 < ir_u < 440.0 and 100.0 < ir_v < 420.0
    assert 200.0 < fpv_u < 440.0 and 100.0 < fpv_v < 380.0
    assert 340.0 < scalar_column(df, "bdx.target_range")[1] < 360.0
