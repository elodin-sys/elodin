from pathlib import Path

import pytest

import bdx_schematic
import visual_check_schematic

SCHEMATICS = (bdx_schematic, visual_check_schematic)
TERRAIN_ASSET = Path(__file__).resolve().parents[3] / "assets" / "mojave_rc_field.glb"


def test_flight_instruments_show_arduplane_mode_and_aero_limit():
    kdl = bdx_schematic.build().emit_kdl()
    assert "component_name=bdx.flight_mode" in kdl
    assert "graph bdx.flight_mode" in kdl
    assert "5 FBWA · 4 ACRO · 0 MANUAL" in kdl
    assert "bdx.aero_valid" in kdl
    assert "0 = outside envelope" in kdl


def test_sensor_cameras_carry_target_overlays_and_telemetry_panel():
    kdl = bdx_schematic.build().emit_kdl()
    assert "overlay_marker bdx.ir_target_pixel" in kdl
    assert "active=bdx.ir_target_in_view" in kdl
    assert "overlay_marker bdx.fpv_target_pixel" in kdl
    assert "active=bdx.fpv_target_in_view" in kdl
    assert 'telemetry_panel name=Readout' in kdl or 'telemetry_panel name="Readout"' in kdl
    assert "bdx.target_range" in kdl


@pytest.mark.parametrize("schematic", SCHEMATICS)
def test_static_terrain_glb(schematic):
    kdl = schematic.build().emit_kdl()

    assert "glb path=mojave_rc_field.glb" in kdl
    assert "frame=ECEF orientation=absolute" in kdl


def test_static_terrain_is_a_materialized_glb():
    with TERRAIN_ASSET.open("rb") as terrain:
        assert terrain.read(4) == b"glTF"
