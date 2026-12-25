"""Derived geodetic, local-ENU, and sensor-camera target projection telemetry.

The ECEF world position is unreadable on graphs, so publish geodetic
lat/lon/altitude, local ENU position, and truth target projections in the
onboard FPV and LWIR camera pixel frames for video_stream overlays.
"""

import math
import typing as ty

import elodin as el
import jax
import jax.numpy as jnp
import numpy as np

from boson640p import BOSON_640P
from frames import ecef_to_geodetic, enu_basis, geodetic_to_ecef

CAMERA_POS_OFFSET_BODY = (1.2, 0.0, 0.1)
FPV_CAM_WIDTH = 640
FPV_CAM_HEIGHT = 480
FPV_CAM_VFOV_DEG = 90.0

Geodetic = ty.Annotated[
    jax.Array,
    el.Component(
        "geodetic",
        el.ComponentType(el.PrimitiveType.F64, (3,)),
        metadata={"priority": "73", "element_names": "lat_deg,lon_deg,alt_m"},
    ),
]
PosENU = ty.Annotated[
    jax.Array,
    el.Component(
        "pos_enu",
        el.ComponentType(el.PrimitiveType.F64, (3,)),
        metadata={"priority": "72", "element_names": "east_m,north_m,up_m"},
    ),
]
IrTargetPixel = ty.Annotated[
    jax.Array,
    el.Component(
        "ir_target_pixel",
        el.ComponentType(el.PrimitiveType.F64, (2,)),
        metadata={"priority": "71", "element_names": "u,v"},
    ),
]
IrTargetInView = ty.Annotated[
    jax.Array,
    el.Component(
        "ir_target_in_view",
        el.ComponentType(el.PrimitiveType.F64, ()),
        metadata={"priority": "71"},
    ),
]
FpvTargetPixel = ty.Annotated[
    jax.Array,
    el.Component(
        "fpv_target_pixel",
        el.ComponentType(el.PrimitiveType.F64, (2,)),
        metadata={"priority": "70", "element_names": "u,v"},
    ),
]
FpvTargetInView = ty.Annotated[
    jax.Array,
    el.Component(
        "fpv_target_in_view",
        el.ComponentType(el.PrimitiveType.F64, ()),
        metadata={"priority": "70"},
    ),
]
TargetRange = ty.Annotated[
    jax.Array,
    el.Component(
        "target_range",
        el.ComponentType(el.PrimitiveType.F64, ()),
        metadata={"priority": "70"},
    ),
]


def default_target_pos_ecef(scenario) -> np.ndarray:
    """Place the static target drone ~350 m ahead and 5 m above initial trim."""
    site = scenario.site
    lat = math.radians(site.lat_deg)
    lon = math.radians(site.lon_deg)
    basis = np.asarray(enu_basis(lat, lon))
    heading = math.radians(scenario.heading_deg)
    forward = math.sin(heading) * basis[0] + math.cos(heading) * basis[1]
    return (
        np.asarray(scenario.initial.pos_ecef, dtype=np.float64) + 350.0 * forward + 5.0 * basis[2]
    )


def _project_flu_to_pixel(
    rel_body: jax.Array, width: float, height: float, focal_px: float
) -> tuple[jax.Array, jax.Array]:
    # Sensor cameras mount along +X forward, +Z up (+Y left -> image right is -Y, down is -Z).
    depth = rel_body[0]
    safe_depth = jnp.where(depth > 0.1, depth, 1.0)
    u = 0.5 * width + focal_px * (-rel_body[1] / safe_depth)
    v = 0.5 * height + focal_px * (-rel_body[2] / safe_depth)
    in_view = (depth > 0.1) & (u >= 0.0) & (u <= width) & (v >= 0.0) & (v <= height)
    uv = jnp.where(in_view, jnp.array([u, v]), jnp.zeros(2))
    return uv, jnp.where(in_view, 1.0, 0.0)


def build_geodetic_telemetry(lat_deg: float, lon_deg: float, elevation_m: float):
    lat = jnp.deg2rad(lat_deg)
    lon = jnp.deg2rad(lon_deg)
    origin = geodetic_to_ecef(lat, lon, elevation_m)
    basis = enu_basis(lat, lon)

    @el.map
    def derive_geodetic(pos: el.WorldPos, _prev: Geodetic) -> tuple[Geodetic, PosENU]:
        # `_prev` scopes the query to entities that carry the telemetry
        # components: a world_pos-only input would also match static scene
        # markers, which lack the outputs.
        lat_v, lon_v, alt_v = ecef_to_geodetic(pos.linear())
        geodetic = jnp.array([jnp.rad2deg(lat_v), jnp.rad2deg(lon_v), alt_v])
        pos_enu = basis @ (pos.linear() - origin)
        return geodetic, pos_enu

    return derive_geodetic


def build_target_camera_telemetry(target_pos_ecef: np.ndarray):
    target_pos = jnp.asarray(target_pos_ecef, dtype=jnp.float64)
    cam_offset = jnp.asarray(CAMERA_POS_OFFSET_BODY, dtype=jnp.float64)
    ir_w = float(BOSON_640P["width"])
    ir_h = float(BOSON_640P["height"])
    ir_focal = (0.5 * ir_w) / math.tan(math.radians(0.5 * float(BOSON_640P["lens_hfov"])))
    fpv_w = float(FPV_CAM_WIDTH)
    fpv_h = float(FPV_CAM_HEIGHT)
    fpv_focal = (0.5 * fpv_h) / math.tan(math.radians(0.5 * FPV_CAM_VFOV_DEG))

    @el.map
    def derive_target_pixels(
        pos: el.WorldPos, _prev: TargetRange
    ) -> tuple[IrTargetPixel, IrTargetInView, FpvTargetPixel, FpvTargetInView, TargetRange]:
        diff_ecef = target_pos - pos.linear()
        rel_body = (pos.angular().inverse() @ diff_ecef) - cam_offset
        ir_uv, ir_vis = _project_flu_to_pixel(rel_body, ir_w, ir_h, ir_focal)
        fpv_uv, fpv_vis = _project_flu_to_pixel(rel_body, fpv_w, fpv_h, fpv_focal)
        return ir_uv, ir_vis, fpv_uv, fpv_vis, jnp.linalg.norm(diff_ecef)

    return derive_target_pixels
