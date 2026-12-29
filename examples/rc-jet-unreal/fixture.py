"""Wrap the existing textured Mojave mesh in a one-tile Cesium test scene."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from mesh import read_glb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/rc-jet"))
from frames import enu_basis, geodetic_to_ecef  # noqa: E402
from scenario import MOJAVE_RC_FIELD  # noqa: E402

TERRAIN = ROOT / "assets/mojave_rc_field.glb"


def geometry() -> tuple[np.ndarray, np.ndarray]:
    """Read the known, single-primitive terrain GLB without changing its image or axes."""
    gltf, read = read_glb(TERRAIN)
    (node,) = gltf["nodes"]
    if {"rotation", "matrix", "scale", "translation"} & node.keys():
        raise ValueError("Expected the Mojave mesh in untransformed, ECEF-relative coordinates")
    (primitive,) = gltf["meshes"][node["mesh"]]["primitives"]
    material = gltf["materials"][primitive["material"]]["pbrMetallicRoughness"]
    texture = gltf["textures"][material["baseColorTexture"]["index"]]
    image = gltf["images"][texture["source"]]
    if "bufferView" not in image or "TEXCOORD_0" not in primitive["attributes"]:
        raise ValueError("The local fixture requires the embedded terrain texture")

    vertices = read(primitive["attributes"]["POSITION"], 5126, "(3,)<f4")
    faces = read(primitive["indices"], 5125, "<u4").reshape(-1, 3)
    # Cesium automatically maps glTF Y-up to tile Z-up. This is the editor's
    # +90 degree X rotation. Applying it again in the tileset would tilt the land.
    return vertices[:, [0, 2, 1]] * np.array([1.0, -1.0, 1.0]), faces


def pad_height(enu: np.ndarray, faces: np.ndarray) -> float:
    """Interpolate the surface where the pad's local vertical meets the mesh."""
    a, b, c = enu[faces].transpose(1, 0, 2)

    def cross(p, q):
        return p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]

    area = cross(b - a, c - a)
    if not np.all(area > 0.0):
        raise ValueError("Mojave terrain triangles must face up in the local tangent frame")
    weights = np.column_stack((cross(b, c), cross(c, a), cross(a, b))) / area[:, None]
    hits = np.all(weights >= -1e-10, axis=1)
    if not np.any(hits):
        raise ValueError("Terrain does not cover the Mojave RC field")
    return float(np.sum(weights[hits] * enu[faces[hits], 2], axis=1).mean())


def build(directory: Path) -> Path:
    site = MOJAVE_RC_FIELD
    lat, lon = np.radians([site.lat_deg, site.lon_deg])
    basis = np.asarray(enu_basis(lat, lon))
    # Match terrain_schematic.STATIC_TERRAIN_POSE, including its 2 m drop.
    origin = np.asarray(geodetic_to_ecef(lat, lon, site.field_elevation_m)) - 2 * basis[2]
    vertices, triangles = geometry()
    enu = vertices @ basis.T
    low, high = enu.min(axis=0), enu.max(axis=0)
    extent = high - low
    if not (45_000 < extent[0] < 48_000 and 27_000 < extent[1] < 30_000):
        raise ValueError(f"Unexpected Mojave east/north coverage in metres: {extent[:2]}")
    height = pad_height(enu, triangles) - 2.0
    if not -3.0 < height < -1.0:
        raise ValueError(f"Terrain misses the editor's pad height by {height:.3f} m")

    # The tile's axes already match ECEF. Only translate. Express its tight
    # oriented bounding box as a local centre and three ECEF half-axis vectors.
    transform = np.eye(4)
    transform[:3, 3] = origin
    center = ((low + high) / 2) @ basis
    axes = basis * (extent[:, None] / 2 + 0.01)
    tileset = {
        "asset": {"version": "1.1"},
        "geometricError": 0,
        "root": {
            "boundingVolume": {"box": [*center.tolist(), *axes.ravel().tolist()]},
            "transform": transform.flatten(order="F").tolist(),
            "refine": "REPLACE",
            "geometricError": 0,
            "content": {"uri": TERRAIN.name},
        },
    }
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TERRAIN, directory / TERRAIN.name)
    path = directory / "tileset.json"
    path.write_text(json.dumps(tileset, indent=2, allow_nan=False) + "\n")
    print(
        f"Mojave: {len(triangles):,} triangles, {extent[0] / 1000:.2f} × {extent[1] / 1000:.2f} km, "
        f"surface {height:.3f} m relative to the physics pad",
        file=sys.stderr,
    )
    return path


if __name__ == "__main__":
    cache = Path(os.environ.get("RC_JET_CACHE", Path.home() / ".cache/rc-jet-flight"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=cache / "fixture")
    print(build(parser.parse_args().directory).resolve())
