"""Bake the four indexed GLB parts with smooth normals in Unreal body coordinates."""

import json
import struct
import sys
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parent.parent / "rc-jet" / "model" / "elodin_package"


def read_glb(path: Path):
    """Read packed accessors in the two existing rc-jet meshes."""
    data = path.read_bytes()
    magic, version, length, size, chunk = struct.unpack_from("<4sIII4s", data)
    if (magic, version, length, chunk) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError(f"Expected a binary glTF 2 model in {path} (check Git LFS)")
    gltf = json.loads(data[20 : 20 + size])
    blob = memoryview(data)[28 + size :]

    def read(index: int, kind: int, dtype: str) -> np.ndarray:
        accessor = gltf["accessors"][index]
        view = gltf["bufferViews"][accessor["bufferView"]]
        if accessor["componentType"] != kind or "byteStride" in view:
            raise ValueError(f"Unsupported accessor in {path}")
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        return np.frombuffer(blob, dtype, count=accessor["count"], offset=start)

    return gltf, read


def bake(output: Path) -> None:
    gltf, read = read_glb(MODEL / "bdx.glb")
    parts = {m["name"]: m for m in gltf["meshes"]}
    with output.open("wb") as stream:
        stream.write(b"BDX1")
        for name in ("fuselage", "wing", "htail", "fin_c"):
            (p,) = parts[name]["primitives"]
            v = read(p["attributes"]["POSITION"], 5126, "(3,)<f4").astype(float)
            faces = read(p["indices"], 5125, "<u4").reshape(-1, 3)
            a, b, c = v[faces].transpose(1, 0, 2)
            normal = np.cross(b - a, c - a)
            if np.sum(a * normal) < 0:
                faces = faces[:, ::-1]
                normal *= -1
            normals = np.zeros_like(v)
            for indices in faces.T:
                np.add.at(normals, indices, normal)
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
            # Reflection also changes the winding from glTF CCW to Unreal clockwise.
            flu_to_fru = np.array([1, -1, 1])
            stream.write(struct.pack("<II", len(v), faces.size))
            np.column_stack((v * 100 * flu_to_fru, normals * flu_to_fru)).astype("<f4").tofile(
                stream
            )
            faces.astype("<u4").tofile(stream)


if __name__ == "__main__":
    bake(Path(sys.argv[1]))
