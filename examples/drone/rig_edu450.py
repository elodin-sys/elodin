"""Give the original EDU-450 propellers named rigid nodes without changing geometry.

Run from the repository root with uv run --with numpy --with scipy. The input
must be the unmodified upstream asset (fetch it from the parent commit's LFS).
"""

import argparse
import copy
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

SOURCE_SHA256 = "6531909459bb28f739a97d7eaa59420429ffa59a5d112f28faeaba6af1b8bcd0"


def load(path):
    raw = Path(path).read_bytes()
    assert raw[:4] == b"glTF"
    size = struct.unpack_from("<I", raw, 12)[0]
    return json.loads(raw[20 : 20 + size]), bytearray(raw[28 + size :])


def accessor(doc, binary, index):
    a = doc["accessors"][index]
    view = doc["bufferViews"][a["bufferView"]]
    dtype = np.dtype({5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]])
    width = {"SCALAR": 1, "VEC3": 3}[a["type"]]
    return np.ndarray(
        (a["count"], width),
        dtype,
        binary,
        offset=view.get("byteOffset", 0) + a.get("byteOffset", 0),
        strides=(view.get("byteStride", width * dtype.itemsize), dtype.itemsize),
    ).copy()


def rig(source, destination):
    assert hashlib.sha256(Path(source).read_bytes()).hexdigest() == SOURCE_SHA256, (
        "Use the original EDU-450 asset"
    )
    doc, binary = load(source)
    original = bytes(binary)
    parts = {i: [] for i in range(5)}
    pivots = {}

    def indices(values):
        while len(binary) % 4:
            binary.append(0)
        data = np.asarray(values, dtype="<u4").tobytes()
        view = len(doc["bufferViews"])
        doc["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data), "target": 34963}
        )
        binary.extend(data)
        index = len(doc["accessors"])
        doc["accessors"].append(
            {"bufferView": view, "componentType": 5125, "count": len(values), "type": "SCALAR"}
        )
        return index

    # Original nodes are flat, identity transforms. Positions are glTF Y-up.
    assert all(set(n) == {"name", "mesh"} for n in doc["nodes"])
    for mesh in doc["meshes"]:
        for primitive in mesh["primitives"]:
            vertices = accessor(doc, binary, primitive["attributes"]["POSITION"])
            faces = accessor(doc, binary, primitive["indices"]).reshape(-1, 3)
            _, welded = np.unique(np.round(vertices, 6), axis=0, return_inverse=True)
            triangles = welded[faces]
            graph = coo_matrix(
                (
                    np.ones(triangles.size),
                    (triangles.ravel(), np.roll(triangles, 1, axis=1).ravel()),
                ),
                shape=(welded.max() + 1, welded.max() + 1),
            )
            _, labels = connected_components(graph, directed=False)
            labels = labels[welded]
            motor = np.zeros(len(vertices), dtype=int)
            for label in np.unique(labels):
                mask = labels == label
                low, high = vertices[mask].min(0), vertices[mask].max(0)
                if low[1] > 0.04 and high[2] - low[2] > 0.24:
                    pivot = (low + high) / 2
                    number = {
                        (True, True): 1,
                        (False, False): 2,
                        (True, False): 3,
                        (False, True): 4,
                    }[(pivot[0] > 0, pivot[2] > 0)]
                    assert number not in pivots
                    pivots[number] = pivot.tolist()
                    motor[mask] = number
            assert np.all(motor[faces] == motor[faces[:, :1]])
            for number in range(5):
                selected = faces[motor[faces[:, 0]] == number].ravel()
                if len(selected):
                    part = copy.deepcopy(primitive)
                    part["indices"] = indices(selected)
                    parts[number].append(part)
    assert set(pivots) == {1, 2, 3, 4}
    doc["meshes"] = [
        {"name": f"Body_{i}" if i == 0 else f"Propeller_{i}", "primitives": parts[i]}
        for i in range(5)
    ]
    doc["nodes"] = [{"name": "Body", "mesh": 0}]
    roots = [0]
    for number in range(1, 5):
        joint = len(doc["nodes"])
        roots.append(joint)
        doc["nodes"].append(
            {"name": f"Rotor_{number}", "translation": pivots[number], "children": [joint + 1]}
        )
        doc["nodes"].append(
            {
                "name": f"Propeller_{number}",
                "mesh": number,
                "translation": [-v for v in pivots[number]],
            }
        )
    doc["scenes"][doc.get("scene", 0)]["nodes"] = roots
    # Positions, normals, materials and original binary bytes remain untouched.
    assert bytes(binary[: len(original)]) == original
    doc["buffers"][0]["byteLength"] = len(binary)
    encoded = json.dumps(doc, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    binary += b"\0" * (-len(binary) % 4)
    result = struct.pack("<4sII", b"glTF", 2, 28 + len(encoded) + len(binary))
    result += struct.pack("<I4s", len(encoded), b"JSON") + encoded
    result += struct.pack("<I4s", len(binary), b"BIN\0") + binary
    Path(destination).write_bytes(result)
    print(
        json.dumps(
            {"bytes": len(result), "sha256": hashlib.sha256(result).hexdigest(), "pivots": pivots},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    rig(args.source, args.destination)
