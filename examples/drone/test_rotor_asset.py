from pathlib import Path

import numpy as np
import pytest
from rig_edu450 import accessor, load


def test_propellers_have_independent_hubs_and_body_keeps_identity_transform():
    path = Path(__file__).resolve().parents[2] / "assets/edu-450-v2-drone.glb"
    if path.read_bytes()[:4] != b"glTF":
        pytest.skip("Fetch the drone asset with git lfs pull")
    doc, binary = load(path)
    nodes = doc["nodes"]
    assert nodes[0] == {"name": "Body", "mesh": 0}
    pivots = []
    for i in range(1, 5):
        joint = next(n for n in nodes if n["name"] == f"Rotor_{i}")
        child = nodes[joint["children"][0]]
        pivot = np.array(joint["translation"])
        np.testing.assert_array_equal(pivot + child["translation"], np.zeros(3))
        assert child["mesh"] == i
        pivots.append(pivot)
        positions = []
        for primitive in doc["meshes"][i]["primitives"]:
            index = accessor(doc, binary, primitive["indices"]).ravel()
            positions.append(accessor(doc, binary, primitive["attributes"]["POSITION"])[index])
        positions = np.concatenate(positions)
        assert len(positions) > 1000
        # Rotate 90 degrees about glTF Y: hub is fixed; blade radius is preserved.
        centered = positions - pivot
        turned = centered @ np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]) + pivot
        np.testing.assert_allclose(
            np.linalg.norm(turned - pivot, axis=1), np.linalg.norm(centered, axis=1)
        )
        assert not np.allclose(turned, positions)
    np.testing.assert_array_equal(
        np.sign(np.array(pivots)[:, [0, 2]]), [[1, 1], [-1, -1], [1, -1], [-1, 1]]
    )
