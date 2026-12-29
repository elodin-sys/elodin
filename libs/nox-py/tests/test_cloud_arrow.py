import importlib.util
import json
import os
import sys
import unittest
from uuid import uuid4

import numpy as np
import pyarrow as pa

if os.environ.get("CLOUD_TEST_MODULE"):
    spec = importlib.util.spec_from_file_location("elodin.cloud", os.environ["CLOUD_TEST_MODULE"])
    cloud = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = cloud
    spec.loader.exec_module(cloud)
else:
    from elodin import cloud


def page(primitive, values, shape):
    dtype = cloud._DTYPES[primitive]
    values = pa.array(np.asarray(values, dtype=dtype).reshape(-1))
    offsets = pa.array([0, len(values)], type=pa.int32())
    schema = pa.schema(
        [("time_us", pa.int64()), ("values", pa.list_(values.type))],
        metadata={
            k: json.dumps(v) if k in ("shape", "next_cursor") else str(v)
            for k, v in {
                "snapshot": 42,
                "primitive": primitive,
                "shape": shape,
                "publication": "digest",
                "next_cursor": None,
            }.items()
        },
    )
    batch = pa.record_batch(
        [pa.array([2**53 + 1], type=pa.int64()), pa.ListArray.from_arrays(offsets, values)],
        schema=schema,
    )
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, schema) as writer:
        writer.write_batch(batch)
    return sink.getvalue().to_pybytes()


class ArrowTests(unittest.TestCase):
    def test_exact_arrow_primitives(self):
        for primitive in cloud._DTYPES:
            value = 2**64 - 1 if primitive == "u64" else -(2**53 + 1) if primitive == "i64" else 1

            class Broker:
                def read(self, *args, primitive=primitive, value=value):
                    return page(primitive, [value, value], [2])

            metadata, t, v = cloud.QuickClient(Broker(), str(uuid4()))._page({})
            self.assertEqual(t.tolist(), [2**53 + 1])
            self.assertEqual(v.tolist(), [[value, value]])
            self.assertEqual(v.dtype, cloud._DTYPES[primitive])
            self.assertIsNone(metadata["next_cursor"])


if __name__ == "__main__":
    unittest.main()
