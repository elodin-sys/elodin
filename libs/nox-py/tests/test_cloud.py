"""Cloud reads preserve the native DB array contract across broker pages."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pytest
from elodin import cloud


def page(times, values, primitive="u64", shape=None, cursor=None, publication="run-v1"):
    dtype = cloud._DTYPES[primitive]
    return {
        "primitive": primitive,
        "shape": [] if shape is None else shape,
        "publication": publication,
        "timestamps": list(times),
        "values": np.asarray(values, dtype=dtype).tolist(),
        "next_cursor": cursor,
    }


class Broker:
    def __init__(self, pages):
        self.pages = iter(pages)
        self.requests = []

    def read(self, path, payload=None):
        self.requests.append((path, payload))
        value = next(self.pages)
        if not isinstance(value, dict) or "primitive" not in value:
            return value
        if isinstance(value["values"], str):
            return b"invalid IPC"
        primitive = value["primitive"]
        flat = pa.array(np.asarray(value["values"], dtype=cloud._DTYPES[primitive]).reshape(-1))
        width = int(np.prod(value["shape"]))
        offsets = pa.array(
            [i * width for i in range(len(value["timestamps"]) + 1)], type=pa.int32()
        )
        schema = pa.schema(
            [("time_us", pa.int64()), ("values", pa.list_(flat.type))],
            metadata={
                k: json.dumps(v) if k in ("shape", "next_cursor") else str(v)
                for k, v in value.items()
                if k not in ("timestamps", "values")
            },
        )
        batch = pa.record_batch(
            [
                pa.array(value["timestamps"], type=pa.int64()),
                pa.ListArray.from_arrays(offsets, flat),
            ],
            schema=schema,
        )
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, schema) as writer:
            writer.write_batch(batch)
        return sink.getvalue().to_pybytes()


def test_scope_requires_cloud_environment(monkeypatch):
    monkeypatch.delenv("ELODIN_CLOUD_BROKER_URL", raising=False)
    monkeypatch.delenv("ELODIN_CLOUD_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="only inside a Cloud execution"):
        cloud.runs()
    with pytest.raises(AttributeError, match="script function"):
        _ = cloud.signal_stats
    with pytest.raises(AttributeError, match="script function"):
        _ = cloud.open_recording


@pytest.mark.parametrize("primitive", cloud._DTYPES)
def test_scalar_primitive_and_duplicate_timestamp_pages(primitive):
    broker = Broker(
        [
            page([10, 10], [0, 1], primitive, cursor="page2"),
            page([10, 11], [1, 0], primitive),
        ]
    )
    with cloud.QuickClient(broker, str(uuid4())) as db:
        timestamps, values = db.time_series("phase", 10, 12)
    np.testing.assert_array_equal(timestamps, [10, 10, 10, 11])
    assert timestamps.dtype == np.dtype("<i8")
    assert values.dtype == cloud._DTYPES[primitive]
    np.testing.assert_array_equal(values, [0, 1, 1, 0])
    assert broker.requests[1][1]["cursor"] == "page2"
    assert broker.requests[1][1]["publication"] == "run-v1"
    with pytest.raises(RuntimeError, match="closed"):
        db.components()


def test_exact_u64_and_tensor_shape():
    broker = Broker(
        [
            page([1], [[2**64 - 1, 2**53 + 1]], shape=[2], cursor="page2"),
            page([2], [[2**63 + 1, 0]], shape=[2]),
        ]
    )
    timestamps, values = cloud.QuickClient(broker, str(uuid4())).time_series("counter", 0, 3)
    assert timestamps.tolist() == [1, 2]
    assert values.shape == (2, 2)
    assert values.tolist() == [[2**64 - 1, 2**53 + 1], [2**63 + 1, 0]]


def test_limit_stops_without_reading_next_page():
    broker = Broker([page([1, 2], [7, 8], cursor="more")])
    _, values = cloud.QuickClient(broker, str(uuid4())).time_series("counter", 0, 3, limit=2)
    assert values.tolist() == [7, 8]
    assert len(broker.requests) == 1


def test_latest_and_empty_series():
    broker = Broker([page([9], [[[1, 2], [3, 4]]], "i32", [2, 2]), page([], [], "f32", [3])])
    db = cloud.QuickClient(broker, str(uuid4()))
    latest = db.latest("tensor")
    assert latest.timestamp_us == 9
    assert latest.values.shape == (2, 2)
    assert latest.values.dtype == np.dtype("<i4")
    timestamps, values = db.time_series("position", 0, 10)
    assert timestamps.shape == (0,)
    assert values.shape == (0, 3)
    with pytest.raises(AttributeError, match="full_database: true"):
        db.sql("SELECT 1")


@pytest.mark.parametrize("invalid", ["publication", "schema", "cursor", "range", "bytes"])
def test_invalid_or_changed_pages_fail_completely(invalid):
    second = page([2], [8])
    if invalid == "publication":
        second["publication"] = "run-v2"
    elif invalid == "schema":
        second = page([2], [8], "i64")
    elif invalid == "cursor":
        second["next_cursor"] = "page2"
    elif invalid == "range":
        second = page([3], [8])
    else:
        second["values"] = "not base64"
    db = cloud.QuickClient(Broker([page([1], [7], cursor="page2"), second]), str(uuid4()))
    with pytest.raises(RuntimeError):
        db.time_series("counter", 0, 3)


def test_broker_manifest_metadata_auth_and_safe_errors(monkeypatch):
    run = str(uuid4())
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            requests.append((self.path, self.headers.get("Authorization")))
            if self.path == "/runs":
                body = {
                    "mode": "quick",
                    "runs": [{"id": run, "name": "flight", "start_us": 10, "end_us": 20}],
                }
            elif self.path.endswith("/components"):
                body = {
                    "counter": {
                        "prim_type": "u64",
                        "shape": [],
                        "element_names": [],
                        "metadata": {"unit": "count"},
                    }
                }
            elif self.path.endswith("/earliest_timestamp"):
                body = {"timestamp_us": 10}
            else:
                self.send_response(413)
                self.end_headers()
                self.wfile.write(json.dumps({"error": "read is 9 MiB; limit 4 MiB"}).encode())
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    worker.start()
    monkeypatch.setenv("ELODIN_CLOUD_BROKER_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("ELODIN_CLOUD_TOKEN", "test-capability")
    try:
        scoped = cloud.runs()
        assert len(scoped) == 1 and scoped[0].id == run and scoped[0].name == "flight"
        with scoped[0].client() as db:
            assert db.components()["counter"].metadata == {"unit": "count"}
            assert db.earliest_timestamp() == 10
        with pytest.raises(RuntimeError, match="9 MiB; limit 4 MiB"):
            cloud._Broker().read("/too-large")
        assert all(auth == "Bearer test-capability" for _, auth in requests)
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def test_full_mode_uses_only_private_local_database(monkeypatch):
    addresses = []
    monkeypatch.setattr(
        cloud.Client, "connect", lambda address: addresses.append(address) or "client"
    )
    run = cloud.Run(str(uuid4()), "flight", 0, 10, Broker([]), "127.0.0.1:2240")
    assert run.client() == "client"
    assert addresses == ["127.0.0.1:2240"]
    with pytest.raises(RuntimeError, match="127.0.0.1"):
        cloud.Run(str(uuid4()), "flight", 0, 10, Broker([]), "elsewhere:2240").client()


def test_latest_scalar_is_a_zero_dimensional_array():
    db = cloud.QuickClient(Broker([page([1], [2**64 - 1])]), str(uuid4()))
    sample = db.latest("counter")
    assert isinstance(sample.values, np.ndarray)
    assert sample.values.shape == ()
    assert sample.values.dtype == np.dtype("<u8")
    assert int(sample.values) == 2**64 - 1


def test_full_manifest_supplies_run_database_address(monkeypatch):
    run = str(uuid4())
    monkeypatch.setattr(
        cloud,
        "_Broker",
        lambda: Broker(
            [
                {
                    "mode": "full",
                    "runs": [
                        {
                            "id": run,
                            "name": "flight",
                            "start_us": 1,
                            "end_us": 2,
                            "address": "127.0.0.1:2240",
                        }
                    ],
                }
            ]
        ),
    )
    assert cloud.runs()[0]._address == "127.0.0.1:2240"


def test_trusted_runner_manifest_uses_local_full_database(monkeypatch, tmp_path):
    import json

    run = str(uuid4())
    manifest = tmp_path / "runs.json"
    manifest.write_text(
        json.dumps(
            {
                "mode": "full",
                "runs": [
                    {
                        "id": run,
                        "name": "flight",
                        "start_us": 1,
                        "end_us": 2,
                        "address": "127.0.0.1:2240",
                    }
                ],
            }
        )
    )
    monkeypatch.setenv("ELODIN_CLOUD_MANIFEST", str(manifest))
    monkeypatch.setattr(cloud, "_Broker", lambda: Broker([]))
    scoped = cloud.runs()[0]
    assert scoped.id == run
    assert scoped._address == "127.0.0.1:2240"


@pytest.mark.parametrize("shape", [[], [2, 3]])
def test_zero_limit_returns_typed_empty_arrays(shape):
    broker = Broker([page([], [], "f32", shape, cursor="unused")])
    timestamps, values = cloud.QuickClient(broker, str(uuid4())).time_series(
        "position", 0, 3, limit=0
    )
    assert timestamps.shape == (0,) and timestamps.dtype == np.dtype("<i8")
    assert values.shape == (0, *shape) and values.dtype == np.dtype("<f4")
    assert len(broker.requests) == 1
    assert broker.requests[0][1]["limit"] == 0


@pytest.mark.parametrize("limit", [np.int64(1), np.uint64(1)])
def test_numpy_integer_limit_serializes_through_real_broker(monkeypatch, limit):
    from io import BytesIO

    monkeypatch.setenv("ELODIN_CLOUD_BROKER_URL", "http://broker.test")
    monkeypatch.setenv("ELODIN_CLOUD_TOKEN", "test-capability")
    broker = cloud._Broker()
    body = Broker([page([1], [7])]).read("/samples", {})
    requests = []

    def respond(request, *, timeout):
        requests.append(json.loads(request.data))
        return BytesIO(body)

    monkeypatch.setattr(broker._http, "open", respond)
    timestamps, values = cloud.QuickClient(broker, str(uuid4())).time_series(
        "counter", 0, 3, limit=limit
    )
    assert timestamps.tolist() == [1] and values.tolist() == [7]
    assert requests[0]["limit"] == 1


def test_quick_client_capability_probes_report_missing_attributes():
    db = cloud.QuickClient(Broker([]), str(uuid4()))
    assert not hasattr(db, "sql")
    assert getattr(db, "sql", None) is None
    with pytest.raises(AttributeError, match="full_database: true"):
        db.sql("SELECT 1")


@pytest.mark.parametrize("name", ["find_runs", "signal_stats", "open_recording"])
def test_module_capability_probes_report_script_functions_absent(name):
    assert not hasattr(cloud, name)
    assert getattr(cloud, name, None) is None
    with pytest.raises(AttributeError, match="script function"):
        getattr(cloud, name)


def nullable_page(primitive, values):
    scalar = pa.from_numpy_dtype(cloud._DTYPES[primitive])
    table = pa.table(
        {
            "time_us": pa.array([1], type=pa.int64()),
            "values": pa.array([values], type=pa.list_(scalar)),
        }
    ).replace_schema_metadata(
        {"primitive": primitive, "publication": "run-v1", "shape": "[2]", "next_cursor": "null"}
    )
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue().to_pybytes()


@pytest.mark.parametrize("primitive", ["f32", "f64"])
def test_float_child_nulls_are_rejected_but_nan_is_preserved(primitive):
    db = cloud.QuickClient(Broker([nullable_page(primitive, [1.0, None])]), str(uuid4()))
    with pytest.raises(RuntimeError, match="Invalid typed Cloud sample page"):
        db.time_series("position", 0, 3)
    db = cloud.QuickClient(Broker([nullable_page(primitive, [1.0, float("nan")])]), str(uuid4()))
    _, values = db.time_series("position", 0, 3)
    assert values[0, 0] == 1.0 and np.isnan(values[0, 1])


def test_invalid_first_page_does_not_pin_publication():
    # Use valid IPC with an invalid primitive so validation fails after reading metadata.
    raw = Broker([page([1], [7])]).read("/samples", {})
    table = pa.ipc.open_stream(raw).read_all()
    metadata = {
        **table.schema.metadata,
        b"primitive": b"invalid",
        b"publication": b"invalid-publication",
    }
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema.with_metadata(metadata)) as writer:
        writer.write_table(table)
    broker = Broker([sink.getvalue().to_pybytes(), page([1], [7], publication="valid-publication")])
    db = cloud.QuickClient(broker, str(uuid4()))
    with pytest.raises(RuntimeError, match="Invalid typed Cloud sample page"):
        db.time_series("counter", 0, 3)
    timestamps, values = db.time_series("counter", 0, 3)
    assert timestamps.tolist() == [1] and values.tolist() == [7]
    assert broker.requests[1][1]["publication"] is None


def test_multi_page_cursor_cycle_is_rejected():
    broker = Broker([page([1], [7], cursor=cursor) for cursor in ("a", "b", "a")])
    db = cloud.QuickClient(broker, str(uuid4()))
    with pytest.raises(RuntimeError, match="cursor did not advance"):
        db.time_series("counter", 0, 3)
    assert len(broker.requests) == 3
