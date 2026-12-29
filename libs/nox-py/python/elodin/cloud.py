"""Read the recordings in a Cloud Python analysis with the ``elodin.db`` API.

``runs()`` is available only inside a Cloud execution. Quick clients implement
``components``, ``time_series``, ``latest`` and ``earliest_timestamp``. Full-mode
clients connect to the runner's private local databases and support all DB methods.
Write analysis files to the directory in ``ELODIN_OUTPUT_DIR``.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from operator import index
from typing import Any, Self
from uuid import UUID

import numpy as np

from .db import Client, Sample

_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_DTYPES = {
    name: np.dtype(dtype)
    for name, dtype in {
        "f64": "<f8",
        "f32": "<f4",
        "i64": "<i8",
        "i32": "<i4",
        "i16": "<i2",
        "i8": "i1",
        "u64": "<u8",
        "u32": "<u4",
        "u16": "<u2",
        "u8": "u1",
        "bool": "?",
    }.items()
}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _Broker:
    def __init__(self) -> None:
        self._url = os.environ.get("ELODIN_CLOUD_BROKER_URL", "").rstrip("/")
        self._token = os.environ.get("ELODIN_CLOUD_TOKEN", "")
        if not self._url or not self._token:
            raise RuntimeError("elodin.cloud.runs() is available only inside a Cloud execution")
        self._http = urllib.request.build_opener(_NoRedirect())

    def read(self, path: str, payload: dict | None = None) -> Any:
        request = urllib.request.Request(
            self._url + path,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Authorization": "Bearer " + self._token, "Content-Type": "application/json"},
        )
        try:
            with self._http.open(
                request,
                timeout=(
                    None
                    if int(os.environ.get("ELODIN_QUERY_SECONDS", "10")) == 0
                    else int(os.environ.get("ELODIN_QUERY_SECONDS", "10")) * 2 + 30
                ),
            ) as response:
                body = response.read(_MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as error:
            # Broker error bodies contain public budget/scope errors, never credentials.
            body = error.read(_MAX_RESPONSE_BYTES + 1)
            if len(body) <= _MAX_RESPONSE_BYTES:
                try:
                    message = json.loads(body).get("error")
                except (ValueError, AttributeError):
                    message = None
                if isinstance(message, str):
                    raise RuntimeError(message) from None
            raise RuntimeError(f"Cloud read failed (HTTP {error.code})") from None
        except urllib.error.URLError:
            raise RuntimeError("Cloud broker unavailable") from None
        if len(body) > _MAX_RESPONSE_BYTES:
            raise RuntimeError("Cloud response exceeds the page byte limit")
        return body if path.endswith("/samples") else json.loads(body)


@dataclass(frozen=True)
class _Component:
    name: str
    prim_type: str
    shape: list[int]
    element_names: list[str]
    metadata: dict[str, str]


class QuickClient:
    """The four read methods of ``elodin.Client``, over typed complete pages.

    Integer values and timestamps travel as little-endian bytes, never floats.
    A read either returns every requested sample or raises; it never reduces data.
    """

    def __init__(self, broker: _Broker, run: str) -> None:
        self._broker = broker
        self._path = f"/runs/{UUID(run)}"
        self._closed = False
        self._publication: str | None = None

    def _read(self, suffix: str, payload: dict | None = None) -> Any:
        if self._closed:
            raise RuntimeError("Cloud client is closed")
        return self._broker.read(self._path + suffix, payload)

    def components(self) -> dict[str, _Component]:
        return {
            name: _Component(name=name, **info) for name, info in self._read("/components").items()
        }

    def earliest_timestamp(self) -> int:
        return self._read("/earliest_timestamp")["timestamp_us"]

    def _page(self, payload: dict) -> tuple[dict, np.ndarray, np.ndarray]:
        import pyarrow as pa

        try:
            stream = pa.ipc.open_stream(
                self._read("/samples", {**payload, "publication": self._publication})
            )
            metadata = stream.schema.metadata
            page = {
                key: metadata[key.encode()].decode()
                for key in ("primitive", "publication", "shape", "next_cursor")
            }
            page["shape"] = json.loads(page["shape"])
            page["next_cursor"] = json.loads(page["next_cursor"])
            table = stream.read_all()
            if table.schema.field("time_us").type != pa.int64():
                raise ValueError("invalid timestamp type")
        except (pa.ArrowException, KeyError, ValueError, TypeError):
            raise RuntimeError("Invalid typed Cloud sample page") from None
        publication = page["publication"]
        if not isinstance(publication, str) or not publication:
            raise RuntimeError("Cloud samples have no publication identity")
        if self._publication is not None and publication != self._publication:
            raise RuntimeError("Recording changed during this analysis; start a new execution")
        try:
            dtype = _DTYPES[page["primitive"]]
            shape = page["shape"]
            if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
                raise ValueError("invalid shape")
            timestamps = table.column("time_us").to_numpy(zero_copy_only=False)
            column = table.column("values").combine_chunks()
            flat = column.flatten()
            values = flat.to_numpy(zero_copy_only=False)
            if (
                values.dtype != dtype
                or flat.null_count
                or column.null_count
                or table.column("time_us").null_count
            ):
                raise ValueError("invalid sample type")
            width = int(np.prod(shape))
            if any(len(value) != width for value in column):
                raise ValueError("invalid sample width")
            values = values.reshape((len(timestamps), *shape))
        except (KeyError, ValueError, TypeError):
            raise RuntimeError("Invalid typed Cloud sample page") from None
        self._publication = publication
        return page, timestamps, values

    def time_series(
        self, name: str, start_us: int, stop_us: int, limit: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        limit = None if limit is None else index(limit)
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        chunks_t, chunks_v = [], []
        cursor = None
        seen_cursors = set()
        remaining = limit
        primitive, shape = None, None
        while True:
            page, timestamps, values = self._page(
                {
                    "name": name,
                    "start_us": int(start_us),
                    "stop_us": int(stop_us),
                    "limit": remaining,
                    "cursor": cursor,
                    "latest": False,
                }
            )
            if primitive is not None and (primitive != page["primitive"] or shape != page["shape"]):
                raise RuntimeError("Cloud sample schema changed between pages")
            primitive, shape = page["primitive"], page["shape"]
            if np.any(timestamps < start_us) or np.any(timestamps >= stop_us):
                raise RuntimeError("Cloud samples outside the requested time range")
            if remaining is not None:
                if len(timestamps) > remaining:
                    raise RuntimeError("Cloud samples exceed the requested limit")
                remaining -= len(timestamps)
            chunks_t.append(timestamps)
            chunks_v.append(values)
            following = page.get("next_cursor")
            if following is None or remaining == 0:
                break
            if not isinstance(following, str) or following in seen_cursors or not len(timestamps):
                raise RuntimeError("Cloud sample cursor did not advance")
            seen_cursors.add(following)
            cursor = following
        return np.concatenate(chunks_t), np.concatenate(chunks_v)

    def latest(self, name: str) -> Sample | None:
        _, timestamps, values = self._page({"name": name, "latest": True, "limit": 1})
        if len(timestamps) > 1:
            raise RuntimeError("Cloud latest returned more than one sample")
        if not len(timestamps):
            return None
        return Sample(name=name, timestamp_us=int(timestamps[0]), values=np.asarray(values[0]))

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> Self:
        if self._closed:
            raise RuntimeError("Cloud client is closed")
        return self

    def __exit__(self, *exc: object) -> bool:
        self.close()
        return False

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        raise AttributeError(f"{name} is unavailable in quick mode; set full_database: true")


@dataclass(frozen=True)
class Run:
    """One recording authorized for this execution. Times are integer microseconds."""

    id: str
    name: str
    start_us: int | None
    end_us: int | None
    _broker: _Broker
    _address: str | None = None

    def client(self) -> QuickClient | Client:
        if self._address is None:
            return QuickClient(self._broker, self.id)
        host, port = self._address.rsplit(":", 1)
        if host != "127.0.0.1" or not 1 <= int(port) <= 65535:
            raise RuntimeError("Full-mode database must run on 127.0.0.1")
        return Client.connect(self._address)


def runs() -> list[Run]:
    """The runs in this execution's scope, in the order requested at start."""
    broker = _Broker()
    local = os.environ.get("ELODIN_CLOUD_MANIFEST")
    if local:
        with open(local) as stream:
            manifest = json.load(stream)
    else:
        manifest = broker.read("/runs")
    mode = manifest["mode"]
    if mode not in ("quick", "full"):
        raise RuntimeError("Unknown Cloud execution mode")
    result = []
    for item in manifest["runs"]:
        address = item.get("address") if mode == "full" else None
        if mode == "full" and not address:
            raise RuntimeError("Full-mode recording has no local database")
        result.append(
            Run(
                str(UUID(item["id"])),
                item["name"],
                item["start_us"],
                item["end_us"],
                broker,
                address,
            )
        )
    return result


def __getattr__(name: str) -> Any:
    if name in {
        "find_projects",
        "find_runs",
        "find_signals",
        "open_recording",
        "run_analysis",
        "analysis_result",
        "download_files",
    } or name.startswith("signal_"):
        raise AttributeError(
            f"{name} is a script function; use elodin.cloud.runs() and run.client() in an analysis"
        )
    raise AttributeError(name)
