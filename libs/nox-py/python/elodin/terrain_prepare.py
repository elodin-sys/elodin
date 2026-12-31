"""Prepare explicit Photo 3D tilesets for declared regions, without running a simulation."""

from __future__ import annotations

import copy
import hashlib
import http.client
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import Request, getproxies, urlopen

import numpy as np

ROOT = "https://tile.googleapis.com/v1/3dtiles/root.json"
IDENTITY = np.eye(4)
MAX_RESOURCE_BYTES = 256 * 1024 * 1024
MAX_PACKAGE_BYTES = 4 * 1024**3
DEFAULT_WORKERS = 16
# A degree is about 111 km. This slack covers a JSON round-trip of the bounds
# without treating a genuinely smaller package as sufficient.
COVERAGE_TOLERANCE_DEG = 1e-5
_STDLIB_URLOPEN = urlopen


def canonical(url):
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.netloc != "tile.googleapis.com"
        or not parts.path.startswith("/v1/3dtiles/")
    ):
        raise ValueError("Only Google Photo 3D resources are supported")
    query = sorted((k, v) for k, v in parse_qsl(parts.query) if k not in {"key", "session"})
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


def read_json(path):
    try:
        value = json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError("Malformed terrain manifest") from error
    if not isinstance(value, dict):
        raise ValueError("Terrain manifest must be an object")
    return value


def validate_package(directory, request, *, exact=False):
    """Verify declared coverage and every prepared file before an offline run."""
    manifest = read_json(directory / "prepared-region.json")
    from .terrain import TerrainRegion

    try:
        previous_regions = manifest["regions"]
        if not isinstance(previous_regions, list) or not previous_regions:
            raise ValueError("Missing terrain regions")
        for old in previous_regions:
            TerrainRegion(**old)
        files = manifest["files"]
        if not isinstance(files, dict) or not all(
            isinstance(name, str) and isinstance(digest, str) for name, digest in files.items()
        ):
            raise ValueError("Invalid terrain file manifest")
        if not isinstance(manifest["tiles"], int) or not isinstance(manifest["bytes"], int):
            raise ValueError("Invalid terrain package counts")
    except (KeyError, TypeError) as error:
        raise ValueError("Malformed terrain package manifest") from error
    regions = json.loads(json.dumps(request["regions"]))
    if exact and previous_regions != regions:
        raise ValueError("Prepared terrain regions changed; prepare the requested coverage")
    if manifest.get("version") != 1 or manifest.get("asset_id") != request["asset_id"]:
        raise ValueError("Terrain package provider/version mismatch")
    for region in regions:
        w, s, e, n = region["bounds"]
        if not any(_covers(old, w, s, e, n, region["max_error"]) for old in previous_regions):
            raise ValueError("Prepared terrain does not cover the requested region/detail")
    if "tileset.json" not in files or "package.json" not in files:
        raise ValueError("Terrain package has no verified entrypoint")
    for relative, expected in files.items():
        path = directory / relative
        if not path.resolve().is_relative_to(directory.resolve()) or path.is_symlink():
            raise ValueError("Terrain package reference escapes its directory")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Terrain file changed or is corrupt: {relative}")
    return manifest


def _covers(prepared, west, south, east, north, max_error) -> bool:
    slack = COVERAGE_TOLERANCE_DEG
    left, bottom, right, top = prepared["bounds"]
    return (
        left <= west + slack
        and bottom <= south + slack
        and right >= east - slack
        and top >= north - slack
        and prepared["max_error"] <= max_error
    )


def trig_interval(lo, hi, cosine=False):
    if cosine:
        lo += math.pi / 2
        hi += math.pi / 2
    values = [math.sin(lo), math.sin(hi)]
    for k in range(
        math.ceil((lo - math.pi / 2) / math.pi), math.floor((hi - math.pi / 2) / math.pi) + 1
    ):
        values.append(math.sin(math.pi / 2 + k * math.pi))
    return min(values), max(values)


def product(*intervals):
    low, high = 1.0, 1.0
    for a, b in intervals:
        values = [low * a, low * b, high * a, high * b]
        low, high = min(values), max(values)
    return low, high


def region_aabb(bounds, heights=(-12000.0, 100000.0)):
    """Conservative ECEF box: interval arithmetic includes the curved WGS84 surface."""
    west, south, east, north = np.radians(bounds)
    # WGS84 prime-vertical radius is between these limits at every latitude.
    radial = (6378137.0 + heights[0], 6399594.0 + heights[1])
    vertical = (
        6378137.0 * (1 - 0.0066943799901413165) + heights[0],
        6399594.0 * (1 - 0.0066943799901413165) + heights[1],
    )
    lat_cos = trig_interval(south, north, True)
    return np.array(
        [
            product(radial, lat_cos, trig_interval(west, east, True)),
            product(radial, lat_cos, trig_interval(west, east)),
            product(vertical, trig_interval(south, north)),
        ]
    )


def tile_aabb(volume, transform):
    if "region" in volume:
        west, south, east, north, low, high = volume["region"]
        if west > east:  # Antimeridian-spanning coarse parents: do not cull them.
            west, east = -math.pi, math.pi
        # 3D Tiles geographic regions are already Earth-fixed; ignore transform.
        return region_aabb(np.degrees([west, south, east, north]), (low, high))
    if "box" in volume:
        values = np.asarray(volume["box"], dtype=float)
        if values.shape != (12,) or not np.all(np.isfinite(values)):
            raise ValueError("Invalid tile bounding box")
        center = transform[:3, :3] @ values[:3] + transform[:3, 3]
        axes = transform[:3, :3] @ values[3:].reshape((3, 3), order="F")
        radius = np.abs(axes).sum(axis=1)
    elif "sphere" in volume:
        values = np.asarray(volume["sphere"], dtype=float)
        if values.shape != (4,) or not np.all(np.isfinite(values)) or values[3] < 0:
            raise ValueError("Invalid tile bounding sphere")
        center = transform[:3, :3] @ values[:3] + transform[:3, 3]
        radius = np.linalg.norm(transform[:3, :3], axis=1) * values[3]
    else:
        raise ValueError("Unsupported tile bounding volume")
    return np.column_stack((center - radius, center + radius))


def intersects(a, b):
    return bool(np.all(a[:, 0] <= b[:, 1]) and np.all(b[:, 0] <= a[:, 1]))


def intersects_geographic(bounds, geographic):
    """Conservative angular culling, avoiding the long radial extent of ECEF boxes."""
    center = bounds.mean(axis=1)
    radius = float(np.linalg.norm((bounds[:, 1] - bounds[:, 0]) / 2))
    distance = float(np.linalg.norm(center))
    if distance <= radius:
        return True
    alpha = math.asin(min(1.0, radius / distance))
    latitude = math.atan2(center[2], math.hypot(center[0], center[1]))
    longitude = math.atan2(center[1], center[0])
    west, south, east, north = np.radians(geographic)

    def geocentric(lat, height):
        radius = 6378137 / math.sqrt(1 - 0.0066943799901413165 * math.sin(lat) ** 2)
        return math.atan2(
            (radius * (1 - 0.0066943799901413165) + height) * math.sin(lat),
            (radius + height) * math.cos(lat),
        )

    bottom = min(geocentric(south, height) for height in (-12000, 100000))
    top = max(geocentric(north, height) for height in (-12000, 100000))
    if latitude + alpha < bottom or latitude - alpha > top:
        return False
    if abs(latitude) + alpha >= math.pi / 2:
        return True
    span = math.asin(min(1.0, math.sin(alpha) / math.cos(latitude)))
    delta = (longitude - (west + east) / 2 + math.pi) % (2 * math.pi) - math.pi
    return abs(delta) <= (east - west) / 2 + span


def validate_glb(data):
    if len(data) < 20:
        raise ValueError("Truncated terrain GLB")
    magic, version, size, json_size, kind = struct.unpack_from("<4sIIII", data)
    if (
        magic != b"glTF"
        or version != 2
        or size != len(data)
        or kind != 0x4E4F534A
        or json_size > len(data) - 20
    ):
        raise ValueError("Invalid terrain GLB")
    document = json.loads(data[20 : 20 + json_size])
    for group in ("buffers", "images"):
        for item in document.get(group, []):
            if "uri" in item and not item["uri"].startswith("data:"):
                raise ValueError("Terrain GLB has an external dependency")


class GoogleSource:
    def __init__(self, token, cache, existing=None):
        self.cache = cache
        self.existing = existing
        self.existing_resources = {}
        self.existing_hashes = {}
        if existing is not None and (existing / "prepared-region.json").is_file():
            try:
                self.existing_resources = read_json(existing / "package.json")["resources"]
                self.existing_hashes = read_json(existing / "prepared-region.json")["files"]
                if not isinstance(self.existing_resources, dict) or not isinstance(
                    self.existing_hashes, dict
                ):
                    raise ValueError("Invalid terrain package index")
            except (ValueError, OSError, KeyError):
                # A damaged package can be repaired from the provider/cache.
                self.existing_resources = {}
                self.existing_hashes = {}
        self.credentials = {}
        self.downloads = 0
        self.hits = 0
        self.bytes = 0
        self.documents = {}
        self._lock = threading.Lock()
        self._local = threading.local()
        self._all_conns = []
        endpoint = "https://api.cesium.com/v1/assets/2275207/endpoint"
        grant = json.loads(
            self.download(Request(endpoint, headers={"Authorization": f"Bearer {token}"}))
        )
        if grant.get("externalType") != "3DTILES":
            raise ValueError("Expected an external Photo 3D ion asset")
        url = grant.get("options", {}).get("url", grant.get("url", ""))
        if canonical(url) != ROOT:
            raise ValueError("Unexpected Photo 3D entrypoint")
        self.credentials = dict(parse_qsl(urlsplit(url).query))
        self.attributions = grant.get("attributions", [])
        self.cache.mkdir(parents=True, exist_ok=True)

    def close(self):
        lock = getattr(self, "_lock", None)
        conns = getattr(self, "_all_conns", None)
        if not conns:
            return
        if lock is not None:
            with lock:
                to_close = list(conns)
                conns.clear()
        else:
            to_close = list(conns)
            conns.clear()
        for conn in to_close:
            try:
                conn.close()
            except OSError:
                pass

    def _fetch_keepalive(self, request):
        parts = urlsplit(request.full_url)
        proxies = getproxies()
        if parts.scheme != "https" or "https" in proxies or "all" in proxies:
            with urlopen(request, timeout=60) as response:
                return response.read(MAX_RESOURCE_BYTES + 1)
        local = getattr(self, "_local", None)
        if local is None:
            local = threading.local()
            self._local = local
        conns = getattr(local, "conns", None)
        if conns is None:
            conns = {}
            local.conns = conns
        conn = conns.get(parts.netloc)
        if conn is None:
            conn = http.client.HTTPSConnection(parts.netloc, timeout=60)
            conns[parts.netloc] = conn
            all_conns = getattr(self, "_all_conns", None)
            lock = getattr(self, "_lock", None)
            if all_conns is not None and lock is not None:
                with lock:
                    all_conns.append(conn)
        target = parts.path + (f"?{parts.query}" if parts.query else "")
        headers = {k: v for k, v in request.header_items()}
        headers.setdefault("Connection", "keep-alive")
        try:
            conn.request("GET", target, headers=headers)
            response = conn.getresponse()
            if 300 <= response.status < 400:
                conn.close()
                conns.pop(parts.netloc, None)
                with urlopen(request, timeout=60) as redirected:
                    return redirected.read(MAX_RESOURCE_BYTES + 1)
            if response.status >= 400:
                conn.close()
                conns.pop(parts.netloc, None)
                raise HTTPError(
                    request.full_url, response.status, response.reason, response.headers, None
                )
            data = response.read(MAX_RESOURCE_BYTES + 1)
            if response.will_close or len(data) > MAX_RESOURCE_BYTES:
                conn.close()
                conns.pop(parts.netloc, None)
            return data
        except (http.client.HTTPException, OSError, TimeoutError):
            conn.close()
            conns.pop(parts.netloc, None)
            raise

    def download(self, request):
        for attempt in range(3):
            try:
                if urlopen is not _STDLIB_URLOPEN:
                    with urlopen(request, timeout=60) as response:
                        data = response.read(MAX_RESOURCE_BYTES + 1)
                else:
                    data = self._fetch_keepalive(request)
                break
            except HTTPError as error:
                message = f"Terrain download failed (HTTP {error.code}); rerun preparation to retry"
                if error.code not in {408, 429, 500, 502, 503, 504}:
                    raise ValueError(message) from None
            except (URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError):
                message = "Terrain download failed or timed out; rerun preparation to retry"
            if attempt == 2:
                raise ValueError(message) from None
            print("Temporary terrain download failure; retrying…", flush=True)
            time.sleep(2**attempt)
        if len(data) > MAX_RESOURCE_BYTES:
            raise ValueError("Terrain resource exceeds the preparation size limit")
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                self.bytes += len(data)
                if self.bytes > MAX_PACKAGE_BYTES:
                    raise ValueError("Terrain preparation exceeded 4 GiB; reduce region/detail")
                self.downloads += 1
        else:
            self.bytes += len(data)
            if self.bytes > MAX_PACKAGE_BYTES:
                raise ValueError("Terrain preparation exceeded 4 GiB; reduce region/detail")
            self.downloads += 1
        return data

    def get(self, url):
        key = canonical(url)
        with self._lock:
            cached_doc = self.documents.get(key)
        if cached_doc is not None:
            return cached_doc
        relative = self.existing_resources.get(key)
        if self.existing is not None and isinstance(relative, str) and relative.endswith(".glb"):
            path = self.existing / relative
            if path.resolve().is_relative_to(self.existing.resolve()) and path.is_file():
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() == self.existing_hashes.get(relative):
                    validate_glb(data)
                    with self._lock:
                        self.hits += 1
                    return data
        cache_path = self.cache / hashlib.sha256(key.encode()).hexdigest()
        # Refresh hierarchy documents to obtain a current session and discover changes.
        if cache_path.exists() and not urlsplit(key).path.endswith(".json"):
            with self._lock:
                self.hits += 1
            return cache_path.read_bytes()
        parts = urlsplit(url)
        with self._lock:
            creds = dict(self.credentials)
        query = {**dict(parse_qsl(parts.query)), **creds}
        authorized = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))
        data = self.download(Request(authorized))
        if not data.startswith(b"glTF"):
            # Discover the session from the fresh root before fetching its descendants.
            document = json.loads(data)

            def sessions(value):
                if isinstance(value, dict):
                    for name, child in value.items():
                        if name in {"uri", "url"} and isinstance(child, str):
                            session = dict(parse_qsl(urlsplit(child).query)).get("session")
                            if session:
                                with self._lock:
                                    self.credentials["session"] = session
                                return True
                        if sessions(child):
                            return True
                elif isinstance(value, list):
                    return any(sessions(child) for child in value)
                return False

            if key == ROOT:
                sessions(document)
            with self._lock:
                self.documents[key] = data
        else:
            validate_glb(data)
            temporary = cache_path.with_suffix(f".part.{threading.get_ident()}")
            temporary.write_bytes(data)
            temporary.replace(cache_path)
        return data


class RegionPackage:
    def __init__(self, source, directory, regions, *, executor=None):
        self.source = source
        self.directory = directory
        self.executor = executor
        self.regions = [
            (region_aabb(region["bounds"]), region["bounds"], region["max_error"])
            for region in regions
        ]
        self.resources = {}
        self.pending_glbs = {}
        self.files = {}
        self.visiting = set()
        self.nodes = 0
        self.tiles = 0
        self.coarser_leaf_tiles = 0
        self.largest_leaf_error = 0.0
        self.byte_count = 0

    def _check_credentials_absent(self, data):
        if any(
            value.encode() in data
            for value in getattr(self.source, "credentials", {}).values()
            if len(value) >= 8
        ):
            raise ValueError("Provider credentials remain in a prepared resource")

    def write(self, name, data):
        self._check_credentials_absent(data)
        self.byte_count += len(data)
        if self.byte_count > MAX_PACKAGE_BYTES:
            raise ValueError("Prepared terrain exceeds 4 GiB; reduce region/detail")
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.files[name] = hashlib.sha256(data).hexdigest()

    def json(self, name, value):
        self.write(name, json.dumps(value, separators=(",", ":"), allow_nan=False).encode())

    def source_node(self, node, base):
        for content in [node["content"]] if "content" in node else node.get("contents", []):
            uri = content.pop("url", content.get("uri"))
            content["uri"] = canonical(urljoin(base, uri))
        for child in node.get("children", []):
            self.source_node(child, base)

    def _is_geometry_url(self, key):
        return not urlsplit(key).path.endswith(".json")

    def resource(self, url, transform, depth=0):
        key = canonical(url)
        if key in self.visiting or depth > 64:
            raise ValueError("Cyclic or excessively deep terrain hierarchy")
        if len(self.resources) >= 100000:
            raise ValueError("Terrain preparation has too many resources")
        digest = hashlib.sha256(key.encode()).hexdigest()
        if self._is_geometry_url(key):
            name = f"tiles/{digest}.glb"
            self.pending_glbs.setdefault(key, (url, name))
            self.resources[key] = name
            return name, False
        # Different inherited transforms must be traversed independently, even if the URI is shared.
        data = self.source.get(url)
        if data.startswith(b"glTF"):
            validate_glb(data)
            name = f"tiles/{digest}.glb"
            if name not in self.files:
                self.write(name, data)
                self.tiles += 1
            self.resources[key] = name
            return name, False
        document = json.loads(data)
        if not isinstance(document, dict) or "root" not in document:
            raise ValueError("Expected an explicit 3D Tiles tileset")
        self.visiting.add(key)
        try:
            original = copy.deepcopy(document)
            self.source_node(original["root"], key)
            source_name = f"source/{digest}.json"
            self.json(source_name, original)
            self.resources[key] = source_name
            document["root"] = self.node(document["root"], url, transform, depth + 1)
            local_digest = hashlib.sha256(key.encode() + transform.tobytes()).hexdigest()
            name = "tileset.json" if key == ROOT else f"tiles/{local_digest}.json"
            self.json(name, document)
            return name, True
        finally:
            self.visiting.remove(key)

    def _prefetch_child_tilesets(self, children, base, parent_transform, depth):
        if self.executor is None or len(children) < 2 or depth >= 64:
            return
        cached_docs = getattr(self.source, "documents", None)
        urls = []
        seen = set()
        for child in children:
            raw_tf = child.get("transform")
            if raw_tf is not None:
                arr = np.asarray(raw_tf, dtype=float)
                if arr.shape != (16,) or not np.all(np.isfinite(arr)):
                    continue
                tf = parent_transform @ arr.reshape((4, 4), order="F")
            else:
                tf = parent_transform
            try:
                bounds = tile_aabb(child["boundingVolume"], tf)
            except (KeyError, ValueError):
                continue
            if not any(
                intersects(bounds, region) and intersects_geographic(bounds, geographic)
                for region, geographic, _ in self.regions
            ):
                continue
            contents = [child["content"]] if "content" in child else child.get("contents", [])
            for content in contents:
                uri = content.get("url", content.get("uri"))
                if not isinstance(uri, str):
                    continue
                full = urljoin(base, uri)
                key = canonical(full)
                if (
                    key not in seen
                    and not self._is_geometry_url(key)
                    and (cached_docs is None or key not in cached_docs)
                ):
                    seen.add(key)
                    urls.append(full)
        if len(urls) > 1:
            futures = [self.executor.submit(self.source.get, url) for url in urls]
            try:
                for future in futures:
                    future.result()
            except Exception:
                for future in futures:
                    future.cancel()
                raise

    def finalize_glbs(self):
        if not self.pending_glbs:
            return
        items = sorted(self.pending_glbs.values(), key=lambda pair: pair[1])
        (self.directory / "tiles").mkdir(parents=True, exist_ok=True)

        def fetch_one(url, name):
            data = self.source.get(url)
            validate_glb(data)
            self._check_credentials_absent(data)
            (self.directory / name).write_bytes(data)
            return name, len(data), hashlib.sha256(data).hexdigest()

        completed = []
        running_bytes = self.byte_count
        if self.executor is not None and len(items) > 1:
            futures = [self.executor.submit(fetch_one, url, name) for url, name in items]
            try:
                for future in as_completed(futures):
                    name, size, digest = future.result()
                    running_bytes += size
                    if running_bytes > MAX_PACKAGE_BYTES:
                        raise ValueError("Prepared terrain exceeds 4 GiB; reduce region/detail")
                    completed.append((name, size, digest))
                    if len(completed) % 500 == 0:
                        total_mb = sum(item[1] for item in completed) / 1e6
                        print(
                            f"Preparing terrain: {len(completed)}/{len(items)} tiles, {total_mb:.1f} MB",
                            flush=True,
                        )
            except Exception:
                for future in futures:
                    future.cancel()
                raise
        else:
            for url, name in items:
                name, size, digest = fetch_one(url, name)
                running_bytes += size
                if running_bytes > MAX_PACKAGE_BYTES:
                    raise ValueError("Prepared terrain exceeds 4 GiB; reduce region/detail")
                completed.append((name, size, digest))
                if len(completed) % 100 == 0:
                    total_mb = sum(item[1] for item in completed) / 1e6
                    print(
                        f"Preparing terrain: {len(completed)}/{len(items)} tiles, {total_mb:.1f} MB",
                        flush=True,
                    )

        completed.sort(key=lambda item: item[0])
        for name, size, digest in completed:
            if name not in self.files:
                self.byte_count += size
                self.files[name] = digest
                self.tiles += 1

    def node(self, node, base, parent, depth):
        self.nodes += 1
        if self.nodes > 500000 or depth > 64:
            raise ValueError("Terrain preparation hierarchy exceeds its traversal limit")
        if "implicitTiling" in node or node.get("extensions"):
            raise ValueError("Terrain preparation requires explicit tiles without tile extensions")
        transform = np.asarray(node.get("transform", IDENTITY.flatten(order="F")), dtype=float)
        if transform.shape != (16,) or not np.all(np.isfinite(transform)):
            raise ValueError("Invalid tile transform")
        transform = parent @ transform.reshape((4, 4), order="F")
        bounds = tile_aabb(node["boundingVolume"], transform)
        matching = [
            error
            for region, geographic, error in self.regions
            if intersects(bounds, region) and intersects_geographic(bounds, geographic)
        ]
        if not matching:
            # An empty outside node retains bounds/refinement without a network reference.
            node.pop("content", None)
            node.pop("contents", None)
            node.pop("children", None)
            return node
        error = float(node["geometricError"]) * np.linalg.norm(transform[:3, :3], ord=2)
        if not math.isfinite(error) or error < 0:
            raise ValueError("Invalid terrain geometric error")
        contents = [node["content"]] if "content" in node else node.get("contents", [])
        has_geometry = False
        has_external = False
        for content in contents:
            uri = content.pop("url", content.get("uri"))
            target, external = self.resource(urljoin(base, uri), transform, depth)
            content["uri"] = ("../" if canonical(base) != ROOT else "") + target
            has_geometry |= not external
            has_external |= external
        if has_geometry and error <= min(matching):
            node.pop("children", None)
        else:
            children = node.get("children", [])
            if has_geometry and not has_external and not children and error > min(matching):
                # A provider leaf has no finer geometry to fetch, even online.
                # Keep its best available content and report this limit explicitly.
                self.coarser_leaf_tiles += 1
                self.largest_leaf_error = max(self.largest_leaf_error, error)
            self._prefetch_child_tilesets(children, base, transform, depth)
            node["children"] = [self.node(child, base, transform, depth + 1) for child in children]
        return node


def _resolve_workers(request):
    raw = request.get("workers")
    if raw is None:
        raw = os.environ.get("ELODIN_TERRAIN_WORKERS", DEFAULT_WORKERS)
    workers = int(raw)
    if workers < 1:
        raise ValueError("Terrain preparation workers must be at least 1")
    return workers


def prepare(request, source):
    from .terrain import TerrainRegion

    if (
        request.get("version") != 1
        or request.get("asset_id") != 2275207
        or not request.get("regions")
    ):
        raise ValueError("Declare Photo 3D terrain regions before preparation")
    for region in request["regions"]:
        TerrainRegion(**region)
    workers = _resolve_workers(request)
    dry_run = bool(request.get("dry_run", False))
    output = Path(request["output"])
    if output.is_symlink():
        raise ValueError("Terrain output must not be a symbolic link")
    if not dry_run and output.exists():
        try:
            result = validate_package(output, request, exact=True)
            print(
                f"Terrain ready: {result['tiles']} tiles, {result['bytes'] / 1e6:.1f} MB (reused)",
                flush=True,
            )
            return result
        except (ValueError, FileNotFoundError):
            if not (output / "prepared-region.json").is_file():
                raise ValueError(
                    "Refusing to replace a directory not created by terrain prepare"
                ) from None
    if dry_run:
        with tempfile.TemporaryDirectory(prefix=".terrain-dry-run-") as tmp:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                package = RegionPackage(
                    source,
                    Path(tmp),
                    request["regions"],
                    executor=executor if workers > 1 else None,
                )
                package.resource(ROOT, IDENTITY)
        report = {
            "version": 1,
            "asset_id": 2275207,
            "regions": request["regions"],
            "tiles": len(package.pending_glbs) + package.tiles,
            "coarser_leaf_tiles": package.coarser_leaf_tiles,
            "largest_leaf_error": package.largest_leaf_error,
            "dry_run": True,
        }
        print(
            f"Terrain dry run: {report['tiles']} tiles across {len(request['regions'])} region(s)",
            flush=True,
        )
        return report
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(f".{output.name}.prepare.lock")
    with lock.open("x"):
        pass
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    backup = output.with_name(f".{output.name}.previous")
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            package = RegionPackage(
                source,
                stage,
                request["regions"],
                executor=executor if workers > 1 else None,
            )
            package.resource(ROOT, IDENTITY)
            package.finalize_glbs()
        if package.tiles == 0:
            raise ValueError("No Photo 3D geometry was found for the declared regions")
        package.json(
            "package.json",
            {"version": 1, "ion_asset_id": 2275207, "root": ROOT, "resources": package.resources},
        )
        package.json("attribution.json", source.attributions)
        if "basemap" in request:
            package.write("earth-lowres.glb", Path(request["basemap"]).read_bytes())
        report = {
            "version": 1,
            "asset_id": 2275207,
            "regions": request["regions"],
            "tiles": package.tiles,
            "coarser_leaf_tiles": package.coarser_leaf_tiles,
            "largest_leaf_error": package.largest_leaf_error,
            "bytes": package.byte_count,
            "files": package.files,
        }
        (stage / "prepared-region.json").write_text(json.dumps(report, indent=2) + "\n")
        for path in [
            stage / name
            for name in package.files
            if name.endswith(".json")
            and not name.startswith("source/")
            and name not in {"package.json", "attribution.json"}
        ]:

            def check_references(value):
                if isinstance(value, dict):
                    for key, item in value.items():
                        if key.lower() in {"uri", "url", "schemauri"} and isinstance(item, str):
                            parts = urlsplit(item)
                            target = (path.parent / parts.path).resolve()
                            if (
                                parts.scheme
                                or parts.netloc
                                or parts.query
                                or parts.fragment
                                or not target.is_relative_to(stage.resolve())
                                or not target.is_file()
                            ):
                                raise ValueError(
                                    "A prepared terrain resource is missing or external"
                                )
                        check_references(item)
                elif isinstance(value, list):
                    for item in value:
                        check_references(item)

            check_references(read_json(path))
        validate_package(stage, request)
        if backup.exists():
            raise ValueError("Previous terrain backup exists; inspect it before preparing again")
        if output.exists():
            old = read_json(output / "prepared-region.json")
            allowed = set(old["files"]) | {"prepared-region.json"}
            if any(
                str(path.relative_to(output)) not in allowed
                for path in output.rglob("*")
                if path.is_file()
            ):
                raise ValueError("Terrain directory contains files not owned by preparation")
            output.rename(backup)
        try:
            stage.rename(output)
        except OSError:
            if backup.exists():
                backup.rename(output)
            raise
        if backup.exists():
            shutil.rmtree(backup)
        print(
            f"Terrain ready: {package.tiles} tiles, {package.byte_count / 1e6:.1f} MB", flush=True
        )
        if package.coarser_leaf_tiles:
            print(
                f"Provider detail limit: {package.coarser_leaf_tiles} leaf tiles are coarser than the requested target (largest geometric error {package.largest_leaf_error:.1f} m)",
                flush=True,
            )
        return report
    finally:
        if stage.exists():
            shutil.rmtree(stage)
        lock.unlink(missing_ok=True)


def main():
    request = read_json(Path(sys.argv[1]))
    # A valid package is usable without any provider connection or credentials.
    if not request.get("dry_run"):
        try:
            report = validate_package(Path(request["output"]), request, exact=True)
        except (FileNotFoundError, ValueError):
            pass
        else:
            print(
                f"Terrain ready: {report['tiles']} tiles, {report['bytes'] / 1e6:.1f} MB (reused)"
            )
            return
    cache = (
        Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
        / "elodin/terrain-photo3d"
    )
    source = GoogleSource(os.environ["ELODIN_CESIUM_TOKEN"], cache, Path(request["output"]))
    try:
        prepare(request, source)
    finally:
        source.close()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        print(f"Terrain preparation failed: {error}", file=sys.stderr)
        sys.exit(1)
