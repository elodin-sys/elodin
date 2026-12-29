use axum::Json;
use axum::Router;
use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Path as AxumPath, State};
use axum::http::{HeaderMap, HeaderValue, Method, Request, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use futures_util::{SinkExt, StreamExt};
use miette::IntoDiagnostic;
use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::{self, Read, Seek, SeekFrom};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use thiserror::Error;
use tracing::warn;

use impeller_wkt::{DbConfig, Schematic};

use crate::DB;

pub use impeller::ASSETS_HTTP_PORT_OFFSET;

/// Active skybox for asset sync: `skybox.active` metadata overrides schematic KDL.
pub fn skybox_name_for_schematic_sync(
    db_config: Option<&DbConfig>,
    schematic: &Schematic,
) -> Option<String> {
    if let Some(config) = db_config
        && let Some(desired) = config.skybox_active_desired()
    {
        return desired;
    }
    schematic.skybox.as_ref().map(|skybox| skybox.name.clone())
}

/// `db:` asset keys to fetch plus the active skybox name for cubemap resolution.
fn schematic_sync_asset_names(
    schematic: &Schematic,
    db_config: Option<&DbConfig>,
) -> (Vec<String>, Option<String>) {
    let skybox_name = skybox_name_for_schematic_sync(db_config, schematic);
    let mut names = impeller_kdl::collect_db_asset_names(schematic);
    if skybox_name.is_some()
        && !names
            .iter()
            .any(|name| name == impeller_kdl::SKYBOX_MANIFEST_ASSET_NAME)
    {
        names.push(impeller_kdl::SKYBOX_MANIFEST_ASSET_NAME.to_string());
    }
    (names, skybox_name)
}

#[derive(Error, Debug, PartialEq, Eq)]
pub enum SanitizeError {
    #[error("invalid asset path")]
    Invalid,
}

#[derive(Clone)]
struct AssetsState {
    assets_dir: PathBuf,
    /// When false (e.g. on a follower replica), `PUT` uploads are rejected so
    /// the read-only mirror cannot diverge from its source.
    writable: bool,
    /// DB handle used to bump `assets.revision` on a successful `PUT`, so
    /// followers re-mirror and editors reload after a byte-only change (RFD
    /// #724). `None` when the server runs without a co-located DB.
    db: Option<Arc<DB>>,
    /// Impeller TCP bind address. `/impeller` WebSockets proxy to loopback on
    /// this port. Unspecified IPs are mapped with [`client_asset_ip`].
    impeller_addr: SocketAddr,
}

/// Upper bound on a single `PUT` asset upload. Generous enough for large GLB
/// meshes while bounding memory use from a hostile client.
const MAX_ASSET_UPLOAD_BYTES: usize = 256 * 1024 * 1024;

pub fn assets_http_addr(tcp: SocketAddr) -> SocketAddr {
    SocketAddr::new(tcp.ip(), tcp.port().saturating_add(ASSETS_HTTP_PORT_OFFSET))
}

fn client_asset_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V4(v4) if v4.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(v6) if v6.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        other => other,
    }
}

pub fn assets_http_base_url(tcp: SocketAddr) -> String {
    let addr = assets_http_addr(tcp);
    let ip = client_asset_ip(addr.ip());
    match ip {
        IpAddr::V4(v4) => format!("http://{v4}:{}", addr.port()),
        IpAddr::V6(v6) => format!("http://[{v6}]:{}", addr.port()),
    }
}

#[derive(Error, Debug)]
pub enum SyncAssetsError {
    #[error("failed to parse schematic KDL")]
    Parse(#[source] impeller_kdl::KdlSchematicError),
    #[error("asset index returned HTTP {0}")]
    IndexStatus(reqwest::StatusCode),
    #[error("failed to fetch asset index from source")]
    IndexFetch(#[from] reqwest::Error),
    #[error("follower asset mirror incomplete: {failed} of {total} assets failed")]
    PartialMirror { failed: usize, total: usize },
    #[error("source asset index empty while follower holds {local} local assets")]
    EmptySourceIndex { local: usize },
    #[error("IO error")]
    Io(#[from] io::Error),
}

const ASSET_FETCH_ATTEMPTS: usize = 8;
const ASSET_FETCH_RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(100);
const ASSET_FETCH_CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(200);
/// Per-read timeout (reqwest resets it after each successful chunk), **not** a
/// total-request timeout. A stalled or dead connection still fails fast and
/// retries, but a large yet healthy mesh/cubemap download is never capped
/// mid-transfer the way a fixed total timeout did (RFD #724, Bug 2).
const ASSET_FETCH_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
/// A follower mirror pass that returns an error (e.g. `PartialMirror` from a
/// slow/missing source asset) is retried a bounded number of times with a
/// backoff, so the follower converges on its own rather than staying incomplete
/// until an unrelated `SetDbConfig` triggers another sync (RFD #724, Bug 3).
const MIRROR_PASS_RETRY_ATTEMPTS: usize = 5;
const MIRROR_PASS_RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(2);

fn sync_http_client() -> Result<reqwest::Client, reqwest::Error> {
    reqwest::Client::builder()
        .connect_timeout(ASSET_FETCH_CONNECT_TIMEOUT)
        .read_timeout(ASSET_FETCH_READ_TIMEOUT)
        .build()
}

fn fetch_error_retryable(err: &reqwest::Error) -> bool {
    err.is_connect() || err.is_timeout()
}

async fn fetch_source_asset(client: &reqwest::Client, url: &str, asset: &str) -> Option<Vec<u8>> {
    for attempt in 0..ASSET_FETCH_ATTEMPTS {
        match client.get(url).send().await {
            Ok(response) => {
                if response.status() == reqwest::StatusCode::NOT_FOUND {
                    tracing::warn!(asset = %asset, %url, "schematic asset missing on source");
                    return None;
                }
                if !response.status().is_success() {
                    tracing::warn!(
                        asset = %asset,
                        status = %response.status(),
                        %url,
                        "failed to fetch schematic asset from source"
                    );
                    return None;
                }
                match response.bytes().await {
                    Ok(bytes) => return Some(bytes.to_vec()),
                    Err(err) => {
                        tracing::warn!(
                            asset = %asset,
                            %url,
                            attempt,
                            error = %err,
                            "failed to read schematic asset response from source"
                        );
                    }
                }
            }
            Err(err) => {
                tracing::warn!(
                    asset = %asset,
                    %url,
                    attempt,
                    error = %err,
                    retryable = fetch_error_retryable(&err),
                    "failed to fetch schematic asset from source"
                );
                if !fetch_error_retryable(&err) {
                    return None;
                }
            }
        }
        if attempt + 1 < ASSET_FETCH_ATTEMPTS {
            tokio::time::sleep(ASSET_FETCH_RETRY_DELAY).await;
        }
    }
    None
}

async fn sync_one_schematic_asset(
    client: &reqwest::Client,
    base: &str,
    assets_dir: &Path,
    name: &str,
) -> Option<Vec<u8>> {
    let url = impeller::asset_http_url(base, name);
    let bytes = fetch_source_asset(client, &url, name).await?;
    if let Err(err) = write_asset_file(assets_dir, name, &bytes) {
        tracing::warn!(
            asset = %name,
            %url,
            error = %err,
            "failed to write schematic asset from source"
        );
        return None;
    }
    tracing::info!(asset = %name, "synced schematic asset from source");
    Some(bytes)
}

/// Serializes follower full-tree asset mirrors. Each `SetDbConfig` that requests
/// an asset sync would otherwise spawn an independent mirror; overlapping passes
/// can run `prune_stale_local_assets` from different index snapshots — deleting
/// keys another in-flight pass still needs, or leaving a mixed, inconsistent
/// follower asset tree (RFD #724, Bug 1).
///
/// Single-flight with coalescing: at most one mirror runs at a time. Requests
/// arriving while a pass runs set a `rerun` flag so exactly one more pass runs
/// afterwards, capturing the latest source state without unbounded stacking.
#[derive(Default)]
pub struct AssetMirrorCoordinator {
    inner: std::sync::Mutex<MirrorRunState>,
}

#[derive(Default)]
struct MirrorRunState {
    running: bool,
    rerun: bool,
}

impl AssetMirrorCoordinator {
    /// Record a mirror request and try to claim the runner slot. Returns `true`
    /// if this caller must run the mirror loop, `false` if a pass is already in
    /// flight (it will observe the `rerun` we set and do one more pass).
    fn try_begin(&self) -> bool {
        let mut st = self.inner.lock().unwrap();
        st.rerun = true;
        if st.running {
            return false;
        }
        st.running = true;
        true
    }

    /// Decide, atomically, whether the runner should do another pass. Clears
    /// `rerun` and returns `true` when a request arrived during the last pass;
    /// otherwise releases the runner slot and returns `false`. Doing both under
    /// one lock avoids a lost wakeup (a request setting `rerun` between an
    /// unlocked check and a separate clear).
    fn finish_or_continue(&self) -> bool {
        let mut st = self.inner.lock().unwrap();
        if st.rerun {
            st.rerun = false;
            true
        } else {
            st.running = false;
            false
        }
    }

    /// Run a full-tree mirror, coalescing concurrent requests. Either performs
    /// the pass(es) itself as the sole runner, or hands off to the pass already
    /// in flight (which will do one more pass on this request's behalf).
    pub async fn mirror_all(&self, source_tcp: SocketAddr, db_path: &Path) {
        if !self.try_begin() {
            return;
        }
        // Clear `running` even if a pass panics, so a crashed mirror never wedges
        // every future sync. Fires only on unwind; the normal path releases the
        // slot via `finish_or_continue`.
        struct PanicGuard<'a>(&'a AssetMirrorCoordinator);
        impl Drop for PanicGuard<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    self.0.inner.lock().unwrap().running = false;
                }
            }
        }
        let _panic_guard = PanicGuard(self);

        loop {
            if !self.finish_or_continue() {
                return;
            }
            // Retry a failed pass with backoff so a follower recovers from a
            // transient `PartialMirror` (slow/large asset) on its own instead of
            // exiting with an incomplete tree until the next unrelated sync
            // request (RFD #724, Bug 3).
            let mut attempt = 0usize;
            while let Err(err) = sync_all_assets_from_source(source_tcp, db_path).await {
                // A newer request is already queued: stop burning this pass's
                // retry budget and let the outer loop start a fresh mirror for
                // the latest state.
                if self.inner.lock().unwrap().rerun {
                    warn!(
                        ?err,
                        "asset mirror incomplete; newer sync queued, deferring retry"
                    );
                    break;
                }
                attempt += 1;
                if attempt >= MIRROR_PASS_RETRY_ATTEMPTS {
                    warn!(
                        ?err,
                        attempts = attempt,
                        "follower asset mirror still incomplete after retries; db: paths may not load"
                    );
                    break;
                }
                warn!(
                    ?err,
                    attempt, "follower asset mirror incomplete; retrying after backoff"
                );
                tokio::time::sleep(MIRROR_PASS_RETRY_DELAY).await;
            }
        }
    }
}

/// Fetches schematic `db:` assets from a source DB Asset Server into `db`'s local
/// `assets/` dir, serialized through the DB's mirror coordinator so concurrent
/// syncs never overlap (RFD #724, Bug 1).
pub async fn sync_schematic_assets_for_db_from_source(source_tcp: SocketAddr, db: &DB) {
    db.asset_mirror.mirror_all(source_tcp, &db.path).await;
}

async fn fetch_source_index(
    client: &reqwest::Client,
    base: &str,
) -> Result<Vec<crate::assets::AssetEntry>, SyncAssetsError> {
    let url = impeller::asset_http_url(base, INDEX_KEY);
    let response = client.get(&url).send().await?;
    if !response.status().is_success() {
        return Err(SyncAssetsError::IndexStatus(response.status()));
    }
    let bytes = response.bytes().await?;
    serde_json::from_slice(&bytes)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err).into())
}

fn local_asset_matches(assets_dir: &Path, key: &str, remote: &[u8]) -> bool {
    read_asset_file(assets_dir, key)
        .ok()
        .is_some_and(|local| local == remote)
}

async fn mirror_asset_from_source(
    client: &reqwest::Client,
    base: &str,
    assets_dir: &Path,
    key: &str,
) -> bool {
    let url = impeller::asset_http_url(base, key);
    let Some(remote) = fetch_source_asset(client, &url, key).await else {
        return false;
    };
    if local_asset_matches(assets_dir, key, &remote) {
        return true;
    }
    write_asset_file(assets_dir, key, &remote)
        .inspect_err(|err| tracing::warn!(asset = %key, ?err, "failed to write mirrored asset"))
        .is_ok()
}

/// Delete local assets whose keys the source no longer advertises, so a follower
/// stops serving files removed upstream. Best-effort: individual prune failures
/// are logged, not fatal. `index_assets_in` already excludes dotfiles (e.g. the
/// ingest marker); reserved keys are skipped defensively.
fn prune_stale_local_assets(assets_dir: &Path, source_keys: &HashSet<String>) {
    let local = match crate::assets::index_assets_in(assets_dir, None) {
        Ok(local) => local,
        Err(err) => {
            warn!(?err, "failed to list local assets for follower prune");
            return;
        }
    };
    for entry in local {
        if source_keys.contains(&entry.key) || is_reserved_asset_key(&entry.key) {
            continue;
        }
        match remove_asset_file(assets_dir, &entry.key) {
            Ok(()) => {
                tracing::info!(asset = %entry.key, "pruned stale local asset removed upstream")
            }
            Err(err) => warn!(asset = %entry.key, ?err, "failed to prune stale local asset"),
        }
    }
}

/// Mirrors the source DB's full asset tree into `db_path/assets/` via `GET /assets/__index__`.
///
/// Assets absent from the source index are pruned locally so the follower never
/// serves files deleted upstream. Returns [`SyncAssetsError::PartialMirror`] when
/// any advertised asset failed to download, so callers don't treat an incomplete
/// tree as a completed sync.
pub async fn sync_all_assets_from_source(
    source_tcp: SocketAddr,
    db_path: &Path,
) -> Result<(), SyncAssetsError> {
    let base = assets_http_base_url(source_tcp);
    let assets_dir = assets_dir(db_path);
    std::fs::create_dir_all(&assets_dir)?;
    let client = sync_http_client().map_err(io::Error::other)?;

    let entries = fetch_source_index(&client, &base).await?;

    // An empty index is never a trustworthy basis for pruning: the source may be
    // up before its assets exist, or briefly serving an empty listing. Pruning
    // against it deletes every locally mirrored asset, leaving the follower with
    // an empty tree while metadata still advertises `schematic.active`. When the
    // follower already holds assets, treat the empty index as an incomplete pass
    // so the coordinator retries and converges once the source publishes its
    // tree. A genuinely empty follower has nothing to lose, so accept it as a
    // completed no-op (RFD #724).
    if entries.is_empty() {
        let local = crate::assets::index_assets_in(&assets_dir, None).unwrap_or_default();
        if local.is_empty() {
            return Ok(());
        }
        warn!(
            local = local.len(),
            "source asset index empty while follower holds assets; skipping prune to avoid wiping mirror"
        );
        return Err(SyncAssetsError::EmptySourceIndex { local: local.len() });
    }

    // Remember every key the source advertises so stale local files can be
    // pruned once the mirror pass completes.
    let mut source_keys = HashSet::new();
    let mut synced = 0usize;
    let mut failed = 0usize;
    for entry in entries {
        if is_reserved_asset_key(&entry.key) {
            continue;
        }
        source_keys.insert(entry.key.clone());
        if mirror_asset_from_source(&client, &base, &assets_dir, &entry.key).await {
            synced += 1;
        } else {
            failed += 1;
        }
    }

    // Prune is destructive, so only run it on a fully successful pass. On a
    // partial pass the source (or its index) may be transiently unhealthy, and
    // deleting local assets against that snapshot would compound the incomplete
    // download with lost files. Skip pruning and return `PartialMirror`; the
    // coordinator reruns and the next complete pass prunes on a trustworthy view
    // (RFD #724).
    if failed > 0 {
        warn!(
            synced,
            failed, "follower asset mirror finished with missing assets; skipping prune"
        );
        return Err(SyncAssetsError::PartialMirror {
            failed,
            total: synced + failed,
        });
    }

    prune_stale_local_assets(&assets_dir, &source_keys);

    Ok(())
}

/// Copies `db:` assets referenced in schematic KDL from a source elodin-db assets server.
pub async fn sync_schematic_assets_from_source(
    source_tcp: SocketAddr,
    db_path: &Path,
    schematic_kdl: &str,
    db_config: Option<&DbConfig>,
) -> Result<(), SyncAssetsError> {
    let schematic = impeller_kdl::parse_schematic(schematic_kdl).map_err(SyncAssetsError::Parse)?;
    let (names, skybox_name) = schematic_sync_asset_names(&schematic, db_config);
    if names.is_empty() {
        return Ok(());
    }

    let base = assets_http_base_url(source_tcp);
    let assets_dir = assets_dir(db_path);
    std::fs::create_dir_all(&assets_dir)?;
    let client = sync_http_client().map_err(io::Error::other)?;
    let mut synced = HashSet::new();
    let mut skybox_manifest = None;

    for name in names {
        if let Some(bytes) = sync_one_schematic_asset(&client, &base, &assets_dir, &name).await {
            if name == impeller_kdl::SKYBOX_MANIFEST_ASSET_NAME {
                skybox_manifest = Some(bytes);
            }
            synced.insert(name);
        }
    }

    if let (Some(skybox_name), Some(manifest)) = (skybox_name, skybox_manifest)
        && let Ok(manifest) = std::str::from_utf8(&manifest)
    {
        match impeller_kdl::skybox_manifest_cubemap_asset_name(manifest, &skybox_name) {
            Ok(Some(cubemap_name)) if !synced.contains(&cubemap_name) => {
                let _ = sync_one_schematic_asset(&client, &base, &assets_dir, &cubemap_name).await;
            }
            Ok(_) => {}
            Err(err) => {
                tracing::warn!(
                    skybox = %skybox_name,
                    error = %err,
                    "failed to resolve skybox cubemap from source manifest"
                );
            }
        }
    }

    Ok(())
}

pub fn assets_dir(db_path: &Path) -> PathBuf {
    db_path.join("assets")
}

pub fn sanitize_asset_path(path: &str) -> Result<PathBuf, SanitizeError> {
    if path.is_empty() || path.contains('\0') {
        return Err(SanitizeError::Invalid);
    }
    let path = Path::new(path);
    for component in path.components() {
        match component {
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(SanitizeError::Invalid);
            }
            Component::CurDir | Component::Normal(_) => {}
        }
    }
    Ok(path.to_path_buf())
}

pub fn write_asset_file(assets_dir: &Path, name: &str, data: &[u8]) -> io::Result<()> {
    if is_reserved_asset_key(name) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "reserved asset key",
        ));
    }
    let rel = sanitize_asset_path(name)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid asset path"))?;
    std::fs::create_dir_all(assets_dir)?;
    let full = assets_dir.join(&rel);
    if let Some(parent) = full.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = full.with_extension("elodin-upload");
    std::fs::write(&tmp, data)?;
    std::fs::rename(&tmp, &full)?;
    Ok(())
}

pub fn read_asset_file(assets_dir: &Path, name: &str) -> io::Result<Vec<u8>> {
    let rel = sanitize_asset_path(name)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid asset path"))?;
    std::fs::read(assets_dir.join(rel))
}

/// Remove a stored asset by key. Sanitized like the read/write paths so a key
/// can never escape the assets root. A missing file is treated as already gone.
pub fn remove_asset_file(assets_dir: &Path, name: &str) -> io::Result<()> {
    let rel = sanitize_asset_path(name)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid asset path"))?;
    match std::fs::remove_file(assets_dir.join(rel)) {
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

/// Reserved key prefix for the asset index listing (network replacement for a
/// filesystem `read_dir`): `GET /assets/__index__` or `GET /assets/__index__/<prefix>`.
pub(crate) const INDEX_KEY: &str = "__index__";

/// Keys reserved by the DB asset layer that must never be stored as real
/// assets. Storing them would be unservable: the index namespace (`__index__`,
/// `__index__/…`) is shadowed by the listing route under `/assets`, and the ingest marker
/// (`.elodin-ingested`) would forge the copy-once guard. Enforced at every write
/// path (uploads, skybox sync, ingest) and skipped when copying a source tree.
pub(crate) fn is_reserved_asset_key(key: &str) -> bool {
    key == crate::assets::INGEST_MARKER
        || key == INDEX_KEY
        || key
            .strip_prefix(INDEX_KEY)
            .is_some_and(|rest| rest.starts_with('/'))
}

fn metadata_etag(meta: &std::fs::Metadata) -> Option<String> {
    let mtime = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos();
    #[cfg(unix)]
    let ino = {
        use std::os::unix::fs::MetadataExt;
        meta.ino()
    };
    #[cfg(not(unix))]
    let ino = 0u64;
    Some(format!("\"{mtime:x}-{ino:x}-{}\"", meta.len()))
}

fn asset_etag(bytes: &[u8]) -> String {
    let mut hasher = DefaultHasher::new();
    bytes.hash(&mut hasher);
    format!("\"{:016x}-{}\"", hasher.finish(), bytes.len())
}

/// One `Range: bytes=` request resolved against a file of `len` bytes.
///
/// `Ok(None)` serves the whole file: the header is absent, not a single byte
/// range, or syntactically invalid. `Err` is a well-formed range that selects
/// no bytes, which the server answers with 416.
fn resolve_byte_range(header: &str, len: u64) -> Result<Option<(u64, u64)>, ()> {
    let Some(spec) = header.trim().strip_prefix("bytes=") else {
        return Ok(None);
    };
    if spec.contains(',') {
        return Ok(None);
    }
    let Some((start, end)) = spec.trim().split_once('-') else {
        return Ok(None);
    };
    if start.is_empty() {
        let Ok(suffix) = end.parse::<u64>() else {
            return Ok(None);
        };
        if suffix == 0 || len == 0 {
            return Err(());
        }
        return Ok(Some((len.saturating_sub(suffix), len - 1)));
    }
    let Ok(start) = start.parse::<u64>() else {
        return Ok(None);
    };
    if start >= len {
        return Err(());
    }
    let end = if end.is_empty() {
        len - 1
    } else {
        let Ok(end) = end.parse::<u64>() else {
            return Ok(None);
        };
        if end < start {
            return Ok(None);
        }
        end.min(len - 1)
    };
    Ok(Some((start, end)))
}

enum AssetBody {
    Full {
        bytes: Vec<u8>,
        etag: String,
    },
    NotModified {
        etag: String,
    },
    Partial {
        bytes: Vec<u8>,
        start: u64,
        end: u64,
        total: u64,
    },
    Unsatisfiable {
        total: u64,
    },
}

fn etag_matches(if_none_match: Option<&str>, etag: &str) -> bool {
    if_none_match.is_some_and(|inm| {
        inm.split(',')
            .map(str::trim)
            .any(|tag| tag == etag || tag == "*")
    })
}

/// Read an asset, seeking to a single byte range instead of loading the file
/// when the request asks for one.
fn read_asset_body(
    path: PathBuf,
    range: Option<String>,
    if_none_match: Option<String>,
) -> io::Result<AssetBody> {
    let mut file = File::open(path)?;
    let meta = file.metadata()?;
    let total = meta.len();
    let span = match range
        .as_deref()
        .map(|header| resolve_byte_range(header, total))
    {
        Some(Err(())) => return Ok(AssetBody::Unsatisfiable { total }),
        Some(Ok(Some(span))) => Some(span),
        Some(Ok(None)) | None => None,
    };
    let Some((start, end)) = span else {
        if let Some(etag) = metadata_etag(&meta) {
            if etag_matches(if_none_match.as_deref(), &etag) {
                return Ok(AssetBody::NotModified { etag });
            }
            let mut bytes = Vec::with_capacity(total as usize);
            file.read_to_end(&mut bytes)?;
            return Ok(AssetBody::Full { bytes, etag });
        }
        let mut bytes = Vec::with_capacity(total as usize);
        file.read_to_end(&mut bytes)?;
        let etag = asset_etag(&bytes);
        if etag_matches(if_none_match.as_deref(), &etag) {
            return Ok(AssetBody::NotModified { etag });
        }
        return Ok(AssetBody::Full { bytes, etag });
    };
    file.seek(SeekFrom::Start(start))?;
    let mut bytes = vec![0u8; (end - start + 1) as usize];
    file.read_exact(&mut bytes)?;
    Ok(AssetBody::Partial {
        bytes,
        start,
        end,
        total,
    })
}

fn accept_ranges(res: &mut Response) {
    res.headers_mut()
        .insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
}

async fn get_asset(
    AxumPath(path): AxumPath<String>,
    headers: HeaderMap,
    State(state): State<Arc<AssetsState>>,
) -> Response {
    if path == INDEX_KEY || path == "__index__/" {
        return index_response(state.assets_dir.clone(), None).await;
    }
    if let Some(prefix) = path.strip_prefix("__index__/") {
        return index_response(state.assets_dir.clone(), Some(prefix.to_string())).await;
    }

    let Ok(rel) = sanitize_asset_path(&path) else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    let full = state.assets_dir.join(rel);
    let range = headers
        .get(header::RANGE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let if_none_match = headers
        .get(header::IF_NONE_MATCH)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    match tokio::task::spawn_blocking(move || read_asset_body(full, range, if_none_match)).await {
        Ok(Ok(AssetBody::NotModified { etag })) => {
            let mut res = StatusCode::NOT_MODIFIED.into_response();
            if let Ok(val) = HeaderValue::from_str(&etag) {
                res.headers_mut().insert(header::ETAG, val);
            }
            accept_ranges(&mut res);
            res
        }
        Ok(Ok(AssetBody::Full { bytes, etag })) => {
            let mut res = bytes.into_response();
            if let Ok(val) = HeaderValue::from_str(&etag) {
                res.headers_mut().insert(header::ETAG, val);
            }
            accept_ranges(&mut res);
            res
        }
        Ok(Ok(AssetBody::Partial {
            bytes,
            start,
            end,
            total,
        })) => {
            let mut res = bytes.into_response();
            *res.status_mut() = StatusCode::PARTIAL_CONTENT;
            if let Ok(value) = HeaderValue::from_str(&format!("bytes {start}-{end}/{total}")) {
                res.headers_mut().insert(header::CONTENT_RANGE, value);
            }
            accept_ranges(&mut res);
            res
        }
        Ok(Ok(AssetBody::Unsatisfiable { total })) => {
            let mut res = StatusCode::RANGE_NOT_SATISFIABLE.into_response();
            if let Ok(value) = HeaderValue::from_str(&format!("bytes */{total}")) {
                res.headers_mut().insert(header::CONTENT_RANGE, value);
            }
            accept_ranges(&mut res);
            res
        }
        Ok(Err(err)) if err.kind() == io::ErrorKind::NotFound => {
            // Followers poll for an asset that is still uploading, so this is
            // not a server fault. It is still a missing asset: keep it at warn
            // so a playback log shows the key that was not collected.
            tracing::warn!(asset = %path, "missing asset: asset http 404");
            StatusCode::NOT_FOUND.into_response()
        }
        Ok(Err(err)) => {
            tracing::error!(asset = %path, ?err, "asset http 500 (read error)");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
        Err(err) => {
            tracing::error!(asset = %path, ?err, "asset http 500 (read task failed)");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

/// `PUT /<key>` writes an asset, the network replacement for a filesystem
/// write. Path sanitization and reserved-key rejection live in
/// `write_asset_file`; here we add the write gate (`writable`) so a follower
/// replica returns `405` instead of diverging from its source. Uploads go
/// through `write_uploaded_asset` so a `.kdl` schematic gets the same local →
/// `db:` path rewrite as Impeller `StoreAsset` and tree ingest.
async fn put_asset(
    AxumPath(path): AxumPath<String>,
    State(state): State<Arc<AssetsState>>,
    body: Bytes,
) -> Response {
    if !state.writable {
        tracing::warn!(asset = %path, "asset http PUT rejected (read-only server)");
        return StatusCode::METHOD_NOT_ALLOWED.into_response();
    }
    let assets_dir = state.assets_dir.clone();
    let name = path.clone();
    let db = state.db.clone();
    match tokio::task::spawn_blocking(move || {
        crate::assets::write_uploaded_asset(&assets_dir, &name, &body)?;
        // Bytes changed: bump the revision so followers re-mirror and editors
        // reload even under an unchanged `schematic.active`. A persistence
        // hiccup must not fail the (already written) upload — log and move on.
        if let Some(db) = db
            && let Err(err) = db.bump_assets_revision()
        {
            tracing::warn!(?err, "failed to bump asset revision after PUT");
        }
        Ok::<(), io::Error>(())
    })
    .await
    {
        Ok(Ok(())) => StatusCode::NO_CONTENT.into_response(),
        Ok(Err(err)) if err.kind() == io::ErrorKind::InvalidInput => {
            // Reserved key or path escaping the assets root: a client fault.
            tracing::warn!(asset = %path, ?err, "asset http PUT 400 (invalid key)");
            StatusCode::BAD_REQUEST.into_response()
        }
        Ok(Err(err)) => {
            tracing::error!(asset = %path, ?err, "asset http PUT 500 (write error)");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
        Err(err) => {
            tracing::error!(asset = %path, ?err, "asset http PUT 500 (write task failed)");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

async fn index_response(assets_dir: PathBuf, prefix: Option<String>) -> Response {
    let walk = tokio::task::spawn_blocking(move || {
        crate::assets::index_assets_in(&assets_dir, prefix.as_deref())
    })
    .await;
    match walk {
        Ok(Ok(entries)) => Json(entries).into_response(),
        Ok(Err(err)) => {
            tracing::error!(?err, "asset index 500 (walk error)");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
        Err(err) => {
            tracing::error!(?err, "asset index 500 (walk task failed)");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

/// Upper bound on a proxied Impeller packet body (the `u32` length prefix).
const MAX_IMPELLER_PACKET_BYTES: usize = 64 * 1024 * 1024;

/// Extra browser origins from `ELODIN_DB_ALLOWED_ORIGINS`.
///
/// A missing `Origin` is a non-browser client and is always allowed. A browser
/// origin is allowed when its host is localhost, matches the request `Host`
/// header, or is listed here. `*` allows every origin. Browsers do not enforce
/// CORS on WebSocket upgrades, so a present-but-denied origin is rejected.
#[derive(Clone, Debug, Default)]
struct OriginPolicy {
    allowed: Vec<String>,
    any: bool,
}

impl OriginPolicy {
    #[cfg(feature = "verify-cors")]
    fn from_env() -> Self {
        match std::env::var("ELODIN_DB_ALLOWED_ORIGINS") {
            Ok(value) => Self::parse(&value),
            Err(_) => Self::default(),
        }
    }

    fn new(origins: impl IntoIterator<Item = impl AsRef<str>>) -> Self {
        let mut policy = Self::default();
        for origin in origins {
            policy.push(origin.as_ref());
        }
        policy
    }

    fn parse(value: &str) -> Self {
        Self::new(value.split(','))
    }

    fn push(&mut self, origin: &str) {
        let origin = origin.trim();
        if origin.is_empty() {
            return;
        }
        if origin == "*" {
            self.any = true;
            return;
        }
        self.allowed.push(normalize_origin(origin));
    }
}

/// Host of an origin (`scheme://host[:port]`), without brackets or port.
fn origin_host(origin: &str) -> Option<&str> {
    let rest = origin.trim().split_once("://")?.1;
    let rest = rest.trim_end_matches('/');
    let host = authority_host(rest);
    if host.is_empty() { None } else { Some(host) }
}

/// Host of a `Host` header or URI authority, without brackets or port.
fn authority_host(authority: &str) -> &str {
    if let Some(rest) = authority.strip_prefix('[')
        && let Some(end) = rest.find(']')
    {
        return &rest[..end];
    }
    authority
        .split_once(':')
        .map(|(host, _)| host)
        .unwrap_or(authority)
}

fn is_localhost_origin(origin: &str) -> bool {
    matches!(
        origin_host(origin),
        Some(host)
            if host == "127.0.0.1"
                || host == "::1"
                || host.eq_ignore_ascii_case("localhost")
    )
}

fn normalize_origin(origin: &str) -> String {
    origin.trim().trim_end_matches('/').to_ascii_lowercase()
}

fn origin_allowed(policy: &OriginPolicy, origin: &str, request_host: Option<&str>) -> bool {
    if policy.any || is_localhost_origin(origin) {
        return true;
    }
    if let (Some(origin_host), Some(request_host)) = (origin_host(origin), request_host)
        && origin_host.eq_ignore_ascii_case(request_host)
    {
        return true;
    }
    let normalized = normalize_origin(origin);
    policy.allowed.iter().any(|allowed| allowed == &normalized)
}

/// Host the client used to reach this server. `X-Forwarded-Host` is ignored:
/// the browser sets `Host` to the address it connected to, which is what
/// same-host origins are compared against.
fn host_header_host(req: &Request<axum::body::Body>) -> Option<String> {
    let raw = req
        .headers()
        .get(header::HOST)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
        .or_else(|| {
            req.uri()
                .authority()
                .map(|authority| authority.as_str().to_owned())
        })?;
    let host = authority_host(&raw);
    if host.is_empty() {
        None
    } else {
        Some(host.to_owned())
    }
}

fn apply_cors(res: &mut Response, origin: &HeaderValue) {
    res.headers_mut()
        .insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin.clone());
    res.headers_mut()
        .insert(header::VARY, HeaderValue::from_static("Origin"));
    res.headers_mut().insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, PUT, OPTIONS"),
    );
    res.headers_mut().insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("content-type, if-none-match, etag, range"),
    );
    res.headers_mut().insert(
        header::ACCESS_CONTROL_EXPOSE_HEADERS,
        HeaderValue::from_static("etag, content-range, accept-ranges, content-length"),
    );
}

async fn origin_guard(
    State(policy): State<OriginPolicy>,
    req: Request<axum::body::Body>,
    next: Next,
) -> Response {
    let origin = req.headers().get(header::ORIGIN).cloned();
    let origin_str = origin.as_ref().and_then(|value| value.to_str().ok());
    let request_host = host_header_host(&req);
    let origin_ok =
        origin_str.is_some_and(|origin| origin_allowed(&policy, origin, request_host.as_deref()));
    if origin.is_some() && !origin_ok {
        tracing::debug!(
            origin = origin_str.unwrap_or("<invalid>"),
            host = request_host.as_deref().unwrap_or("<none>"),
            "rejecting browser origin"
        );
        return StatusCode::FORBIDDEN.into_response();
    }

    if req.method() == Method::OPTIONS {
        let mut res = StatusCode::NO_CONTENT.into_response();
        if origin_ok && let Some(origin) = origin.as_ref() {
            apply_cors(&mut res, origin);
        }
        return res;
    }

    let mut res = next.run(req).await;
    if origin_ok && let Some(origin) = origin.as_ref() {
        apply_cors(&mut res, origin);
    }
    res
}

fn impeller_connect_addr(addr: SocketAddr) -> SocketAddr {
    SocketAddr::new(client_asset_ip(addr.ip()), addr.port())
}

async fn read_len_packet<R: tokio::io::AsyncRead + Unpin>(r: &mut R) -> io::Result<Vec<u8>> {
    use tokio::io::AsyncReadExt;
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf).await?;
    let n = u32::from_le_bytes(len_buf) as usize;
    if n > MAX_IMPELLER_PACKET_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "impeller packet too large",
        ));
    }
    let mut pkt = vec![0u8; 4 + n];
    pkt[..4].copy_from_slice(&len_buf);
    r.read_exact(&mut pkt[4..]).await?;
    Ok(pkt)
}

async fn ws_impeller(
    ws: WebSocketUpgrade,
    State(state): State<Arc<AssetsState>>,
) -> impl IntoResponse {
    let addr = impeller_connect_addr(state.impeller_addr);
    ws.on_upgrade(move |socket| proxy_impeller_ws(socket, addr))
}

async fn proxy_impeller_ws(ws: WebSocket, addr: SocketAddr) {
    use tokio::io::AsyncWriteExt;
    let mut tcp = match tokio::net::TcpStream::connect(addr).await {
        Ok(stream) => stream,
        Err(err) => {
            tracing::warn!(?err, %addr, "impeller websocket proxy connect failed");
            let mut ws = ws;
            let _ = ws.close().await;
            return;
        }
    };
    let _ = tcp.set_nodelay(true);
    tracing::debug!(%addr, "impeller websocket proxy connected");
    let (mut tcp_read, mut tcp_write) = tcp.split();
    let (mut ws_sink, mut ws_stream) = ws.split();

    let tcp_to_ws = async {
        while let Ok(pkt) = read_len_packet(&mut tcp_read).await {
            if ws_sink.send(Message::Binary(pkt.into())).await.is_err() {
                break;
            }
        }
    };
    let ws_to_tcp = async {
        while let Some(msg) = ws_stream.next().await {
            match msg {
                Ok(Message::Binary(bytes)) => {
                    if tcp_write.write_all(&bytes).await.is_err() {
                        break;
                    }
                }
                Ok(Message::Close(_)) | Err(_) => break,
                Ok(Message::Ping(_) | Message::Pong(_) | Message::Text(_)) => {}
            }
        }
    };
    tokio::select! {
        _ = tcp_to_ws => {}
        _ = ws_to_tcp => {}
    }
}

fn assets_router(state: Arc<AssetsState>) -> Router {
    assets_router_with_origins(state, default_origin_policy())
}

/// `verify-cors` checks localhost, same-host, and `ELODIN_DB_ALLOWED_ORIGINS`.
/// Without that feature every browser origin is allowed, same as `*`.
#[cfg(feature = "verify-cors")]
fn default_origin_policy() -> OriginPolicy {
    OriginPolicy::from_env()
}

#[cfg(not(feature = "verify-cors"))]
fn default_origin_policy() -> OriginPolicy {
    OriginPolicy::parse("*")
}

fn assets_router_with_origins(state: Arc<AssetsState>, origins: OriginPolicy) -> Router {
    base_assets_router()
        .layer(middleware::from_fn_with_state(origins, origin_guard))
        .with_state(state)
}

const ASSETS_ROUTE: &str = "/assets/{*path}";

fn base_assets_router() -> Router<Arc<AssetsState>> {
    Router::new()
        .route("/impeller", get(ws_impeller))
        .route("/impeller/msg", get(ws_impeller))
        .route(ASSETS_ROUTE, get(get_asset).put(put_asset))
        .layer(DefaultBodyLimit::max(MAX_ASSET_UPLOAD_BYTES))
}

async fn serve_assets_with_listener(
    listener: tokio::net::TcpListener,
    addr: SocketAddr,
    impeller_addr: SocketAddr,
    assets_dir: PathBuf,
    writable: bool,
    db: Option<Arc<DB>>,
) -> miette::Result<()> {
    let state = Arc::new(AssetsState {
        assets_dir,
        writable,
        db,
        impeller_addr,
    });
    let app = assets_router(state);
    tracing::info!(
        ?addr,
        ?impeller_addr,
        writable,
        "assets http server listening"
    );
    axum::serve(listener, app).await.into_diagnostic()?;
    Ok(())
}

pub async fn serve_assets(
    addr: SocketAddr,
    assets_dir: PathBuf,
    writable: bool,
) -> miette::Result<()> {
    if writable {
        std::fs::create_dir_all(&assets_dir).into_diagnostic()?;
    }
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .into_diagnostic()?;
    serve_assets_with_listener(listener, addr, addr, assets_dir, writable, None).await
}

pub fn spawn_assets_http(
    db_path: &Path,
    tcp_addr: SocketAddr,
    writable: bool,
    db: Option<Arc<DB>>,
) -> io::Result<()> {
    let addr = assets_http_addr(tcp_addr);
    let assets_dir = assets_dir(db_path);
    // A read-only server must not create `{db}/assets/` (that mutates an
    // archive) and must still start when the tree is not writable.
    if writable {
        std::fs::create_dir_all(&assets_dir)?;
    }
    let listener = std::net::TcpListener::bind(addr)?;
    listener.set_nonblocking(true)?;
    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
    stellarator::struc_con::tokio(move |_| async move {
        match tokio::net::TcpListener::from_std(listener) {
            Ok(listener) => {
                if ready_tx.send(Ok(())).is_ok()
                    && let Err(err) = serve_assets_with_listener(
                        listener, addr, tcp_addr, assets_dir, writable, db,
                    )
                    .await
                {
                    tracing::error!(?err, "assets http server failed");
                }
            }
            Err(err) => {
                tracing::error!(?err, "assets http server listener setup failed");
                let _ = ready_tx.send(Err(err));
            }
        }
    });
    match ready_rx.recv() {
        Ok(result) => result,
        Err(_) => Err(io::Error::other(
            "assets http server thread exited before listener setup completed",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tempfile::tempdir;

    #[test]
    fn mirror_coordinator_coalesces_overlapping_requests() {
        let coord = AssetMirrorCoordinator::default();

        // First request claims the runner slot.
        assert!(coord.try_begin(), "first request becomes the runner");
        // Any number of requests arriving while a pass runs are absorbed, not
        // started — this is what prevents overlapping prune/download passes.
        assert!(
            !coord.try_begin(),
            "concurrent request must not start a pass"
        );
        assert!(
            !coord.try_begin(),
            "further concurrent requests also absorbed"
        );

        // After the pass, exactly one more pass runs to capture the latest
        // source state, regardless of how many requests were absorbed.
        assert!(
            coord.finish_or_continue(),
            "absorbed requests trigger one rerun"
        );
        // No new request during that rerun: the runner releases the slot.
        assert!(
            !coord.finish_or_continue(),
            "no pending request must release the runner slot"
        );

        // Slot is free again: a later request starts a fresh runner, which runs
        // one pass for that request and then releases the slot when idle.
        assert!(coord.try_begin(), "slot released, new runner can claim it");
        assert!(
            coord.finish_or_continue(),
            "runner performs the pass for its initiating request"
        );
        assert!(
            !coord.finish_or_continue(),
            "and releases cleanly when idle"
        );
    }

    #[test]
    fn assets_route_uses_the_http_prefix() {
        assert_eq!(
            ASSETS_ROUTE,
            format!("/{}/{{*path}}", impeller::ASSETS_HTTP_PREFIX)
        );
    }

    #[test]
    fn sanitize_rejects_traversal_and_empty() {
        assert_eq!(
            sanitize_asset_path("rocket.glb").unwrap(),
            PathBuf::from("rocket.glb")
        );
        assert_eq!(
            sanitize_asset_path("models/rocket.glb").unwrap(),
            PathBuf::from("models/rocket.glb")
        );
        assert_eq!(
            sanitize_asset_path("model..v2.glb").unwrap(),
            PathBuf::from("model..v2.glb")
        );
        assert!(sanitize_asset_path("").is_err());
        assert!(sanitize_asset_path("../secret").is_err());
        assert!(sanitize_asset_path("foo/../../secret").is_err());
        assert!(sanitize_asset_path("/etc/passwd").is_err());
    }

    #[test]
    fn write_and_read_asset_file_round_trip() {
        let dir = tempdir().unwrap();
        let assets = dir.path().join("assets");
        write_asset_file(&assets, "rocket.glb", b"glb-bytes").unwrap();
        assert_eq!(
            read_asset_file(&assets, "rocket.glb").unwrap(),
            b"glb-bytes".to_vec()
        );
        assert!(assets.join("rocket.glb").is_file());
    }

    #[test]
    fn assets_http_addr_uses_port_offset() {
        let tcp: SocketAddr = "127.0.0.1:2240".parse().unwrap();
        assert_eq!(assets_http_addr(tcp), "127.0.0.1:2241".parse().unwrap());
    }

    #[test]
    fn spawn_assets_http_reports_bind_conflict() {
        let dir = tempdir().unwrap();
        let conflict = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let assets_addr = conflict.local_addr().unwrap();
        let tcp = SocketAddr::new(
            assets_addr.ip(),
            assets_addr.port() - ASSETS_HTTP_PORT_OFFSET,
        );

        let err = spawn_assets_http(dir.path(), tcp, true, None).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AddrInUse);
    }

    #[test]
    fn spawn_assets_http_read_only_does_not_create_assets_dir() {
        let dir = tempdir().unwrap();
        let mut readonly = std::fs::metadata(dir.path()).unwrap().permissions();
        let original = readonly.clone();
        readonly.set_readonly(true);
        std::fs::set_permissions(dir.path(), readonly).unwrap();

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let assets_addr = listener.local_addr().unwrap();
        drop(listener);
        let tcp = SocketAddr::new(
            assets_addr.ip(),
            assets_addr.port() - ASSETS_HTTP_PORT_OFFSET,
        );

        let result = spawn_assets_http(dir.path(), tcp, false, None);
        std::fs::set_permissions(dir.path(), original).unwrap();
        result.unwrap();
        assert!(!dir.path().join("assets").exists());
    }

    #[tokio::test]
    async fn spawn_assets_http_serves_after_startup() {
        let dir = tempdir().unwrap();
        let assets = dir.path().join("assets");
        write_asset_file(&assets, "rocket.glb", b"spawned-payload").unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let assets_addr = listener.local_addr().unwrap();
        drop(listener);
        let tcp = SocketAddr::new(
            assets_addr.ip(),
            assets_addr.port() - ASSETS_HTTP_PORT_OFFSET,
        );

        spawn_assets_http(dir.path(), tcp, true, None).unwrap();

        let client = reqwest::Client::new();
        let response = client
            .get(impeller::asset_http_url(
                &format!("http://{assets_addr}"),
                "rocket.glb",
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let etag = response
            .headers()
            .get(header::ETAG)
            .and_then(|v| v.to_str().ok())
            .expect("asset responses must include ETag for the editor disk cache")
            .to_owned();
        assert_eq!(response.bytes().await.unwrap().as_ref(), b"spawned-payload");

        let not_modified = client
            .get(impeller::asset_http_url(
                &format!("http://{assets_addr}"),
                "rocket.glb",
            ))
            .header(header::IF_NONE_MATCH, &etag)
            .send()
            .await
            .unwrap();
        assert_eq!(not_modified.status(), StatusCode::NOT_MODIFIED);

        let cors = client
            .get(impeller::asset_http_url(
                &format!("http://{assets_addr}"),
                "rocket.glb",
            ))
            .header(header::ORIGIN, "http://127.0.0.1:8080")
            .send()
            .await
            .unwrap();
        assert_eq!(cors.status(), StatusCode::OK);
        assert_eq!(
            cors.headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("http://127.0.0.1:8080")
        );

        let foreign = client
            .get(impeller::asset_http_url(
                &format!("http://{assets_addr}"),
                "rocket.glb",
            ))
            .header(header::ORIGIN, "http://evil.example")
            .send()
            .await
            .unwrap();
        #[cfg(feature = "verify-cors")]
        assert_eq!(foreign.status(), StatusCode::FORBIDDEN);
        #[cfg(not(feature = "verify-cors"))]
        {
            assert_eq!(foreign.status(), StatusCode::OK);
            assert_eq!(
                foreign
                    .headers()
                    .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                    .and_then(|v| v.to_str().ok()),
                Some("http://evil.example")
            );
        }
    }

    #[test]
    fn localhost_origin_matches_trunk_ports() {
        assert!(is_localhost_origin("http://127.0.0.1:8080"));
        assert!(is_localhost_origin("http://localhost:8080"));
        assert!(is_localhost_origin("http://[::1]:8080"));
        assert!(is_localhost_origin("http://127.0.0.1"));
        assert!(is_localhost_origin("https://127.0.0.1:8080"));
        assert!(!is_localhost_origin("http://example.com"));
        assert!(!is_localhost_origin("null"));
    }

    #[test]
    fn origin_allowed_covers_localhost_same_host_and_list() {
        let policy = OriginPolicy::new(["https://ops.example.com/"]);
        assert!(origin_allowed(
            &policy,
            "https://127.0.0.1:8080",
            Some("db.internal")
        ));
        assert!(origin_allowed(&policy, "http://labpc:8080", Some("labpc")));
        assert!(origin_allowed(
            &policy,
            "http://[fd00::1]:8080",
            Some("fd00::1")
        ));
        assert!(origin_allowed(
            &policy,
            "https://OPS.example.com",
            Some("other")
        ));
        assert!(!origin_allowed(&policy, "http://other:3000", Some("labpc")));
        assert!(!origin_allowed(&policy, "null", Some("labpc")));

        let any = OriginPolicy::parse("*");
        assert!(origin_allowed(&any, "http://evil.example", None));
        let listed = OriginPolicy::parse("https://ops.example.com, *");
        assert!(listed.any);
    }

    #[tokio::test]
    async fn impeller_websocket_proxies_length_prefixed_packets() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio_tungstenite::tungstenite::Message as WsMessage;

        let impeller = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let impeller_addr = impeller.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut stream, _) = impeller.accept().await.unwrap();
            let mut len_buf = [0u8; 4];
            stream.read_exact(&mut len_buf).await.unwrap();
            let n = u32::from_le_bytes(len_buf) as usize;
            let mut body = vec![0u8; n];
            stream.read_exact(&mut body).await.unwrap();
            stream.write_all(&len_buf).await.unwrap();
            stream.write_all(&body).await.unwrap();
        });

        let dir = tempdir().unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let http_addr = listener.local_addr().unwrap();
        let state = Arc::new(AssetsState {
            assets_dir: dir.path().join("assets"),
            writable: true,
            db: None,
            impeller_addr,
        });
        tokio::spawn(async move {
            axum::serve(listener, assets_router(state)).await.unwrap();
        });

        let url = format!("ws://{http_addr}/impeller");
        let (mut ws, _) = tokio_tungstenite::connect_async(url).await.unwrap();
        let mut pkt = 12u32.to_le_bytes().to_vec();
        pkt.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        ws.send(WsMessage::Binary(pkt.clone().into()))
            .await
            .unwrap();
        let echoed = ws.next().await.unwrap().unwrap();
        assert_eq!(echoed.into_data(), pkt);
    }

    #[tokio::test]
    async fn impeller_websocket_rejects_non_localhost_origin() {
        use tokio_tungstenite::tungstenite::client::IntoClientRequest;

        let dir = tempdir().unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let http_addr = listener.local_addr().unwrap();
        let state = Arc::new(AssetsState {
            assets_dir: dir.path().join("assets"),
            writable: false,
            db: None,
            impeller_addr: "127.0.0.1:1".parse().unwrap(),
        });
        tokio::spawn(async move {
            axum::serve(
                listener,
                assets_router_with_origins(state, OriginPolicy::default()),
            )
            .await
            .unwrap();
        });

        let mut request = format!("ws://{http_addr}/impeller")
            .into_client_request()
            .unwrap();
        request
            .headers_mut()
            .insert("Origin", "http://evil.example".parse().unwrap());
        let err = tokio_tungstenite::connect_async(request)
            .await
            .expect_err("remote origin must not open the impeller proxy");
        let message = err.to_string();
        assert!(
            message.contains("403") || message.contains("Forbidden"),
            "{message}"
        );

        let mut allowed = format!("ws://{http_addr}/impeller")
            .into_client_request()
            .unwrap();
        allowed
            .headers_mut()
            .insert("Origin", "http://127.0.0.1:8080".parse().unwrap());
        // Handshake can succeed even when the upstream impeller port is closed;
        // the proxy connects lazily after the upgrade.
        tokio_tungstenite::connect_async(allowed)
            .await
            .expect("localhost origin may open the impeller proxy");
    }

    async fn ws_upgrade_status(addr: SocketAddr, host: &str, origin: &str) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let request = format!(
            "GET /impeller HTTP/1.1\r\n\
             Host: {host}\r\n\
             Origin: {origin}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\
             \r\n"
        );
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut buf = [0u8; 64];
        let n = stream.read(&mut buf).await.unwrap();
        let status = std::str::from_utf8(&buf[..n])
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap();
        status.parse().unwrap()
    }

    fn impeller_proxy_state(dir: &std::path::Path) -> Arc<AssetsState> {
        Arc::new(AssetsState {
            assets_dir: dir.join("assets"),
            writable: false,
            db: None,
            impeller_addr: "127.0.0.1:1".parse().unwrap(),
        })
    }

    #[tokio::test]
    async fn impeller_websocket_allows_same_host_origin() {
        let dir = tempdir().unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let http_addr = listener.local_addr().unwrap();
        let state = impeller_proxy_state(dir.path());
        tokio::spawn(async move {
            axum::serve(
                listener,
                assets_router_with_origins(state, OriginPolicy::default()),
            )
            .await
            .unwrap();
        });

        assert_eq!(
            ws_upgrade_status(http_addr, "labpc:2241", "http://labpc:3000").await,
            StatusCode::SWITCHING_PROTOCOLS.as_u16()
        );
        assert_eq!(
            ws_upgrade_status(http_addr, "[fd00::1]:2241", "http://[fd00::1]:8080").await,
            StatusCode::SWITCHING_PROTOCOLS.as_u16()
        );
        assert_eq!(
            ws_upgrade_status(http_addr, "labpc:2241", "http://other:3000").await,
            StatusCode::FORBIDDEN.as_u16()
        );
    }

    #[tokio::test]
    async fn impeller_websocket_allows_listed_origin() {
        use tokio_tungstenite::tungstenite::client::IntoClientRequest;

        let dir = tempdir().unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let http_addr = listener.local_addr().unwrap();
        let state = impeller_proxy_state(dir.path());
        tokio::spawn(async move {
            axum::serve(
                listener,
                assets_router_with_origins(state, OriginPolicy::new(["https://ops.example.com"])),
            )
            .await
            .unwrap();
        });

        let mut request = format!("ws://{http_addr}/impeller")
            .into_client_request()
            .unwrap();
        request
            .headers_mut()
            .insert(header::ORIGIN, "https://ops.example.com".parse().unwrap());
        tokio_tungstenite::connect_async(request)
            .await
            .expect("listed origin may open the impeller proxy");
    }

    #[tokio::test]
    async fn get_over_http_allows_dot_dot_in_asset_name() {
        let dir = tempdir().unwrap();
        let assets = dir.path().join("assets");
        write_asset_file(&assets, "model..v2.glb", b"rocket-payload").unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();

        let state = Arc::new(AssetsState {
            assets_dir: assets.clone(),
            writable: true,
            db: None,
            impeller_addr: "127.0.0.1:0".parse().unwrap(),
        });
        let app = Router::new()
            .route(ASSETS_ROUTE, get(get_asset))
            .with_state(state);

        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        tokio::time::sleep(Duration::from_millis(50)).await;

        let client = reqwest::Client::new();
        let get_response = client
            .get(impeller::asset_http_url(
                &format!("http://{bound}"),
                "model..v2.glb",
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(get_response.status(), StatusCode::OK);
        assert_eq!(
            get_response.bytes().await.unwrap().as_ref(),
            b"rocket-payload"
        );
    }

    #[tokio::test]
    async fn get_missing_asset_returns_404() {
        let dir = tempdir().unwrap();
        let assets = dir.path().join("assets");
        std::fs::create_dir_all(&assets).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();

        let state = Arc::new(AssetsState {
            assets_dir: assets,
            writable: true,
            db: None,
            impeller_addr: "127.0.0.1:0".parse().unwrap(),
        });
        let app = Router::new()
            .route(ASSETS_ROUTE, get(get_asset))
            .with_state(state);

        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        tokio::time::sleep(Duration::from_millis(50)).await;

        let response = reqwest::Client::new()
            .get(impeller::asset_http_url(
                &format!("http://{bound}"),
                "missing.glb",
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    fn header_str<'a>(response: &'a reqwest::Response, name: &str) -> Option<&'a str> {
        response
            .headers()
            .get(name)
            .and_then(|value| value.to_str().ok())
    }

    #[tokio::test]
    async fn ranged_get_returns_only_the_requested_bytes() {
        let dir = tempdir().unwrap();
        let assets = dir.path().join("assets");
        let payload: Vec<u8> = (0u8..100).collect();
        write_asset_file(&assets, "videos/clip.mp4", &payload).unwrap();
        let bound = spawn_test_asset_server(assets, false).await;
        let url = impeller::asset_http_url(&format!("http://{bound}"), "videos/clip.mp4");
        let client = reqwest::Client::new();

        let mid = client
            .get(&url)
            .header(header::RANGE, "bytes=10-19")
            .send()
            .await
            .unwrap();
        assert_eq!(mid.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(header_str(&mid, "content-range"), Some("bytes 10-19/100"));
        assert_eq!(header_str(&mid, "accept-ranges"), Some("bytes"));
        assert!(mid.headers().get(header::ETAG).is_none());
        assert_eq!(&mid.bytes().await.unwrap()[..], &payload[10..20]);

        let open = client
            .get(&url)
            .header(header::RANGE, "bytes=90-")
            .send()
            .await
            .unwrap();
        assert_eq!(open.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(header_str(&open, "content-range"), Some("bytes 90-99/100"));
        assert_eq!(&open.bytes().await.unwrap()[..], &payload[90..]);

        let suffix = client
            .get(&url)
            .header(header::RANGE, "bytes=-5")
            .send()
            .await
            .unwrap();
        assert_eq!(suffix.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            header_str(&suffix, "content-range"),
            Some("bytes 95-99/100")
        );
        assert_eq!(&suffix.bytes().await.unwrap()[..], &payload[95..]);

        let clamped = client
            .get(&url)
            .header(header::RANGE, "bytes=95-500")
            .send()
            .await
            .unwrap();
        assert_eq!(clamped.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            header_str(&clamped, "content-range"),
            Some("bytes 95-99/100")
        );

        let past = client
            .get(&url)
            .header(header::RANGE, "bytes=100-110")
            .send()
            .await
            .unwrap();
        assert_eq!(past.status(), StatusCode::RANGE_NOT_SATISFIABLE);
        assert_eq!(header_str(&past, "content-range"), Some("bytes */100"));
        assert!(past.bytes().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn range_preflight_allows_the_range_header() {
        let dir = tempdir().unwrap();
        let assets = dir.path().join("assets");
        write_asset_file(&assets, "videos/clip.mp4", b"0123456789").unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let state = Arc::new(AssetsState {
            assets_dir: assets,
            writable: false,
            db: None,
            impeller_addr: "127.0.0.1:0".parse().unwrap(),
        });
        tokio::spawn(async move {
            axum::serve(listener, assets_router(state)).await.unwrap();
        });
        tokio::time::sleep(Duration::from_millis(50)).await;

        let url = impeller::asset_http_url(&format!("http://{bound}"), "videos/clip.mp4");
        let client = reqwest::Client::new();
        let preflight = client
            .request(Method::OPTIONS, &url)
            .header(header::ORIGIN, "http://127.0.0.1:8080")
            .header(header::ACCESS_CONTROL_REQUEST_METHOD, "GET")
            .header(header::ACCESS_CONTROL_REQUEST_HEADERS, "range")
            .send()
            .await
            .unwrap();
        assert_eq!(preflight.status(), StatusCode::NO_CONTENT);
        let allow = header_str(&preflight, "access-control-allow-headers").unwrap();
        assert!(allow.split(',').any(|name| name.trim() == "range"));

        let ranged = client
            .get(&url)
            .header(header::ORIGIN, "http://127.0.0.1:8080")
            .header(header::RANGE, "bytes=0-3")
            .send()
            .await
            .unwrap();
        assert_eq!(ranged.status(), StatusCode::PARTIAL_CONTENT);
        let expose = header_str(&ranged, "access-control-expose-headers").unwrap();
        for name in ["content-range", "accept-ranges", "content-length"] {
            assert!(
                expose.split(',').any(|header| header.trim() == name),
                "{name} is not exposed: {expose}"
            );
        }
    }

    #[test]
    fn byte_range_covers_span_suffix_and_open_end() {
        assert_eq!(resolve_byte_range("bytes=10-19", 100), Ok(Some((10, 19))));
        assert_eq!(resolve_byte_range("bytes=90-", 100), Ok(Some((90, 99))));
        assert_eq!(resolve_byte_range("bytes=-5", 100), Ok(Some((95, 99))));
        assert_eq!(resolve_byte_range("bytes=95-500", 100), Ok(Some((95, 99))));
        assert_eq!(resolve_byte_range("bytes=100-110", 100), Err(()));
        assert_eq!(resolve_byte_range("bytes=0-0", 0), Err(()));
        assert_eq!(resolve_byte_range("bytes=0-1,2-3", 100), Ok(None));
        assert_eq!(resolve_byte_range("not-bytes", 100), Ok(None));
    }

    #[tokio::test]
    async fn assets_are_served_only_under_assets_prefix() {
        let dir = tempdir().unwrap();
        let assets = dir.path().join("assets");
        write_asset_file(&assets, "impeller/widget.glb", b"widget").unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let state = Arc::new(AssetsState {
            assets_dir: assets,
            writable: true,
            db: None,
            impeller_addr: "127.0.0.1:0".parse().unwrap(),
        });
        let app = assets_router(state);
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(Duration::from_millis(50)).await;

        let client = reqwest::Client::new();
        let ok = client
            .get(impeller::asset_http_url(
                &format!("http://{bound}"),
                "impeller/widget.glb",
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(ok.status(), StatusCode::OK);
        assert_eq!(ok.bytes().await.unwrap().as_ref(), b"widget");

        for path in ["widget.glb", "impeller/widget.glb", "rocket.glb"] {
            let response = client
                .get(format!("http://{bound}/{path}"))
                .send()
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::NOT_FOUND,
                "{path} must not be served at the server root"
            );
        }
    }

    /// Builds an in-process asset server and returns its bound address.
    #[cfg(test)]
    async fn spawn_test_asset_server(assets_dir: PathBuf, writable: bool) -> SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let state = Arc::new(AssetsState {
            assets_dir,
            writable,
            db: None,
            impeller_addr: "127.0.0.1:0".parse().unwrap(),
        });
        let app = Router::new()
            .route(ASSETS_ROUTE, get(get_asset).put(put_asset))
            .layer(DefaultBodyLimit::max(MAX_ASSET_UPLOAD_BYTES))
            .with_state(state);
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        bound
    }

    #[tokio::test]
    async fn put_then_get_round_trips_when_writable() {
        let dir = tempdir().unwrap();
        let assets = dir.path().join("assets");
        let bound = spawn_test_asset_server(assets, true).await;

        let client = reqwest::Client::new();
        let put = client
            .put(impeller::asset_http_url(
                &format!("http://{bound}"),
                "models/rocket.glb",
            ))
            .body(b"glb-bytes".to_vec())
            .send()
            .await
            .unwrap();
        assert_eq!(put.status(), StatusCode::NO_CONTENT);

        let get = client
            .get(impeller::asset_http_url(
                &format!("http://{bound}"),
                "models/rocket.glb",
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(get.status(), StatusCode::OK);
        assert_eq!(get.bytes().await.unwrap().as_ref(), b"glb-bytes");
    }

    #[tokio::test]
    async fn put_rewrites_schematic_paths_to_db() {
        let dir = tempdir().unwrap();
        let assets = dir.path().join("assets");
        write_asset_file(&assets, "meshes/drone.glb", b"glb").unwrap();
        let bound = spawn_test_asset_server(assets, true).await;

        // A schematic uploaded over HTTP must get the same local → db: path
        // rewrite as Impeller StoreAsset and tree ingest, or the editor and
        // followers resolve `meshes/drone.glb` as a relative URL and fail.
        let client = reqwest::Client::new();
        let put = client
            .put(impeller::asset_http_url(
                &format!("http://{bound}"),
                "schematics/main.kdl",
            ))
            .body(
                b"object_3d \"drone.world_pos\" {\n    glb path=\"meshes/drone.glb\"\n}\n".to_vec(),
            )
            .send()
            .await
            .unwrap();
        assert_eq!(put.status(), StatusCode::NO_CONTENT);

        let stored = client
            .get(impeller::asset_http_url(
                &format!("http://{bound}"),
                "schematics/main.kdl",
            ))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(
            stored.contains("path=\"db:meshes/drone.glb\""),
            "PUT schematic should be rewritten to db: paths, got:\n{stored}"
        );
    }

    #[tokio::test]
    async fn put_rejected_on_read_only_server() {
        let dir = tempdir().unwrap();
        let assets = dir.path().join("assets");
        let bound = spawn_test_asset_server(assets.clone(), false).await;

        let put = reqwest::Client::new()
            .put(impeller::asset_http_url(
                &format!("http://{bound}"),
                "models/rocket.glb",
            ))
            .body(b"glb-bytes".to_vec())
            .send()
            .await
            .unwrap();
        assert_eq!(put.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert!(!assets.join("models/rocket.glb").exists());
    }

    #[tokio::test]
    async fn put_rejects_reserved_key() {
        let dir = tempdir().unwrap();
        let assets = dir.path().join("assets");
        let bound = spawn_test_asset_server(assets, true).await;

        let put = reqwest::Client::new()
            .put(impeller::asset_http_url(
                &format!("http://{bound}"),
                INDEX_KEY,
            ))
            .body(b"forged-index".to_vec())
            .send()
            .await
            .unwrap();
        assert_eq!(put.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn open_skips_assets_directory() {
        use crate::DB;

        let dir = tempdir().unwrap();
        let db = DB::create(dir.path().to_path_buf()).unwrap();
        drop(db);

        let assets = dir.path().join("assets");
        std::fs::create_dir_all(&assets).unwrap();
        std::fs::write(assets.join("rocket.glb"), b"payload").unwrap();

        DB::open(dir.path().to_path_buf()).expect("open should ignore assets/");
    }

    #[tokio::test]
    async fn sync_schematic_assets_from_source_copies_db_assets() {
        let dir = tempdir().unwrap();
        let source_assets = dir.path().join("source_assets");
        std::fs::create_dir_all(source_assets.join("models")).unwrap();
        std::fs::create_dir_all(source_assets.join("icons")).unwrap();
        std::fs::create_dir_all(source_assets.join("skyboxes")).unwrap();
        std::fs::write(source_assets.join("models/rocket.glb"), b"from-source").unwrap();
        std::fs::write(source_assets.join("icons/marker.png"), b"png-source").unwrap();
        let skybox_manifest = r#"
(
    version: 2,
    entries: [
        (
            name: "desert_night",
            prompt: "mojave",
            style: M3Photoreal,
            blockade: None,
            cubemap_file: "desert_night.cubemap.ktx2",
            face_size: 2048,
            created_at: "2026-05-11T05:34:26Z",
        ),
    ],
    default: Some("desert_night"),
)
"#;
        std::fs::write(source_assets.join("skyboxes/manifest.ron"), skybox_manifest).unwrap();
        std::fs::write(
            source_assets.join("skyboxes/desert_night.cubemap.ktx2"),
            b"ktx2-source",
        )
        .unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let tcp = SocketAddr::new(bound.ip(), bound.port().saturating_sub(1));

        let state = Arc::new(AssetsState {
            assets_dir: source_assets.clone(),
            writable: true,
            db: None,
            impeller_addr: "127.0.0.1:0".parse().unwrap(),
        });
        let app = Router::new()
            .route(ASSETS_ROUTE, get(get_asset))
            .with_state(state);

        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        tokio::time::sleep(Duration::from_millis(50)).await;

        let follower_db = dir.path().join("follower_db");
        let kdl = r#"
skybox name="desert_night"

object_3d "rocket.world_pos" {
    glb path="db:models/rocket.glb"
    icon path="db:icons/marker.png"
}
"#;
        sync_schematic_assets_from_source(tcp, &follower_db, kdl, None)
            .await
            .unwrap();

        assert_eq!(
            std::fs::read(assets_dir(&follower_db).join("models/rocket.glb")).unwrap(),
            b"from-source".to_vec()
        );
        assert_eq!(
            std::fs::read(assets_dir(&follower_db).join("icons/marker.png")).unwrap(),
            b"png-source".to_vec()
        );
        assert_eq!(
            std::fs::read(assets_dir(&follower_db).join("skyboxes/manifest.ron")).unwrap(),
            skybox_manifest.as_bytes().to_vec()
        );
        assert_eq!(
            std::fs::read(assets_dir(&follower_db).join("skyboxes/desert_night.cubemap.ktx2"))
                .unwrap(),
            b"ktx2-source".to_vec()
        );
    }

    #[tokio::test]
    async fn sync_schematic_assets_uses_skybox_active_metadata() {
        let dir = tempdir().unwrap();
        let source_assets = dir.path().join("source_assets");
        std::fs::create_dir_all(source_assets.join("skyboxes")).unwrap();
        let skybox_manifest = r#"
(
    version: 2,
    entries: [
        (
            name: "desert_night",
            prompt: "mojave",
            style: M3Photoreal,
            blockade: None,
            cubemap_file: "desert_night.cubemap.ktx2",
            face_size: 2048,
            created_at: "2026-05-11T05:34:26Z",
        ),
        (
            name: "alpine",
            prompt: "alpine",
            style: M3Photoreal,
            blockade: None,
            cubemap_file: "alpine.cubemap.ktx2",
            face_size: 2048,
            created_at: "2026-05-11T05:34:26Z",
        ),
    ],
    default: Some("desert_night"),
)
"#;
        std::fs::write(source_assets.join("skyboxes/manifest.ron"), skybox_manifest).unwrap();
        std::fs::write(
            source_assets.join("skyboxes/desert_night.cubemap.ktx2"),
            b"mojave",
        )
        .unwrap();
        std::fs::write(
            source_assets.join("skyboxes/alpine.cubemap.ktx2"),
            b"alpine",
        )
        .unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let tcp = SocketAddr::new(bound.ip(), bound.port().saturating_sub(1));

        let state = Arc::new(AssetsState {
            assets_dir: source_assets.clone(),
            writable: true,
            db: None,
            impeller_addr: "127.0.0.1:0".parse().unwrap(),
        });
        let app = Router::new()
            .route(ASSETS_ROUTE, get(get_asset))
            .with_state(state);

        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        tokio::time::sleep(Duration::from_millis(50)).await;

        let follower_db = dir.path().join("follower_db");
        let kdl = r#"
skybox name="desert_night"
"#;
        let mut db_config = DbConfig::default();
        db_config.set_skybox_active(Some("alpine"));

        sync_schematic_assets_from_source(tcp, &follower_db, kdl, Some(&db_config))
            .await
            .unwrap();

        assert_eq!(
            std::fs::read(assets_dir(&follower_db).join("skyboxes/alpine.cubemap.ktx2")).unwrap(),
            b"alpine".to_vec()
        );
        assert!(
            !assets_dir(&follower_db)
                .join("skyboxes/desert_night.cubemap.ktx2")
                .exists()
        );
    }

    #[tokio::test]
    async fn sync_schematic_assets_from_source_continues_after_write_error() {
        let dir = tempdir().unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let tcp = SocketAddr::new(bound.ip(), bound.port().saturating_sub(1));

        let app = Router::new().route("/{*path}", get(|| async { "from-source" }));

        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        tokio::time::sleep(Duration::from_millis(50)).await;

        let follower_db = dir.path().join("follower_db");
        let kdl = r#"
object_3d "bad.world_pos" {
    glb path="db:bad/../invalid.glb"
}

object_3d "rocket.world_pos" {
    glb path="db:models/rocket.glb"
}
"#;
        sync_schematic_assets_from_source(tcp, &follower_db, kdl, None)
            .await
            .unwrap();

        assert_eq!(
            std::fs::read(assets_dir(&follower_db).join("models/rocket.glb")).unwrap(),
            b"from-source".to_vec()
        );
    }

    #[tokio::test]
    async fn sync_returns_ok_when_assets_server_unreachable() {
        let dir = tempdir().unwrap();
        let tcp: SocketAddr = "127.0.0.1:49152".parse().unwrap();

        let kdl = r#"
object_3d "rocket.world_pos" {
    glb path="db:rocket.glb"
}
"#;
        sync_schematic_assets_from_source(tcp, dir.path(), kdl, None)
            .await
            .unwrap();
        assert!(!assets_dir(dir.path()).join("rocket.glb").exists());
    }

    #[tokio::test]
    async fn sync_waits_for_late_assets_server() {
        let dir = tempdir().unwrap();
        let source_assets = dir.path().join("source_assets");
        std::fs::create_dir_all(source_assets.join("models")).unwrap();
        std::fs::write(source_assets.join("models/rocket.glb"), b"from-source").unwrap();

        let state = Arc::new(AssetsState {
            assets_dir: source_assets.clone(),
            writable: true,
            db: None,
            impeller_addr: "127.0.0.1:0".parse().unwrap(),
        });
        let app = Router::new()
            .route(ASSETS_ROUTE, get(get_asset))
            .with_state(state);

        let reserved = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let assets_addr = reserved.local_addr().unwrap();
        let tcp = SocketAddr::new(assets_addr.ip(), assets_addr.port().saturating_sub(1));
        drop(reserved);

        let server = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(250)).await;
            let listener = tokio::net::TcpListener::bind(assets_addr).await.unwrap();
            axum::serve(listener, app).await.unwrap();
        });

        let follower_db = dir.path().join("follower_db");
        let kdl = r#"
object_3d "rocket.world_pos" {
    glb path="db:models/rocket.glb"
}
"#;
        sync_schematic_assets_from_source(tcp, &follower_db, kdl, None)
            .await
            .unwrap();
        server.abort();

        assert_eq!(
            std::fs::read(assets_dir(&follower_db).join("models/rocket.glb")).unwrap(),
            b"from-source".to_vec()
        );
    }

    #[test]
    fn skybox_name_for_schematic_sync_prefers_metadata() {
        let schematic = Schematic {
            skybox: Some(impeller_wkt::SkyboxConfig {
                name: "desert_night".to_string(),
            }),
            ..Default::default()
        };
        let mut config = DbConfig::default();
        config.set_skybox_active(Some("alpine"));
        assert_eq!(
            skybox_name_for_schematic_sync(Some(&config), &schematic).as_deref(),
            Some("alpine")
        );
    }

    #[test]
    fn schematic_sync_asset_names_includes_manifest_for_metadata_only_skybox() {
        let schematic = Schematic::default();
        let mut config = DbConfig::default();
        config.set_skybox_active(Some("alpine"));
        let (names, skybox) = schematic_sync_asset_names(&schematic, Some(&config));
        assert_eq!(skybox.as_deref(), Some("alpine"));
        assert_eq!(
            names,
            vec![impeller_kdl::SKYBOX_MANIFEST_ASSET_NAME.to_string()]
        );
    }

    #[tokio::test]
    async fn sync_schematic_assets_metadata_only_skybox_active() {
        let dir = tempdir().unwrap();
        let source_assets = dir.path().join("source_assets");
        std::fs::create_dir_all(source_assets.join("skyboxes")).unwrap();
        let skybox_manifest = r#"
(
    version: 2,
    entries: [
        (
            name: "alpine",
            prompt: "alpine",
            style: M3Photoreal,
            blockade: None,
            cubemap_file: "alpine.cubemap.ktx2",
            face_size: 2048,
            created_at: "2026-05-11T05:34:26Z",
        ),
    ],
    default: Some("alpine"),
)
"#;
        std::fs::write(source_assets.join("skyboxes/manifest.ron"), skybox_manifest).unwrap();
        std::fs::write(
            source_assets.join("skyboxes/alpine.cubemap.ktx2"),
            b"alpine",
        )
        .unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let tcp = SocketAddr::new(bound.ip(), bound.port().saturating_sub(1));

        let state = Arc::new(AssetsState {
            assets_dir: source_assets.clone(),
            writable: true,
            db: None,
            impeller_addr: "127.0.0.1:0".parse().unwrap(),
        });
        let app = Router::new()
            .route(ASSETS_ROUTE, get(get_asset))
            .with_state(state);

        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        tokio::time::sleep(Duration::from_millis(50)).await;

        let follower_db = dir.path().join("follower_db");
        let kdl = r#"
viewport "main" { }
"#;
        let mut db_config = DbConfig::default();
        db_config.set_skybox_active(Some("alpine"));

        sync_schematic_assets_from_source(tcp, &follower_db, kdl, Some(&db_config))
            .await
            .unwrap();

        assert_eq!(
            std::fs::read(assets_dir(&follower_db).join("skyboxes/alpine.cubemap.ktx2")).unwrap(),
            b"alpine".to_vec()
        );
    }

    #[tokio::test]
    async fn index_endpoint_lists_assets_and_filters_prefix() {
        use crate::assets::AssetEntry;

        let dir = tempdir().unwrap();
        let assets = dir.path().join("assets");
        write_asset_file(&assets, "meshes/rocket.glb", b"glb").unwrap();
        write_asset_file(&assets, "schematics/main.kdl", b"kdl").unwrap();
        // The marker is a reserved key; create it directly to exercise the
        // index's dotfile exclusion without going through `write_asset_file`.
        std::fs::write(assets.join(".elodin-ingested"), b"{}").unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let state = Arc::new(AssetsState {
            assets_dir: assets.clone(),
            writable: true,
            db: None,
            impeller_addr: "127.0.0.1:0".parse().unwrap(),
        });
        let app = Router::new()
            .route(ASSETS_ROUTE, get(get_asset))
            .with_state(state);
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(Duration::from_millis(50)).await;

        let client = reqwest::Client::new();
        let all_bytes = client
            .get(impeller::asset_http_url(
                &format!("http://{bound}"),
                INDEX_KEY,
            ))
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let all: Vec<AssetEntry> = serde_json::from_slice(&all_bytes).unwrap();
        let keys: Vec<_> = all.iter().map(|e| e.key.as_str()).collect();
        assert_eq!(keys, vec!["meshes/rocket.glb", "schematics/main.kdl"]);

        let schematics_bytes = client
            .get(impeller::asset_http_url(
                &format!("http://{bound}"),
                "__index__/schematics/",
            ))
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let schematics: Vec<AssetEntry> = serde_json::from_slice(&schematics_bytes).unwrap();
        assert_eq!(schematics.len(), 1);
        assert_eq!(schematics[0].key, "schematics/main.kdl");
    }

    #[test]
    fn write_asset_file_rejects_reserved_keys() {
        let dir = tempdir().unwrap();
        let assets = dir.path().join("assets");

        for key in ["__index__", "__index__/foo", ".elodin-ingested"] {
            let err = write_asset_file(&assets, key, b"x").unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "key {key} allowed");
            assert!(!assets.join(key).exists(), "key {key} was written");
        }

        // Names that merely share the prefix are normal assets.
        write_asset_file(&assets, "__index__notreserved.glb", b"x").unwrap();
        assert!(assets.join("__index__notreserved.glb").is_file());
    }

    #[tokio::test]
    async fn follower_sync_fetches_active_schematic_file() {
        use crate::DB;

        let dir = tempdir().unwrap();
        let active_key = "schematics/main.kdl";
        let active_kdl = "viewport {\n}\n";

        // Source serves the active schematic file over its asset server.
        let source_assets = dir.path().join("source_assets");
        write_asset_file(&source_assets, active_key, active_kdl.as_bytes()).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let tcp = SocketAddr::new(bound.ip(), bound.port().saturating_sub(1));
        let state = Arc::new(AssetsState {
            assets_dir: source_assets,
            writable: true,
            db: None,
            impeller_addr: "127.0.0.1:0".parse().unwrap(),
        });
        let app = Router::new()
            .route(ASSETS_ROUTE, get(get_asset))
            .with_state(state);
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(Duration::from_millis(50)).await;

        // Follower state after a pointer-only repoint replicated from the
        // source: the active pointer is set but the asset file is still missing
        // locally.
        let follower_db = DB::create(dir.path().join("follower_db")).unwrap();
        follower_db.with_state_mut(|s| s.db_config.set_schematic_active(active_key));

        sync_schematic_assets_for_db_from_source(tcp, &follower_db).await;

        // The active file is fetched from the source so the follower's asset
        // server can serve the key its config points at.
        assert_eq!(
            std::fs::read(assets_dir(&follower_db.path).join(active_key)).unwrap(),
            active_kdl.as_bytes()
        );
        assert_eq!(
            follower_db.read_active_schematic().as_deref(),
            Some(active_kdl)
        );
    }

    #[tokio::test]
    async fn sync_all_assets_prunes_assets_removed_from_source() {
        let dir = tempdir().unwrap();
        let source_assets = dir.path().join("source_assets");
        write_asset_file(&source_assets, "models/keep.glb", b"keep").unwrap();
        let bound = spawn_test_asset_server(source_assets, false).await;
        let tcp = SocketAddr::new(bound.ip(), bound.port().saturating_sub(1));

        // Follower already holds a stale asset the source no longer lists.
        let follower_db = dir.path().join("follower_db");
        let follower_assets = assets_dir(&follower_db);
        write_asset_file(&follower_assets, "models/stale.glb", b"stale").unwrap();

        sync_all_assets_from_source(tcp, &follower_db)
            .await
            .unwrap();

        assert_eq!(
            std::fs::read(follower_assets.join("models/keep.glb")).unwrap(),
            b"keep"
        );
        assert!(
            !follower_assets.join("models/stale.glb").exists(),
            "asset removed upstream must be pruned locally (Bug 1)"
        );
    }

    #[tokio::test]
    async fn sync_all_assets_errors_on_partial_fetch() {
        // Source advertises a key in its index but 404s the actual GET, so the
        // mirror completes with a missing asset and must report failure (Bug 2).
        async fn index() -> Response {
            Json(vec![crate::assets::AssetEntry {
                key: "models/rocket.glb".to_string(),
                size: 3,
            }])
            .into_response()
        }
        async fn missing() -> Response {
            StatusCode::NOT_FOUND.into_response()
        }
        let app = Router::new()
            .route(
                &format!("/{}/{INDEX_KEY}", impeller::ASSETS_HTTP_PREFIX),
                get(index),
            )
            .route("/{*path}", get(missing));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let tcp = SocketAddr::new(bound.ip(), bound.port().saturating_sub(1));
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(Duration::from_millis(50)).await;

        let dir = tempdir().unwrap();
        let follower_db = dir.path().join("follower_db");
        let err = sync_all_assets_from_source(tcp, &follower_db)
            .await
            .unwrap_err();
        assert!(
            matches!(
                err,
                SyncAssetsError::PartialMirror {
                    failed: 1,
                    total: 1
                }
            ),
            "expected PartialMirror, got {err:?}"
        );
    }

    #[tokio::test]
    async fn sync_all_assets_skips_prune_on_partial_fetch() {
        // Source advertises a key it then 404s, so the pass is partial. A stale
        // local asset absent from the index must NOT be pruned during that
        // incomplete, possibly-unhealthy pass — pruning waits for a full pass so
        // the follower never loses files against an untrustworthy snapshot.
        async fn index() -> Response {
            Json(vec![crate::assets::AssetEntry {
                key: "models/rocket.glb".to_string(),
                size: 3,
            }])
            .into_response()
        }
        async fn missing() -> Response {
            StatusCode::NOT_FOUND.into_response()
        }
        let app = Router::new()
            .route(
                &format!("/{}/{INDEX_KEY}", impeller::ASSETS_HTTP_PREFIX),
                get(index),
            )
            .route("/{*path}", get(missing));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let tcp = SocketAddr::new(bound.ip(), bound.port().saturating_sub(1));
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(Duration::from_millis(50)).await;

        let dir = tempdir().unwrap();
        let follower_db = dir.path().join("follower_db");
        let follower_assets = assets_dir(&follower_db);
        write_asset_file(&follower_assets, "models/stale.glb", b"stale").unwrap();

        let err = sync_all_assets_from_source(tcp, &follower_db)
            .await
            .unwrap_err();
        assert!(
            matches!(err, SyncAssetsError::PartialMirror { failed: 1, .. }),
            "expected PartialMirror, got {err:?}"
        );
        assert!(
            follower_assets.join("models/stale.glb").exists(),
            "stale asset must survive a partial pass; prune only runs on a full pass"
        );
    }

    #[tokio::test]
    async fn sync_all_assets_skips_prune_on_empty_index() {
        // Source returns an empty index (up before assets exist, or a transient
        // empty listing). A follower that already mirrors assets must NOT prune
        // them to nothing against that snapshot; it reports an incomplete pass so
        // the coordinator retries and converges once the source publishes assets.
        async fn index() -> Response {
            Json(Vec::<crate::assets::AssetEntry>::new()).into_response()
        }
        let app = Router::new().route(
            &format!("/{}/{INDEX_KEY}", impeller::ASSETS_HTTP_PREFIX),
            get(index),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let tcp = SocketAddr::new(bound.ip(), bound.port().saturating_sub(1));
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(Duration::from_millis(50)).await;

        let dir = tempdir().unwrap();
        let follower_db = dir.path().join("follower_db");
        let follower_assets = assets_dir(&follower_db);
        write_asset_file(&follower_assets, "models/rocket.glb", b"keep").unwrap();

        let err = sync_all_assets_from_source(tcp, &follower_db)
            .await
            .unwrap_err();
        assert!(
            matches!(err, SyncAssetsError::EmptySourceIndex { local: 1 }),
            "expected EmptySourceIndex, got {err:?}"
        );
        assert!(
            follower_assets.join("models/rocket.glb").exists(),
            "an empty source index must not wipe the locally mirrored tree"
        );
    }

    #[tokio::test]
    async fn sync_all_assets_accepts_empty_index_for_empty_follower() {
        // An empty source index paired with an empty follower is a legitimate
        // no-op, not an error: nothing to mirror and nothing to lose.
        async fn index() -> Response {
            Json(Vec::<crate::assets::AssetEntry>::new()).into_response()
        }
        let app = Router::new().route(
            &format!("/{}/{INDEX_KEY}", impeller::ASSETS_HTTP_PREFIX),
            get(index),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let tcp = SocketAddr::new(bound.ip(), bound.port().saturating_sub(1));
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(Duration::from_millis(50)).await;

        let dir = tempdir().unwrap();
        let follower_db = dir.path().join("follower_db");
        sync_all_assets_from_source(tcp, &follower_db)
            .await
            .expect("empty index with empty follower is a no-op");
    }

    #[tokio::test]
    async fn mirror_all_retries_until_source_recovers() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // The source advertises an asset that 404s on the first fetch (a slow /
        // still-uploading asset) and succeeds afterwards. `mirror_all` must retry
        // the failed pass on its own and converge, rather than exiting with an
        // incomplete tree until an unrelated sync request arrives (Bug 3).
        async fn index() -> Response {
            Json(vec![crate::assets::AssetEntry {
                key: "models/rocket.glb".to_string(),
                size: 3,
            }])
            .into_response()
        }
        async fn flaky_asset(State(hits): State<Arc<AtomicUsize>>) -> Response {
            if hits.fetch_add(1, Ordering::SeqCst) == 0 {
                StatusCode::NOT_FOUND.into_response()
            } else {
                b"abc".to_vec().into_response()
            }
        }
        let hits = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route(
                &format!("/{}/{INDEX_KEY}", impeller::ASSETS_HTTP_PREFIX),
                get(index),
            )
            .route("/{*path}", get(flaky_asset))
            .with_state(hits.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let tcp = SocketAddr::new(bound.ip(), bound.port().saturating_sub(1));
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        tokio::time::sleep(Duration::from_millis(50)).await;

        let dir = tempdir().unwrap();
        let follower_db = dir.path().join("follower_db");
        let follower_assets = assets_dir(&follower_db);

        AssetMirrorCoordinator::default()
            .mirror_all(tcp, &follower_db)
            .await;

        assert!(
            follower_assets.join("models/rocket.glb").exists(),
            "retry should recover the asset once the source serves it"
        );
        assert!(
            hits.load(Ordering::SeqCst) >= 2,
            "the failed pass must be retried at least once"
        );
    }
}
