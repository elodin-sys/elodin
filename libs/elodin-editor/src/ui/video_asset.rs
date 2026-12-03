//! Playback of an MP4 stored as a database asset.
//!
//! The component named by the video panel holds frame indexes. This module
//! range-reads the file's `moov` box once, then the samples around the
//! playhead, and feeds Annex-B access units into the existing decoder cache.

use std::ops::Range;
use std::time::Duration;

use bevy::prelude::{Commands, Component, Entity, Query, Res};
use bevy::tasks::{IoTaskPool, Task, futures_lite::future};
use impeller::types::{ComponentId, Timestamp};
use impeller_bevy::{ComponentMetadataRegistry, ConnectionAddr, TelemetryCache};
use re_mp4::{Mp4, StsdBoxContent, TrackKind};
use rtsp_ingest::annexb::{AnnexBConverter, ParameterSets};
use web_time::Instant;

use super::video_stream::{VideoFrameCache, VideoStream};
use crate::plugins::http_client::{self, RangedBytes};
use crate::sensor_camera::SensorCameraConfigs;

const HEADER_WINDOW: u64 = 64 * 1024;
const MAX_FETCH_BYTES: u64 = 8 * 1024 * 1024;
const MAX_BOX_STEPS: u8 = 8;
const FETCH_RETRY_DELAY: Duration = Duration::from_secs(1);

#[derive(Clone, Debug)]
pub struct Mp4Sample {
    pub offset: u64,
    pub size: u32,
    pub pts_us: i64,
    pub sync: bool,
}

#[derive(Clone)]
struct SampleTable {
    samples: Vec<Mp4Sample>,
    converter: AnnexBConverter,
}

impl SampleTable {
    fn pts_us(&self, index: i64) -> Option<i64> {
        if index < 0 {
            return None;
        }
        self.samples.get(index as usize).map(|sample| sample.pts_us)
    }

    /// PTS of the last sync sample at or before `pts`. Imports reject
    /// reordered frames, so samples are in display order.
    fn sync_at_or_before(&self, pts: i64) -> Option<i64> {
        let end = self.samples.partition_point(|sample| sample.pts_us <= pts);
        self.samples[..end]
            .iter()
            .rev()
            .find(|sample| sample.sync)
            .map(|sample| sample.pts_us)
    }

    /// First unfetched range around `media`. Reaches back to the sync sample
    /// the playhead decodes from when its GOP starts before the window.
    fn fetch_gap(&self, cache: &VideoFrameCache, media: Timestamp) -> Option<Range<Timestamp>> {
        let gap = cache.first_uncovered(&super::video_stream::playback_window(media))?;
        match self.sync_at_or_before(media.0) {
            Some(sync) if sync < gap.start.0 => cache.first_uncovered(&(Timestamp(sync)..gap.end)),
            _ => Some(gap),
        }
    }

    fn samples_covering(&self, gap: Range<i64>) -> Vec<Mp4Sample> {
        let mut chosen = Vec::new();
        let mut span_start = u64::MAX;
        let mut span_end = 0u64;
        for sample in self
            .samples
            .iter()
            .filter(|sample| gap.contains(&sample.pts_us))
        {
            let sample_end = sample.offset.saturating_add(u64::from(sample.size));
            let next_start = span_start.min(sample.offset);
            let next_end = span_end.max(sample_end);
            if !chosen.is_empty() && next_end.saturating_sub(next_start) > MAX_FETCH_BYTES {
                break;
            }
            span_start = next_start;
            span_end = next_end;
            chosen.push(sample.clone());
        }
        chosen
    }
}

enum OpenState {
    Pending(Task<Result<SampleTable, String>>),
    Ready(SampleTable),
    Failed(String),
}

type FetchedFrames = Vec<(Timestamp, Vec<u8>)>;

struct SampleFetch {
    task: Task<Result<FetchedFrames, String>>,
    gap: Range<Timestamp>,
    anchor: Timestamp,
}

#[derive(Component)]
pub struct VideoAsset {
    pub component_id: ComponentId,
    url: String,
    open: OpenState,
    fetch: Option<SampleFetch>,
    retry_at: Option<Instant>,
}

impl VideoAsset {
    #[cfg(test)]
    pub(crate) fn url(&self) -> &str {
        &self.url
    }

    pub fn is_ready(&self) -> bool {
        matches!(self.open, OpenState::Ready(_))
    }

    pub fn failure(&self) -> Option<&str> {
        match &self.open {
            OpenState::Failed(message) => Some(message),
            _ => None,
        }
    }

    /// Media timestamp of the frame the index selects at `db_time`.
    /// `None` is a missing sample or the `-1` end marker.
    pub fn media_timestamp(
        &self,
        telemetry: &TelemetryCache,
        db_time: Timestamp,
    ) -> Option<Timestamp> {
        let OpenState::Ready(table) = &self.open else {
            return None;
        };
        let value = telemetry.get_at_or_before(&self.component_id, db_time)?;
        let index = match value.get(0) {
            Some(impeller::types::ElementValue::I64(index)) => index,
            _ => None?,
        };
        table.pts_us(index).map(Timestamp)
    }

    pub fn drive(
        &mut self,
        cache: &mut VideoFrameCache,
        db_time: Timestamp,
        telemetry: &TelemetryCache,
    ) {
        self.poll_open();
        self.poll_fetch(cache);
        if self.fetch.is_some() || !self.is_ready() {
            return;
        }
        if self.retry_at.is_some_and(|at| Instant::now() < at) {
            return;
        }
        let Some(media) = self.media_timestamp(telemetry, db_time) else {
            return;
        };
        let (gap, samples, converter) = {
            let OpenState::Ready(table) = &self.open else {
                return;
            };
            let Some(gap) = table.fetch_gap(cache, media) else {
                return;
            };
            let samples = table.samples_covering(gap.start.0..gap.end.0);
            (gap, samples, table.converter.clone())
        };
        if samples.is_empty() {
            cache.note_covered(gap);
            return;
        }
        let span_start = samples
            .iter()
            .map(|sample| sample.offset)
            .min()
            .expect("gap selected at least one sample");
        let span_end = samples
            .iter()
            .map(|sample| sample.offset.saturating_add(u64::from(sample.size)))
            .max()
            .expect("gap selected at least one sample");
        let url = self.url.clone();
        self.fetch = Some(SampleFetch {
            gap,
            anchor: media,
            task: IoTaskPool::get().spawn(async move {
                fetch_samples(url, span_start, span_end, samples, converter).await
            }),
        });
    }

    fn poll_open(&mut self) {
        let OpenState::Pending(task) = &mut self.open else {
            return;
        };
        let Some(result) = future::block_on(future::poll_once(task)) else {
            return;
        };
        self.open = match result {
            Ok(table) => OpenState::Ready(table),
            Err(message) => OpenState::Failed(message),
        };
    }

    fn poll_fetch(&mut self, cache: &mut VideoFrameCache) {
        let Some(fetch) = &mut self.fetch else {
            return;
        };
        let Some(result) = future::block_on(future::poll_once(&mut fetch.task)) else {
            return;
        };
        let gap = fetch.gap.clone();
        let anchor = fetch.anchor;
        self.fetch = None;
        match result {
            Ok(frames) if !frames.is_empty() => {
                for (timestamp, frame) in frames {
                    cache.insert_raw(timestamp, frame, anchor);
                }
            }
            Ok(_) => cache.note_covered(gap),
            Err(message) => {
                bevy::log::warn!(error = %message, "video asset sample read failed; retrying");
                self.retry_at = Some(Instant::now() + FETCH_RETRY_DELAY);
            }
        }
    }
}

pub fn attach_video_assets(
    mut commands: Commands,
    streams: Query<(Entity, &VideoStream, Option<&VideoAsset>)>,
    metadata: Option<Res<ComponentMetadataRegistry>>,
    configs: Option<Res<SensorCameraConfigs>>,
    connection: Option<Res<ConnectionAddr>>,
) {
    let Some(metadata) = metadata else {
        return;
    };
    for (entity, stream, asset) in &streams {
        // Raw and locally rendered cameras draw their own frames; an H.264 one can be an asset.
        let sensor_camera = configs.as_ref().is_some_and(|configs| {
            configs.0.iter().any(|config| {
                config.camera_name == stream.msg_name
                    && (config.render_local || config.format != "h264")
            })
        });
        if sensor_camera {
            if asset.is_some() {
                commands.entity(entity).remove::<VideoAsset>();
            }
            continue;
        }
        if asset.is_some() {
            continue;
        }
        let Some(meta) = metadata
            .0
            .values()
            .find(|meta| meta.name == stream.msg_name && meta.video_asset().is_some())
        else {
            continue;
        };
        let component_id = meta.component_id;
        let key = meta.video_asset().expect("video.asset was just checked");
        let url = asset_url(connection.as_deref(), key);
        let open_url = url.clone();
        let open =
            OpenState::Pending(IoTaskPool::get().spawn(async move { open_asset(open_url).await }));
        commands.entity(entity).insert(VideoAsset {
            component_id,
            url,
            open,
            fetch: None,
            retry_at: None,
        });
    }
}

fn asset_url(connection: Option<&ConnectionAddr>, key: &str) -> String {
    match connection {
        Some(connection) => connection.endpoint().assets_url(key).to_string(),
        None => {
            let base = crate::object_3d::assets_http_base("127.0.0.1:2240".parse().expect("addr"));
            impeller::asset_http_url(&base, key)
        }
    }
}

async fn open_asset(url: String) -> Result<SampleTable, String> {
    let head = http_client::get_range(&url, 0, HEADER_WINDOW - 1).await?;
    if !head.partial {
        return table_from_bytes(&head.bytes);
    }
    let mut from = 0u64;
    let mut window = head.bytes;
    let mut ftyp = None;
    let mut moov = None;
    for _ in 0..MAX_BOX_STEPS {
        match scan_boxes(head.total, from, &window)? {
            Scan::Located { ftyp, moov } => {
                return assemble_table(&url, from, &window, ftyp, moov).await;
            }
            Scan::Need { at, found } => {
                ftyp = ftyp.or(found.ftyp);
                moov = moov.or(found.moov);
                if let (Some(ftyp), Some(moov)) = (ftyp.clone(), moov.clone()) {
                    return assemble_table(&url, from, &window, ftyp, moov).await;
                }
                if at == from || at >= head.total {
                    break;
                }
                let header = http_client::get_range(&url, at, at.saturating_add(31)).await?;
                if !header.partial {
                    return table_from_bytes(&header.bytes);
                }
                from = at;
                window = header.bytes;
            }
        }
    }
    Err(format!("{url}: moov box not found"))
}

async fn assemble_table(
    url: &str,
    window_start: u64,
    window: &[u8],
    ftyp: Range<u64>,
    moov: Range<u64>,
) -> Result<SampleTable, String> {
    let mut bytes = slice_or_fetch(url, window_start, window, ftyp).await?;
    bytes.extend(slice_or_fetch(url, window_start, window, moov).await?);
    table_from_bytes(&bytes)
}

async fn slice_or_fetch(
    url: &str,
    window_start: u64,
    window: &[u8],
    range: Range<u64>,
) -> Result<Vec<u8>, String> {
    let window_end = window_start + window.len() as u64;
    if range.start >= window_start && range.end <= window_end {
        let start = (range.start - window_start) as usize;
        let end = (range.end - window_start) as usize;
        return Ok(window[start..end].to_vec());
    }
    let response = http_client::get_range(url, range.start, range.end.saturating_sub(1)).await?;
    if response.partial {
        return Ok(response.bytes);
    }
    response
        .bytes
        .get(range.start as usize..range.end as usize)
        .map(<[u8]>::to_vec)
        .ok_or_else(|| format!("{url}: full response is shorter than the moov box"))
}

async fn fetch_samples(
    url: String,
    span_start: u64,
    span_end: u64,
    samples: Vec<Mp4Sample>,
    converter: AnnexBConverter,
) -> Result<FetchedFrames, String> {
    let response: RangedBytes =
        http_client::get_range(&url, span_start, span_end.saturating_sub(1)).await?;
    let base = if response.partial { span_start } else { 0 };
    let mut frames = Vec::with_capacity(samples.len());
    for sample in samples {
        let start = sample
            .offset
            .checked_sub(base)
            .ok_or_else(|| format!("{url}: sample starts before the response"))?
            as usize;
        let end = start + sample.size as usize;
        let access_unit = response
            .bytes
            .get(start..end)
            .ok_or_else(|| format!("{url}: sample extends past the response"))?;
        match converter.convert(access_unit) {
            Ok(annexb) => frames.push((Timestamp(sample.pts_us), annexb)),
            Err(err) => {
                bevy::log::warn!(%url, pts_us = sample.pts_us, %err, "skipped undecodable video sample")
            }
        }
    }
    Ok(frames)
}

fn table_from_bytes(bytes: &[u8]) -> Result<SampleTable, String> {
    let mp4 = Mp4::read_bytes(bytes).map_err(|err| err.to_string())?;
    if !mp4.moofs.is_empty() {
        return Err("fragmented MP4 is not supported".to_string());
    }
    let track = mp4
        .tracks()
        .values()
        .find(|track| track.kind == Some(TrackKind::Video))
        .ok_or_else(|| "no video track".to_string())?;
    let StsdBoxContent::Avc1(avc1) = &track.trak(&mp4).mdia.minf.stbl.stsd.contents else {
        return Err("video is not H.264".to_string());
    };
    let avcc = &avc1.avcc.contents;
    let params = ParameterSets::new(
        avcc.sequence_parameter_sets
            .first()
            .map(|nal| nal.bytes.clone())
            .unwrap_or_default(),
        avcc.picture_parameter_sets
            .first()
            .map(|nal| nal.bytes.clone())
            .unwrap_or_default(),
    );
    let converter = AnnexBConverter::new(params)
        .with_nal_length_size(usize::from(avcc.length_size_minus_one) + 1)
        .map_err(|err| err.to_string())?;
    if track.timescale == 0 || track.samples.is_empty() {
        return Err("video track has no frames".to_string());
    }
    let first_pts = track.samples[0].composition_timestamp;
    let mut samples = Vec::with_capacity(track.samples.len());
    for sample in &track.samples {
        let pts_us = ((i128::from(sample.composition_timestamp) - i128::from(first_pts))
            * 1_000_000)
            / i128::from(track.timescale);
        samples.push(Mp4Sample {
            offset: sample.offset,
            size: u32::try_from(sample.size).map_err(|_| "frame does not fit".to_string())?,
            pts_us: i64::try_from(pts_us)
                .map_err(|_| "frame timestamp does not fit".to_string())?,
            sync: sample.is_sync,
        });
    }
    Ok(SampleTable { samples, converter })
}

struct BoxHeader {
    header_len: u64,
    size: u64,
    kind: [u8; 4],
}

pub struct FoundBoxes {
    pub ftyp: Option<Range<u64>>,
    pub moov: Option<Range<u64>>,
}

pub enum Scan {
    Located {
        ftyp: Range<u64>,
        moov: Range<u64>,
    },
    /// `at` is the next header to read. `found` keeps boxes already seen, including
    /// ones that sat in an earlier window.
    Need {
        at: u64,
        found: FoundBoxes,
    },
}

/// Walk top-level boxes in `window`, which holds the file bytes starting at `from`.
pub fn scan_boxes(file_len: u64, from: u64, window: &[u8]) -> Result<Scan, String> {
    let mut pos = from;
    let window_end = from + window.len() as u64;
    let mut ftyp = None;
    let mut moov = None;
    while pos < file_len {
        if pos < from || pos + 8 > window_end {
            return Ok(finish_scan(ftyp, moov, pos));
        }
        let local = (pos - from) as usize;
        let header = match box_header(&window[local..]) {
            HeaderRead::NeedMore => return Ok(finish_scan(ftyp, moov, pos)),
            HeaderRead::Header(header) => header,
            HeaderRead::Invalid => return Err(format!("invalid box header at {pos}")),
        };
        let size = if header.size == 0 {
            file_len.saturating_sub(pos)
        } else {
            header.size
        };
        if size < header.header_len {
            return Err(format!("box at {pos} is shorter than its header"));
        }
        let end = pos.saturating_add(size);
        match &header.kind {
            b"ftyp" => ftyp = Some(pos..end),
            b"moov" => moov = Some(pos..end),
            _ => {}
        }
        if ftyp.is_some() && moov.is_some() {
            return Ok(finish_scan(ftyp, moov, end));
        }
        pos = end;
    }
    Ok(finish_scan(ftyp, moov, file_len))
}

fn finish_scan(ftyp: Option<Range<u64>>, moov: Option<Range<u64>>, at: u64) -> Scan {
    match (ftyp, moov) {
        (Some(ftyp), Some(moov)) => Scan::Located { ftyp, moov },
        (ftyp, moov) => Scan::Need {
            at,
            found: FoundBoxes { ftyp, moov },
        },
    }
}

enum HeaderRead {
    Header(BoxHeader),
    NeedMore,
    Invalid,
}

fn box_header(bytes: &[u8]) -> HeaderRead {
    if bytes.len() < 8 {
        return HeaderRead::NeedMore;
    }
    let size32 = u32::from_be_bytes(bytes[0..4].try_into().unwrap());
    let mut kind = [0u8; 4];
    kind.copy_from_slice(&bytes[4..8]);
    if size32 == 1 {
        if bytes.len() < 16 {
            return HeaderRead::NeedMore;
        }
        let size = u64::from_be_bytes(bytes[8..16].try_into().unwrap());
        if size < 16 {
            return HeaderRead::Invalid;
        }
        return HeaderRead::Header(BoxHeader {
            header_len: 16,
            size,
            kind,
        });
    }
    if size32 != 0 && size32 < 8 {
        return HeaderRead::Invalid;
    }
    HeaderRead::Header(BoxHeader {
        header_len: 8,
        size: u64::from(size32),
        kind,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rtsp_ingest::annexb::{START_CODE, nal_type, nal_unit_type, split_annexb_nals};

    fn box_bytes(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut bytes = ((8 + payload.len()) as u32).to_be_bytes().to_vec();
        bytes.extend(kind);
        bytes.extend(payload);
        bytes
    }

    #[test]
    fn moov_at_the_head_is_located_without_another_read() {
        let ftyp = box_bytes(b"ftyp", b"isom");
        let moov = box_bytes(b"moov", &[0; 32]);
        let mut file = ftyp.clone();
        file.extend(&moov);
        let mdat_size = 1000u32.to_be_bytes();
        file.extend(mdat_size);
        file.extend(b"mdat");
        let scan = scan_boxes(file.len() as u64, 0, &file).unwrap();
        let Scan::Located {
            ftyp: ftyp_range,
            moov: moov_range,
        } = scan
        else {
            panic!("expected both boxes");
        };
        assert_eq!(ftyp_range.start, 0);
        assert!(moov_range.start < 64);
        assert!(moov_range.end <= ftyp.len() as u64 + moov.len() as u64);
    }

    #[test]
    fn moov_at_the_tail_asks_for_the_header_after_mdat() {
        let ftyp = box_bytes(b"ftyp", b"isom");
        let mdat_payload = 4_000u32;
        let mut prefix = ftyp.clone();
        prefix.extend((8 + mdat_payload).to_be_bytes());
        prefix.extend(b"mdat");
        let file_len = prefix.len() as u64 + mdat_payload as u64 + 40;
        let scan = scan_boxes(file_len, 0, &prefix).unwrap();
        let Scan::Need { at, found } = scan else {
            panic!("mdat should defer the next header");
        };
        assert_eq!(found.ftyp.unwrap().start, 0);
        assert_eq!(at, ftyp.len() as u64 + 8 + u64::from(mdat_payload));

        let moov = box_bytes(b"moov", &[7; 20]);
        let scan = scan_boxes(at + moov.len() as u64, at, &moov).unwrap();
        let Scan::Need { found: tail, .. } = scan else {
            panic!("the tail window has moov and not ftyp");
        };
        let moov_range = tail.moov.expect("moov");
        assert_eq!(moov_range.start, at);
        assert_eq!(moov_range.end, at + moov.len() as u64);
    }

    #[test]
    fn annexb_puts_parameter_sets_ahead_of_an_idr() {
        let sps = vec![0x67, 0x42, 0x00, 0x0a];
        let pps = vec![0x68, 0xce, 0x38, 0x80];
        let idr = [0x65, 0x88];
        let mut avc = (idr.len() as u32).to_be_bytes().to_vec();
        avc.extend(idr);
        let converter = AnnexBConverter::new(ParameterSets::new(sps.clone(), pps.clone()))
            .with_nal_length_size(4)
            .unwrap();
        let annexb = converter.convert(&avc).unwrap();
        let nals = split_annexb_nals(&annexb);
        assert!(annexb.starts_with(&START_CODE));
        assert_eq!(nal_unit_type(nals[0]), Some(nal_type::SPS));
        assert_eq!(nals[0], sps.as_slice());
        assert_eq!(nal_unit_type(nals[1]), Some(nal_type::PPS));
        assert_eq!(nal_unit_type(nals[2]), Some(nal_type::IDR_SLICE));
    }

    /// One frame every 100 ms for `seconds`, sync samples at `syncs_us`.
    fn table(seconds: i64, syncs_us: &[i64]) -> SampleTable {
        SampleTable {
            samples: (0..seconds * 10)
                .map(|i| Mp4Sample {
                    offset: i as u64 * 10,
                    size: 10,
                    pts_us: i * 100_000,
                    sync: syncs_us.contains(&(i * 100_000)),
                })
                .collect(),
            converter: AnnexBConverter::new(ParameterSets::default()),
        }
    }

    #[test]
    fn frame_index_maps_to_media_time() {
        let table = table(1, &[0]);
        assert_eq!(table.pts_us(0), Some(0));
        assert_eq!(table.pts_us(1), Some(100_000));
        assert_eq!(table.pts_us(-1), None);
        assert_eq!(table.pts_us(10), None);
    }

    #[test]
    fn seek_into_a_long_gop_fetches_from_its_sync_sample() {
        let table = table(20, &[0, 12_000_000]);
        let mut cache = VideoFrameCache::default();
        let gap = table.fetch_gap(&cache, Timestamp(8_000_000)).unwrap();
        assert_eq!(gap.start, Timestamp(0));

        for sample in table.samples_covering(gap.start.0..gap.end.0) {
            cache.insert_raw(Timestamp(sample.pts_us), vec![0; 4], Timestamp(8_000_000));
        }
        let next = table.fetch_gap(&cache, Timestamp(8_000_000)).unwrap();
        assert!(next.start.0 > 8_000_000, "refetched {next:?}");
    }

    #[test]
    fn sync_inside_the_window_keeps_the_window() {
        let table = table(20, &[0, 6_000_000]);
        let gap = table
            .fetch_gap(&VideoFrameCache::default(), Timestamp(8_000_000))
            .unwrap();
        assert_eq!(gap.start, Timestamp(5_000_000));
    }
}
