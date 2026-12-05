//! Read one frame of an imported MP4 at a database timestamp.
//!
//! `import-video` stores the file at `assets/videos/<name>.mp4` and an `i64`
//! sample index in component `<name>`. This module turns that index into the
//! Annex-B access unit or the decoded RGBA pixels.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use impeller::types::{ComponentId, Timestamp};
use openh264::decoder::Decoder;
use openh264::formats::YUVSource;
use re_mp4::{Mp4, StsdBoxContent, TrackKind};
use rtsp_ingest::annexb::{AnnexBConverter, ParameterSets};

use crate::{DB, Error};

/// How a caller wants the selected frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoFormat {
    /// Decoded pixels, `height * width * 4`, straight alpha.
    Rgba,
    /// One Annex-B access unit. Keyframes carry SPS and PPS.
    AnnexB,
}

struct Sample {
    offset: u64,
    size: u64,
    is_sync: bool,
}

/// An open imported video and the decoder state for forward reads.
pub struct VideoFrames {
    file: File,
    samples: Vec<Sample>,
    component_id: ComponentId,
    converter: AnnexBConverter,
    decoder: Decoder,
    decoded_from: Option<usize>,
    decoded_through: Option<usize>,
    decoded_rgba: Option<Vec<u8>>,
}

impl VideoFrames {
    /// Open the video indexed by component `name`.
    ///
    /// `Ok(None)` means that component has no `video.asset` metadata.
    pub fn open(db: &DB, name: &str) -> Result<Option<Self>, Error> {
        let component_id = ComponentId::new(name);
        let Some(key) = db.with_state(|state| {
            state
                .get_component_metadata(component_id)
                .and_then(|metadata| metadata.video_asset().map(str::to_string))
        }) else {
            return Ok(None);
        };

        let path = db.path.join("assets").join(&key);
        let file = File::open(&path)?;
        let file_len = file.metadata()?.len();
        let mp4 = Mp4::read(std::io::BufReader::new(file.try_clone()?), file_len)
            .map_err(|err| invalid(format!("{}: {err}", path.display())))?;
        let track = mp4
            .tracks()
            .values()
            .find(|track| track.kind == Some(TrackKind::Video))
            .ok_or_else(|| invalid(format!("{}: no video track", path.display())))?;
        let StsdBoxContent::Avc1(avc1) = &track.trak(&mp4).mdia.minf.stbl.stsd.contents else {
            return Err(invalid(format!("{}: video is not H.264", path.display())));
        };
        let avcc = &avc1.avcc.contents;
        let converter = AnnexBConverter::new(ParameterSets::new(
            avcc.sequence_parameter_sets
                .first()
                .map(|nal| nal.bytes.clone())
                .unwrap_or_default(),
            avcc.picture_parameter_sets
                .first()
                .map(|nal| nal.bytes.clone())
                .unwrap_or_default(),
        ))
        .with_nal_length_size(usize::from(avcc.length_size_minus_one) + 1)
        .map_err(|err| invalid(err.to_string()))?;
        let samples = track
            .samples
            .iter()
            .map(|sample| Sample {
                offset: sample.offset,
                size: sample.size,
                is_sync: sample.is_sync,
            })
            .collect();
        Ok(Some(Self {
            file: File::open(path)?,
            samples,
            component_id,
            converter,
            decoder: Decoder::new().map_err(|err| invalid(err.to_string()))?,
            decoded_from: None,
            decoded_through: None,
            decoded_rgba: None,
        }))
    }

    /// The frame index at or before `timestamp`.
    ///
    /// `None` before the first frame and at the `-1` sample that ends the clip.
    pub fn frame_at(&self, db: &DB, timestamp: Timestamp) -> Option<(Timestamp, usize)> {
        let (selected, value) = db.with_state(|state| {
            let series = &state.get_component(self.component_id)?.time_series;
            let (selected, value) = series.get_at_or_before(timestamp)?;
            Some((selected, value.to_vec()))
        })?;
        let index = i64::from_le_bytes(value.as_chunks::<8>().0.first().copied()?);
        if index < 0 {
            return None;
        }
        let index = usize::try_from(index).ok()?;
        self.samples.get(index)?;
        Some((selected, index))
    }

    /// True when sample `n` is a random-access point.
    pub fn is_sync(&self, n: usize) -> bool {
        self.samples.get(n).is_some_and(|sample| sample.is_sync)
    }

    /// Annex-B access unit for sample `n`. A keyframe starts with SPS and PPS.
    pub fn annexb(&mut self, n: usize) -> Result<Vec<u8>, Error> {
        let sample = self
            .samples
            .get(n)
            .ok_or_else(|| invalid(format!("frame {n} is past the end")))?;
        let offset = sample.offset;
        let size = usize::try_from(sample.size).map_err(|_| invalid("frame does not fit"))?;
        self.file.seek(SeekFrom::Start(offset))?;
        let mut access_unit = vec![0; size];
        self.file.read_exact(&mut access_unit)?;
        self.converter
            .convert(&access_unit)
            .map_err(|err| invalid(err.to_string()))
    }

    /// Decoded RGBA for sample `n`.
    ///
    /// A forward step decodes only the frames since the last one. Any other
    /// step restarts at the keyframe at or before `n`.
    pub fn rgba(&mut self, n: usize) -> Result<Vec<u8>, Error> {
        let keyframe = self
            .samples
            .get(..=n)
            .ok_or_else(|| invalid(format!("frame {n} is past the end")))?
            .iter()
            .rposition(|sample| sample.is_sync)
            .ok_or_else(|| invalid(format!("frame {n} has no keyframe")))?;
        if self.decoded_from == Some(keyframe)
            && self.decoded_through == Some(n)
            && let Some(cached) = &self.decoded_rgba
        {
            return Ok(cached.clone());
        }
        let start = if self.decoded_from == Some(keyframe)
            && self
                .decoded_through
                .is_some_and(|previous| previous >= keyframe && previous < n)
        {
            self.decoded_through.expect("previous frame") + 1
        } else {
            self.decoder = Decoder::new().map_err(|err| invalid(err.to_string()))?;
            self.decoded_from = None;
            self.decoded_through = None;
            self.decoded_rgba = None;
            keyframe
        };

        let mut image = None;
        for index in start..=n {
            let packet = self.annexb(index)?;
            match self
                .decoder
                .decode(&packet)
                .map_err(|err| invalid(err.to_string()))?
            {
                Some(yuv) => {
                    let (width, height) = yuv.dimensions();
                    let mut rgba = vec![0; width * height * 4];
                    yuv.write_rgba8(&mut rgba);
                    image = Some(rgba);
                }
                None if index == n => {
                    return Err(invalid(format!("frame {n} did not decode")));
                }
                None => {}
            }
        }
        let image = image.ok_or_else(|| invalid(format!("frame {n} did not decode")))?;
        self.decoded_from = Some(keyframe);
        self.decoded_through = Some(n);
        self.decoded_rgba = Some(image.clone());
        Ok(image)
    }

    /// The frame `format` asks for at or before `timestamp`.
    pub fn bytes_at(
        &mut self,
        db: &DB,
        timestamp: Timestamp,
        format: VideoFormat,
    ) -> Result<Option<(Timestamp, Vec<u8>)>, Error> {
        let Some((selected, index)) = self.frame_at(db, timestamp) else {
            return Ok(None);
        };
        let bytes = match format {
            VideoFormat::AnnexB => self.annexb(index)?,
            VideoFormat::Rgba => self.rgba(index)?,
        };
        Ok(Some((selected, bytes)))
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    ))
}
