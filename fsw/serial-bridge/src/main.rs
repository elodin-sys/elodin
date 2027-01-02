use anyhow::{Context, bail};
use impeller::types::{LenPacket, Msg, PacketId, Timestamp, msg_id};
use impeller_stellar::{Client, SinkExt, StreamExt};
use impeller_wkt::{
    MsgMetadata, MsgStream, SetComponentMetadata, SetMsgMetadata, log_entry_msg_schema,
};
use serde::{Deserialize, Serialize};
use std::{
    env,
    net::SocketAddr,
    sync::Arc,
    time::{Duration, Instant},
};
use stellarator::io::AsyncWrite;
use stellarator::net::TcpStream;
use stellarator::serial::SerialPort;
use stellarator::{io::SplitExt, rent, struc_con::Joinable};
use zerocopy::{Immutable, IntoBytes, KnownLayout, TryFromBytes};

use blackbox::{
    CompassRecord, GpsRecord, HEADER_LEN, ImuRecord, Imx6EnvRecord, Imx6ImuRecord, Imx6InsRecord,
    MAGIC, Record, SocRecord, StatusRecord, VERSION, kind,
};

#[derive(db_macros::AsVTable, db_macros::Metadatatize)]
#[db(parent = "aleph")]
#[repr(C)]
struct HousekeepingTable {
    #[db(timestamp)]
    time: i64,
    baro: f32,
    baro_temp: f32,
    vin: f32,
    vbat: f32,
    aux_current: f32,
    rtc_vbat: f32,
    cpu_temp: f32,
    // The Orin's telemetry as the STM32 last received it
    soc_temp: f32,
    soc_cpu_usage: f32,
    soc_gpu_usage: f32,
}

#[derive(db_macros::AsVTable, db_macros::Metadatatize)]
#[db(parent = "mcu")]
#[repr(C)]
struct StatusTable {
    #[db(timestamp)]
    time: i64,
    uptime_ms: u32,
    devices: u32,
    dropped_frames: u32,
    loop_max_us: u32,
    can_rx: u32,
    spi_rx: u32,
    rc_link_quality: u32,
    rc_rssi: f32,
    imx6_errors: u32,
    /// Counted here: gaps in the sequence numbers since the link came up
    missed_frames: u32,
}

#[derive(db_macros::AsVTable, db_macros::Metadatatize)]
#[db(parent = "ublox")]
#[repr(C)]
struct GpsTable {
    #[db(timestamp)]
    time: i64,
    unix_epoch_ms: i64,
    itow: u32,
    lat: i32,
    lon: i32,
    alt_msl: i32,
    alt_wgs84: i32,
    vel_ned: [i32; 3],
    ground_speed: u32,
    heading_motion: i32,
    h_acc: u32,
    v_acc: u32,
    s_acc: u32,
    fix_type: u8,
    satellites: u8,
    valid_flags: u8,
    #[db(skip)]
    _pad: u8,
}

#[derive(db_macros::AsVTable, db_macros::Metadatatize)]
#[db(parent = "qmc5883l")]
#[repr(C)]
struct CompassTable {
    #[db(timestamp)]
    time: i64,
    mag: [i16; 3],
    status: u8,
    #[db(skip)]
    _pad: u8,
}

#[derive(db_macros::AsVTable, db_macros::Metadatatize)]
#[db(parent = "imu")]
#[repr(C)]
struct ImuTable {
    #[db(timestamp)]
    time: i64,
    accel: [f32; 3],
    gyro: [f32; 3],
    mag: [f32; 3],
}

#[derive(db_macros::AsVTable, db_macros::Metadatatize)]
#[db(parent = "imx6")]
#[repr(C)]
struct Imx6ImuTable {
    #[db(timestamp)]
    time: i64,
    accel: [f32; 3],
    gyro: [f32; 3],
}

#[derive(db_macros::AsVTable, db_macros::Metadatatize)]
#[db(parent = "imx6")]
#[repr(C)]
struct Imx6InsTable {
    #[db(timestamp)]
    time: i64,
    q_hat: [f32; 4],
    ins_status: u32,
    hdw_status: u32,
}

#[derive(db_macros::AsVTable, db_macros::Metadatatize)]
#[db(parent = "imx6")]
#[repr(C)]
struct Imx6EnvTable {
    #[db(timestamp)]
    time: i64,
    mag: [f32; 3],
    baro: f32,
    baro_temp: f32,
}

/// What tegrastats-bridge writes, as far as the STM32 is interested
#[derive(db_macros::AsVTable, TryFromBytes, Immutable, KnownLayout, Clone)]
#[db(parent = "aleph")]
#[repr(C)]
struct SocTable {
    cpu_usage: [f32; 8],
    thermal_zones: [f32; 10],
    gpu_usage: f32,
}

const LOG_STREAM_NAME: &str = "aleph.stm32.log";
const LOG_STREAM_ID: PacketId = msg_id(LOG_STREAM_NAME);
const DEFAULT_SERIAL_PORT: &str = "/dev/ttyTHS1";
const DEFAULT_SERIAL_BAUD: u64 = 115_200;
const GPS_WAIT_LOG_INTERVAL: u64 = 500;
const RETRY_DELAY: Duration = Duration::from_secs(1);

struct GpsClock {
    anchor_gps_us: i64,
    anchor_instant: Instant,
    last_emitted_us: i64,
}

impl GpsClock {
    fn new(anchor_gps_us: i64) -> Self {
        Self {
            anchor_gps_us,
            anchor_instant: Instant::now(),
            last_emitted_us: anchor_gps_us,
        }
    }

    fn update(&mut self, unix_epoch_ms: i64) {
        self.anchor_gps_us = unix_epoch_ms.saturating_mul(1000);
        self.anchor_instant = Instant::now();
    }

    fn timestamp_us(&self, now: Instant) -> i64 {
        let elapsed = now.duration_since(self.anchor_instant);
        self.anchor_gps_us
            .saturating_add(elapsed.as_micros() as i64)
    }

    fn timestamp(&mut self) -> Timestamp {
        let ts = self.timestamp_us(Instant::now());
        let ts = ts.max(self.last_emitted_us.saturating_add(1));
        self.last_emitted_us = ts;
        Timestamp(ts)
    }

    fn emit_gps_timestamp(&mut self, unix_epoch_ms: i64) -> Option<Timestamp> {
        let candidate_us = unix_epoch_ms.saturating_mul(1000);
        self.update(unix_epoch_ms);
        self.last_emitted_us = self.last_emitted_us.max(candidate_us);
        Some(Timestamp(self.last_emitted_us))
    }
}

struct ClockState {
    gps_mode: bool,
    clock: Option<GpsClock>,
    dropped: u64,
}

impl ClockState {
    fn new(gps_mode: bool) -> Self {
        Self {
            gps_mode,
            clock: None,
            dropped: 0,
        }
    }

    fn sensor_ts(&mut self) -> Option<Timestamp> {
        if !self.gps_mode {
            return Some(Timestamp::now());
        }
        if let Some(clock) = self.clock.as_mut() {
            return Some(clock.timestamp());
        }
        self.dropped += 1;
        if self.dropped % GPS_WAIT_LOG_INTERVAL == 1 {
            println!(
                "waiting for GPS clock lock, dropping non-GPS frame (count={})",
                self.dropped
            );
        }
        None
    }

    fn gps_ts(&mut self, unix_epoch_ms: i64) -> Option<Timestamp> {
        if !self.gps_mode {
            return Some(Timestamp::now());
        }
        if unix_epoch_ms <= 0 {
            self.dropped += 1;
            if self.dropped % GPS_WAIT_LOG_INTERVAL == 1 {
                println!(
                    "waiting for valid GPS UTC time, dropping GPS frame (count={})",
                    self.dropped
                );
            }
            return None;
        }
        if let Some(clock) = self.clock.as_mut() {
            Some(
                clock
                    .emit_gps_timestamp(unix_epoch_ms)
                    .unwrap_or(Timestamp::now()),
            )
        } else {
            let anchor_us = unix_epoch_ms.saturating_mul(1000);
            let mut clock = GpsClock::new(anchor_us);
            let ts = clock
                .emit_gps_timestamp(unix_epoch_ms)
                .unwrap_or(Timestamp(anchor_us));
            self.clock = Some(clock);
            self.dropped = 0;
            println!("GPS clock locked at unix_epoch_ms={}", unix_epoch_ms);
            Some(ts)
        }
    }
}

fn main() -> anyhow::Result<()> {
    stellarator::run(run)
}

async fn run() -> anyhow::Result<()> {
    loop {
        if let Err(err) = connect().await {
            println!("{err:#}");
            stellarator::sleep(RETRY_DELAY).await;
        }
    }
}

/// Sets the flight controller's GPIOs, J8 pins 1 to 4.
#[derive(Serialize, Deserialize, postcard_schema::Schema, Debug)]
struct Command {
    gpios: [bool; 4],
}

#[derive(Serialize)]
struct LogLine {
    level: u8,
    message: String,
}

impl Msg for LogLine {
    const ID: PacketId = LOG_STREAM_ID;
}

/// Splits a frame into its kind, its sequence number (or log level) and its record.
fn parse_frame(decoded: &[u8]) -> Option<(u8, u8, &[u8])> {
    let (header, payload) = decoded.split_at_checked(HEADER_LEN)?;
    (header[..2] == MAGIC && header[2] == VERSION).then_some((header[3], header[4], payload))
}

/// Cores that the power mode turned off read NaN.
fn mean_of_online(cores: &[f32]) -> f32 {
    let online: Vec<f32> = cores.iter().copied().filter(|x| x.is_finite()).collect();
    online.iter().sum::<f32>() / online.len() as f32
}

async fn send_to_stm32(port: &SerialPort, kind: u8, payload: &[u8]) -> anyhow::Result<()> {
    let mut frame = vec![MAGIC[0], MAGIC[1], VERSION, kind, 0];
    frame.extend_from_slice(payload);
    let mut encoded = cobs::encode_vec(&frame);
    encoded.push(0);
    port.write_all(encoded).await.0?;
    Ok(())
}

/// Serial port, and its baud rate. USB ignores the rate.
fn serial_settings() -> anyhow::Result<(String, u64)> {
    let port =
        env::var("ALEPH_SERIAL_BRIDGE_PORT").unwrap_or_else(|_| DEFAULT_SERIAL_PORT.to_string());
    let baud = match env::var("ALEPH_SERIAL_BRIDGE_BAUD") {
        Ok(value) => value
            .parse()
            .with_context(|| format!("failed to parse ALEPH_SERIAL_BRIDGE_BAUD={value}"))?,
        Err(env::VarError::NotPresent) => DEFAULT_SERIAL_BAUD,
        Err(err) => return Err(err).context("failed to read ALEPH_SERIAL_BRIDGE_BAUD"),
    };
    Ok((port, baud))
}

fn gps_clock_enabled() -> bool {
    env::var("ALEPH_SERIAL_BRIDGE_GPS_CLOCK")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

async fn connect() -> anyhow::Result<()> {
    let (serial_port, serial_baud) = serial_settings()?;
    let db = SocketAddr::new([127, 0, 0, 1].into(), 2240);

    let mut port = SerialPort::open(&serial_port)
        .await
        .with_context(|| format!("waiting for {serial_port}"))?;
    port.set_baud(match serial_baud {
        9600 => stellarator::serial::Baud::B9600,
        115200 => stellarator::serial::Baud::B115200,
        _ => stellarator::serial::Baud::Other(serial_baud),
    })?;
    let port = Arc::new(port);
    println!("opened {serial_port}");

    let stream = TcpStream::connect(db).await.context("elodin-db")?;
    let (rx, tx) = stream.split();
    let tx = impeller_stellar::PacketSink::new(tx);
    let mut rx = impeller_stellar::PacketStream::new(rx);

    let gps_clock_mode = gps_clock_enabled();
    println!("GPS-disciplined timestamping: {gps_clock_mode}");

    for name in ["aleph", "mcu", "imu", "imx6", "qmc5883l"] {
        tx.send(&SetComponentMetadata::new(name, name)).await.0?;
    }
    // (kind of frame, its size, the table it goes to)
    let mut tables: Vec<(u8, usize, PacketId)> = Vec::new();
    macro_rules! table {
        ($kind:expr, $record:ty, $table:ty) => {{
            let id: PacketId = fastrand::u16(..).to_le_bytes();
            tx.init_world::<$table>(id).await?;
            tables.push(($kind, size_of::<$record>(), id));
        }};
    }
    table!(kind::HOUSEKEEPING, Record, HousekeepingTable);
    table!(kind::STATUS, StatusRecord, StatusTable);
    table!(kind::IMU, ImuRecord, ImuTable);
    table!(kind::COMPASS, CompassRecord, CompassTable);
    table!(kind::IMX6_IMU, Imx6ImuRecord, Imx6ImuTable);
    table!(kind::IMX6_INS, Imx6InsRecord, Imx6InsTable);
    table!(kind::IMX6_ENV, Imx6EnvRecord, Imx6EnvTable);
    if gps_clock_mode {
        tx.send(&SetComponentMetadata::new("ublox", "ublox"))
            .await
            .0?;
        table!(kind::GPS, GpsRecord, GpsTable);
    }

    tx.send(&SetMsgMetadata {
        id: LOG_STREAM_ID,
        metadata: MsgMetadata {
            name: LOG_STREAM_NAME.to_string(),
            schema: log_entry_msg_schema(),
            metadata: Default::default(),
        },
    })
    .await
    .0?;
    tx.init_msg::<Command>().await?;
    tx.send(&MsgStream {
        msg_id: Command::ID,
    })
    .await
    .0?;

    let command_port = port.clone();
    let commands =
        stellarator::struc_con::stellar::<anyhow::Result<()>, _, _>(move || async move {
            let mut buf = vec![0; 256];
            loop {
                let pkt = rx.next(buf).await?;
                if let impeller::types::OwnedPacket::Msg(m) = &pkt
                    && m.id == Command::ID
                {
                    let command = m.parse::<Command>()?;
                    println!("{command:?}");
                    let states = command.gpios.map(u8::from);
                    send_to_stm32(&command_port, kind::GPIO, &states).await?;
                }
                buf = pkt.into_buf().into_inner();
            }
        });

    let soc_port = port.clone();
    let soc = stellarator::struc_con::stellar::<anyhow::Result<()>, _, _>(move || async move {
        let mut client = Client::connect(db).await.map_err(anyhow::Error::from)?;
        let mut samples = client.subscribe::<SocTable>().await?;
        loop {
            let sample = samples.next().await?;
            let record = SocRecord {
                temp: sample.thermal_zones.into_iter().fold(f32::NAN, f32::max),
                cpu_usage: mean_of_online(&sample.cpu_usage),
                gpu_usage: sample.gpu_usage,
            };
            send_to_stm32(&soc_port, kind::SOC, record.as_bytes()).await?;
        }
    });

    let records = stellarator::struc_con::stellar::<anyhow::Result<()>, _, _>(move || async move {
        let mut buf = vec![0u8; 4096];
        let mut frame = impeller_frame::FrameDecoder::<Vec<u8>>::default();
        let mut clock_state = ClockState::new(gps_clock_mode);
        let mut sequence: Option<u8> = None;
        let mut missed_frames: u32 = 0;
        let (mut bytes, mut frames, mut bad_frames) = (0, 0, 0);
        let mut last_report = Instant::now();
        loop {
            if last_report.elapsed() >= Duration::from_secs(10) {
                println!(
                    "{} KB/s, {} frames/s, {bad_frames} bad frames, {missed_frames} missed",
                    bytes / 10240,
                    frames / 10,
                );
                (bytes, frames) = (0, 0);
                last_report = Instant::now();
            }
            let n = rent!(port.read(buf).await, buf)?;
            if n == 0 {
                bail!("the serial port closed");
            }
            bytes += n;
            let mut data = &buf[..n];
            while !data.is_empty() {
                let (decoded, consumed) = frame.push(data)?;
                data = &data[consumed..];
                let Some(decoded) = decoded else {
                    break;
                };
                frames += 1;
                let Some((kind, tag, record)) = parse_frame(decoded) else {
                    bad_frames += 1;
                    continue;
                };
                if kind == kind::LOG {
                    let message = String::from_utf8_lossy(record).into_owned();
                    tx.send(&LogLine {
                        level: tag,
                        message,
                    })
                    .await
                    .0?;
                    continue;
                }
                let expected = sequence.map(|last| last.wrapping_add(1));
                if expected.is_some_and(|expected| expected != tag) {
                    missed_frames += 1;
                }
                sequence = Some(tag);

                let Some(&(_, _, id)) = tables
                    .iter()
                    .find(|(k, len, _)| *k == kind && *len == record.len())
                else {
                    // GPS frames without the GPS clock end here
                    bad_frames += u32::from(kind != kind::GPS);
                    continue;
                };
                let timestamp = if kind == kind::GPS {
                    let unix_epoch_ms = i64::from_le_bytes(record[..8].try_into()?);
                    clock_state.gps_ts(unix_epoch_ms)
                } else {
                    clock_state.sensor_ts()
                };
                let Some(timestamp) = timestamp else {
                    continue;
                };
                let mut table = LenPacket::table(id, 12 + record.len());
                table.extend_from_slice(&timestamp.0.to_le_bytes());
                table.extend_from_slice(record);
                if kind == kind::STATUS {
                    table.extend_from_slice(&missed_frames.to_le_bytes());
                }
                tx.send(table).await.0?;
            }
        }
    });

    let tasks = futures_lite::future::race(async { commands.join().await.unwrap() }, async {
        records.join().await.unwrap()
    });
    futures_lite::future::race(tasks, async { soc.join().await.unwrap() })
        .await
        .unwrap()
}
