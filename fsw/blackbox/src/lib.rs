//! Records shared by `sensor-fw` and `serial-bridge`.
//!
//! On the link between them a frame is a header (`MAGIC`, `VERSION`, a [`kind`], and a sequence
//! number, or the level of a log line) and a record, COBS-encoded and ended by a zero byte.
#![no_std]

pub const MAGIC: [u8; 2] = *b"EL";
pub const VERSION: u8 = 1;
pub const HEADER_LEN: usize = 5;

pub mod kind {
    // STM32 to Orin
    pub const LOG: u8 = 1;
    pub const GPS: u8 = 2;
    pub const COMPASS: u8 = 3;
    pub const IMU: u8 = 4;
    pub const HOUSEKEEPING: u8 = 5;
    pub const STATUS: u8 = 6;
    pub const IMX6_IMU: u8 = 7;
    pub const IMX6_INS: u8 = 8;
    pub const IMX6_ENV: u8 = 9;
    // Orin to STM32
    pub const GPIO: u8 = 16;
    pub const SOC: u8 = 17;
}

/// Bits of [`StatusRecord::devices`]: what works on the flight controller.
pub mod device {
    pub const SD_CARD: u32 = 1 << 0;
    pub const BMM350: u32 = 1 << 1;
    pub const BMP581: u32 = 1 << 2;
    pub const BMI270_I2C: u32 = 1 << 3;
    pub const BMI270_SPI: u32 = 1 << 4;
    pub const FRAM: u32 = 1 << 5;
    pub const COMPASS: u32 = 1 << 6;
    pub const ELRS: u32 = 1 << 7;
    /// An IMX-6 has answered since power-up, so the board has one.
    pub const IMX6_FITTED: u32 = 1 << 8;
    pub const IMX6: u32 = 1 << 9;
}

/// Sent once a second.
#[derive(
    zerocopy::FromBytes,
    zerocopy::IntoBytes,
    zerocopy::Immutable,
    zerocopy::KnownLayout,
    Clone,
    Default,
)]
#[repr(C)]
pub struct StatusRecord {
    pub uptime_ms: u32,
    pub devices: u32,
    pub dropped_frames: u32, // frames that did not fit in the link's queue
    pub loop_max_us: u32,
    pub can_rx: u32,
    pub spi_rx: u32,          // transfers on the Orin's SPI link
    pub rc_link_quality: u32, // percent, from the ExpressLRS receiver
    pub rc_rssi: f32,         // dBm
    pub imx6_errors: u32,     // bad packets from the IMX-6
}

/// Sent at 10 Hz, and stored on the SD card.
#[derive(
    zerocopy::FromBytes, zerocopy::IntoBytes, zerocopy::Immutable, zerocopy::KnownLayout, Clone,
)]
#[repr(C)]
pub struct Record {
    pub baro: f32,
    pub baro_temp: f32,
    pub vin: f32,
    pub vbat: f32,
    pub aux_current: f32,
    pub rtc_vbat: f32,
    pub cpu_temp: f32,
    pub soc: SocRecord,
}

/// The Orin's own telemetry, for the STM32 to log and act on. NaN until it arrives.
#[derive(
    zerocopy::FromBytes,
    zerocopy::IntoBytes,
    zerocopy::Immutable,
    zerocopy::KnownLayout,
    Clone,
    Copy,
)]
#[repr(C)]
pub struct SocRecord {
    pub temp: f32,      // C, hottest zone
    pub cpu_usage: f32, // percent, mean of the cores
    pub gpu_usage: f32, // percent
}

/// GPS data from UBX-NAV-PVT
#[derive(
    zerocopy::FromBytes, zerocopy::IntoBytes, zerocopy::Immutable, zerocopy::KnownLayout, Clone,
)]
#[repr(C)]
pub struct GpsRecord {
    pub unix_epoch_ms: i64,  // unix epoch milliseconds derived from UTC fields
    pub itow: u32,           // GPS time of week, ms
    pub lat: i32,            // 1e-7 degrees
    pub lon: i32,            // 1e-7 degrees
    pub alt_msl: i32,        // mm above mean sea level
    pub alt_wgs84: i32,      // mm above WGS84 ellipsoid
    pub vel_ned: [i32; 3],   // mm/s [north, east, down]
    pub ground_speed: u32,   // mm/s
    pub heading_motion: i32, // 1e-5 degrees
    pub h_acc: u32,          // mm horizontal accuracy
    pub v_acc: u32,          // mm vertical accuracy
    pub s_acc: u32,          // mm/s speed accuracy
    pub fix_type: u8,        // 0=none, 2=2D, 3=3D
    pub satellites: u8,
    pub valid_flags: u8,
    pub _pad: u8,
}

/// High-rate IMU data from the BMI270s. Body frame: forward, right, down.
#[derive(
    zerocopy::FromBytes, zerocopy::IntoBytes, zerocopy::Immutable, zerocopy::KnownLayout, Clone,
)]
#[repr(C)]
pub struct ImuRecord {
    pub accel: [f32; 3], // g, direction of gravity: [0, 0, 1] when level
    pub gyro: [f32; 3],  // dps
    pub mag: [f32; 3],   // uT (latest BMM350 value, repeated between mag updates)
}

/// External compass data from QMC5883L
#[derive(
    zerocopy::FromBytes, zerocopy::IntoBytes, zerocopy::Immutable, zerocopy::KnownLayout, Clone,
)]
#[repr(C)]
pub struct CompassRecord {
    pub mag: [i16; 3], // raw LSB [x, y, z]
    pub status: u8,
    pub _pad: u8,
}

/// Inertial Sense IMX-6 preintegrated IMU, in the same frame as [`ImuRecord`]
#[derive(
    zerocopy::FromBytes, zerocopy::IntoBytes, zerocopy::Immutable, zerocopy::KnownLayout, Clone,
)]
#[repr(C)]
pub struct Imx6ImuRecord {
    pub accel: [f32; 3], // g
    pub gyro: [f32; 3],  // dps
}

/// Inertial Sense IMX-6 attitude solution
#[derive(
    zerocopy::FromBytes, zerocopy::IntoBytes, zerocopy::Immutable, zerocopy::KnownLayout, Clone,
)]
#[repr(C)]
pub struct Imx6InsRecord {
    pub q_hat: [f32; 4], // body to NED, xyzw
    pub ins_status: u32, // eInsStatusFlags
    pub hdw_status: u32, // eHdwStatusFlags
}

/// Inertial Sense IMX-6 magnetometer and barometer
#[derive(
    zerocopy::FromBytes, zerocopy::IntoBytes, zerocopy::Immutable, zerocopy::KnownLayout, Clone,
)]
#[repr(C)]
pub struct Imx6EnvRecord {
    pub mag: [f32; 3],  // uT
    pub baro: f32,      // Pa
    pub baro_temp: f32, // C
}
