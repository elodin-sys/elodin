//! Inertial Sense IMX-6 on SPI2, speaking its binary protocol (ISB).
//!
//! The module is optional. It sends nothing unless asked, so the driver asks for its identity
//! until it answers, then for the data sets below. Requests are not stored in the module.
//! Its axes are the board's: forward, right, down.
//! It is polled: firmware 3.1.1.0 crashes when its data-ready output is enabled.
//!
//! Packets and structures are from inertial-sense-sdk, src/ISComm.h and src/data_sets.h.

use fugit::MicrosDuration;
use hal::gpio::Pin;
use hal::pac;
use hal::spi::{BaudRate, Spi, SpiConfig};
use heapless::Deque;

use crate::blackbox::{Imx6EnvRecord, Imx6ImuRecord, Imx6InsRecord};
use crate::monotonic::Instant;

const DEV_INFO: u8 = 1;
const PIMU: u8 = 3;
const INS_2: u8 = 5;
const MAGNETOMETER: u8 = 52;
const BAROMETER: u8 = 53;

/// Data sets to stream, and their periods: in 5 ms steps, or 20 ms for the last two.
const STREAMS: [(u8, u8); 4] = [(PIMU, 1), (INS_2, 1), (MAGNETOMETER, 5), (BAROMETER, 5)];

const HARDWARE_TYPE_IMX: u8 = 3;
const RUNNING_APPLICATION: u8 = 2;

// The module takes 3 s to boot. If it boots with CS low it misses the bit sync until CS next
// rises, so every request starts with a CS edge.
const RETRY_PERIOD: MicrosDuration<u64> = MicrosDuration::<u64>::millis(200);
const SILENCE_TIMEOUT: MicrosDuration<u64> = MicrosDuration::<u64>::millis(1000);

const STANDARD_GRAVITY: f32 = 9.80665;

pub enum Output {
    Imu(Imx6ImuRecord),
    Ins(Imx6InsRecord),
    Env(Imx6EnvRecord),
}

pub struct Imx6 {
    spi: Spi<pac::SPI2>,
    cs: Pin,
    pending: Deque<u8, 128>, // requests to send
    parser: Parser,
    streaming: bool,
    last_request: Instant,
    last_packet: Instant,
    env: Imx6EnvRecord,
    /// The module has answered since power-up.
    pub fitted: bool,
}

impl Imx6 {
    pub fn new(spi2: pac::SPI2, cs: Pin, now: Instant) -> Self {
        let config = SpiConfig {
            mode: embedded_hal::spi::MODE_3,
            ..Default::default()
        };
        // 100 MHz / 32. Checked clean to 4 MHz with one idle clock between bytes.
        let spi = Spi::new(spi2, config, BaudRate::Div32);
        spi.regs.cr1.modify(|_, w| w.spe().clear_bit());
        spi.regs
            .cfg2
            .modify(|_, w| w.midi().bits(1).afcntr().set_bit());
        spi.regs.cr1.modify(|_, w| w.spe().set_bit());
        Self {
            spi,
            cs,
            pending: Deque::new(),
            parser: Parser::new(),
            streaming: false,
            last_request: now,
            last_packet: now,
            env: Imx6EnvRecord {
                mag: [0.0; 3],
                baro: 0.0,
                baro_temp: 0.0,
            },
            fitted: false,
        }
    }

    pub fn is_streaming(&self) -> bool {
        self.streaming
    }

    pub fn errors(&self) -> u32 {
        self.parser.errors
    }

    /// Exchanges up to 16 bytes without waiting for the bus.
    pub fn update(&mut self, now: Instant) -> Option<Output> {
        let silent = now.checked_duration_since(self.last_packet) > Some(SILENCE_TIMEOUT);
        if self.streaming && silent {
            defmt::warn!("IMX-6 stopped answering");
            self.streaming = false;
        }
        if !self.streaming && now.checked_duration_since(self.last_request) > Some(RETRY_PERIOD) {
            self.last_request = now;
            self.restart(now);
            self.request(DEV_INFO, 0);
        }

        // Checked before reading, or bytes that arrive in between would pile up in the FIFO.
        let idle = self.spi.regs.sr.read().txc().bit_is_set();
        let output = self.receive(now);
        if idle {
            // Start the next 16 bytes. One register access moves four.
            for _ in 0..4 {
                let word = core::array::from_fn(|_| self.pending.pop_front().unwrap_or(0));
                let word = u32::from_le_bytes(word);
                self.spi.regs.txdr.write(|w| w.txdr().bits(word));
            }
            self.spi.regs.cr1.modify(|_, w| w.cstart().set_bit());
        }
        output
    }

    fn receive(&mut self, now: Instant) -> Option<Output> {
        let mut output = None;
        while self.spi.regs.sr.read().rxwne().bit_is_set() {
            let word = self.spi.regs.rxdr.read().rxdr().bits();
            for byte in word.to_le_bytes() {
                if self.parser.push(byte) {
                    self.last_packet = now;
                    output = self.handle_packet().or(output);
                }
            }
        }
        output
    }

    /// Resets the bit sync on both sides.
    fn restart(&mut self, now: Instant) {
        while self.spi.regs.sr.read().txc().bit_is_clear() {}
        self.receive(now);
        self.cs.set_high();
        self.pending.clear();
        self.parser.reset();
        cortex_m::asm::delay(4000); // 10 us
        self.cs.set_low();
        cortex_m::asm::delay(4000);
    }

    /// Asks for a data set, once if the period is zero.
    fn request(&mut self, id: u8, period: u8) {
        const GET_DATA: u8 = 3;
        // Header, then p_data_get_t: id, size, offset and period, 16 bits each
        let packet = [0xEF, 0x49, GET_DATA, 0, 8, 0, id, 0, 0, 0, 0, 0, period, 0];
        let checksum = fletcher16(&packet);
        for byte in packet.into_iter().chain(checksum) {
            let _ = self.pending.push_back(byte);
        }
    }

    fn handle_packet(&mut self) -> Option<Output> {
        let (id, data) = self.parser.packet();
        match (id, data.len()) {
            (DEV_INFO, 84) => {
                self.fitted = true;
                let ready = data[2] == HARDWARE_TYPE_IMX && data[3] == RUNNING_APPLICATION;
                if ready && !self.streaming {
                    let serial = u32_at(data, 4);
                    defmt::info!("IMX-6 serial number {}, firmware {}", serial, data[12..16]);
                    self.streaming = true;
                    for (id, period) in STREAMS {
                        self.request(id, period);
                    }
                }
                None
            }
            // pimu_t: time, dt, status, theta (rad), vel (m/s)
            (PIMU, 40) => {
                let dt = f32_at(data, 8);
                if !(dt > 0.0 && dt < 0.1) {
                    return None;
                }
                let gyro = vec3_at(data, 16).map(|angle| (angle / dt).to_degrees());
                let accel = vec3_at(data, 28).map(|velocity| velocity / dt / STANDARD_GRAVITY);
                Some(Output::Imu(Imx6ImuRecord {
                    accel: accel.map(|axis| -axis), // the direction of gravity, like ImuRecord
                    gyro,
                }))
            }
            // ins_2_t: week, time of week, insStatus, hdwStatus, qn2b (wxyz), ...
            (INS_2, 72) => {
                let [w, x, y, z] = [20, 24, 28, 32].map(|offset| f32_at(data, offset));
                Some(Output::Ins(Imx6InsRecord {
                    q_hat: [x, y, z, w],
                    ins_status: u32_at(data, 12),
                    hdw_status: u32_at(data, 16),
                }))
            }
            // magnetometer_t: time, mag (uT)
            (MAGNETOMETER, 20) => {
                self.env.mag = vec3_at(data, 8);
                Some(Output::Env(self.env.clone()))
            }
            // barometer_t: time, pressure (kPa), altitude, temperature, humidity
            (BAROMETER, 24) => {
                self.env.baro = f32_at(data, 8) * 1000.0;
                self.env.baro_temp = f32_at(data, 16);
                None
            }
            _ => None,
        }
    }
}

fn u32_at(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

fn f32_at(data: &[u8], offset: usize) -> f32 {
    f32::from_bits(u32_at(data, offset))
}

fn vec3_at(data: &[u8], offset: usize) -> [f32; 3] {
    [0, 4, 8].map(|i| f32_at(data, offset + i))
}

fn fletcher16(data: &[u8]) -> [u8; 2] {
    let (mut a, mut b) = (0u8, 0u8);
    for &byte in data {
        a = a.wrapping_add(byte);
        b = b.wrapping_add(a);
    }
    [a, b]
}

/// Finds packets in the byte stream: 0xEF 0x49, flags and type, id, payload size (16 bits),
/// payload, Fletcher-16.
pub struct Parser {
    buf: [u8; 160],
    len: usize,
    skip: usize,
    pub errors: u32,
}

impl Parser {
    const HEADER: usize = 6;
    const MAX_PAYLOAD: usize = 2048;
    const DATA: u8 = 4;

    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self {
            buf: [0; 160],
            len: 0,
            skip: 0,
            errors: 0,
        }
    }

    fn reset(&mut self) {
        self.len = 0;
        self.skip = 0;
    }

    fn payload_len(&self) -> usize {
        u16::from_le_bytes([self.buf[4], self.buf[5]]) as usize
    }

    /// Takes a byte. True when it completes a data packet.
    pub fn push(&mut self, byte: u8) -> bool {
        if self.skip > 0 {
            self.skip -= 1;
            return false;
        }
        if self.len == 1 && byte != 0x49 {
            self.len = 0;
        }
        if self.len == 0 && byte != 0xEF {
            return false;
        }
        self.buf[self.len] = byte;
        self.len += 1;
        if self.len < Self::HEADER {
            return false;
        }

        let payload = self.payload_len();
        if payload > Self::MAX_PAYLOAD {
            self.errors += 1;
            self.len = 0;
            return false;
        }
        let total = Self::HEADER + payload + 2;
        if total > self.buf.len() {
            // Not one of ours
            self.skip = total - Self::HEADER;
            self.len = 0;
            return false;
        }
        if self.len < total {
            return false;
        }
        self.len = 0;
        if fletcher16(&self.buf[..total - 2]) != self.buf[total - 2..total] {
            self.errors += 1;
            return false;
        }
        self.buf[2] & 0x0F == Self::DATA
    }

    /// Id and payload of the packet that `push` just completed.
    pub fn packet(&self) -> (u8, &[u8]) {
        let end = Self::HEADER + self.payload_len();
        (self.buf[3], &self.buf[Self::HEADER..end])
    }
}
