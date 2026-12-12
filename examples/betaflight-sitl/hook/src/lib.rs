//! Native `el.NativeStepHook` (ABI v1) for 8 kHz lockstep Betaflight SITL.
//!
//! Runs completely outside the Python GIL on Elodin's prepared component columns:
//! reads `accel`, `gyro`, `world_pos`, `world_vel`, and the 1-tick-latched `rc_command`
//! directly from world memory, exchanges FDM/RC/Servo UDP datagrams with Betaflight SITL
//! (zero heap allocations in the hot loop, pre-bound UDP sockets), and writes normalized
//! `[BR, FR, BL, FL]` motor commands back into `motor_command` before the DB commit.
//!
//! When the run records a deterministic witness (`el.DeterminismTrace`), the hook also
//! populates the witness channels `betaflight.fdm`, `betaflight.rc`, `betaflight.motors`,
//! and external channel `betaflight.servo_reply`. During `elodin determinism replay-hook`
//! or `world.replay_pre_commit`, `betaflight.servo_reply` is read-only (`writable == 0`),
//! so the hook replays the recorded replies offline without opening sockets or launching
//! Betaflight.

use std::cell::UnsafeCell;
use std::ffi::{CStr, c_char, c_void};
use std::fs;
use std::io::{self, ErrorKind};
use std::net::{Ipv4Addr, SocketAddrV4, UdpSocket};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

static LAST_STEP_TICK: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST_STEP_LOCKSTEP_OK: AtomicBool = AtomicBool::new(false);
static LAST_STEP_LOCKSTEP_STEPS: AtomicU64 = AtomicU64::new(0);
static LAST_STEP_TIMEOUTS: AtomicU64 = AtomicU64::new(0);

fn reset_last_step_status() {
    LAST_STEP_LOCKSTEP_OK.store(false, Ordering::Relaxed);
    LAST_STEP_LOCKSTEP_STEPS.store(0, Ordering::Relaxed);
    LAST_STEP_TIMEOUTS.store(0, Ordering::Relaxed);
    LAST_STEP_TICK.store(u64::MAX, Ordering::Release);
}

fn publish_row0_status(tick: u64, lockstep_ok: bool, lockstep_steps: u64, timeouts: u64) {
    LAST_STEP_LOCKSTEP_OK.store(lockstep_ok, Ordering::Relaxed);
    LAST_STEP_LOCKSTEP_STEPS.store(lockstep_steps, Ordering::Relaxed);
    LAST_STEP_TIMEOUTS.store(timeouts, Ordering::Relaxed);
    LAST_STEP_TICK.store(tick, Ordering::Release);
}

/// `ElodinColumn` layout of `el.NativeStepHook`, ABI version 1.
#[repr(C)]
pub struct ElodinColumn {
    pub name: *const c_char,
    pub data: *mut u8,
    pub row_bytes: u64,
    pub writable: u32,
}

/// `ElodinStep` layout of `el.NativeStepHook`, ABI version 1.
#[repr(C)]
pub struct ElodinStep {
    pub abi_version: u32,
    pub tick: u64,
    pub timestamp: i64,
    pub rows: u64,
    pub row_start: u64,
    pub row_end: u64,
    pub columns: *const ElodinColumn,
    pub column_count: u64,
    pub state: *mut c_void,
    pub error: *mut c_char,
    pub error_capacity: u64,
}

const ABI_VERSION: u32 = 1;

const ACCEL_BYTES: usize = 3 * 8;
const GYRO_BYTES: usize = 3 * 8;
const WORLD_POS_BYTES: usize = 7 * 8;
const WORLD_VEL_BYTES: usize = 6 * 8;
const RC_CMD_BYTES: usize = 6 * 2;
const MOTOR_CMD_BYTES: usize = 4 * 8;

/// Wire packet sizes matching `comms.py` and Betaflight `sitl.c`.
pub const FDM_SIZE: usize = 18 * 8; // 144 bytes (<18d)
pub const RC_SIZE: usize = 8 + 16 * 2; // 40 bytes (<d16H)
pub const SERVO_SIZE: usize = 4 * 4; // 16 bytes (<4f)

const GRAVITY_DEFAULT: f64 = 9.80665;
const SEA_LEVEL_PA: f64 = 101_325.0;
const RC_CENTER: u16 = 1500;
const RC_MIN: u16 = 1000;
const RC_ARMED: u16 = 1800;
const RC_ANGLE: u16 = 1800;

const FIELDS: [(&str, usize); 6] = [
    ("accel", ACCEL_BYTES),
    ("gyro", GYRO_BYTES),
    ("world_pos", WORLD_POS_BYTES),
    ("world_vel", WORLD_VEL_BYTES),
    ("rc_command", RC_CMD_BYTES),
    ("motor_command", MOTOR_CMD_BYTES),
];

/// Configuration parsed once during `_init`.
struct Config {
    host: Ipv4Addr,
    state_port: u16,
    rc_port: u16,
    pwm_port: u16,
    port_stride: u16,
    dt_s: f64,
    warmup_packets: u64,
    boot_wait_ms: u64,
    timeout_ms: u64,
    fail_fast: bool,
    scripted_native: bool,
    initial_angle_mode: bool,
    boot_grace_s: f64,
    arm_duration_s: f64,
    throttle_duration_s: f64,
    flight_throttle: f64,
    stats_json: Option<PathBuf>,
}

impl Config {
    fn from_env() -> Result<Self, String> {
        let host_str = std::env::var("ELODIN_BF_HOST").unwrap_or_else(|_| "127.0.0.1".into());
        let host: Ipv4Addr = host_str
            .parse()
            .map_err(|_| format!("ELODIN_BF_HOST is not a valid IPv4 address: {host_str:?}"))?;
        let dt_s: f64 = env_or("ELODIN_BF_DT_S", 1.0f64 / 8000.0)?;
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(format!(
                "ELODIN_BF_DT_S must be positive and finite: {dt_s}"
            ));
        }
        let warmup_s: f64 = env_or("ELODIN_BF_WARMUP_S", 0.5)?;
        let warmup_packets = (warmup_s / dt_s) as u64;
        let stats_json = std::env::var("ELODIN_BF_STATS_JSON")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        Ok(Self {
            host,
            state_port: env_or("ELODIN_BF_STATE_PORT", 9003u16)?,
            rc_port: env_or("ELODIN_BF_RC_PORT", 9004u16)?,
            pwm_port: env_or("ELODIN_BF_PWM_PORT", 9002u16)?,
            port_stride: env_or("ELODIN_BF_PORT_STRIDE", 10u16)?,
            dt_s,
            warmup_packets,
            boot_wait_ms: env_or("ELODIN_BF_BOOT_WAIT_MS", 2000u64)?,
            timeout_ms: env_or("ELODIN_BF_TIMEOUT_MS", 100u64)?,
            fail_fast: env_or("ELODIN_BF_FAIL_FAST", 1u8)? != 0,
            scripted_native: env_or("ELODIN_BF_SCRIPTED_NATIVE", 0u8)? != 0,
            initial_angle_mode: env_or("ELODIN_BF_INITIAL_ANGLE", 0u8)? != 0,
            boot_grace_s: env_or("ELODIN_BF_BOOT_GRACE_S", 5.0f64)?,
            arm_duration_s: env_or("ELODIN_BF_ARM_DURATION_S", 2.0f64)?,
            throttle_duration_s: env_or("ELODIN_BF_THROTTLE_DURATION_S", 10.0f64)?,
            flight_throttle: env_or("ELODIN_BF_FLIGHT_THROTTLE", 0.4f64)?,
            stats_json,
        })
    }
}

/// Unconnected UDP sockets for a single drone row, matching `comms.BetaflightSyncBridge`.
struct DroneLink {
    state_sock: UdpSocket,
    rc_sock: UdpSocket,
    pwm_sock: UdpSocket,
    state_addr: SocketAddrV4,
    rc_addr: SocketAddrV4,
    timeout: Duration,
}

impl DroneLink {
    fn open(cfg: &Config, row: usize) -> Result<Self, String> {
        let offset = (row as u16).saturating_mul(cfg.port_stride);
        let state_addr = SocketAddrV4::new(cfg.host, cfg.state_port + offset);
        let rc_addr = SocketAddrV4::new(cfg.host, cfg.rc_port + offset);
        let pwm_port = cfg.pwm_port + offset;

        // Bind on UNSPECIFIED so non-loopback ELODIN_BF_HOST targets are reachable,
        // and leave send sockets unconnected so ICMP port-unreachable errors while
        // Betaflight is booting or restarting match Python's sendto() timeout path.
        let state_sock = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))
            .map_err(|e| format!("bind state socket for row {row}: {e}"))?;
        let rc_sock = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))
            .map_err(|e| format!("bind rc socket for row {row}: {e}"))?;

        let pwm_sock = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, pwm_port))
            .map_err(|e| format!("bind pwm socket :{pwm_port}: {e}"))?;
        let timeout = Duration::from_millis(cfg.timeout_ms.max(1));
        pwm_sock
            .set_read_timeout(Some(timeout))
            .map_err(|e| format!("set pwm timeout: {e}"))?;

        // Drain any stale packets left over from an earlier run.
        pwm_sock
            .set_nonblocking(true)
            .map_err(|e| format!("set pwm nonblocking: {e}"))?;
        let mut scratch = [0u8; 256];
        loop {
            match pwm_sock.recv(&mut scratch) {
                Ok(_) => continue,
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        pwm_sock
            .set_nonblocking(false)
            .map_err(|e| format!("restore pwm blocking: {e}"))?;
        pwm_sock
            .set_read_timeout(Some(timeout))
            .map_err(|e| format!("restore pwm timeout: {e}"))?;

        Ok(Self {
            state_sock,
            rc_sock,
            pwm_sock,
            state_addr,
            rc_addr,
            timeout,
        })
    }

    #[inline(always)]
    fn send_retry(sock: &UdpSocket, buf: &[u8], addr: SocketAddrV4) -> io::Result<usize> {
        let mut retried_refused = false;
        loop {
            match sock.send_to(buf, addr) {
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == ErrorKind::ConnectionRefused && !retried_refused => {
                    // Consume any stale queued ICMP error once so the current datagram is sent.
                    retried_refused = true;
                    continue;
                }
                res => return res,
            }
        }
    }

    #[inline(always)]
    fn recv_retry(&self, buf: &mut [u8]) -> io::Result<usize> {
        let mut started: Option<Instant> = None;
        loop {
            match self.pwm_sock.recv(buf) {
                Err(err) if err.kind() == ErrorKind::Interrupted => {
                    let t0 = *started.get_or_insert_with(Instant::now);
                    let elapsed = t0.elapsed();
                    if elapsed >= self.timeout {
                        let _ = self.pwm_sock.set_read_timeout(Some(self.timeout));
                        return Err(io::Error::new(
                            ErrorKind::TimedOut,
                            "udp recv interrupted past timeout",
                        ));
                    }
                    let remaining = (self.timeout - elapsed).max(Duration::from_micros(1));
                    let _ = self.pwm_sock.set_read_timeout(Some(remaining));
                }
                res => {
                    if started.is_some() {
                        let _ = self.pwm_sock.set_read_timeout(Some(self.timeout));
                    }
                    return res;
                }
            }
        }
    }

    #[inline(always)]
    fn exchange(
        &self,
        fdm: &[u8; FDM_SIZE],
        rc: &[u8; RC_SIZE],
        servo_out: &mut [u8; SERVO_SIZE],
    ) -> io::Result<usize> {
        Self::send_retry(&self.state_sock, fdm, self.state_addr)?;
        Self::send_retry(&self.rc_sock, rc, self.rc_addr)?;
        self.recv_retry(servo_out)
    }
}

/// Per-row mutable telemetry and link state.
///
/// Elodin's `NativeStepHook` ABI guarantees each concurrent worker owns a disjoint
/// half-open row slice `[row_start, row_end)`, so per-row `UnsafeCell` access is
/// race-free and lock-free in the 8 kHz hot path.
struct RowState {
    link: Option<DroneLink>,
    lockstep_steps: u64,
    warmup_responses: u64,
    timeouts: u64,
    max_motor: f64,
    max_altitude: f64,
    final_z: f64,
    final_vz: f64,
    last_motors: [f64; 4],
    last_tick: u64,
    first_tick_at: Option<Instant>,
    last_tick_at: Option<Instant>,
    rtt_sum_ns: u128,
    rtt_max_ns: u64,
    rtt_count: u64,
}

struct SyncCell(UnsafeCell<RowState>);
// Safety: Elodin dispatches disjoint row ranges `[row_start, row_end)` to workers.
unsafe impl Sync for SyncCell {}

struct Hook {
    cfg: Config,
    cols: [usize; FIELDS.len()],
    fdm_ch: Option<usize>,
    rc_ch: Option<usize>,
    motors_ch: Option<usize>,
    reply_ch: Option<usize>,
    rows: Vec<SyncCell>,
}

/// Pack 18 little-endian `f64`s into the exact 144-byte FDM datagram `comms.py` produces.
#[inline(always)]
pub fn pack_fdm(
    timestamp_s: f64,
    accel_flu: [f64; 3],
    gyro_flu: [f64; 3],
    world_pos: [f64; 7],
    world_vel: [f64; 6],
    out: &mut [u8; FDM_SIZE],
) {
    // Elodin FLU -> Betaflight FRD (Gazebo bridge convention): [x, -y, -z]
    let gyro_frd = [gyro_flu[0], -gyro_flu[1], -gyro_flu[2]];
    let accel_frd = [accel_flu[0], -accel_flu[1], -accel_flu[2]];
    // Elodin scalar-last [qx, qy, qz, qw] -> Gazebo scalar-first conjugated by Rx(pi): [qw, qx, -qy, -qz]
    let quat_fdm = [world_pos[3], world_pos[0], -world_pos[1], -world_pos[2]];
    let vel_enu = [world_vel[3], world_vel[4], world_vel[5]];
    let pos_enu = [world_pos[4], world_pos[5], world_pos[6]];
    let pressure = SEA_LEVEL_PA - 12.0 * pos_enu[2];

    let vals: [f64; 18] = [
        timestamp_s,
        gyro_frd[0],
        gyro_frd[1],
        gyro_frd[2],
        accel_frd[0],
        accel_frd[1],
        accel_frd[2],
        quat_fdm[0],
        quat_fdm[1],
        quat_fdm[2],
        quat_fdm[3],
        vel_enu[0],
        vel_enu[1],
        vel_enu[2],
        pos_enu[0],
        pos_enu[1],
        pos_enu[2],
        pressure,
    ];
    for (i, v) in vals.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
    }
}

/// Pack `<d16H` RC datagram matching `RCPacket.pack()` in `comms.py`.
#[inline(always)]
pub fn pack_rc(timestamp_s: f64, rc6: [u16; 6], out: &mut [u8; RC_SIZE]) {
    out[0..8].copy_from_slice(&timestamp_s.to_le_bytes());
    for (i, ch) in rc6.iter().enumerate() {
        out[8 + i * 2..10 + i * 2].copy_from_slice(&ch.to_le_bytes());
    }
    let center = RC_CENTER.to_le_bytes();
    for i in 6..16 {
        out[8 + i * 2..10 + i * 2].copy_from_slice(&center);
    }
}

/// Unpack `<4f` normalized motor reply matching `ServoPacket.from_bytes()` in `comms.py`.
#[inline(always)]
pub fn unpack_servo(buf: &[u8; SERVO_SIZE]) -> [f64; 4] {
    [
        f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as f64,
        f32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]) as f64,
        f32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as f64,
        f32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]) as f64,
    ]
}

/// Pure deterministic equivalent of `controls.ScriptedGuidance.update` + `semantic_to_rc`.
#[inline(always)]
fn scripted_rc_for_time(cfg: &Config, sim_time_s: f64) -> [u16; 6] {
    let mode_pwm = if cfg.initial_angle_mode {
        RC_ANGLE
    } else {
        RC_MIN
    };
    if sim_time_s < cfg.boot_grace_s {
        [RC_CENTER, RC_CENTER, RC_MIN, RC_CENTER, RC_MIN, mode_pwm]
    } else if sim_time_s < cfg.boot_grace_s + cfg.arm_duration_s {
        [RC_CENTER, RC_CENTER, RC_MIN, RC_CENTER, RC_ARMED, mode_pwm]
    } else if sim_time_s < cfg.boot_grace_s + cfg.arm_duration_s + cfg.throttle_duration_s {
        let thr_f = cfg.flight_throttle.clamp(0.0, 1.0);
        let thr = (RC_MIN as f64 + thr_f * (2000.0 - RC_MIN as f64)).round() as u16;
        [
            RC_CENTER,
            RC_CENTER,
            thr.clamp(RC_MIN, 2000),
            RC_CENTER,
            RC_ARMED,
            mode_pwm,
        ]
    } else {
        [RC_CENTER, RC_CENTER, RC_MIN, RC_CENTER, RC_MIN, mode_pwm]
    }
}

#[inline(always)]
fn read_f64_array<const N: usize>(bytes: &[u8]) -> [f64; N] {
    let mut out = [0.0f64; N];
    for (i, dst) in out.iter_mut().enumerate() {
        let off = i * 8;
        *dst = f64::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]);
    }
    out
}

#[inline(always)]
fn read_u16_array<const N: usize>(bytes: &[u8]) -> [u16; N] {
    let mut out = [0u16; N];
    for (i, dst) in out.iter_mut().enumerate() {
        let off = i * 2;
        *dst = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
    }
    out
}

#[inline(always)]
fn write_f64_array<const N: usize>(vals: [f64; N], dst: &mut [u8]) {
    for (i, v) in vals.iter().enumerate() {
        dst[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
    }
}

#[inline(always)]
fn write_u16_array<const N: usize>(vals: [u16; N], dst: &mut [u8]) {
    for (i, v) in vals.iter().enumerate() {
        dst[i * 2..(i + 1) * 2].copy_from_slice(&v.to_le_bytes());
    }
}

fn find_column(
    columns: &[ElodinColumn],
    name: &str,
    row_bytes: usize,
) -> Result<Option<usize>, String> {
    let idx = columns
        .iter()
        .position(|c| unsafe { CStr::from_ptr(c.name) }.to_bytes() == name.as_bytes());
    if let Some(i) = idx
        && columns[i].row_bytes as usize != row_bytes
    {
        return Err(format!(
            "{name:?} rows must be {row_bytes} bytes, got {}",
            columns[i].row_bytes
        ));
    }
    Ok(idx)
}

impl Hook {
    fn new(step: &ElodinStep) -> Result<Self, String> {
        if step.abi_version != ABI_VERSION {
            return Err(format!(
                "unsupported ElodinStep ABI version {} (expected {ABI_VERSION})",
                step.abi_version
            ));
        }
        let cfg = Config::from_env()?;
        let columns =
            unsafe { std::slice::from_raw_parts(step.columns, step.column_count as usize) };
        let mut cols = [0usize; FIELDS.len()];
        for (dst, (name, row_bytes)) in cols.iter_mut().zip(FIELDS) {
            *dst = find_column(columns, name, row_bytes)?
                .ok_or_else(|| format!("batch is missing required field {name:?}"))?;
        }
        if columns[cols[5]].writable == 0 {
            return Err("\"motor_command\" must be a writable field".into());
        }
        if cfg.scripted_native && columns[cols[4]].writable == 0 {
            return Err("\"rc_command\" must be writable when ELODIN_BF_SCRIPTED_NATIVE=1".into());
        }

        let fdm_ch = find_column(columns, "betaflight.fdm", FDM_SIZE)?;
        let rc_ch = find_column(columns, "betaflight.rc", RC_SIZE)?;
        let motors_ch = find_column(columns, "betaflight.motors", MOTOR_CMD_BYTES)?;
        let reply_ch = find_column(columns, "betaflight.servo_reply", SERVO_SIZE)?;
        let replaying = reply_ch.is_some_and(|idx| columns[idx].writable == 0);

        let n_rows = step.rows as usize;
        let mut rows = Vec::with_capacity(n_rows);

        if !replaying {
            // Open sockets first so we are listening before Betaflight finishes booting.
            let mut links = Vec::with_capacity(n_rows);
            for row in 0..n_rows {
                links.push(DroneLink::open(&cfg, row)?);
            }
            if cfg.boot_wait_ms > 0 {
                std::thread::sleep(Duration::from_millis(cfg.boot_wait_ms));
            }
            // Warmup phase matching main.py: prime Betaflight gyro/RC processing.
            let mode_pwm = if cfg.initial_angle_mode {
                RC_ANGLE
            } else {
                RC_MIN
            };
            let init_rc = [RC_CENTER, RC_CENTER, RC_MIN, RC_CENTER, RC_MIN, mode_pwm];
            let idle_accel = [0.0, 0.0, GRAVITY_DEFAULT];
            let idle_gyro = [0.0, 0.0, 0.0];
            let idle_pos = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
            let idle_vel = [0.0; 6];
            let mut fdm_buf = [0u8; FDM_SIZE];
            let mut rc_buf = [0u8; RC_SIZE];
            let mut servo_buf = [0u8; SERVO_SIZE];

            for (row_idx, link) in links.into_iter().enumerate() {
                let mut warmup_ok = 0u64;
                let mut consecutive_timeouts = 0u64;
                for i in 0..cfg.warmup_packets {
                    let ts = (i as f64) * cfg.dt_s;
                    pack_fdm(ts, idle_accel, idle_gyro, idle_pos, idle_vel, &mut fdm_buf);
                    pack_rc(ts, init_rc, &mut rc_buf);
                    if let Ok(n) = link.exchange(&fdm_buf, &rc_buf, &mut servo_buf)
                        && n >= SERVO_SIZE
                    {
                        warmup_ok += 1;
                        consecutive_timeouts = 0;
                    } else {
                        consecutive_timeouts += 1;
                        if cfg.fail_fast && consecutive_timeouts >= 25 {
                            return Err(format!(
                                "Betaflight SITL did not respond during warmup on row {row_idx} after {consecutive_timeouts} timeouts"
                            ));
                        }
                    }
                }
                rows.push(SyncCell(UnsafeCell::new(RowState {
                    link: Some(link),
                    lockstep_steps: 0,
                    warmup_responses: warmup_ok,
                    timeouts: 0,
                    max_motor: 0.0,
                    max_altitude: f64::NEG_INFINITY,
                    final_z: 0.0,
                    final_vz: 0.0,
                    last_motors: [0.0; 4],
                    last_tick: 0,
                    first_tick_at: None,
                    last_tick_at: None,
                    rtt_sum_ns: 0,
                    rtt_max_ns: 0,
                    rtt_count: 0,
                })));
            }
        } else {
            for _ in 0..n_rows {
                rows.push(SyncCell(UnsafeCell::new(RowState {
                    link: None,
                    lockstep_steps: 0,
                    warmup_responses: 0,
                    timeouts: 0,
                    max_motor: 0.0,
                    max_altitude: f64::NEG_INFINITY,
                    final_z: 0.0,
                    final_vz: 0.0,
                    last_motors: [0.0; 4],
                    last_tick: 0,
                    first_tick_at: None,
                    last_tick_at: None,
                    rtt_sum_ns: 0,
                    rtt_max_ns: 0,
                    rtt_count: 0,
                })));
            }
        }

        Ok(Self {
            cfg,
            cols,
            fdm_ch,
            rc_ch,
            motors_ch,
            reply_ch,
            rows,
        })
    }

    #[inline(always)]
    fn step(&self, step: &ElodinStep) -> Result<(), String> {
        let columns =
            unsafe { std::slice::from_raw_parts(step.columns, step.column_count as usize) };
        let col_slice = |col_idx: usize, row: usize| -> &mut [u8] {
            let c = &columns[col_idx];
            let sz = c.row_bytes as usize;
            unsafe { std::slice::from_raw_parts_mut(c.data.add(row * sz), sz) }
        };

        let start = step.row_start as usize;
        let end = step.row_end as usize;
        let sim_time_s = (step.tick as f64) * self.cfg.dt_s;
        let packet_time_s = ((self.cfg.warmup_packets + step.tick) as f64) * self.cfg.dt_s;

        let mut fdm_buf = [0u8; FDM_SIZE];
        let mut rc_buf = [0u8; RC_SIZE];
        let mut servo_buf = [0u8; SERVO_SIZE];

        for row in start..end {
            // Safety: disjoint row range `[row_start, row_end)` owned by this worker call.
            let rstate = unsafe { &mut *self.rows[row].0.get() };

            let accel = read_f64_array::<3>(col_slice(self.cols[0], row));
            let gyro = read_f64_array::<3>(col_slice(self.cols[1], row));
            let world_pos = read_f64_array::<7>(col_slice(self.cols[2], row));
            let world_vel = read_f64_array::<6>(col_slice(self.cols[3], row));
            let rc_sent = read_u16_array::<6>(col_slice(self.cols[4], row));

            let z = world_pos[6];
            let vz = world_vel[5];
            let now = Instant::now();
            if rstate.first_tick_at.is_none() {
                rstate.first_tick_at = Some(now);
            }
            rstate.last_tick_at = Some(now);
            if z > rstate.max_altitude {
                rstate.max_altitude = z;
            }
            rstate.final_z = z;
            rstate.final_vz = vz;
            rstate.last_tick = step.tick;

            pack_fdm(
                packet_time_s,
                accel,
                gyro,
                world_pos,
                world_vel,
                &mut fdm_buf,
            );
            pack_rc(packet_time_s, rc_sent, &mut rc_buf);

            if let Some(ch) = self.fdm_ch {
                col_slice(ch, row).copy_from_slice(&fdm_buf);
            }
            if let Some(ch) = self.rc_ch {
                col_slice(ch, row).copy_from_slice(&rc_buf);
            }

            let (motors, got_reply): ([f64; 4], bool) = match (&rstate.link, self.reply_ch) {
                (Some(link), reply_ch) => {
                    let t0 = Instant::now();
                    match link.exchange(&fdm_buf, &rc_buf, &mut servo_buf) {
                        Ok(n) if n >= SERVO_SIZE => {
                            let rtt_ns = t0.elapsed().as_nanos();
                            rstate.rtt_sum_ns += rtt_ns;
                            let rtt_u64 = rtt_ns.min(u64::MAX as u128) as u64;
                            if rtt_u64 > rstate.rtt_max_ns {
                                rstate.rtt_max_ns = rtt_u64;
                            }
                            rstate.rtt_count += 1;
                            if let Some(ch) = reply_ch {
                                col_slice(ch, row).copy_from_slice(&servo_buf);
                            }
                            let decoded = unpack_servo(&servo_buf);
                            rstate.last_motors = decoded;
                            rstate.lockstep_steps += 1;
                            (decoded, true)
                        }
                        Ok(n) => {
                            if row == 0 {
                                publish_row0_status(
                                    step.tick,
                                    false,
                                    rstate.lockstep_steps,
                                    rstate.timeouts,
                                );
                            }
                            return Err(format!(
                                "short Betaflight servo packet on row {row} tick {}: {n} < {SERVO_SIZE}",
                                step.tick
                            ));
                        }
                        Err(err)
                            if matches!(
                                err.kind(),
                                ErrorKind::WouldBlock
                                    | ErrorKind::TimedOut
                                    | ErrorKind::ConnectionRefused
                            ) =>
                        {
                            rstate.timeouts += 1;
                            if self.cfg.fail_fast
                                && (rstate.lockstep_steps > 0 || rstate.warmup_responses > 0)
                            {
                                if row == 0 {
                                    publish_row0_status(
                                        step.tick,
                                        false,
                                        rstate.lockstep_steps,
                                        rstate.timeouts,
                                    );
                                }
                                return Err(format!(
                                    "Betaflight SITL timeout on row {row} at tick {} ({} ms)",
                                    step.tick, self.cfg.timeout_ms
                                ));
                            }
                            (rstate.last_motors, false)
                        }
                        Err(err) => {
                            if row == 0 {
                                publish_row0_status(
                                    step.tick,
                                    false,
                                    rstate.lockstep_steps,
                                    rstate.timeouts,
                                );
                            }
                            return Err(format!(
                                "Betaflight UDP exchange failed on row {row} tick {}: {err}",
                                step.tick
                            ));
                        }
                    }
                }
                (None, Some(reply_ch)) => {
                    servo_buf.copy_from_slice(col_slice(reply_ch, row));
                    let decoded = unpack_servo(&servo_buf);
                    rstate.last_motors = decoded;
                    rstate.lockstep_steps += 1;
                    (decoded, true)
                }
                (None, None) => {
                    return Err(
                        "replay mode requires betaflight.servo_reply external channel".into(),
                    );
                }
            };

            if row == 0 {
                publish_row0_status(step.tick, got_reply, rstate.lockstep_steps, rstate.timeouts);
            }

            for m in motors {
                if m > rstate.max_motor {
                    rstate.max_motor = m;
                }
            }

            write_f64_array(motors, col_slice(self.cols[5], row));
            if let Some(ch) = self.motors_ch {
                write_f64_array(motors, col_slice(ch, row));
            }

            // In pure-native scripted mode, retain next tick's RC command in place
            // AFTER exchanging tick N-1's command (exact 1-tick latch semantics).
            if self.cfg.scripted_native {
                let next_rc = scripted_rc_for_time(&self.cfg, sim_time_s);
                write_u16_array(next_rc, col_slice(self.cols[4], row));
            }
        }
        Ok(())
    }

    fn write_stats(&self) {
        let Some(path) = &self.cfg.stats_json else {
            return;
        };
        let mut entries = Vec::with_capacity(self.rows.len());
        for (idx, cell) in self.rows.iter().enumerate() {
            let s = unsafe { &*cell.0.get() };
            let rtt_mean_us = if s.rtt_count > 0 {
                (s.rtt_sum_ns as f64) / (s.rtt_count as f64) / 1000.0
            } else {
                0.0
            };
            let max_alt = if s.max_altitude.is_finite() {
                s.max_altitude
            } else {
                0.0
            };
            let sim_wall_s = match (s.first_tick_at, s.last_tick_at) {
                (Some(t0), Some(t1)) => t1.saturating_duration_since(t0).as_secs_f64(),
                _ => 0.0,
            };
            entries.push(format!(
                "{{\"row\":{idx},\"last_tick\":{},\"warmup_responses\":{},\"lockstep_steps\":{},\"timeouts\":{},\"max_motor\":{:.6},\"max_altitude\":{:.6},\"final_z\":{:.6},\"final_vz\":{:.6},\"sim_wall_s\":{:.6},\"udp_rtt_mean_us\":{:.3},\"udp_rtt_max_us\":{:.3}}}",
                s.last_tick,
                s.warmup_responses,
                s.lockstep_steps,
                s.timeouts,
                s.max_motor,
                max_alt,
                s.final_z,
                s.final_vz,
                sim_wall_s,
                rtt_mean_us,
                (s.rtt_max_ns as f64) / 1000.0,
            ));
        }
        let body = format!("{{\"rows\":[{}]}}\n", entries.join(","));
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(path, body);
    }
}

fn env_or<T: std::str::FromStr>(name: &str, default: T) -> Result<T, String> {
    match std::env::var(name) {
        Ok(v) if !v.is_empty() => v.parse().map_err(|_| format!("{name} is not valid: {v:?}")),
        _ => Ok(default),
    }
}

fn fail(step: &ElodinStep, msg: &str) -> i32 {
    if !step.error.is_null() && step.error_capacity > 0 {
        let len = msg.len().min(step.error_capacity as usize - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(msg.as_ptr(), step.error.cast(), len);
            *step.error.add(len) = 0;
        }
    }
    1
}

/// # Safety
/// Called once by `el.NativeStepHook` with a valid step and state pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn betaflight_step_init(
    step: *const ElodinStep,
    state: *mut *mut c_void,
) -> i32 {
    reset_last_step_status();
    let step = unsafe { &*step };
    match Hook::new(step) {
        Ok(hook) => {
            unsafe { *state = Box::into_raw(Box::new(hook)).cast() };
            0
        }
        Err(err) => fail(step, &err),
    }
}

/// Read the latest row-0 lockstep exchange status recorded by `betaflight_step`.
///
/// Returns `1` if `betaflight_step` has executed at least one tick since the most
/// recent `betaflight_step_init`, or `0` otherwise.
///
/// # Safety
/// Any non-null output pointer must be valid and properly aligned for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn betaflight_last_step_status(
    out_tick: *mut u64,
    out_lockstep_ok: *mut u32,
    out_lockstep_steps: *mut u64,
    out_timeouts: *mut u64,
) -> i32 {
    let tick = LAST_STEP_TICK.load(Ordering::Acquire);
    if tick == u64::MAX {
        return 0;
    }
    let ok = u32::from(LAST_STEP_LOCKSTEP_OK.load(Ordering::Relaxed));
    let steps = LAST_STEP_LOCKSTEP_STEPS.load(Ordering::Relaxed);
    let timeouts = LAST_STEP_TIMEOUTS.load(Ordering::Relaxed);
    unsafe {
        if !out_tick.is_null() {
            *out_tick = tick;
        }
        if !out_lockstep_ok.is_null() {
            *out_lockstep_ok = ok;
        }
        if !out_lockstep_steps.is_null() {
            *out_lockstep_steps = steps;
        }
        if !out_timeouts.is_null() {
            *out_timeouts = timeouts;
        }
    }
    1
}

/// # Safety
/// Called each tick by `el.NativeStepHook` with valid step and state from `betaflight_step_init`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn betaflight_step(step: *const ElodinStep) -> i32 {
    let step = unsafe { &*step };
    let hook = unsafe { &*step.state.cast::<Hook>() };
    match hook.step(step) {
        Ok(()) => 0,
        Err(err) => fail(step, &err),
    }
}

/// # Safety
/// Called once by `el.NativeStepHook` when the runner is dropped.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn betaflight_step_destroy(state: *mut c_void) {
    if !state.is_null() {
        let hook = unsafe { Box::from_raw(state.cast::<Hook>()) };
        hook.write_stats();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_fdm_matches_gazebo_bridge_conventions() {
        let accel = [1.0, 2.0, 9.80665];
        let gyro = [0.5, -0.25, 0.125];
        let world_pos = [0.1, 0.2, 0.3, 0.9, 10.0, -5.0, 2.5];
        let world_vel = [0.5, -0.25, 0.125, 3.0, 4.0, -1.0];
        let mut buf = [0u8; FDM_SIZE];
        pack_fdm(1.25, accel, gyro, world_pos, world_vel, &mut buf);
        let vals = read_f64_array::<18>(&buf);
        assert_eq!(vals[0], 1.25);
        assert_eq!(&vals[1..4], &[0.5, 0.25, -0.125]); // FLU -> FRD
        assert_eq!(&vals[4..7], &[1.0, -2.0, -9.80665]); // FLU -> FRD
        assert_eq!(&vals[7..11], &[0.9, 0.1, -0.2, -0.3]); // xyzw -> [w, x, -y, -z]
        assert_eq!(&vals[11..14], &[3.0, 4.0, -1.0]); // ENU vel
        assert_eq!(&vals[14..17], &[10.0, -5.0, 2.5]); // ENU pos
        assert!((vals[17] - (101_325.0 - 30.0)).abs() < 1e-12);
    }

    #[test]
    fn pack_rc_and_unpack_servo_match_wire_layout() {
        let mut rc = [0u8; RC_SIZE];
        pack_rc(2.5, [1510, 1490, 1400, 1505, 1800, 1000], &mut rc);
        assert_eq!(f64::from_le_bytes(rc[0..8].try_into().unwrap()), 2.5);
        let ch = read_u16_array::<16>(&rc[8..40]);
        assert_eq!(&ch[..6], &[1510, 1490, 1400, 1505, 1800, 1000]);
        assert!(ch[6..].iter().all(|&v| v == 1500));

        let mut servo = [0u8; SERVO_SIZE];
        for (i, v) in [0.1f32, 0.2, 0.3, 0.4].iter().enumerate() {
            servo[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let decoded = unpack_servo(&servo);
        assert!((decoded[0] - 0.1).abs() < 1e-6);
        assert!((decoded[3] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn last_step_status_reports_replies_and_timeouts() {
        reset_last_step_status();
        let mut tick = 99u64;
        let mut ok = 99u32;
        let mut steps = 99u64;
        let mut timeouts = 99u64;
        assert_eq!(
            unsafe { betaflight_last_step_status(&mut tick, &mut ok, &mut steps, &mut timeouts) },
            0
        );

        publish_row0_status(4, true, 5, 0);
        assert_eq!(
            unsafe { betaflight_last_step_status(&mut tick, &mut ok, &mut steps, &mut timeouts) },
            1
        );
        assert_eq!((tick, ok, steps, timeouts), (4, 1, 5, 0));

        publish_row0_status(5, false, 5, 1);
        assert_eq!(
            unsafe { betaflight_last_step_status(&mut tick, &mut ok, &mut steps, &mut timeouts) },
            1
        );
        assert_eq!((tick, ok, steps, timeouts), (5, 0, 5, 1));
    }

    #[test]
    fn drone_link_binds_unspecified_and_handles_closed_peer_as_timeout() {
        let base_cfg = |host: Ipv4Addr, state_port: u16, rc_port: u16| Config {
            host,
            state_port,
            rc_port,
            pwm_port: 0,
            port_stride: 4,
            dt_s: 1.0 / 8000.0,
            warmup_packets: 0,
            boot_wait_ms: 0,
            timeout_ms: 10,
            fail_fast: false,
            scripted_native: false,
            initial_angle_mode: false,
            boot_grace_s: 0.0,
            arm_duration_s: 0.0,
            throttle_duration_s: 0.0,
            flight_throttle: 0.0,
            stats_json: None,
        };

        // Non-loopback remote target must open cleanly (was rejected when bound to 127.0.0.1).
        let remote_cfg = base_cfg(Ipv4Addr::new(192, 0, 2, 1), 9003, 9004);
        let remote_link = DroneLink::open(&remote_cfg, 0).expect("open remote-target link");
        assert!(
            remote_link
                .state_sock
                .local_addr()
                .unwrap()
                .ip()
                .is_unspecified()
        );
        assert!(
            remote_link
                .rc_sock
                .local_addr()
                .unwrap()
                .ip()
                .is_unspecified()
        );

        // Sending to an unbound loopback peer must time out instead of failing with ConnectionRefused.
        let closed_state = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let closed_rc = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let closed_state_port = closed_state.local_addr().unwrap().port();
        let closed_rc_port = closed_rc.local_addr().unwrap().port();
        drop(closed_state);
        drop(closed_rc);

        let local_cfg = base_cfg(Ipv4Addr::LOCALHOST, closed_state_port, closed_rc_port);
        let local_link = DroneLink::open(&local_cfg, 0).expect("open loopback link");
        let fdm = [0u8; FDM_SIZE];
        let rc = [0u8; RC_SIZE];
        let mut servo = [0u8; SERVO_SIZE];
        for _ in 0..2 {
            let err = local_link
                .exchange(&fdm, &rc, &mut servo)
                .expect_err("closed peer should time out");
            assert!(
                matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut),
                "expected timeout, got {err:?}"
            );
        }
    }
}
