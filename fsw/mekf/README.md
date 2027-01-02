# Aleph Sensor Pipeline & MEKF Engineering Specification

## Overview

The Aleph flight computer runs a sensor pipeline that reads dual BMI270 IMUs, a BMM350 magnetometer, a BMP581 barometer, an optional Inertial Sense IMX-6, an optional QMC5883L external compass, and an optional u-blox GPS (M10Q or M9N) on an STM32H747 microcontroller. The raw IMU data is pre-integrated using a coning & sculling filter, then everything is streamed over USB to the Orin NX where it is written to Elodin-DB and consumed by a Multiplicative Extended Kalman Filter (MEKF) for attitude estimation.

---

## Hardware

### STM32H747 (Cortex-M7 @ 400 MHz)

| Sensor | Part | Bus | ODR | Notes |
|---|---|---|---|---|
| IMU | BMI270 (U16) | I2C2 @ 1 MHz | 1600 Hz | Averaged with U18 |
| IMU | BMI270 (U18) | SPI5 | 1600 Hz | Averaged with U16 |
| INS | IMX-6 (U26) | SPI2 | 200 Hz | Optional. IMU, attitude, magnetometer and barometer |
| Magnetometer | BMM350 | I2C3 | ~400 Hz | On-board |
| Barometer | BMP581 | I2C3 | ~50 Hz | On-board |
| GPS | u-blox M10Q or M9N | UART7 | 5 Hz | External on J4, optional |
| External compass | QMC5883L | I2C4 | 50 Hz | External on J7, optional |

### Orin NX (Linux, aarch64)

| Service | Purpose |
|---|---|
| `serial-bridge` | Reads COBS frames from USB, writes to Elodin-DB |
| `elodin-db` | Time-series telemetry database on port 2240 |
| `mekf` | Attitude estimation from IMU/mag data |

---

## Coordinate Frame: FRD Body Frame

All sensor data output by the STM32 is in **FRD (Forward-Right-Down)** body frame:

- **+X** = forward (board front edge, toward connectors)
- **+Y** = right
- **+Z** = down (toward Earth when level)

When the board is level and stationary:
- `accel = [0, 0, +1.0]` (gravity in +Z = down)
- `gyro = [0, 0, 0]` (no rotation)

### Axis Corrections Applied on STM32

`fsw/sensor-fw/src/main.rs` turns each sensor's axes into the body frame, from its mounting on the board (EL0002 rev 7) and the axis drawings in its datasheet:

| Sensor | Chip axes on the board | `gyro`, `mag` | `accel` |
|---|---|---|---|
| BMI270 (U16, U18) | x forward, y left, z up | `[x, -y, -z]` | `[-x, y, z]` |
| BMM350 (U19) | x left, y forward, z down | `[y, -x, z]` | |
| IMX-6 (U26) | forward, right, down | `[x, y, z]` | `[-x, -y, -z]` |

An accelerometer reads specific force. `accel` is its opposite, the direction of gravity, so its signs are those of the gyro reversed.

---

## Coning & Sculling Pre-Integration

The STM32 performs 2-sample Bortz coning and sculling correction on the raw IMU data before transmission. This removes high-frequency conical motion and rotation-acceleration coupling errors that would be lost during decimation.

### Algorithm

Implemented in `fsw/sensor-fw/src/coning_sculling.rs`:

```
FOR EACH raw sample (gyro_frd, accel_frd, dt):
  delta_angle = gyro * dt
  delta_vel   = accel * dt

  coning_correction += (2/3) * cross(prev_delta_angle, delta_angle)
  sculling_correction = (1/2) * cross(accum_delta_angle, delta_vel)
  corrected_delta_vel = delta_vel + sculling_correction

  accum_delta_angle += delta_angle
  accum_delta_vel   += corrected_delta_vel

  EVERY N samples:
    output_gyro  = (accum_delta_angle + coning_correction) / accum_dt
    output_accel = accum_delta_vel / accum_dt
    EMIT and RESET
```

### Decimation

| IMU Config | Input Rate | N | Output Rate |
|---|---|---|---|
| 2 IMUs (I2C + SPI) | ~3,080 Hz combined | 4 | ~770 Hz |
| 1 IMU (I2C only) | ~1,530 Hz | 2 | ~765 Hz |

The output rate is consistent at ~765-770 Hz regardless of IMU count.

### Output Units

| Field | Unit | Description |
|---|---|---|
| `accel[3]` | g (9.81 m/s^2 = 1.0) | Coning/sculling-corrected specific force, FRD |
| `gyro[3]` | degrees/second | Coning/sculling-corrected angular rate, FRD |
| `mag[3]` | microtesla (uT) | Latest BMM350 magnetometer reading (repeated at IMU rate) |

---

## Link to the Orin

USB 2.0 full speed, CDC-ACM, from the STM32's OTG_HS to the Orin: `/dev/serial/by-id/usb-Elodin_Aleph_Flight_Controller-if00`. About 50 KB/s. The UART between them (`/dev/ttyTHS1`) is for flashing, and for `c-blinky`.

A frame is COBS-encoded and ends in a zero byte:

```
Byte 0-1: 'E' 'L'     (magic)
Byte 2:   version (1)
Byte 3:   kind
Byte 4:   sequence number, or the level of a log line
Byte 5+:  record
```

The kinds and the records are in [fsw/blackbox](../blackbox/src/lib.rs), which both ends share. `mcu.missed_frames` counts gaps in the sequence. The Orin sends GPIO commands, and its own temperature and load, which the STM32 stores on the SD card and returns as `aleph.soc_*`.

---

## Elodin-DB Component Schema

The serial-bridge writes sensor data to Elodin-DB as time-series components. Each component has a GPS-disciplined microsecond timestamp (when GPS is enabled) or wall-clock timestamp.

### IMU Component (`imu`)

| Field | Type | Unit |
|---|---|---|
| `time` | i64 | microseconds since epoch |
| `accel` | [f32; 3] | g, FRD |
| `gyro` | [f32; 3] | dps, FRD |
| `mag` | [f32; 3] | uT, FRD |

Rate: ~790 Hz. Queryable as `imu.accel`, `imu.gyro`, `imu.mag`.

### IMX-6 Components (`imx6`)

Empty on a flight controller without an IMX-6.

| Field | Type | Unit | Rate |
|---|---|---|---|
| `accel` | [f32; 3] | g, FRD, direction of gravity | 200 Hz |
| `gyro` | [f32; 3] | dps, FRD | 200 Hz |
| `q_hat` | [f32; 4] | attitude, body to NED, scalar last | 200 Hz |
| `ins_status`, `hdw_status` | u32 | Inertial Sense status flags | 200 Hz |
| `mag` | [f32; 3] | uT, FRD | 10 Hz |
| `baro`, `baro_temp` | f32 | Pascals, Celsius | 10 Hz |

### STM32 Component (`mcu`)

`uptime_ms`, `devices` (bits in `blackbox::device`), `dropped_frames`, `missed_frames`, `loop_max_us`, `can_rx`, `spi_rx`, `rc_link_quality`, `rc_rssi` and `imx6_errors`, once a second.

### GPS Component (`ublox`)

| Field | Type | Unit |
|---|---|---|
| `time` | i64 | microseconds since epoch |
| `unix_epoch_ms` | i64 | UTC ms |
| `itow` | u32 | GPS time of week, ms |
| `lat` | i32 | 1e-7 degrees |
| `lon` | i32 | 1e-7 degrees |
| `alt_msl` | i32 | mm |
| `alt_wgs84` | i32 | mm |
| `vel_ned` | [i32; 3] | mm/s [N, E, D] |
| `ground_speed` | u32 | mm/s |
| `heading_motion` | i32 | 1e-5 degrees |
| `h_acc` | u32 | mm |
| `v_acc` | u32 | mm |
| `s_acc` | u32 | mm/s |
| `fix_type` | u8 | 0=none, 2=2D, 3=3D |
| `satellites` | u8 | |
| `valid_flags` | u8 | |

Rate: 5 Hz. Supports M10Q (9600 baud) and M9N (38400 baud) via NixOS config.

### Barometer / Power Component (`aleph`)

| Field | Type | Unit |
|---|---|---|
| `baro` | f32 | Pascals |
| `baro_temp` | f32 | Celsius |
| `vin` | f32 | Volts |
| `vbat` | f32 | Volts |
| `aux_current` | f32 | Amps |
| `rtc_vbat` | f32 | Volts |
| `cpu_temp` | f32 | Celsius, STM32 |
| `soc_temp`, `soc_cpu_usage`, `soc_gpu_usage` | f32 | The Orin, as the STM32 last heard |

Rate: 10 Hz.

### External Compass Component (`qmc5883l`)

| Field | Type | Unit |
|---|---|---|
| `mag` | [i16; 3] | raw LSB |
| `status` | u8 | |

Rate: 50 Hz.

---

## MEKF Attitude Estimation

The MEKF runs on the Orin NX as the `mekf` systemd service. It subscribes to the `imu` component in Elodin-DB and produces attitude estimates.

### Input

Subscribes to the `imu` vtable (accel, gyro, mag) at ~790 Hz. The IMX-6 is not an input: its own attitude, `imx6.q_hat`, is there to compare.

- **gyro**: converted from dps to rad/s, used directly as angular velocity
- **accel**: normalized, used as gravity reference vector `[0, 0, 1]` (FRD: down = +Z)
- **mag**: soft-iron calibrated via configurable `mag_cal.a` (3x3 matrix) and `mag_cal.b` (3-vector offset), then normalized. Together with the accel it gives east, the cross product of down and the field, so it sets the heading only: an uncalibrated magnetometer turns the yaw but does not tilt roll and pitch. Calibrations made before the `mag` records were in FRD have to be redone
- A zero mag (sent by sensor-fw when the BMM350 is missing) or a zero accel is left out of the update, so the filter keeps running on the remaining vector and the gyro. A single vector cannot observe rotation or gyro bias about its own axis, so its update holds the bias and leaves rotation about that axis to the gyro: without the mag, yaw drifts with the residual gyro bias
- A non-finite gyro sample is replaced with the bias estimate, so that step propagates a zero corrected rate (the attitude holds, the covariance still grows); if the filter state itself becomes non-finite, it resets to identity attitude with zero bias

### Output Component (`aleph`)

| Field | Type | Description |
|---|---|---|
| `q_hat` | [f64; 4] | Attitude quaternion (scalar-last: `[qx, qy, qz, qw]`) |
| `b_hat` | [f64; 3] | Gyro bias estimate (rad/s) |
| `gyro_est` | [f64; 3] | Bias-corrected angular velocity (rad/s) |
| `world_pos` | SpatialTransform | Rotation as a spatial transform for visualization |
| `mag_cal` | [f64; 3] | Calibrated+normalized magnetometer vector (zero when the mag is missing) |

Rate: ~790 Hz (one output per IMU input).

### Default Configuration

```lua
-- /root/mekf.lua (configurable per-Aleph)
config.mekf.accel_sigma = 160e-6
config.mekf.mag_sigma = 3e-4
config.mekf.gyro_sigma = math.rad(0.008)
config.mekf.gyro_bias_sigma = 0.001
config.mekf.dt = 1.0 / 800.0
config.mekf.mag_ref = wmm(latitude, longitude, altitude)  -- WMM reference field, NED
```

The `mag_ref` should be set to the local magnetic field vector using the World Magnetic Model. The `wmm()` Lua helper is available in the config script.

---

## Timestamping

### GPS-Disciplined Mode (default when GPS configured)

When `services.sensor-fw.gps.model` is set:
1. The serial-bridge waits for the first valid GPS NAV-PVT frame with `unix_epoch_ms > 0`
2. It anchors a local clock to that GPS time
3. All subsequent sensor timestamps are derived from `GPS_anchor + elapsed_monotonic`
4. GPS timestamps are refreshed on each NAV-PVT frame (5 Hz)
5. Timestamps are guaranteed monotonically increasing (max of candidate vs last emitted)

### Wall-Clock Mode (no GPS)

When no GPS is configured, the serial-bridge uses `Timestamp::now()` (system wall-clock in microseconds since epoch).

---

## Deployment

### NixOS Configuration

```nix
# Minimal: IMU/mag/baro only (no GPS)
services.sensor-fw.enable = true;

# With M10Q GPS:
services.sensor-fw.gps.model = "m10q";

# With M9N-5883 GPS:
services.sensor-fw.gps.model = "m9n";
```

Setting `gps.model` automatically enables GPS-disciplined timestamping.

### Deploy Commands

```bash
# Default (no GPS):
./deploy.sh root@<aleph-ip>

# With M10Q GPS:
./deploy.sh -c m10q root@<aleph-ip>

# With M9N GPS:
./deploy.sh -c m9n root@<aleph-ip>
```

### Querying Data

```bash
# IMU accel (last 10 samples)
elodin-db query --eql "imu.accel" --offset -10 --flatten /db/default-*

# GPS position
elodin-db query --eql "ublox.lat" --offset -5 /db/default-*

# MEKF attitude quaternion
elodin-db query --eql "aleph.q_hat" --offset -5 --flatten /db/default-*

# Connect live from development machine
elodin editor <aleph-ip>:2240
```

---

## Performance Summary

| Metric | Value |
|---|---|
| IMU output rate | ~790 Hz (coning/sculling corrected) |
| IMU latency (sensor to DB) | < 2 ms |
| GPS rate | 5 Hz (NAV-PVT) |
| MEKF rate | ~790 Hz (1:1 with IMU) |
| USB bandwidth | ~50 KB/s of about 1 MB/s |
| STM32 CPU utilization | < 15% |
| Accel range | ±8g |
| Gyro range | ±2000 dps |
| Accel noise (typical) | ±0.03g per sample |
| Gyro noise (typical) | ±0.5 dps per sample |

---

## Source Files
Relative to the public repo path:
https://github.com/elodin-sys/elodin

| File | Description |
|---|---|
| `fsw/sensor-fw/src/main.rs` | STM32 main loop, sensor polling, axis corrections, integrator |
| `fsw/sensor-fw/src/coning_sculling.rs` | Coning & sculling pre-integration filter |
| `fsw/sensor-fw/src/bmi270.rs` | BMI270 I2C driver |
| `fsw/sensor-fw/src/bmi270_spi.rs` | BMI270 SPI driver |
| `fsw/sensor-fw/src/ubx.rs` | u-blox UBX protocol driver (M10Q + M9N) |
| `fsw/sensor-fw/src/command.rs` | UART COBS framing and EL protocol |
| `fsw/serial-bridge/src/main.rs` | Orin-side UART receiver and Elodin-DB writer |
| `fsw/mekf/src/main.rs` | MEKF attitude estimator |
| `fsw/blackbox/src/lib.rs` | Shared record definitions (ImuRecord, GpsRecord, etc.) |
| `libs/impeller/frame/src/lib.rs` | COBS FrameDecoder |
| `aleph/modules/sensor-fw.nix` | NixOS module (GPS config, flash service) |
