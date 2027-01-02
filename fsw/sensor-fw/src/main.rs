#![no_main]
#![no_std]

extern crate alloc;

use alloc::boxed::Box;
use cortex_m::delay::Delay;
use embedded_hal::delay::DelayNs;
use embedded_hal_compat::ForwardCompat;
use embedded_io::Write;
use fugit::{ExtU32 as _, RateExtU32 as _};
use hal::{i2c, pac, usart};

use sensor_fw::blackbox::{SocRecord, StatusRecord, device, kind};
use sensor_fw::bsp::aleph::{self as bsp};
use sensor_fw::{dma::*, i2c_dma::*, peripheral::*, *};

const ELRS_RATE: fugit::Hertz<u64> = fugit::Hertz::<u64>::Hz(8000);
const ELRS_PERIOD: fugit::MicrosDuration<u64> = ELRS_RATE.into_duration();

const CAN_RATE: fugit::Hertz<u64> = fugit::Hertz::<u64>::Hz(10);
const CAN_PERIOD: fugit::MicrosDuration<u64> = CAN_RATE.into_duration();

const HOUSEKEEPING_RATE: fugit::Hertz<u64> = fugit::Hertz::<u64>::Hz(10);
const HOUSEKEEPING_PERIOD: fugit::MicrosDuration<u64> = HOUSEKEEPING_RATE.into_duration();

/// Body frame (forward, right, down) from the axes of the BMI270s. U16 and U18 are mounted
/// alike: x is forward, y left, z up. The accelerometer reads specific force, and the records
/// hold the opposite, the direction of gravity.
fn bmi270_to_frd(gyro: [f32; 3], accel: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    (
        [gyro[0], -gyro[1], -gyro[2]],
        [-accel[0], accel[1], accel[2]],
    )
}

#[cortex_m_rt::entry]
fn main() -> ! {
    defmt::info!("Starting");
    sensor_fw::init_heap();

    // `blackbox::device` bits of what works
    let mut devices = 0;

    let pins = bsp::Pins::take().unwrap();
    let bsp::Pins {
        red_led,
        green_led,
        blue_led,
        pk1: spi5_cs,
        pe4: fram_cs,
        ph3: imx6_cs,
        pg10: orin_spi_cs,

        // GPIO connector pins
        mut gpio,
        mut orin_int,
        ..
    } = pins;
    defmt::info!("Configured peripherals");
    sensor_fw::set_panic_led(red_led);

    let mut cp = cortex_m::Peripherals::take().unwrap();
    let mut dp = pac::Peripherals::take().unwrap();

    cp.DCB.enable_trace();
    cp.DWT.enable_cycle_counter();

    let clock_cfg = bsp::clock_cfg(&dp.PWR);
    clock_cfg.setup().unwrap();
    let mut delay = Delay::new(cp.SYST, clock_cfg.systick()).forward();
    defmt::info!("Configured clocks");

    let mut monotonic = monotonic::Monotonic::new(dp.TIM2, &clock_cfg);
    defmt::info!("Configured monotonic timer");

    let mut blue_led = led::PeriodicLed::new(blue_led, 200u32.millis());

    let elrs_uart = Box::new(healing_usart::HealingUsart::new(usart::Usart::new(
        dp.UART4,
        crsf::CRSF_BAUDRATE,
        usart::UsartConfig::default(),
        &clock_cfg,
    )));
    defmt::info!("Configured ELRS UART (UART4)");
    let mut crsf = crsf::CrsfReceiver::new(elrs_uart);

    let mut debug_uart = Box::new(healing_usart::HealingUsart::new(usart::Usart::new(
        dp.USART6,
        115200,
        usart::UsartConfig::default(),
        &clock_cfg,
    )));
    defmt::info!("Configured debug UART");

    let gps_uart = Box::new(healing_usart::HealingUsart::new(usart::Usart::new(
        dp.UART7,
        ubx::GPS_BAUDRATE,
        usart::UsartConfig::default(),
        &clock_cfg,
    )));
    defmt::info!("Configured GPS UART (UART7 @ {})", ubx::GPS_BAUDRATE);

    // Generate a 600kHz PWM signal on TIM3
    let pwm_timer = dp.TIM3.timer(600.kHz(), Default::default(), &clock_cfg);
    defmt::info!("Configured PWM timer");

    let [_i2c1_rx, i2c2_rx, i2c3_rx, dshot_tx, ..] = dp.DMA1.split();

    let sd = match sdmmc::Sdmmc::new(&dp.RCC, dp.SDMMC1, &clock_cfg) {
        Ok(sd) => {
            defmt::info!("Configured SDMMC");
            Some(sd)
        }
        Err(e) => {
            defmt::warn!("Failed to configure SDMMC: {:?}", e);
            None
        }
    };
    let mut sdmmc_fs = sd.map(|s| s.fatfs(green_led));
    let mut blackbox = sdmmc_fs.as_mut().map(|fs| fs.blackbox(monotonic.now()));
    if blackbox.as_ref().is_some_and(|b| b.is_open()) {
        devices |= device::SD_CARD;
        defmt::info!("Configured blackbox");
    }

    defmt::debug!("Initializing I2C + DMA");
    let mut i2c3_dma = I2cDma::new(
        dp.I2C3,
        i2c::I2cConfig {
            speed: i2c::I2cSpeed::FastPlus1M,
            ..Default::default()
        },
        i2c3_rx,
        &clock_cfg,
        &mut dp.DMAMUX1,
        &mut dp.DMAMUX2,
    );
    let mut i2c2_dma = I2cDma::new(
        dp.I2C2,
        i2c::I2cConfig {
            speed: i2c::I2cSpeed::FastPlus1M,
            ..Default::default()
        },
        i2c2_rx,
        &clock_cfg,
        &mut dp.DMAMUX1,
        &mut dp.DMAMUX2,
    );
    let mut bmm350 = match bmm350::Bmm350::new(&mut i2c3_dma, bmm350::Address::Low, &mut delay) {
        Ok(sensor) => {
            defmt::info!("Configured BMM350");
            devices |= device::BMM350;
            Some(sensor)
        }
        Err(e) => {
            defmt::warn!("Failed to initialize BMM350: {:?}", e);
            None
        }
    };

    let mut bmp581 = match bmp581::Bmp581::new(&mut i2c3_dma, bmp581::Address::Low, &mut delay) {
        Ok(sensor) => {
            defmt::info!("Configured BMP581");
            devices |= device::BMP581;
            Some(sensor)
        }
        Err(e) => {
            defmt::warn!("Failed to initialize BMP581: {:?}", e);
            None
        }
    };

    let mut bmi270 = match bmi270::Bmi270::new(&mut i2c2_dma, bmi270::Address::Low, &mut delay) {
        Ok(sensor) => {
            defmt::info!("Configured BMI270 (I2C)");
            devices |= device::BMI270_I2C;
            Some(sensor)
        }
        Err(e) => {
            defmt::warn!("Failed to initialize BMI270 I2C: {:?}", e);
            None
        }
    };

    if fm25v02a::is_present(dp.SPI4, fram_cs) {
        devices |= device::FRAM;
        defmt::info!("F-RAM present");
    } else {
        defmt::warn!("F-RAM does not answer");
    }

    let can = can::setup_can(dp.FDCAN1, &dp.RCC);
    let mut can = dronecan::DroneCan::new(can);
    defmt::info!("Configured DroneCAN");

    let mut dshot_driver = dshot::Driver::new(pwm_timer, dshot_tx, &mut dp.DMAMUX1);
    defmt::info!("Configured DSHOT driver");

    // Initialize monitor for voltage and current readings
    let mut monitor = monitor::Monitor::new(
        dp.ADC1,
        dp.ADC3,
        dp.ADC3_COMMON,
        dp.PWR,
        &dp.RCC,
        bsp::monitor::VIN_CHANNEL,
        bsp::monitor::VBAT_CHANNEL,
        bsp::monitor::AUX_CURRENT_CHANNEL,
        bsp::monitor::VIN_DIVIDER,
        bsp::monitor::VBAT_DIVIDER,
        bsp::monitor::AUX_CURRENT_GAIN,
    );
    defmt::info!("Configured voltage/current monitor");

    let mut bmi270_spi = match bmi270_spi::Bmi270Spi::new(dp.SPI5, spi5_cs, &mut delay) {
        Ok(sensor) => {
            defmt::info!("Configured BMI270 (SPI)");
            devices |= device::BMI270_SPI;
            Some(sensor)
        }
        Err(e) => {
            defmt::warn!("Failed to initialize BMI270 SPI: {:?}", e);
            None
        }
    };

    // I2C4 for external compass (QMC5883L on J7)
    let i2c4_raw = i2c::I2c::new(
        dp.I2C4,
        i2c::I2cConfig {
            speed: i2c::I2cSpeed::Standard100K,
            ..Default::default()
        },
        &clock_cfg,
    );
    let i2c::I2c { regs, cfg } = i2c4_raw;
    let mut i2c4 = i2c::I2c {
        regs: regs.into(),
        cfg,
    };
    defmt::info!("Configured I2C4 for external compass");

    // GPS via UBX on UART7 (J4) -- liveness tracked at runtime
    let mut gps = ubx::Ubx::new(gps_uart, &mut delay);
    defmt::info!("Configured UBX GPS driver");

    let mut ext_compass = match qmc5883l::Qmc5883l::new(&mut i2c4, &mut delay) {
        Ok(sensor) => {
            defmt::info!("Configured QMC5883L external compass");
            devices |= device::COMPASS;
            Some(sensor)
        }
        Err(e) => {
            defmt::warn!("Failed to initialize QMC5883L: {:?}", e);
            None
        }
    };

    let mut imx6 = imx6::Imx6::new(dp.SPI2, imx6_cs, monotonic.now());
    let mut orin_spi = orin_spi::OrinSpi::new(dp.SPI1, orin_spi_cs, &dp.RCC);
    defmt::info!("Devices: {=u32:#b}", devices);

    let imu_count = bmi270.is_some() as u32 + bmi270_spi.is_some() as u32;
    let decimation = if imu_count >= 2 { 4 } else { 2 };
    let mut integrator = coning_sculling::ConingScullingIntegrator::new(decimation);
    let mut last_i2c_imu_time = monotonic.now();
    let mut last_spi_imu_time = monotonic.now();
    defmt::info!(
        "Coning/sculling: {} IMU(s), N={}, target ~800 Hz",
        imu_count,
        decimation
    );

    let mut i2c_samples_sec: u32 = 0;
    let mut spi_samples_sec: u32 = 0;
    let mut imu_out_sec: u32 = 0;
    let mut last_diag = monotonic.now();
    let mut last_i2c_gyro: [f32; 3] = [0.0; 3];
    let mut last_i2c_accel: [f32; 3] = [0.0; 3];
    let mut last_spi_gyro: [f32; 3] = [0.0; 3];
    let mut last_spi_accel: [f32; 3] = [0.0; 3];
    let mut last_out_gyro: [f32; 3] = [0.0; 3];
    let mut last_out_accel: [f32; 3] = [0.0; 3];
    let mut imu_dt_sum_us: u64 = 0;
    let mut imu_dt_count: u32 = 0;
    let mut imu_dt_min_us: u64 = u64::MAX;
    let mut imu_bunched: u32 = 0;
    let mut last_any_imu_time = monotonic.now();
    let mut last_any_imu_was_i2c: bool = false;
    let mut loop_count: u32 = 0;
    let mut max_loop_cycles: u32 = 0;
    let mut loop_start_cycles: u32 = cortex_m::peripheral::DWT::cycle_count();
    let mut repoll_samples: u32 = 0;
    let mut repoll_emits: u32 = 0;
    let mut last_fix_count: u32 = 0;
    let mut gps_ever_seen: bool = false;
    let mut last_crsf_frames: u32 = 0;
    let mut can_rx: u32 = 0;
    let mut soc = SocRecord {
        temp: f32::NAN,
        cpu_usage: f32::NAN,
        gpu_usage: f32::NAN,
    };

    let mut last_elrs_update = monotonic.now();
    let mut last_dshot_update = monotonic.now();
    let mut last_can_update = monotonic.now();
    let mut last_housekeeping = monotonic.now();
    let usb_alloc = usb_serial::usb_bus(
        dp.OTG1_HS_GLOBAL,
        dp.OTG1_HS_DEVICE,
        dp.OTG1_HS_PWRCLK,
        &clock_cfg,
    );
    let mut orin = orin_link::OrinLink::new(usb_serial::UsbSerial::new(&usb_alloc));

    loop {
        let cyc = cortex_m::peripheral::DWT::cycle_count();
        let iter_cycles = cyc.wrapping_sub(loop_start_cycles);
        loop_start_cycles = cyc;
        if iter_cycles > max_loop_cycles {
            max_loop_cycles = iter_cycles;
        }
        loop_count += 1;

        let now = monotonic.now();
        let ts = now.duration_since_epoch();
        orin.poll(|received| match received {
            orin_link::Received::Gpio(states) => {
                for (pin, high) in gpio.iter_mut().zip(states) {
                    if high { pin.set_high() } else { pin.set_low() }
                }
            }
            orin_link::Received::Soc(record) => soc = record,
        });
        orin_spi.poll();

        if now.checked_duration_since(last_elrs_update).unwrap() > ELRS_PERIOD {
            last_elrs_update = now;
            defmt::trace!("{}: Reading ELRS data", ts);

            crsf.update(monotonic.now());
        } else if now.checked_duration_since(last_dshot_update).unwrap() > dshot::UPDATE_PERIOD {
            last_dshot_update = now;
            defmt::trace!("{}: Sending DSHOT data", ts);

            let control = crsf.frsky();
            let armed = control.armed();
            dshot_driver.write_throttle([control.throttle.into(); 4], armed, now);
        } else if now.checked_duration_since(last_can_update).unwrap() > CAN_PERIOD {
            last_can_update = now;
            defmt::trace!("{}: CAN update", ts);
            if let Some(msg) = can.read(now) {
                can_rx += 1;
                if let Ok(msg) = dronecan::Message::try_from(msg) {
                    defmt::debug!("{}: Received message: {}", ts, msg);
                }
            }
        } else if now.checked_duration_since(last_housekeeping).unwrap() > HOUSEKEEPING_PERIOD {
            last_housekeeping = now;
            let record = blackbox::Record {
                baro: bmp581.as_ref().map_or(0.0, |s| s.data.pressure_pascal),
                baro_temp: bmp581.as_ref().map_or(0.0, |s| s.data.temp_c),
                vin: monitor.data.vin,
                vbat: monitor.data.vbat,
                aux_current: monitor.data.aux_current,
                rtc_vbat: monitor.data.rtc_vbat,
                cpu_temp: monitor.data.cpu_temp,
                soc,
            };
            orin.write_record(kind::HOUSEKEEPING, &record);
        }

        blue_led.update(now);

        match imx6.update(now) {
            Some(imx6::Output::Imu(record)) => orin.write_record(kind::IMX6_IMU, &record),
            Some(imx6::Output::Ins(record)) => orin.write_record(kind::IMX6_INS, &record),
            Some(imx6::Output::Env(record)) => orin.write_record(kind::IMX6_ENV, &record),
            None => {}
        }

        let mag_updated = bmm350
            .as_mut()
            .is_some_and(|s| s.update(&mut i2c3_dma, now));
        // IMU: poll both BMI270s, feed into coning/sculling integrator, emit at ~800 Hz
        // Active interleave: when one sensor fires, defer the other to prevent bunching
        let interleave_gap = fugit::MicrosDuration::<u32>::micros(200);
        let i2c_imu_updated = bmi270
            .as_mut()
            .is_some_and(|s| s.update(&mut i2c2_dma, now));
        let spi_imu_updated = if i2c_imu_updated {
            if let Some(ref mut spi) = bmi270_spi {
                let earliest = now + interleave_gap;
                if spi.next_update < earliest {
                    spi.next_update = earliest;
                }
            }
            false
        } else {
            bmi270_spi.as_mut().is_some_and(|s| s.update(now))
        };

        // BMM350 (U19): x is left, y forward, z down
        let mag = bmm350
            .as_ref()
            .map_or([0.0; 3], |s| [s.data.mag[1], -s.data.mag[0], s.data.mag[2]]);

        macro_rules! feed_integrator {
            ($gyro:expr, $accel:expr, $last_time:expr, $track_interleave:expr, $is_i2c:expr) => {{
                let imu_now = monotonic.now();
                let dt_us = imu_now
                    .checked_duration_since($last_time)
                    .map_or(1, |d| d.ticks().max(1));
                $last_time = imu_now;
                if $track_interleave {
                    let combined_dt = imu_now
                        .checked_duration_since(last_any_imu_time)
                        .map_or(0, |d| d.ticks());
                    last_any_imu_time = imu_now;
                    imu_dt_sum_us += combined_dt;
                    imu_dt_count += 1;
                    if combined_dt < imu_dt_min_us {
                        imu_dt_min_us = combined_dt;
                    }
                    if combined_dt < 100 && $is_i2c == last_any_imu_was_i2c {
                        imu_bunched += 1;
                    }
                    last_any_imu_was_i2c = $is_i2c;
                }
                let dt = dt_us as f32 / 1_000_000.0;
                if let Some(out) = integrator.push($gyro, $accel, dt) {
                    imu_out_sec += 1;
                    last_out_gyro = out.gyro;
                    last_out_accel = out.accel;
                    let record = blackbox::ImuRecord {
                        accel: out.accel,
                        gyro: out.gyro,
                        mag,
                    };
                    orin.write_record(kind::IMU, &record);
                    true
                } else {
                    false
                }
            }};
        }

        macro_rules! poll_i2c {
            () => {
                if bmi270
                    .as_mut()
                    .is_some_and(|s| s.update(&mut i2c2_dma, monotonic.now()))
                {
                    let s = bmi270.as_ref().unwrap();
                    i2c_samples_sec += 1;
                    let (gyro, accel) = bmi270_to_frd(s.gyro_dps, s.accel_g);
                    last_i2c_gyro = gyro;
                    last_i2c_accel = accel;
                    repoll_samples += 1;
                    if feed_integrator!(gyro, accel, last_i2c_imu_time, false, true) {
                        repoll_emits += 1;
                    }
                }
            };
        }

        if i2c_imu_updated {
            let s = bmi270.as_ref().unwrap();
            i2c_samples_sec += 1;
            let (gyro, accel) = bmi270_to_frd(s.gyro_dps, s.accel_g);
            last_i2c_gyro = gyro;
            last_i2c_accel = accel;
            if feed_integrator!(gyro, accel, last_i2c_imu_time, true, true) {
                poll_i2c!();
            }
        }
        if spi_imu_updated {
            if let Some(ref mut i2c) = bmi270 {
                let earliest = now + interleave_gap;
                if i2c.next_update < earliest {
                    i2c.next_update = earliest;
                }
            }
            let s = bmi270_spi.as_ref().unwrap();
            spi_samples_sec += 1;
            let (gyro, accel) = bmi270_to_frd(s.gyro_dps, s.accel_g);
            last_spi_gyro = gyro;
            last_spi_accel = accel;
            if feed_integrator!(gyro, accel, last_spi_imu_time, true, false) {
                poll_i2c!();
            }
        }

        if now.checked_duration_since(last_diag).unwrap() > fugit::MicrosDuration::<u64>::secs(1) {
            last_diag = now;
            use core::fmt::Write as FmtWrite;
            let avg_combined_dt = if imu_dt_count > 0 {
                imu_dt_sum_us / imu_dt_count as u64
            } else {
                0
            };
            let min_combined_dt = if imu_dt_min_us == u64::MAX {
                0
            } else {
                imu_dt_min_us
            };
            let mut log_buf = heapless::String::<86>::new();
            let _ = write!(
                log_buf,
                "i2c={}/s spi={}/s out={}/s dt avg={}us min={}us b={}",
                i2c_samples_sec,
                spi_samples_sec,
                imu_out_sec,
                avg_combined_dt,
                min_combined_dt,
                imu_bunched,
            );
            orin.write_log(log_buf.as_bytes());

            log_buf.clear();
            let _ = write!(
                log_buf,
                "I2C g=[{:.1},{:.1},{:.1}] a=[{:.3},{:.3},{:.3}]",
                last_i2c_gyro[0],
                last_i2c_gyro[1],
                last_i2c_gyro[2],
                last_i2c_accel[0],
                last_i2c_accel[1],
                last_i2c_accel[2],
            );
            orin.write_log(log_buf.as_bytes());

            if spi_samples_sec > 0 {
                log_buf.clear();
                let _ = write!(
                    log_buf,
                    "SPI g=[{:.1},{:.1},{:.1}] a=[{:.3},{:.3},{:.3}]",
                    last_spi_gyro[0],
                    last_spi_gyro[1],
                    last_spi_gyro[2],
                    last_spi_accel[0],
                    last_spi_accel[1],
                    last_spi_accel[2],
                );
                orin.write_log(log_buf.as_bytes());
            }

            log_buf.clear();
            let _ = write!(
                log_buf,
                "OUT g=[{:.1},{:.1},{:.1}] a=[{:.3},{:.3},{:.3}]",
                last_out_gyro[0],
                last_out_gyro[1],
                last_out_gyro[2],
                last_out_accel[0],
                last_out_accel[1],
                last_out_accel[2],
            );
            orin.write_log(log_buf.as_bytes());

            log_buf.clear();
            let _ = write!(
                log_buf,
                "loops={}/s max={}us",
                loop_count,
                max_loop_cycles / 400,
            );
            orin.write_log(log_buf.as_bytes());

            let gps_alive = gps.fix_count > last_fix_count;
            if gps_alive {
                gps_ever_seen = true;
            }
            last_fix_count = gps.fix_count;

            log_buf.clear();
            let _ = write!(log_buf, "repoll: {}/{}", repoll_samples, repoll_emits,);
            if gps_ever_seen {
                let _ = write!(log_buf, " gps:{}", if gps_alive { "ok" } else { "--" });
            }
            orin.write_log(log_buf.as_bytes());

            let elrs_alive = crsf.frames != last_crsf_frames;
            last_crsf_frames = crsf.frames;
            crsf.ping();
            can.broadcast_status(now);
            for (bit, working) in [
                (device::BMI270_I2C, i2c_samples_sec > 0),
                (device::BMI270_SPI, spi_samples_sec > 0),
                (device::ELRS, elrs_alive),
                (device::IMX6_FITTED, imx6.fitted),
                (device::IMX6, imx6.is_streaming()),
            ] {
                devices = if working {
                    devices | bit
                } else {
                    devices & !bit
                };
            }
            orin.write_record(
                kind::STATUS,
                &StatusRecord {
                    uptime_ms: ts.to_millis() as u32,
                    devices,
                    dropped_frames: orin.dropped_frames,
                    loop_max_us: max_loop_cycles / 400,
                    can_rx,
                    spi_rx: orin_spi.transfers,
                    rc_link_quality: crsf.link_quality as u32,
                    rc_rssi: crsf.rssi,
                    imx6_errors: imx6.errors(),
                },
            );
            // One pulse a second, for the Orin to count
            orin_int.toggle();

            i2c_samples_sec = 0;
            spi_samples_sec = 0;
            imu_out_sec = 0;
            imu_dt_sum_us = 0;
            imu_dt_count = 0;
            imu_dt_min_us = u64::MAX;
            imu_bunched = 0;
            loop_count = 0;
            max_loop_cycles = 0;
            repoll_samples = 0;
            repoll_emits = 0;
        }

        if let Some(ref mut s) = bmp581 {
            let _ = s.update(&mut i2c3_dma, now);
        }
        let _ = monitor.update(now);

        // GPS: poll UART for new UBX frames
        if gps.update() {
            let d = &gps.data;
            let record = blackbox::GpsRecord {
                unix_epoch_ms: d.unix_epoch_ms,
                itow: d.itow,
                lat: d.lat,
                lon: d.lon,
                alt_msl: d.alt_msl,
                alt_wgs84: d.alt_wgs84,
                vel_ned: [d.vel_n, d.vel_e, d.vel_d],
                ground_speed: d.ground_speed.max(0) as u32,
                heading_motion: d.heading_motion,
                h_acc: d.h_acc,
                v_acc: d.v_acc,
                s_acc: d.s_acc,
                fix_type: d.fix_type,
                satellites: d.satellites,
                valid_flags: d.valid_flags,
                _pad: 0,
            };
            orin.write_record(kind::GPS, &record);
            if gps.fix_count % 5 == 1 {
                defmt::info!(
                    "GPS fix={} sats={} lat={} lon={} h_acc={}mm",
                    d.fix_type,
                    d.satellites,
                    d.lat,
                    d.lon,
                    d.h_acc,
                );
            }
        }

        // External compass: poll I2C4
        let compass_updated = ext_compass
            .as_mut()
            .is_some_and(|s| s.update(&mut i2c4, now));
        if compass_updated {
            let c = &ext_compass.as_ref().unwrap().data;
            let record = blackbox::CompassRecord {
                mag: [c.mag_x, c.mag_y, c.mag_z],
                status: c.status,
                _pad: 0,
            };
            orin.write_record(kind::COMPASS, &record);
        }

        if mag_updated {
            let record = blackbox::Record {
                baro: bmp581.as_ref().map_or(0.0, |s| s.data.pressure_pascal),
                baro_temp: bmp581.as_ref().map_or(0.0, |s| s.data.temp_c),
                vin: monitor.data.vin,
                vbat: monitor.data.vbat,
                aux_current: monitor.data.aux_current,
                rtc_vbat: monitor.data.rtc_vbat,
                cpu_temp: monitor.data.cpu_temp,
                soc,
            };
            if let Some(ref mut bb) = blackbox {
                bb.write_record(record);
            }
        }

        if mag_updated && bmm350.as_ref().is_some_and(|s| s.data.sample % 400 == 0) {
            defmt::info!(
                "{}: mag: {}, mag_temp: {}, gyro: {}, accel: {}, baro: {}, baro_temp: {}°C",
                ts,
                bmm350.as_ref().map_or([0.0; 3], |s| s.data.mag),
                bmm350.as_ref().map_or(0.0, |s| s.data.temp),
                bmi270.as_ref().map_or([0.0; 3], |s| s.gyro_dps),
                bmi270.as_ref().map_or([0.0; 3], |s| s.accel_g),
                bmp581.as_ref().map_or(0.0, |s| s.data.pressure_pascal),
                bmp581.as_ref().map_or(0.0, |s| s.data.temp_c),
            );
            defmt::info!(
                "{}: vin: {}V, vbat: {}V, current: {}A, rtc_vbat: {}V, cpu_temp: {}°C",
                ts,
                monitor.data.vin,
                monitor.data.vbat,
                monitor.data.aux_current,
                monitor.data.rtc_vbat,
                monitor.data.cpu_temp,
            );
            debug_uart.write_fmt(format_args!("{}\r\n", ts)).unwrap();
        }
        delay.delay_ns(0);
    }
}
