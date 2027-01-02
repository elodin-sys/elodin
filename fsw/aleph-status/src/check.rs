//! `aleph-status --check`: is this stack healthy? Judges the live data in Elodin-DB, the Orin, the
//! carrier, and every link to the flight controller. The stack has to lie still.

use std::{
    net::SocketAddr,
    process::Command,
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use blackbox::device;
use db_macros::AsVTable;
use impeller::vtable::AsVTable;
use impeller_stellar::StreamExt;
use nu_ansi_term::Color;
use zerocopy::{Immutable, KnownLayout, TryFromBytes};

const SAMPLE_TIME: Duration = Duration::from_secs(5);

#[derive(AsVTable, Debug, Clone, TryFromBytes, Immutable, KnownLayout)]
#[db(parent = "imu")]
struct Imu {
    accel: [f32; 3],
    gyro: [f32; 3],
    mag: [f32; 3],
}

#[derive(AsVTable, Debug, Clone, TryFromBytes, Immutable, KnownLayout)]
#[db(parent = "aleph")]
struct Housekeeping {
    baro: f32,
    baro_temp: f32,
    vin: f32,
    vbat: f32,
    aux_current: f32,
    rtc_vbat: f32,
    cpu_temp: f32,
    soc_temp: f32,
}

#[derive(AsVTable, Debug, Clone, TryFromBytes, Immutable, KnownLayout)]
#[db(parent = "mcu")]
struct Mcu {
    uptime_ms: u32,
    devices: u32,
    dropped_frames: u32,
    can_rx: u32,
    spi_rx: u32,
    missed_frames: u32,
}

#[derive(AsVTable, Debug, Clone, TryFromBytes, Immutable, KnownLayout)]
#[db(parent = "aleph")]
struct Mekf {
    q_hat: [f64; 4],
}

#[derive(AsVTable, Debug, Clone, TryFromBytes, Immutable, KnownLayout)]
#[db(parent = "aleph")]
struct Soc {
    thermal_zones: [f32; 10],
}

#[derive(AsVTable, Debug, Clone, TryFromBytes, Immutable, KnownLayout)]
#[db(parent = "imx6")]
struct Imx6Imu {
    accel: [f32; 3],
    gyro: [f32; 3],
}

#[derive(AsVTable, Debug, Clone, TryFromBytes, Immutable, KnownLayout)]
#[db(parent = "imx6")]
struct Imx6Ins {
    q_hat: [f32; 4],
    hdw_status: u32,
}

#[derive(AsVTable, Debug, Clone, TryFromBytes, Immutable, KnownLayout)]
#[db(parent = "imx6")]
struct Imx6Env {
    mag: [f32; 3],
    baro: f32,
}

struct Samples<T> {
    values: Vec<T>,
    rate: f32,
}

impl<T> Samples<T> {
    fn mean<const N: usize>(&self, field: impl Fn(&T) -> [f32; N]) -> [f32; N] {
        let mut sum = [0f64; N];
        for value in &self.values {
            for (sum, x) in sum.iter_mut().zip(field(value)) {
                *sum += x as f64;
            }
        }
        sum.map(|sum| (sum / self.values.len() as f64) as f32)
    }
}

fn sample<T>() -> JoinHandle<Samples<T>>
where
    T: AsVTable + TryFromBytes + Immutable + KnownLayout + Clone + Send + 'static,
{
    thread::spawn(|| {
        stellarator::run(|| async {
            let mut values = Vec::new();
            let mut times: Option<(Instant, Instant)> = None;
            let receive = async {
                let addr = SocketAddr::new([127, 0, 0, 1].into(), 2240);
                let mut client = impeller_stellar::Client::connect(addr).await.ok()?;
                let mut stream = client.subscribe::<T>().await.ok()?;
                loop {
                    values.push(stream.next().await.ok()?);
                    let now = Instant::now();
                    times = Some((times.map_or(now, |(first, _)| first), now));
                }
            };
            let timeout = async {
                stellarator::sleep(SAMPLE_TIME).await;
                None::<()>
            };
            futures_lite::future::race(receive, timeout).await;
            let rate = times.map_or(0.0, |(first, last)| {
                (values.len() - 1) as f32 / (last - first).as_secs_f32().max(1e-3)
            });
            Samples { values, rate }
        })
    })
}

#[derive(Default)]
struct Report {
    failures: Vec<&'static str>,
    warnings: Vec<&'static str>,
}

impl Report {
    fn check(&mut self, ok: bool, name: &'static str, detail: String) {
        if ok {
            println!("[{}] {name}: {detail}", Color::Green.paint("PASS"));
        } else {
            println!("[{}] {name}: {detail}", Color::Red.paint("FAIL"));
            self.failures.push(name);
        }
    }

    fn warn_unless(&mut self, ok: bool, name: &'static str, detail: String) {
        if ok {
            return self.check(true, name, detail);
        }
        println!("[{}] {name}: {detail}", Color::Yellow.paint("WARN"));
        self.warnings.push(name);
    }

    fn info(&self, name: &str, detail: &str) {
        println!("[INFO] {name}: {detail}");
    }
}

/// Runs a command and returns what it printed, or nothing if it failed.
fn output(command: &str) -> Option<String> {
    let output = Command::new("sh").arg("-c").arg(command).output().ok()?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    output.status.success().then_some(text)
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Roll and pitch in degrees, of a body to NED quaternion (xyzw)
fn roll_pitch([x, y, z, w]: [f32; 4]) -> [f32; 2] {
    let roll = (2.0 * (w * x + y * z)).atan2(1.0 - 2.0 * (x * x + y * y));
    let pitch = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0).asin();
    [roll.to_degrees(), pitch.to_degrees()]
}

/// Prints the findings. True if nothing failed.
pub fn run() -> bool {
    let mut report = Report::default();
    println!(
        "Sampling for {} s. Keep the stack still.",
        SAMPLE_TIME.as_secs()
    );
    let imu = sample::<Imu>();
    let housekeeping = sample::<Housekeeping>();
    let mcu = sample::<Mcu>();
    let mekf = sample::<Mekf>();
    let soc = sample::<Soc>();
    let imx6_imu = sample::<Imx6Imu>();
    let imx6_ins = sample::<Imx6Ins>();
    let imx6_env = sample::<Imx6Env>();
    let imu = imu.join().unwrap();
    let housekeeping = housekeeping.join().unwrap();
    let mcu = mcu.join().unwrap();
    let mekf = mekf.join().unwrap();
    let soc = soc.join().unwrap();
    let imx6_imu = imx6_imu.join().unwrap();
    let imx6_ins = imx6_ins.join().unwrap();
    let imx6_env = imx6_env.join().unwrap();

    check_orin(&mut report, &soc);
    check_carrier(&mut report);

    let imx6 = match (mcu.values.first(), mcu.values.last()) {
        (Some(first), Some(last)) => {
            check_mcu(&mut report, first, last, mcu.rate);
            check_housekeeping(&mut report, &housekeeping);
            check_imu(&mut report, &imu, &mekf);
            let fitted = last.devices & device::IMX6_FITTED != 0;
            if fitted {
                check_imx6(
                    &mut report,
                    &imx6_imu,
                    &imx6_ins,
                    &imx6_env,
                    &mekf,
                    &housekeeping,
                );
            } else {
                report.info("IMX-6", "none has answered: not fitted, or dead");
            }
            check_links(&mut report, last);
            if fitted { "fitted" } else { "absent" }
        }
        _ => {
            report.check(
                false,
                "STM32",
                "no records in Elodin-DB. See journalctl -u sensor-fw-flash -u serial-bridge"
                    .into(),
            );
            "unknown"
        }
    };

    let result = if report.failures.is_empty() {
        "pass"
    } else {
        "fail"
    };
    println!(
        "STACK_CHECK={result} imx6={imx6} failed=[{}] warnings=[{}]",
        report.failures.join(", "),
        report.warnings.join(", ")
    );
    report.failures.is_empty()
}

fn check_orin(report: &mut Report, soc: &Samples<Soc>) {
    let failed = output("systemctl --failed --plain --no-legend | cut -d' ' -f1 | tr '\n' ' '");
    report.check(
        failed.as_deref() == Some(""),
        "Services",
        match failed.as_deref() {
            Some("") => "none failed".into(),
            units => format!("failed: {}", units.unwrap_or("systemctl does not work")),
        },
    );

    let root = output("findmnt -no SOURCE /").unwrap_or_default();
    report.check(
        root.starts_with("/dev/nvme"),
        "NVMe",
        format!("root is on {root}"),
    );

    let flashed = output("systemctl is-active sensor-fw-flash").unwrap_or("inactive".into());
    report.check(
        flashed == "active",
        "STM32 flashing",
        format!("sensor-fw-flash is {flashed}"),
    );

    let zones = soc.values.last().map(|soc| soc.thermal_zones);
    let hottest = zones.into_iter().flatten().fold(f32::NAN, f32::max);
    report.check(
        hottest < 85.0 && soc.rate > 0.5,
        "Orin temperature",
        format!("{hottest:.1} C in the hottest zone, {:.1} Hz", soc.rate),
    );

    let rpm = output("cat $(grep -l pwm_tach /sys/class/hwmon/*/name | xargs dirname)/rpm");
    let rpm: u32 = rpm.and_then(|rpm| rpm.parse().ok()).unwrap_or(0);
    report.warn_unless(rpm > 0, "Fan", format!("{rpm} rpm"));

    let networks = output(
        "test -e /sys/class/net/wlan0 && iwctl station wlan0 scan; sleep 4; \
         iwctl station wlan0 get-networks | tail -n +5 | grep -c '[^[:space:]]'",
    );
    let networks: u32 = networks.and_then(|n| n.parse().ok()).unwrap_or(0);
    report.warn_unless(
        networks > 0,
        "Wi-Fi",
        format!("{networks} networks in range"),
    );

    let speed: Option<i32> =
        output("cat /sys/class/net/enP8p1s0/speed").and_then(|speed| speed.parse().ok());
    match speed {
        Some(speed) if speed > 0 => report.check(
            speed >= 1000,
            "Ethernet",
            format!("link up at {speed} Mbit/s"),
        ),
        _ => report.info(
            "Ethernet",
            "no link. Needs a cable on the flight controller's J3",
        ),
    }
}

fn check_carrier(report: &mut Report) {
    // TCAL9539 inputs. Port 0: fault flags of the fan, cameras and USB-C1 on the odd bits.
    // Port 1: power good of 5 V, 3.3 V and standby on bits 1 to 3.
    let ports = output("i2ctransfer -f -y 1 w1@0x74 0x00 r2").unwrap_or("no reply".into());
    let bytes: Vec<u8> = ports
        .split(' ')
        .filter_map(|byte| u8::from_str_radix(byte.trim_start_matches("0x"), 16).ok())
        .collect();
    let ok = matches!(bytes[..], [flags, good] if flags & 0xAA == 0xAA && good & 0x0E == 0x0E);
    report.check(
        ok,
        "Carrier rails",
        format!("fault and power-good flags {ports}"),
    );

    for (name, address) in [
        ("USB-C0 PD controller", "0x20"),
        ("USB-C3 PD controller", "0x21"),
    ] {
        // The mode register reads "APP " once the configuration EEPROM has loaded
        let mode = output(&format!("i2ctransfer -f -y 1 w1@{address} 0x03 r5"));
        let ok = mode.as_deref() == Some("0x04 0x41 0x50 0x50 0x20");
        let detail = if ok {
            "running its configuration".into()
        } else {
            format!("mode {mode:?}")
        };
        report.check(ok, name, detail);
    }
}

fn check_mcu(report: &mut Report, first: &Mcu, last: &Mcu, rate: f32) {
    let missed = last.missed_frames - first.missed_frames;
    let dropped = last.dropped_frames - first.dropped_frames;
    report.check(
        last.uptime_ms > first.uptime_ms && missed == 0 && dropped == 0 && rate > 0.5,
        "USB link",
        format!(
            "{missed} frames missed, {dropped} dropped, STM32 up {} s",
            last.uptime_ms / 1000
        ),
    );
    for (name, bit) in [
        ("BMM350 magnetometer", device::BMM350),
        ("BMP581 barometer", device::BMP581),
        ("BMI270 on I2C", device::BMI270_I2C),
        ("BMI270 on SPI", device::BMI270_SPI),
        ("F-RAM", device::FRAM),
        ("ExpressLRS receiver", device::ELRS),
    ] {
        let ok = last.devices & bit != 0;
        report.check(
            ok,
            name,
            if ok { "works" } else { "does not answer" }.into(),
        );
    }
    let card = last.devices & device::SD_CARD != 0;
    report.info(
        "microSD",
        if card {
            "card in use"
        } else {
            "no card in use"
        },
    );
}

fn check_housekeeping(report: &mut Report, housekeeping: &Samples<Housekeeping>) {
    let Some(h) = housekeeping.values.last() else {
        return report.check(false, "Housekeeping", "no records".into());
    };
    report.check(
        (8.0..12.0).contains(&housekeeping.rate),
        "Housekeeping",
        format!("{:.1} Hz", housekeeping.rate),
    );
    report.check(
        (8.0..21.0).contains(&h.vin),
        "Input voltage",
        format!(
            "{:.2} V, battery {:.2} V, 5 V AUX {:.3} A",
            h.vin, h.vbat, h.aux_current
        ),
    );
    report.check(
        (2.0..3.6).contains(&h.rtc_vbat),
        "RTC backup cell",
        format!("{:.2} V", h.rtc_vbat),
    );
    report.check(
        (0.0..85.0).contains(&h.cpu_temp) && (0.0..85.0).contains(&h.baro_temp),
        "Board temperature",
        format!("STM32 {:.1} C, barometer {:.1} C", h.cpu_temp, h.baro_temp),
    );
    report.check(
        (70_000.0..110_000.0).contains(&h.baro),
        "Air pressure",
        format!("{:.1} hPa", h.baro / 100.0),
    );
    report.check(
        (1.0..100.0).contains(&h.soc_temp),
        "Orin data on the STM32",
        format!("it has the Orin at {:.1} C", h.soc_temp),
    );
}

fn check_imu(report: &mut Report, imu: &Samples<Imu>, mekf: &Samples<Mekf>) {
    let (accel, gyro, mag) = (
        imu.mean(|s| s.accel),
        imu.mean(|s| s.gyro),
        imu.mean(|s| s.mag),
    );
    report.check(
        imu.rate > 600.0 && (0.95..1.05).contains(&norm(&accel)) && norm(&gyro) < 3.0,
        "BMI270 data",
        format!(
            "{:.0} Hz, |a| {:.3} g, |w| {:.2} deg/s",
            imu.rate,
            norm(&accel),
            norm(&gyro)
        ),
    );
    report.check(
        (5.0..2000.0).contains(&norm(&mag)),
        "BMM350 data",
        format!("|B| {:.0} uT", norm(&mag)),
    );
    let q = mekf.mean(|s| s.q_hat.map(|x| x as f32));
    let [roll, pitch] = roll_pitch(q);
    report.check(
        mekf.rate > 600.0 && (0.98..1.02).contains(&norm(&q)),
        "Attitude filter",
        format!("{:.0} Hz, roll {roll:.1}, pitch {pitch:.1} deg", mekf.rate),
    );
}

fn check_imx6(
    report: &mut Report,
    imu: &Samples<Imx6Imu>,
    ins: &Samples<Imx6Ins>,
    env: &Samples<Imx6Env>,
    mekf: &Samples<Mekf>,
    housekeeping: &Samples<Housekeeping>,
) {
    let (accel, gyro) = (imu.mean(|s| s.accel), imu.mean(|s| s.gyro));
    report.check(
        imu.rate > 190.0 && (0.98..1.02).contains(&norm(&accel)) && norm(&gyro) < 1.0,
        "IMX-6 IMU",
        format!(
            "{:.0} Hz, |a| {:.3} g, |w| {:.2} deg/s",
            imu.rate,
            norm(&accel),
            norm(&gyro)
        ),
    );

    const CRITICAL: u32 = 0x8000_0000;
    const SATURATION: u32 = 0x0000_0F00;
    let status = ins.values.iter().fold(0, |all, s| all | s.hdw_status);
    report.check(
        !ins.values.is_empty() && status & (CRITICAL | SATURATION) == 0,
        "IMX-6 status",
        format!("hdwStatus {status:#010x}"),
    );

    let here = roll_pitch(ins.mean(|s| s.q_hat));
    let filter = roll_pitch(mekf.mean(|s| s.q_hat.map(|x| x as f32)));
    let apart = (here[0] - filter[0]).abs().max((here[1] - filter[1]).abs());
    report.check(
        ins.rate > 190.0 && apart < 3.0,
        "IMX-6 attitude",
        format!(
            "{:.0} Hz, roll {:.1}, pitch {:.1} deg, {apart:.1} deg from the filter",
            ins.rate, here[0], here[1]
        ),
    );

    let baro = env.mean(|s| [s.baro])[0];
    let difference = baro - housekeeping.mean(|s| [s.baro])[0];
    let mag = norm(&env.mean(|s| s.mag));
    report.check(
        env.rate > 8.0 && difference.abs() < 500.0 && (5.0..2000.0).contains(&mag),
        "IMX-6 barometer and magnetometer",
        format!(
            "{:.1} hPa, {:.1} hPa from the BMP581, |B| {mag:.0} uT",
            baro / 100.0,
            difference / 100.0
        ),
    );
}

/// The links between the boards that carry no data yet.
fn check_links(report: &mut Report, before: &Mcu) {
    // sensor-fw toggles the line once a second
    let edges = output("timeout 5 gpiomon --num-events=3 gpiochip0 85").map(|e| e.lines().count());
    report.check(
        edges == Some(3),
        "Interrupt line",
        format!("{} of 3 edges in 5 s", edges.unwrap_or(0)),
    );

    let reply = output("printf 12345678 | spi-pipe -d /dev/spidev0.0 -s 1000000 -b 8 -n 1");
    report.check(
        reply.as_deref() == Some("ALEPH-H7"),
        "SPI",
        format!(
            "the STM32 answered {}",
            reply.as_deref().unwrap_or("nothing")
        ),
    );

    // sensor-fw broadcasts a DroneCAN NodeStatus (341) as node 1, once a second. Answer as node 2.
    let was_down = output("ip link show can0 | grep -q 'state DOWN'").is_some();
    if was_down {
        output("ip link set can0 up type can bitrate 1000000");
    }
    let heard = output("timeout 4 candump -n 2 can0,05015501:1FFFFFFF").map(|f| f.lines().count());
    output("for i in 1 2 3; do cansend can0 05015502#00000000000000C0; sleep 0.2; done");
    thread::sleep(Duration::from_secs(2));
    if was_down {
        output("ip link set can0 down");
    }
    let after = sample::<Mcu>().join().unwrap();
    let after = after.values.last().unwrap_or(before);
    let received = after.can_rx - before.can_rx;
    report.check(
        heard == Some(2) && received >= 3,
        "CAN",
        format!(
            "the Orin heard {} of 2 frames, the STM32 {received} of 3",
            heard.unwrap_or(0)
        ),
    );
    report.check(
        after.spi_rx > before.spi_rx,
        "SPI, seen from the STM32",
        format!("{} transfers", after.spi_rx - before.spi_rx),
    );
}
