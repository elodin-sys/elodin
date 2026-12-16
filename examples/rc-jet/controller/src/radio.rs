//! Linux joydev delivers all initial axis positions on open, even for a switch
//! that has not moved. Read the selected transmitter without a gamepad mapping.
use crate::input::{Mode, Sticks};
use std::{
    fs::File,
    io::{self, Read},
    path::PathBuf,
    time::{Duration, Instant},
};

#[derive(Clone, Copy)]
struct Axes([i16; 5]);

impl Axes {
    fn parse(spec: &str) -> io::Result<Self> {
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "ELODIN_RC_JET_AXES requires five distinct signed axis numbers (1–256), e.g. 1,-2,3,4,5",
            )
        };
        let mut axes = [0; 5];
        let mut fields = spec.split(',');
        for i in 0..5 {
            let axis: i16 = fields
                .next()
                .ok_or_else(invalid)?
                .trim()
                .parse()
                .map_err(|_| invalid())?;
            if !(1..=256).contains(&axis.unsigned_abs())
                || axes[..i].iter().any(|v: &i16| v.abs() == axis.abs())
            {
                return Err(invalid());
            }
            axes[i] = axis;
        }
        if fields.next().is_some() {
            return Err(invalid());
        }
        Ok(Self(axes))
    }
}

#[derive(Default)]
struct SwitchState {
    values: [Option<f64>; 5],
}

impl SwitchState {
    fn event(&mut self, event: [u8; 8], axes: Axes, monitor: bool) {
        // struct js_event (linux/joystick.h). Accept JS_EVENT_INIT | JS_EVENT_AXIS.
        if event[6] & !0x80 != 0x02 {
            return;
        }
        let axis = i16::from(event[7]) + 1;
        let raw = i16::from_ne_bytes([event[4], event[5]]);
        let value = (f64::from(raw) / 32767.0).clamp(-1., 1.);
        if let Some(i) = axes.0.iter().position(|a| a.abs() == axis) {
            self.values[i] = Some(value * f64::from(axes.0[i].signum()));
        }
        if monitor {
            print!("axis {axis:>3} {value:+.3}  ");
            if let Some(([r, p, t, y], mode)) = self.sample() {
                println!("roll {r:+.3}  pitch {p:+.3}  throttle {t:.3}  yaw {y:+.3}  {mode:?}");
            } else {
                println!("waiting for all five mapped axes");
            }
        }
    }

    fn sample(&self) -> Option<(Sticks, Mode)> {
        let [r, p, t, y, switch] = self.values;
        let mode = match switch? {
            v if v < -0.5 => Mode::Fbwa,
            v if v > 0.5 => Mode::Manual,
            _ => Mode::Acro,
        };
        Some(([r?, p?, (t? + 1.) / 2., y?], mode))
    }
}

pub struct Radio {
    path: PathBuf,
    axes: Axes,
    state: SwitchState,
    file: Option<File>,
    next_open: Instant,
    open_error: Option<io::ErrorKind>,
}

impl Radio {
    pub fn configured() -> io::Result<Option<Self>> {
        let Some(path) = std::env::var_os("ELODIN_RC_JET_RADIO") else {
            return Ok(None);
        };
        let spec = std::env::var("ELODIN_RC_JET_AXES").unwrap_or_else(|_| "1,2,3,4,5".into());
        Ok(Some(Self {
            path: path.into(),
            axes: Axes::parse(&spec)?,
            state: SwitchState::default(),
            file: None,
            next_open: Instant::now(),
            open_error: None,
        }))
    }

    fn open(&self) -> io::Result<File> {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(&self.path)
        }
        #[cfg(not(target_os = "linux"))]
        Err(io::ErrorKind::Unsupported.into())
    }

    // A poll on the controller's clock must never wait for physical input.
    fn poll(&mut self, monitor: bool) -> io::Result<()> {
        if self.file.is_none() {
            if Instant::now() < self.next_open {
                return Ok(());
            }
            self.next_open = Instant::now() + Duration::from_millis(250);
            self.file = Some(self.open()?);
            self.open_error = None;
            eprintln!("EdgeTX connected: {}", self.path.display());
        }
        let file = self.file.as_mut().unwrap();
        let mut event = [0; 8];
        for _ in 0..256 {
            match file.read(&mut event) {
                Ok(8) => self.state.event(event, self.axes, monitor),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
                Ok(_) => return Err(io::ErrorKind::UnexpectedEof.into()),
            }
        }
        Ok(())
    }

    pub fn read(&mut self) -> Option<(Sticks, Mode)> {
        if let Err(error) = self.poll(false) {
            if self.file.take().is_some() {
                eprintln!("EdgeTX disconnected: {error}");
                self.state = SwitchState::default();
            } else if self.open_error != Some(error.kind()) {
                eprintln!("Waiting for EdgeTX at {}: {error}", self.path.display());
                self.open_error = Some(error.kind());
            }
        }
        self.state.sample()
    }

    pub fn monitor() -> io::Result<()> {
        let mut radio = Self::configured()?.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "set ELODIN_RC_JET_RADIO to a Linux joystick such as /dev/input/js0",
            )
        })?;
        loop {
            radio.poll(true)?;
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(number: u8, value: i16, initial: bool) -> [u8; 8] {
        let [lo, hi] = value.to_ne_bytes();
        [0, 0, 0, 0, lo, hi, if initial { 0x82 } else { 2 }, number]
    }

    #[test]
    fn initial_switch_and_signed_mapping() {
        let axes = Axes::parse("2,-1,3,4,-6").unwrap();
        let mut state = SwitchState::default();
        for (index, value) in [i16::MIN, 32767, 0, -32767, 1000].into_iter().enumerate() {
            state.event(axis(index as u8, value, true), axes, false);
        }
        assert!(state.sample().is_none());
        state.event(axis(5, 32767, true), axes, false);
        assert_eq!(state.sample(), Some(([1., 1., 0.5, -1.], Mode::Fbwa)));
        state.event(axis(5, 0, false), axes, false);
        assert_eq!(state.sample().unwrap().1, Mode::Acro);
        state.event(axis(5, -32767, false), axes, false);
        assert_eq!(state.sample().unwrap().1, Mode::Manual);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn loss_discards_initial_state_before_reconnect() {
        use std::{io::Write, os::fd::OwnedFd, os::unix::net::UnixStream};
        let mut radio = Radio {
            path: PathBuf::new(),
            axes: Axes::parse("1,2,3,4,5").unwrap(),
            state: SwitchState::default(),
            file: None,
            next_open: Instant::now(),
            open_error: None,
        };
        // Exercise the same nonblocking poll and EOF paths as /dev/input/js*.
        for (position, expected) in [(32767, Mode::Manual), (0, Mode::Acro)] {
            let (reader, mut writer) = UnixStream::pair().unwrap();
            reader.set_nonblocking(true).unwrap();
            radio.file = Some(File::from(OwnedFd::from(reader)));
            for i in 0..4 {
                writer.write_all(&axis(i, 0, true)).unwrap();
            }
            assert_eq!(radio.read(), None);
            writer.write_all(&axis(4, position, true)).unwrap();
            assert_eq!(radio.read().unwrap().1, expected);
            assert_eq!(radio.read().unwrap().1, expected);
            drop(writer);
            assert_eq!(radio.read(), None);
            assert!(radio.file.is_none());
        }
    }

    #[test]
    fn invalid_mappings_are_rejected() {
        for bad in [
            "1,2,3,4",
            "1,2,3,4,5,6",
            "0,2,3,4,5",
            "1,-1,3,4,5",
            "-32768,2,3,4,5",
        ] {
            assert!(Axes::parse(bad).is_err(), "{bad}");
        }
    }
}
