//! Deterministic live-stick sequences for the two hosts. Time starts at handover.
use crate::input::{Mode, NEUTRAL, Sticks};
use std::io;

#[derive(Debug, Clone, Copy)]
pub enum Script {
    Neutral,
    Roll,
    Pitch,
    Throttle,
    Yaw,
    Flyby,
    Modes,
    Aerobatics,
}

impl Script {
    pub fn parse(value: &str) -> io::Result<Option<Self>> {
        match value {
            "" => Ok(None),
            "neutral" => Ok(Some(Self::Neutral)),
            "roll" => Ok(Some(Self::Roll)),
            "pitch" => Ok(Some(Self::Pitch)),
            "throttle" => Ok(Some(Self::Throttle)),
            "yaw" => Ok(Some(Self::Yaw)),
            "flyby" => Ok(Some(Self::Flyby)),
            "modes" => Ok(Some(Self::Modes)),
            "aerobatics" => Ok(Some(Self::Aerobatics)),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unknown ELODIN_RC_JET_SCRIPT={value}"),
            )),
        }
    }

    pub fn at(self, tick: u64) -> (Sticks, Mode) {
        let mut sticks = NEUTRAL;
        // Zero is the first live FBWA tick. No wall clock or device state in a trace.
        let seconds = tick as f64 / 300.0;
        let pulse = if (2.0..3.0).contains(&seconds) {
            0.20
        } else {
            0.0
        };
        match self {
            Self::Modes => return modes(tick),
            Self::Aerobatics => return aerobatics(tick),
            Self::Neutral => (),
            Self::Roll => sticks[0] = pulse,
            Self::Pitch => sticks[1] = pulse,
            Self::Throttle => sticks[2] += pulse,
            Self::Yaw => sticks[3] = pulse,
            Self::Flyby => {
                let ramp =
                    |start: f64, end: f64| (seconds - start).min(end - seconds).clamp(0.0, 1.0);
                sticks[0] = 0.45 * ramp(4.0, 13.0);
                sticks[1] = -0.12 * ramp(15.0, 20.0);
            }
        }
        (sticks, Mode::Fbwa)
    }
}

fn modes(tick: u64) -> (Sticks, Mode) {
    let mut sticks = NEUTRAL;
    // All six directed transitions, two very short selections, and a
    // repeated switch. Maintain a small stick offset through the first.
    if (450..750).contains(&tick) {
        sticks[0] = 0.04;
    }
    // After the final MANUAL confirmation, check both servo stops on
    // each axis independently. These are deliberately out-of-trim inputs.
    if (6000..6900).contains(&tick) {
        let axis = [0, 1, 3][((tick - 6000) / 300) as usize];
        sticks[axis] = match tick % 300 {
            0..90 => 1.0,
            90..180 => -1.0,
            _ => 0.0,
        };
    }
    let mode = match tick {
        600..1200 | 3000..3600 | 4200..4230 | 4800..5400 => Mode::Acro,
        1200..1800 | 2400..3000 | 4230..4260 | 5400.. => Mode::Manual,
        _ => Mode::Fbwa,
    };
    (sticks, mode)
}

fn aerobatics(tick: u64) -> (Sticks, Mode) {
    let mut sticks = NEUTRAL;
    // Enter each mode before the manoeuvre. Leave the throttle at trim.
    if (1500..2190).contains(&tick) || (4050..4300).contains(&tick) {
        sticks[0] = 1.0;
    }
    let mode = match tick {
        990..2250 => Mode::Acro,
        3450..4650 => Mode::Manual,
        _ => Mode::Fbwa,
    };
    (sticks, mode)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_trace_uses_live_ticks_only() {
        for (script, axis) in [
            (Script::Roll, 0),
            (Script::Pitch, 1),
            (Script::Throttle, 2),
            (Script::Yaw, 3),
        ] {
            let mut expected = NEUTRAL;
            expected[axis] += 0.2;
            assert_eq!(script.at(599).0, NEUTRAL);
            assert_eq!(script.at(600).0, expected);
            assert_eq!(script.at(899).0, expected);
            assert_eq!(script.at(900).0, NEUTRAL);
        }
        assert_eq!(Script::Flyby.at(1200).0, NEUTRAL);
        assert_eq!(Script::Flyby.at(1350).0[0], 0.225);
        assert_eq!(Script::Flyby.at(2400).0[0], 0.45);
        assert_eq!(Script::Flyby.at(3900).0, NEUTRAL);
        assert!(Script::Flyby.at(5100).0[1] < 0.0);
        assert_eq!(Script::Flyby.at(6000).0, NEUTRAL);
    }

    #[test]
    fn manual_and_scripted_input_are_exclusive() {
        assert!(Script::parse("").unwrap().is_none());
        assert_eq!(
            Script::parse("neutral").unwrap().unwrap().at(900).0,
            NEUTRAL
        );
        assert!(Script::parse("typo").is_err());
    }

    #[test]
    fn scripts_start_assisted_then_request_the_selected_mode() {
        for name in ["modes", "aerobatics"] {
            let script = Script::parse(name).unwrap().unwrap();
            assert_eq!(script.at(0), (NEUTRAL, Mode::Fbwa));
            assert_eq!(script.at(1100).1, Mode::Acro);
            assert_eq!(
                script.at(3500).1,
                if name == "modes" {
                    Mode::Acro
                } else {
                    Mode::Manual
                }
            );
        }
    }
}
