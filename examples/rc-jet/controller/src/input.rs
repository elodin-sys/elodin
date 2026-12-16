//! Merge live input at 100 Hz. A maintained transmitter switch always wins.

use crate::radio::Radio;
use device_query::{DeviceQuery, DeviceState, Keycode};
use gilrs::{Axis, Button, Gilrs};

/// Positive commands mean right bank, nose up, more thrust, and yaw right.
pub type Sticks = [f64; 4];
/// The demo starts in moving trim. The pilot inherits its cruise throttle.
pub const NEUTRAL: Sticks = [0.0, 0.0, 0.21317, 0.0];

/// ArduPlane custom_mode values, shared with the SITL hook.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(u8)]
pub enum Mode {
    #[default]
    Fbwa = 5,
    Acro = 4,
    Manual = 0,
}

fn gamepad([lx, ly, rx, ry]: Sticks, mode1: bool) -> Sticks {
    let (pitch, throttle) = if mode1 { (ly, ry) } else { (ry, ly) };
    let deadzone = |x: f64| x.signum() * ((x.abs() - 0.1) / 0.9).clamp(0.0, 1.0);
    [
        deadzone(rx),
        -deadzone(pitch),
        ((throttle + 1.0) * 0.5).clamp(0.0, 1.0),
        deadzone(lx),
    ]
}

struct Pilot {
    key_ramps: Sticks,
    throttle: f64,
    throttle_engaged: bool,
    pad_anchor: Option<f64>,
    radio_active: bool,
    buttons: [bool; 2],
    mode: Mode,
    last: Sticks,
}

impl Default for Pilot {
    fn default() -> Self {
        Self {
            key_ramps: [0.; 4],
            throttle: NEUTRAL[2],
            throttle_engaged: false,
            pad_anchor: None,
            radio_active: false,
            buttons: [false; 2],
            mode: Mode::Fbwa,
            last: NEUTRAL,
        }
    }
}

impl Pilot {
    fn keyboard(&mut self, keys: &[Keycode]) -> Sticks {
        let held = |key| keys.contains(&key);
        let difference = |a: bool, b: bool| f64::from(u8::from(a)) - f64::from(u8::from(b));
        let directions = [
            difference(held(Keycode::Right), held(Keycode::Left)),
            difference(held(Keycode::Down), held(Keycode::Up)),
            difference(held(Keycode::W), held(Keycode::S)),
            difference(
                held(Keycode::E) || held(Keycode::D),
                held(Keycode::Q) || held(Keycode::A),
            ),
        ];
        // Forty samples to full travel. A new direction starts with a fine tap.
        for i in [0, 1, 3] {
            let dir = directions[i];
            self.key_ramps[i] = dir * ((dir * self.key_ramps[i]).max(0.) + 0.025).min(1.);
        }
        self.key_ramps[2] = (self.throttle + 0.01 * directions[2]).clamp(0., 1.);
        self.key_ramps
    }

    fn update(
        &mut self,
        keys: &[Keycode],
        pad: Option<(Sticks, bool)>,
        radio: Option<(Sticks, Mode)>,
    ) {
        let buttons = [keys.contains(&Keycode::F6), pad.is_some_and(|(_, rb)| rb)];
        let pressed = buttons
            .iter()
            .zip(self.buttons)
            .any(|(&new, old)| new && !old);
        self.buttons = buttons;
        if self.radio_active != radio.is_some() {
            self.radio_active = radio.is_some();
            self.throttle_engaged = false;
            self.pad_anchor = None;
            self.key_ramps = [0.; 4];
            if !self.radio_active {
                // Preserve the last actual throttle, including any smoothing.
                self.throttle = self.last[2];
                self.last = [0., 0., self.throttle, 0.];
                self.mode = Mode::Fbwa;
                return;
            }
        }
        let mut command = if self.radio_active {
            [0., 0., self.throttle, 0.]
        } else {
            self.keyboard(keys)
        };
        let analog = if let Some((sticks, mode)) = radio {
            self.mode = mode;
            Some(sticks)
        } else {
            if pressed {
                self.mode = match self.mode {
                    Mode::Fbwa => Mode::Acro,
                    Mode::Acro => Mode::Manual,
                    Mode::Manual => Mode::Fbwa,
                };
            }
            pad.map(|(sticks, _)| sticks)
        };
        if let Some(sticks) = analog {
            for i in [0, 1, 3] {
                if self.radio_active || sticks[i].abs() >= command[i].abs() {
                    command[i] = sticks[i];
                }
            }
            // Passing through an idle pad's position with W/S is not a pickup.
            // Measure movement from key release so even a slow sweep can take over.
            let near = (sticks[2] - command[2]).abs() <= 0.05;
            if self.radio_active {
                self.throttle_engaged |= near;
            } else if keys.contains(&Keycode::W) || keys.contains(&Keycode::S) {
                self.throttle_engaged = false;
                self.pad_anchor = Some(sticks[2]);
            } else {
                let anchor = *self.pad_anchor.get_or_insert(sticks[2]);
                self.throttle_engaged |= near && (sticks[2] - anchor).abs() > 0.01;
            }
            if self.throttle_engaged {
                command[2] = sticks[2];
            }
        } else {
            self.throttle_engaged = false;
            self.pad_anchor = None;
        }
        self.throttle = command[2];
        for (last, next) in self.last.iter_mut().zip(command) {
            *last += 0.3 * (next - *last);
        }
    }
}

pub struct InputReader {
    gilrs: Option<Gilrs>,
    keyboard: Option<DeviceState>,
    mode1: bool,
    radio: Option<Radio>,
    pilot: Pilot,
}

impl InputReader {
    pub fn new(mode1: bool) -> std::io::Result<Self> {
        Ok(Self {
            radio: Radio::configured()?,
            gilrs: Gilrs::new()
                .map_err(|err| eprintln!("Gamepad unavailable: {err}"))
                .ok(),
            keyboard: DeviceState::checked_new(),
            mode1,
            pilot: Pilot::default(),
        })
    }

    pub fn read(&mut self, tick: u64) -> (Sticks, Mode) {
        if tick.is_multiple_of(3) {
            let radio = self.radio.as_mut().and_then(Radio::read);
            let pad = self.gilrs.as_mut().and_then(|gilrs| {
                while gilrs.next_event().is_some() {}
                let (_, pad) = gilrs.gamepads().find(|(_, pad)| pad.is_connected())?;
                let axes = [
                    Axis::LeftStickX,
                    Axis::LeftStickY,
                    Axis::RightStickX,
                    Axis::RightStickY,
                ];
                let sticks = gamepad(axes.map(|axis| f64::from(pad.value(axis))), self.mode1);
                Some((sticks, pad.is_pressed(Button::RightTrigger)))
            });
            let keys = self
                .keyboard
                .as_ref()
                .map(DeviceState::get_keys)
                .unwrap_or_default();
            self.pilot.update(&keys, pad, radio);
        }
        (self.pilot.last, self.pilot.mode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stick_modes_and_directions_are_normalized() {
        assert_eq!(gamepad([1.0, 1.0, 1.0, -1.0], false), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(gamepad([1.0, -1.0, 1.0, 1.0], true), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(gamepad([0.05, -1.0, -0.05, 0.05], false), [0.0; 4]);
    }

    #[test]
    fn keyboard_taps_full_travel_and_release() {
        let mut p = Pilot::default();
        let keys = [Keycode::Right, Keycode::Down, Keycode::D, Keycode::W];
        for i in 1..=50 {
            p.update(&keys, None, None);
            for axis in [0, 1, 3] {
                if i == 1 {
                    assert!((0.0..0.01).contains(&p.last[axis]));
                }
                if i == 40 {
                    assert_eq!(p.key_ramps[axis], 1.);
                }
            }
        }
        assert!(p.last[0] > 0.998);
        assert!((p.throttle - NEUTRAL[2] - 0.50).abs() < 1e-8);
        p.update(&[], None, None);
        assert!((0.69..0.71).contains(&p.last[0]));
        for _ in 0..50 {
            p.update(
                &[Keycode::Left, Keycode::Up, Keycode::Q, Keycode::S],
                None,
                None,
            );
        }
        assert!(p.last[0] < -0.998 && p.last[1] < -0.998 && p.last[3] < -0.998);
    }

    #[test]
    fn keyboard_can_cross_an_idle_pad_and_reclaim_throttle_after_pickup() {
        let mut p = Pilot::default();
        let pad = |throttle| Some(([0., 0., throttle, 0.], false));
        for (key, end) in [(Keycode::W, 1.), (Keycode::S, 0.)] {
            for _ in 0..130 {
                p.update(&[key], pad(0.5), None);
            }
            assert_eq!(p.throttle, end);
            assert!((p.last[2] - end).abs() < 1e-5);
            assert!(!p.throttle_engaged);
        }
        for _ in 0..48 {
            p.update(&[Keycode::W], pad(0.5), None);
        }
        p.update(&[], pad(0.5), None);
        assert!(!p.throttle_engaged);
        assert!((p.throttle - 0.48).abs() < 1e-8);
        p.update(&[], pad(0.48), None);
        assert!(p.throttle_engaged);
        p.update(&[], pad(0.7), None);
        assert_eq!(p.throttle, 0.7);
        p.update(&[Keycode::S], pad(0.68), None);
        p.update(&[], pad(0.68), None);
        assert!(!p.throttle_engaged);
        assert!((p.throttle - 0.69).abs() < 1e-8);
    }

    #[test]
    fn buttons_trigger_once_per_press() {
        let mut p = Pilot::default();
        for _ in 0..30 {
            p.update(&[Keycode::F6], None, None);
            assert_eq!(p.mode, Mode::Acro);
        }
        for _ in 0..30 {
            p.update(&[], Some((NEUTRAL, true)), None);
            assert_eq!(p.mode, Mode::Manual);
        }
        p.update(&[], None, None);
        p.update(&[Keycode::F6], Some((NEUTRAL, true)), None);
        assert_eq!(p.mode, Mode::Fbwa);
    }

    #[test]
    fn transmitter_wins_then_loss_centers_controls_and_rearms_pickup() {
        let mut p = Pilot::default();
        let pad = Some((gamepad([0.; 4], false), true));
        p.update(&[], pad, None);
        assert!(!p.throttle_engaged);
        p.update(&[], None, Some((NEUTRAL, Mode::Manual)));
        assert!(p.throttle_engaged);
        let high = [1., -1., 0.81, 1.];
        p.update(&[Keycode::F6], pad, Some((high, Mode::Manual)));
        assert_eq!(p.mode, Mode::Manual);
        let retained = p.last[2];
        p.update(&[Keycode::F6], pad, None);
        assert_eq!(p.mode, Mode::Fbwa);
        assert_eq!(p.last, [0., 0., retained, 0.]);
        p.update(&[Keycode::F6], pad, None);
        assert_eq!(p.mode, Mode::Fbwa);
        assert_eq!(p.last[2], retained);
        p.update(&[Keycode::W], None, Some((high, Mode::Acro)));
        assert_eq!(p.mode, Mode::Acro);
        assert!(!p.throttle_engaged);
        assert_eq!(p.last[2], retained);
    }
}
