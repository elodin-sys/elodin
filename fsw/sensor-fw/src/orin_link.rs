//! The USB link to the Orin. Carries the records of the `blackbox` crate, both ways.

use heapless::{Deque, Vec};
use zerocopy::{FromBytes, Immutable, IntoBytes};

use crate::blackbox::{HEADER_LEN, MAGIC, SocRecord, VERSION, kind};
use crate::usb_serial::UsbSerial;

const MAX_FRAME: usize = 128;

pub enum Received {
    Gpio([bool; 4]),
    Soc(SocRecord),
}

pub struct OrinLink<'a> {
    usb: UsbSerial<'a>,
    tx: Deque<u8, 4096>,
    rx: Vec<u8, MAX_FRAME>,
    sequence: u8,
    pub dropped_frames: u32,
}

impl<'a> OrinLink<'a> {
    pub fn new(usb: UsbSerial<'a>) -> Self {
        Self {
            usb,
            tx: Deque::new(),
            rx: Vec::new(),
            sequence: 0,
            dropped_frames: 0,
        }
    }

    pub fn write_record<R: IntoBytes + Immutable>(&mut self, kind: u8, record: &R) {
        self.sequence = self.sequence.wrapping_add(1);
        self.write_frame(kind, self.sequence, record.as_bytes());
    }

    pub fn write_log(&mut self, message: &[u8]) {
        self.write_frame(kind::LOG, 0, message);
    }

    fn write_frame(&mut self, kind: u8, tag: u8, payload: &[u8]) {
        if !self.usb.is_open() {
            return;
        }
        let mut frame = Vec::<u8, MAX_FRAME>::new();
        let fits = frame
            .extend_from_slice(&[MAGIC[0], MAGIC[1], VERSION, kind, tag])
            .and_then(|_| frame.extend_from_slice(payload));
        let mut encoded = [0u8; MAX_FRAME + 2];
        let len = cobs::encode(&frame, &mut encoded) + 1; // the next byte is the zero that ends it
        // Whole frames only: a cut one would cost the Orin the next one too.
        if fits.is_err() || self.tx.capacity() - self.tx.len() < len {
            self.dropped_frames += 1;
            return;
        }
        for &byte in &encoded[..len] {
            let _ = self.tx.push_back(byte);
        }
    }

    /// Moves bytes both ways. Call it on every pass of the main loop.
    pub fn poll(&mut self, mut on_received: impl FnMut(Received)) {
        self.usb.poll();
        if !self.usb.is_open() {
            self.tx.clear();
        }
        while let Ok(n) = self.usb.write(self.tx.as_slices().0)
            && n > 0
        {
            for _ in 0..n {
                self.tx.pop_front();
            }
        }

        let mut buf = [0u8; 64];
        let n = self.usb.read(&mut buf).unwrap_or(0);
        for &byte in &buf[..n] {
            if byte != 0 {
                if self.rx.push(byte).is_err() {
                    self.rx.clear();
                }
                continue;
            }
            if let Some(received) = decode(&mut self.rx) {
                on_received(received);
            }
            self.rx.clear();
        }
    }
}

fn decode(frame: &mut [u8]) -> Option<Received> {
    let len = cobs::decode_in_place(frame).ok()?;
    let (header, payload) = frame[..len].split_at_checked(HEADER_LEN)?;
    if header[..2] != MAGIC || header[2] != VERSION {
        return None;
    }
    match header[3] {
        kind::GPIO => {
            let states: [u8; 4] = payload.try_into().ok()?;
            Some(Received::Gpio(states.map(|state| state != 0)))
        }
        kind::SOC => Some(Received::Soc(SocRecord::read_from_bytes(payload).ok()?)),
        _ => None,
    }
}
