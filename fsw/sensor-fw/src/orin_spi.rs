//! SPI1, where the Orin is the controller. Answers every transfer with a signature, so that the
//! Orin can check the link. Nothing else uses it yet.

use hal::gpio::Pin;
use hal::pac;

const SIGNATURE: [u8; 8] = *b"ALEPH-H7";

pub struct OrinSpi {
    regs: pac::SPI1,
    cs: Pin,
    pub transfers: u32,
}

impl OrinSpi {
    pub fn new(regs: pac::SPI1, cs: Pin, rcc: &pac::RCC) -> Self {
        rcc.apb2enr.modify(|_, w| w.spi1en().set_bit());
        rcc.apb2rstr.modify(|_, w| w.spi1rst().set_bit());
        rcc.apb2rstr.modify(|_, w| w.spi1rst().clear_bit());
        // The reset value of CFG2 is what we want: peripheral, mode 0, hardware chip select
        regs.cfg1.modify(|_, w| w.dsize().bits(7));
        let spi = Self {
            regs,
            cs,
            transfers: 0,
        };
        spi.arm();
        spi
    }

    /// Empties both FIFOs and queues the signature.
    fn arm(&self) {
        self.regs.cr1.modify(|_, w| w.spe().clear_bit());
        self.regs
            .ifcr
            .write(|w| w.udrc().set_bit().ovrc().set_bit());
        self.regs.cr1.modify(|_, w| w.spe().set_bit());
        for word in SIGNATURE.as_chunks::<4>().0 {
            // A 32-bit write queues four 8-bit frames
            let word = u32::from_le_bytes(*word);
            self.regs.txdr.write(|w| w.txdr().bits(word));
        }
    }

    pub fn poll(&mut self) {
        let status = self.regs.sr.read();
        let started = status.rxwne().bit_is_set() || status.rxplvl().bits() != 0;
        if started && self.cs.is_high() {
            self.transfers += 1;
            self.arm();
        }
    }
}
