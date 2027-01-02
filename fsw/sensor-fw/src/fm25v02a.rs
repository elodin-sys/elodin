//! FM25V02A F-RAM on SPI4. Nothing is stored in it yet, so this only checks that it answers.

use hal::gpio::Pin;
use hal::pac;
use hal::spi::{BaudRate, Spi, SpiConfig};

const READ_ID: u8 = 0x9F;
// The last byte also holds the die revision in its low bits
const ID: [u8; 8] = [0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0xC2, 0x22];

pub fn is_present(spi4: pac::SPI4, mut cs: Pin) -> bool {
    let mut spi = Spi::new(spi4, SpiConfig::default(), BaudRate::Div32);
    let mut buf = [0u8; 9];
    buf[0] = READ_ID;
    cs.set_low();
    let result = spi.transfer(&mut buf);
    cs.set_high();
    result.is_ok() && buf[1..] == ID
}
