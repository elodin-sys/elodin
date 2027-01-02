//! Runs on the STM32H747: `cargo test --test integration`
#![no_std]
#![no_main]

use heapless::Vec;
use sensor_fw::imx6::Parser;

/// A data packet as the IMX-6 sends it
fn packet(id: u8, payload: &[u8]) -> Vec<u8, 400> {
    let size = (payload.len() as u16).to_le_bytes();
    let mut packet = Vec::new();
    packet
        .extend_from_slice(&[0xEF, 0x49, 4, id, size[0], size[1]])
        .unwrap();
    packet.extend_from_slice(payload).unwrap();
    let (mut a, mut b) = (0u8, 0u8);
    for byte in &packet {
        a = a.wrapping_add(*byte);
        b = b.wrapping_add(a);
    }
    packet.extend_from_slice(&[a, b]).unwrap();
    packet
}

/// How many data packets the parser finds
fn count(parser: &mut Parser, bytes: &[u8]) -> usize {
    bytes.iter().filter(|byte| parser.push(**byte)).count()
}

#[defmt_test::tests]
mod tests {
    use super::{Parser, count, packet};
    use defmt::{assert, assert_eq};

    #[test]
    fn finds_a_packet_between_idle_bytes() {
        let mut parser = Parser::new();
        assert_eq!(count(&mut parser, &[0, 0, 0xEF, 0, 0xEF]), 0);
        assert_eq!(count(&mut parser, &packet(3, &[7; 40])), 1);
        let (id, data) = parser.packet();
        assert_eq!(id, 3);
        assert!(data == [7; 40]);
        assert_eq!(parser.errors, 0);
    }

    #[test]
    fn rejects_a_bad_checksum() {
        let mut parser = Parser::new();
        let mut bad = packet(3, &[7; 40]);
        bad[20] ^= 1;
        assert_eq!(count(&mut parser, &bad), 0);
        assert_eq!(parser.errors, 1);
        assert_eq!(count(&mut parser, &packet(3, &[7; 40])), 1);
    }

    #[test]
    fn recovers_after_a_truncated_packet() {
        let mut parser = Parser::new();
        assert_eq!(count(&mut parser, &packet(3, &[7; 40])[..30]), 0);
        // The cut packet swallows the start of the next one, and no more than that
        let found =
            count(&mut parser, &packet(3, &[7; 40])) + count(&mut parser, &packet(3, &[7; 40]));
        assert_eq!(found, 1);
    }

    #[test]
    fn rejects_an_impossible_size() {
        let mut parser = Parser::new();
        assert_eq!(count(&mut parser, &[0xEF, 0x49, 4, 3, 0xFF, 0xFF]), 0);
        assert_eq!(parser.errors, 1);
        assert_eq!(count(&mut parser, &packet(3, &[7; 40])), 1);
    }

    #[test]
    fn skips_a_packet_larger_than_the_buffer() {
        let mut parser = Parser::new();
        assert_eq!(count(&mut parser, &packet(12, &[9; 288])), 0);
        assert_eq!(count(&mut parser, &packet(3, &[7; 40])), 1);
        assert_eq!(parser.errors, 0);
    }
}
