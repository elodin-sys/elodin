# Aleph Blinky Bare Metal C Firmware

Simple LED blink firmware for Aleph written in bare metal C.

## Build + Flash

```bash
# Build firmware.elf (downloads toolchain automatically)
./build.sh

# Use system toolchain instead
./build.sh --system

# Flash using openocd
../openocd/flash.sh firmware.elf
```

## Aleph Deploy Flow

The Aleph NixOS configuration packages this firmware as `firmware.elf` and
`firmware.bin`, deploys it to the Orin NX, and flashes it with the
`c-blinky-flash` systemd unit during `./deploy.sh`.

`flash-mcu` resets the STM32 into its ROM bootloader with `BOOT0` and `NRST` (carrier
GPIO9 and GPIO11), and writes `firmware.bin` over `/dev/ttyTHS1` with `stm32flash`.

After flashing, `c-blinky` emits COBS-framed UART log messages on the
board-to-board link. `serial-bridge` forwards those messages into Elodin-DB on
the `aleph.stm32.log` stream, which can be viewed in an Editor
`log_stream` pane.

## Clock Configuration

- **HSE**: 24MHz external oscillator
- **PLL1**: 24MHz ÷ 3 × 100 ÷ 2 = 400MHz (SYSCLK)
- **Power**: LDO enabled, SMPS disabled

## Runtime Behavior

- Boots the STM32H7 from the Orin-deployed payload after UART-bootloader flashing
- Toggles the red LED every 500ms
- Emits `c-blinky boot`, `LED: ON`, and `LED: OFF` log lines at `INFO` level
