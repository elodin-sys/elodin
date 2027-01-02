# Debug probe firmware

Bare-metal firmware for U2, the STM32G0B1KBU6N on USB hub port 2, with no RTOS
or vendor HAL. Derived from the Seward probe firmware. `dap` is the probe image;
`blinky` is a first-light image with RTT and LED cadences.

`dap` enumerates as one composite device:

| Interface | Function |
| --- | --- |
| 0 | CMSIS-DAP v2 (bulk, WinUSB), SWD to the STM32H747 |
| 1 | DFU run-time, detaches the probe into its ROM bootloader |
| 2-3 | CDC-ACM `Aleph FC UART3` (probe USART4) |
| 4-5 | CDC-ACM `Aleph FC UART6` (probe USART5) |

Pins are in [bsp.h](bsp.h) and come from `modules/Debugger/Debugger.zen`.

## Build and flash

From the repository root:

```sh
nix shell nixpkgs#gcc-arm-embedded nixpkgs#dfu-util nixpkgs#openocd nixpkgs#probe-rs-tools
./fsw/probe/build.sh
./fsw/probe/tests/run.sh            # host-model tests; no hardware access
./fsw/probe/flash.sh dfu dap        # over USB-C; a blank part boots to ROM DFU
```

The build writes both images to `fsw/probe/build/`. It uses a system
`arm-none-eabi-gcc` (GCC 13 or later), or downloads the toolchain on
Apple-silicon macOS and x86-64/AArch64 Linux. USB DFU uses `dfu-util`. SWD
(`flash`, `rtt`, `info`) uses OpenOCD with an external CMSIS-DAP
probe on the bottom pads TP1 (SWCLK) and TP2 (SWDIO) plus GND. The probe's NRST
is not brought out. Run `./fsw/probe/flash.sh help` for every command.

## Using it

- probe-rs, OpenOCD and pyOCD find the probe by its `CMSIS-DAP` interface
  string. Flash the flight controller with, for example,
  `probe-rs run --chip STM32H747XIHx firmware.elf`.
- The consoles open as ordinary serial ports (`/dev/cu.usbmodem*` on macOS,
  `/dev/ttyACM*` on Linux). Baud rate, parity (none, odd, even), 7 or 8 data
  bits and 1, 1.5 or 2 stop bits follow the host's line coding, from 1200 baud
  to 4 Mbaud. DTR, RTS and breaks are accepted and ignored.
- `DAP_Vendor1` (0x81) controls the STM32H747 BOOT0: payload byte 1 forces it
  high, 0 releases it to R3's pull-down. Force it and pulse reset to start the
  STM32 ROM bootloader. `DAP_Vendor0` (0x80) reports the probe's last reset
  cause, crash count and saved fault PC/LR.

## Board checks

`DAP_Vendor2` (0x82) takes an operation byte and returns four bytes, which
OpenOCD prints:

```sh
dapcmd() { openocd -f interface/cmsis-dap.cfg -c "cmsis_dap_vid_pid 0x1209 0x0001; cmsis_dap_backend usb_bulk; transport select swd; adapter speed 1000; swd newdap chip cpu -expected-id 0; dap create chip.dap -chain-position chip.cpu; init; cmsis-dap cmd $*; shutdown"; }
dapcmd 0x82 0
```

| Operation | Returns |
| --- | --- |
| 0 status | VBUS in mV (low byte, high byte); flags: bit 0 `MCU_INT`, bit 1 `CC_FLT`, bit 2 `HUB_VBUS_DET`; `FLASH_OPTR` bits 31:24 |
| 1 Type-C | `CC_FLT`, CC1 level, CC2 level, PD state (`PdState` in [pd.h](pd.h)). Good: `01`, one CC at 1-3 (default, 1.5 A, 3 A) and the other 0 |
| 2 hub detach | `00`. Half a second later the hub leaves USB for 1 s, then the probe resets |
| 3 option bytes | `00` already set, `01` programming, then the probe resets, `ff` refused (readout protection) |
| 4 contract | USB PD contract in mV and mA (low byte, high byte), zeros without one |

Operation 3 sets nBOOT_SEL = 0 and NRST_MODE = GPIO, once per board. Status then
ends in `f6`.

`./fsw/probe/check.sh` runs operations 0, 1, 4 and, if needed, 3, and prints
`PROBE_CHECK=pass` or `fail`. `uv run fsw/probe/ports.py` prints the probe's
serial number and its UART3 and UART6 ports.

## USB Power Delivery

The probe is the board's USB PD sink ([pd.h](pd.h)). It asks the source for its
highest fixed voltage up to 20 V, which the Orin needs: it does not start from
5 V. A source without PD, or a probe that is blank or crashed, leaves the board
at 5 V. The probe never sends a Hard Reset, because that cuts the power; it
recovers with Soft Resets instead.

## LEDs

| LED | Meaning |
| --- | --- |
| Indicator (PA4) | 1 Hz heartbeat until the host configures the device, then steady on, flickering with DAP or console traffic |
| RGB amber | Not configured by a host |
| RGB green | Configured |
| RGB magenta | BOOT0 forced high |
| RGB red | Running after a counted crash reset |
| RGB blue | Entering the ROM bootloader |

The RGB LED changes only with state. A frame masks interrupts for about 30 us,
and USART4/5 have no FIFO, so per-transfer flicker stays on the GPIO LED.

## Recovery

- `./fsw/probe/flash.sh dfu dap` detaches a running `dap` into the ROM,
  downloads the image and waits for the probe to return. `detach` enters the
  ROM without flashing. The ROM's USB ID is `0483:df11`.
- A blank part boots the ROM through FLASH_ACR.EMPTY, which only a power
  cycle re-evaluates (RM0444 §2.5). Leaving DFU, the ROM jumps straight into
  the image (AN3156 §5.5); `dap` sets VTOR and clears EMPTY, so the first USB
  flash needs no power cycle. `blinky` leaves EMPTY set, so until a power
  cycle a reset of it returns to the ROM.
- Three consecutive counted fault/watchdog resets enter the ROM. A processed
  non-diagnostic DAP request clears the crash count. The watchdog is nominally
  3 s and freezes while a debugger halts the core.
- If USB recovery fails, bridge TP21 (3V3) to TP1 (PA14-BOOT0) while plugging in
  to force the ROM, which needs the option bytes above, or use SWD on TP1/TP2. **`blinky` has no USB; replace it over SWD or by
  forcing the ROM.**

## Limits and open items

- SWD defaults to 1 MHz, caps at 2 MHz and rejects rates below 10 kHz. SWDIO is
  wired straight to the STM32H747, with no translator.
- No SWO capture or target voltage sensing.
- USB PD takes fixed voltages only (no PPS, no EPR). The hub stays attached when
  only a battery is present.
- The USB VID:PID is the pid.codes test ID `1209:0001`, shared with Seward and
  provisional until the Aleph Flight Controller gets its own. The UID-derived
  serial separates probes.
- Run on one rev 7 board: enumeration, probe-rs and OpenOCD against the
  STM32H747, both consoles, 921600 baud streaming without loss, DFU round trips.
  WL-ICLED timing has not been measured on a scope.
