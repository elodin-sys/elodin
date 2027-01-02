# STM32H747 self-test

Bare-metal bring-up test for the flight controller MCU (M7 core). It checks the
MCU, clocks and every onboard part it can reach without external hardware, and
prints one line per check.

## Run it

Disconnect the flight-controller board from the Orin carrier and every external
peripheral before running this test. It deliberately drives connector and
microSD pins and validates unloaded carrier-translator outputs.

Flash the debug probe first (`fsw/probe`), then, from the repository root:

```sh
nix shell nixpkgs#gcc-arm-embedded nixpkgs#probe-rs-tools
./fsw/selftest/build.sh
./fsw/selftest/flash.sh
./fsw/selftest/check.py UART3_PORT UART6_PORT --imx6 yes
```

The green LED blinks after a pass and the red one after a failure. The test also
runs at power-up, so a microSD card or a CAN cable left in can turn it red.

`check.py` reruns the test, answers the UART6 ping and fails on any `[FAIL]`.

The IMX-6 (U26) is optional. `--imx6 yes` requires a working module and
`--imx6 no` requires that none is found. The default, `auto`, accepts either, so
it can't tell a dead module from an unfitted one. A module that shows any sign of
life but doesn't work is a failure in every mode.

For a board that must remain stacked, flash the separately built safe image and
run the automated two-console checker:

```sh
./fsw/selftest/flash.sh --stacked
./fsw/selftest/check.py UART3_PORT UART6_PORT --stacked
```

Stack-safe mode never drives CAN, connector pins, or the carrier translator
inputs, and the microSD pins only for `f`. Those checks require the
isolated-board flow above.

Open the probe's `Aleph FC UART3` console at 115200 8N1 (for example
`screen /dev/cu.usbmodem*3 115200`) and press a key from the table below. The blue LED is lit
while the test runs; afterwards green blinks if nothing failed and red blinks
if something did. A fault stops with the red LED on and `[FAULT]` on the
console.

`build.sh` needs `arm-none-eabi-gcc`; `flash.sh` needs `probe-rs`.

## Commands

`check.py --key K` sends one and waits for its result; add `--until TEXT` for
those that don't end in a summary.

| Key | Action |
| --- | --- |
| `r` | Run the self-test again |
| `p`, `c` | ExpressLRS passthrough on UART6: ROM loader, or CRSF. Until reset |
| `k` | CAN with a pin-to-pin JST GH cable from J2 to J10: each transceiver must drive both buses |
| `d` | microSD card in SPI mode (CLK, CMD, D0, D3), and the `SD_EN` (PB7) switch |
| `f` | **Erases** a microSD card and formats it as FAT32 for `sensor-fw`, unless it is FAT32 already. Give `check.py` `--timeout 600` |
| `w` | One connector pin high at a time for a meter, then P5V_AUX off. Any key steps |
| `i` | IMX-6 deep test, about 70 s. Keep the board still |
| `s` | Live IMX-6 data |
| `u` | IMX-6 UART0 on the UART6 console at the module's baud rate, for Inertial Sense tools. Until reset |
| `g` | Enable IMX-6 G9 data ready. Module firmware 3.1.1.0 faults on this write and keeps the old value |
| `x` | IMX-6 `SET_DATA` checks over SPI2 |

`k`, `d` and `w` are not in the stack-safe image. Remove the card before `r`, which
drives the socket pins.

Inertial Sense's cltool 3.1.1 can't open serial ports on macOS. Use it, or
EvalTool, from Linux.

## Checks

| Check | Pass condition |
| --- | --- |
| Device ID, flash size | DEV_ID 0x450, 2048 KB; silicon revision reported |
| Readout protection | RDP level 0; BCM7/BCM4 boot options reported |
| Supply | PWR_CR3 LDO on, SMPS off, ACTVOSRDY |
| HSE, PLL1, LSE | HSE ready in 100 ms, PLL1 locks from HSE, LSE ready in 3 s |
| Pulled control lines | SENS1/SENS2/SD/P5V_AUX enables, ELRS BOOT/EN, INS and F-RAM CS read high; INS data ready (PA6) low through R52 |
| I2C1..I2C3 | Lines idle high; EEPROM ACK at 0x50; BMI270 0x24, BMM350 0x33, BMP581 0x50 (or BMP384 0x50 at 0x76) |
| I2C3 lines | Rise time, SCL/SDA crosstalk, per-bit readback of both sensor addresses and a full scan, informational |
| I2C4 (J7) | Scan, informational |
| F-RAM (SPI4) | RDID `7F7F7F7F7F7FC22208` (revision field free); last byte written, read back and restored |
| BMI270 (SPI5) | Chip ID 0x24; INT1 moves PG7 both ways |
| SENS2 rail (PJ5) | A written ACC_RANGE returns to its reset value after a 100 ms off cycle |
| SENS1 rail (PA4) | Measured on PH3 through the INS CS pull-up: above 3.135 V, below 0.1 V after 200 ms off, and back. The I2C2 BMI270 reports a power-on reset. Needs no IMX-6 |
| PC2/PC3 switches | SYSCFG_PMCR PC2SO and PC3SO set, so SPI2 MISO/MOSI are separate from the PC2_C/PC3_C analog pads |
| IMX-6 (SPI2) | One-shot `DID_DEV_INFO` request answered within 6 s (firmware 3.1.1 needs 3.0 s to boot): hardware type IMX, running its application; serial number, hardware and firmware versions reported |
| IMX-6 absent | Silent on SPI2 and UART5, data ready low and TX0 not driven: reported as not fitted, no warning. Silent on SPI2 alone, or with TX0 driven, is a failure |
| IMX-6 UART5 | `DID_DEV_INFO` at the module's `ser0BaudRate` returns the same serial number |
| IMX-6 status | SPI enabled, no critical fault or saturation, and no hardware fault in the module's boot BIT. A boot fault is rerun once the module has been up 12 s, because about one boot in 40 flags a false one |
| IMX-6 IMU | One `DID_PIMU` sample: accelerometer magnitude 900-1100 mg with the board at rest; gyro rate and IMU status reported |
| IMX-6 data ready | `DID_FLASH_CONFIG.ioConfig` read back. If G9 data ready is enabled (`IO_CONFIG_G9_SPI_DRDY`, bits 5:4 = 3), PA6 must be low at idle, high while a reply waits and low once it has been read. A warning if it isn't enabled: the factory default puts data ready on G13, which isn't connected, and firmware 3.1.1.0 can't be switched. SPI2 works polled without it |
| ADC | VDDA from VREFINT 3.1-3.5 V; VIN 4.5-21 V; VBAT 12-16.8 V (2 % divider tolerance) if a pack is fitted; P5V_AUX current reported |
| Die temperature | Internal sensor from TS_CAL1 (30 C) and TS_CAL2 (130 C), 0-85 C |
| RTC backup cell | BT1 through the internal VBAT/4 channel, 2.0-3.4 V |
| ExpressLRS | Download boot with PG5 low, then normal boot after PG6 reset, both read from the ESP32-C3 ROM's `rst:...,boot:...` line on UART4 |
| CAN1, CAN2 | TXD driven low comes back low on RXD (U12 on J2, U13 on J10), and the other bus stays recessive |
| UART6 | Sends `Aleph FC UART6 ping` and expects `pong` back from a host on the probe's `Aleph FC UART6` console within 2 s; a warning if nothing answers |
| EEPROM write | Last byte (0xFFFF) written with its complement, read back and restored |
| Connector and microSD pins | The 36 JST GH and microSD signal pins follow the MCU pulls both ways (except the board pulls on CTS, UART8 TX and I2C4), and driving each one moves no other. Nothing is driven if the pulls show a fault |
| Carrier translators | U8/U10 drive their four STM32-side outputs (SPI1 SCK/MOSI/CS, UART1 RX) with no carrier attached, so P1V8 and OE are up |
| LEDs | Red, green, blue for 0.4 s each, checked by eye |

Not covered by `r`: USB, CAN traffic, microSD cards (`d`), the P5V_AUX voltage and open
connector pins, which need external hardware or a driver stack. Ethernet has no
STM32 side to test: the RMII pins are not routed off the MCU.

For the UART6 check, keep a terminal on the `Aleph FC UART6` console and type
`pong` when the ping arrives, or script the reply.

## Design

- The supply leaves Run* mode on the LDO before anything else, as ST's
  `ExitRun0Mode` does for `USE_PWR_LDO_SUPPLY`. VDDSMPS is grounded, and
  PWR_CR3 is write-once per power cycle.
- The system clock stays on the 64 MHz HSI. HSE and PLL1 are only started to
  prove they work, so a bad crystal can't stop the console.
- Sensors and memories are bit-banged on GPIOs, so a failure points at the
  part, its rail or its wiring rather than a peripheral setup.
- The SENS2 test holds CS, SCK and MOSI low while the rail is off, as the spec
  requires. PA6 (IMX-6 G9, the module's SPI strap) is only ever an input, and
  the IMX-6 SPI2 lines float outside the INS test, so cycling P3V3_SENS1 can't
  back-power the module.
- The IMX-6 is bit-banged in SPI mode 3 at about 200 kHz with Inertial Sense
  binary (ISB) packets. Requests are one-shot, so the test leaves the module's
  streaming configuration alone. It doesn't send a stop-broadcasts command, and
  it skips packets for other data sets. A module that has just powered up gets
  3 s to boot; press `r` if it needs longer.

Register names come from ST's CMSIS header (`cmsis/`, cmsis-device-h7 v1.10.8
and Arm CMSIS 5.9.0, Apache-2.0). Pin functions come from ST's
STM32_open_pin_data; analog pads and calibration addresses from DS12930 Rev 3
and ST's H7 LL/HAL drivers. Device IDs come from the BMI270 (BST-BMI270-DS000),
BMM350 (BST-BMM350-DS001), BMP581 (BST-BMP581-DS004), BMP384
(BST-BMP384-DS003) and FM25V02A (Cypress 001-90865 Rev *H) datasheets. The IMX-6
SPI timing and framing come from Inertial Sense's SPI protocol page
(docs.inertialsense.com) and the packet, `dev_info_t` and `pimu_t` layouts from
inertial-sense-sdk (`src/ISComm.h`, `src/data_sets.h`); the request bytes match
its `ExampleProjects/SPI_RPi5` examples. The
ESP32-C3 boot line format and 115200 baud are from Espressif's esptool
documentation.
