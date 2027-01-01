# Flight controller bring-up (EL0002 rev 7)

## Which one to use

| | Use it for |
| --- | --- |
| **[One-shot script](#one-shot-script)** | Every board |
| **[Full procedure](#full-procedure)** | The first boards of a new revision or assembly run, a board that fails the script, or a suspected connector, CAN, microSD or battery fault |

Run all commands from the repository root. Connect one board at a time.

## One-shot script

Connect the FC/debug USB-C. The board can be factory blank, alone or stacked on
its Orin carrier. Say whether it has an IMX-6 (U26):

```sh
./fsw/bringup-stacked.sh --imx6 yes      # or --imx6 no
```

With a [bench Nomad](#bench-transmitter) and an antenna on J16, also test the radio:

```sh
./fsw/bringup-stacked.sh --imx6 yes --nomad NOMAD_PORT
```

It passes if the last lines include `BRINGUP_HEALTH=pass`. On a failure, `step=`
names the stage and `report=` the full log.

| Step | What it does |
| --- | --- |
| `build` | Builds the probe, self-test and ExpressLRS images |
| `g0-dfu` | Flashes the debug probe (U2), blank or not |
| `probe-check` | Sets the probe's option bytes, checks VBUS and the Type-C lines |
| `selftest` | Flashes the stack-safe self-test onto the H747 (U1) and runs it twice |
| `elrs` | Flashes ExpressLRS 4.1.0 onto the ESP32-C3 (U22) and checks that it boots |
| `radio-link` | With `--nomad`: binds the receiver and checks the link over the air |
| `final-selftest` | Runs the self-test once more |
| `artifact-hashes` | Prints the SHA-256 of every image. ExpressLRS `firmware.bin` differs on every build |

It took under 4 minutes from a blank board with the radio test and the downloads
already cached. It leaves the self-test on the H747, so flash the flight firmware
next. On a stacked board, then deploy the Orin with `aleph/deploy.sh`.

It doesn't test CAN, the connector pins, microSD, the battery input, Ethernet or
the carrier translators. The full procedure covers all but the carrier.

**Validated so far:** one board, on its own, from blank, on macOS. Not yet run
stacked on a carrier, on Linux, or on a real board without an IMX-6.

## Full procedure

Do the stages in order and stop at the first failure. The board must be **off the
carrier**: the full self-test drives connector pins.

### Equipment

- USB-C data cable and a Mac or Linux machine with Nix
- Multimeter with fine probe tips
- microSD card. The test only reads it
- 4-pin JST GH cable, wired straight through (pin 1 to pin 1)
- Bench supply at 14.8 V with a 1 A limit, or a 4S pack. **Never 6S**
- 2.4 GHz antenna with a U.FL plug, and a [bench Nomad](#bench-transmitter)

### Lights

| Light | Meaning |
| --- | --- |
| Power, top, below the GPIO connector | Steady yellow-green: 3.3 V is up |
| STATUS, top right (H747) | Blue: self-test running. Blinking green: passed. Blinking red: failed. Steady red: firmware fault. Off: blank |
| Probe, top, bottom centre | Steady green: connected to a host. Blinking: no host, normal on battery alone. Off: blank or in DFU |
| ExpressLRS, right edge below J16 | Yellow double flash: waiting to bind |

The self-test runs at every power-up, so allow about 20 s for the STATUS light.

### 1. Inspect, unpowered

Connect nothing. Look for solder bridges, damaged parts and missing parts, and
note whether the IMX-6 is fitted. Then measure resistance. The pads are labelled
on the bottom of the board; a corner mounting hole is ground.

| Measure | Expect |
| --- | --- |
| VBAT pad to ground, once it settles | Well above 10 kΩ. **Under 1 kΩ: never connect a battery** |
| Ethernet (J3) pins 1-2, 3-4, 5-6, 7-8 | A few ohms at most |
| Ethernet (J3) pins 2-3, 4-5, 6-7 | About 120 Ω |

### 2. Rails, on USB

Plug in USB. The power light must come on. Measure DC volts to a mounting hole.

**The 5V and 3.3V pads are about 2 mm apart. Bridging them can destroy the
board.** Touch one pad at a time.

| Pad | Expect |
| --- | --- |
| VBUS | 4.75-5.25 V |
| VIN | Within 0.1 V of VBUS |
| 5V | 4.5-5.2 V |
| 5V-AUX | Within 0.1 V of 5V |
| 3.3V, beside 5V | 3.23-3.37 V |
| 3V3, left edge (ExpressLRS) | 3.23-3.37 V |
| 1.8V | 1.76-1.83 V |
| VBAT | Under 1 V |

### 3. Flash everything

Run the [one-shot script](#one-shot-script) without `--nomad`. It must end in
`BRINGUP_HEALTH=pass`.

### 4. Full self-test

Open one shell for the remaining stages and set the ports:

```sh
nix shell nixpkgs#gcc-arm-embedded nixpkgs#probe-rs-tools nixpkgs#openocd nixpkgs#esptool nixpkgs#uv
read -r PROBE U3 U6 < <(uv run -q fsw/probe/ports.py)
```

Nothing may be connected except USB. Load the full image, which adds the CAN,
connector, microSD socket and translator checks:

```sh
./fsw/selftest/flash.sh
./fsw/selftest/check.py $U3 $U6 --imx6 yes --runs 10      # or --imx6 no
```

Pass: `HOST_CHECK=pass` with `failed=0` on every run. The first board gave 53
passed on USB and 54 with a battery. One warning is normal with an IMX-6: its
data-ready signal (G9) can't be enabled on module firmware 3.1.1.0. SPI2 works
polled without it.

With an IMX-6, keep the board still and run its deep test, about 70 s:

```sh
./fsw/selftest/check.py $U3 $U6 --key i --timeout 180
```

Pass: `0 failed`. Two warnings are normal.

### 5. microSD

1. Unplug USB, insert the card, plug USB back in. STATUS may blink red: the
   normal self-test expects an empty socket.
2. Run the card test. Pass: `4 passed, 0 failed`.

   ```sh
   ./fsw/selftest/check.py $U3 $U6 --key d
   ```
3. Unplug USB and remove the card.

This uses SPI mode, so D1 and D2 are only checked for shorts, in stage 4.

### 6. CAN

J2 (FDCAN1) and J10 (FDCAN2) have the same pinout: 1 `V` (5 V), 2 `L`, 3 `H`,
4 `G`. This is not the Pixhawk order.

1. Check that the cable is straight through: held side by side the same way up,
   both plugs have the wires in the same order. **A mirrored cable shorts 5 V to
   ground.**
2. With USB unplugged, connect J2 to J10. Measure the 5V-AUX pad to ground. Near
   0 Ω means the cable is crossed: remove it.
3. Plug in USB and run the cable test. Pass: `2 passed, 0 failed`.

   ```sh
   ./fsw/selftest/check.py $U3 $U6 --key k
   ```
4. Unplug USB and remove the cable.

STATUS blinks red with the cable in, because the normal self-test expects the two
buses to be separate. This test checks levels, not CAN frames.

### 7. Connector pins

1. Plug in USB with nothing else connected. STATUS must blink green.
2. Check that the `V` pin of each JST GH connector except Ethernet reads about 5 V.
3. Open the console and press `w`:

   ```sh
   screen $U3 115200
   ```
4. The console names one pin and drives it to 3.3 V. Check it at the connector's
   solder tails, then press space for the next. **Don't bridge `V` to its
   neighbour.**

   | Console | Board label | Pins, in order |
   | --- | --- | --- |
   | J14 | TELEM / UART2 | T, R, C, S |
   | J4 | UART7 | T, R |
   | J5 | UART8 / RC | T, R |
   | J7 | I2C4 | C, D |
   | J8 | GPIO | 1, 2, 3, 4 |
   | J6 | TIM1 / TIM4 | 1-4, then 1-4 |
   | J9 | TIM2 / TIM8 | 1-4, then 1-4 |

   J5 `T` and both J7 pins always read 3.3 V.
5. At `P5V_AUX off`, the 5V-AUX pad must read about 0 V. Press space to restore it.
6. Quit `screen` with Ctrl-A, K, Y. Nothing else can use the port until you do.

### 8. Battery input

**USB stays unplugged until step 4**, so a fault can't put battery voltage on the
computer.

1. Unplug USB.
2. Check the polarity at the plug. With J12 on the right edge of the top side,
   **+ is the pin farther from the USB-C port**, marked with a triangle.
3. Connect the battery or supply. Disconnect it at once if the supply hits its
   limit or anything gets hot. Then measure:

   | Pad | Expect |
   | --- | --- |
   | VBAT | The battery voltage |
   | VIN | Within 0.2 V of VBAT |
   | 5V | 5.10-5.25 V |
   | 3.3V | 3.23-3.37 V |
   | VBUS | About 1 V or less. **Above 2 V: don't plug in USB** |

   STATUS must blink green. The probe light blinks, as it has no host.
4. Plug in USB, leave the battery connected, and run the self-test. `VIN` and
   `VBAT` must both pass.

   ```sh
   ./fsw/selftest/check.py $U3 $U6 --imx6 yes      # or --imx6 no
   ```

### 9. Power changeover

Start with both connected and STATUS blinking green. Wait 15 s after each step:

1. Disconnect the battery.
2. Reconnect the battery, same polarity.
3. Unplug USB.
4. Plug in USB.

Pass: the power light never goes out and STATUS keeps blinking green. If STATUS
turns blue, the H747 reset and is running its self-test again.

### 10. Radio link

1. Put an antenna on J16 and both antennas on the Nomad, **before the Nomad has
   power**. Place it about 1 m away.
2. Run the link test, which binds the receiver first. That takes about 40 s.

   ```sh
   ./fsw/elrs/link_test.py NOMAD_PORT $U3 $U6
   ```

Pass: `LINK=pass`. The first board gave 40 of 40 stick positions, link quality
100 % and -32 dBm. Below the default limits, check the antennas first.

The receiver stays bound to the bench Nomad. Bind it to the vehicle's transmitter
before flying.

### 11. Finish

1. Disconnect everything but USB, then run the stage 4 self-test once more.
2. Fill in the [record](#record).
3. Flash the flight firmware. The self-test is still on the H747.

## Bench transmitter

A RadioMaster Nomad, converted once. **It then transmits at 10 mW whenever it has
power, so keep both antennas on.** Reflash a release before flying with it.

```sh
./fsw/elrs/nomad.sh build
./fsw/elrs/nomad.sh backup NOMAD_PORT nomad-stock.bin
./fsw/elrs/nomad.sh flash NOMAD_PORT
```

`nomad.sh restore NOMAD_PORT nomad-stock.bin` undoes it. The image is built for
the US (FCC). The port is `/dev/cu.usbserial-*` on macOS and usually
`/dev/ttyUSB*` on Linux.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| The script finds no probe | Use a USB-C **data** cable and connect one board. A probe with bad firmware and no USB needs [recovery](probe/README.md#recovery) |
| H747 won't attach | `./fsw/selftest/flash.sh --connect-under-reset`. The script tries this itself |
| STATUS blinks red at power-up | Remove the microSD card and CAN cable. Then run `check.py` and read the `[FAIL]` lines |
| `check.py` can't use the port | Close `screen` and any other terminal on it |
| IMX-6 fails with `--imx6 yes` | Power-cycle and rerun. It needs 3 s to boot. If it fails again, check U26 and its rail (`SENS1 rail`) |
| IMX-6 reports a built-in test fault | Firmware 3.1.1.0 can give false faults in its first 10 s. The self-test reruns the check on a warm module, so a reported fault is real |
| The bench Nomad doesn't appear | Most often a charge-only cable |
| Flashing the Nomad fails | Connect it straight to the computer, not through a dock |
| No radio link | Check all three antennas. Give the Nomad 4.1.0 from `nomad.sh`, not stock firmware |

## Not covered

- USB PD above 5 V: the probe has no PD firmware
- CAN frames, 4-bit microSD, Ethernet traffic, GNSS and radio range
- Everything on the carrier side of J1
- Probe recovery through TP21 and TP1: documented, but never tried on rev 7

## Record

```text
Board / date / operator:
Probe serial:                     IMX-6: fitted / not fitted, SN, firmware:
1  Inspection, VBAT resistance, Ethernet pairs:
2  VBUS      VIN      5V      5V-AUX      3.3V      3V3      1.8V
3  BRINGUP_HEALTH, report file:
4  Self-test passed / failed / warnings, IMX-6 deep test:
5  microSD:
6  CAN:
7  Connector pins, P5V_AUX off:
8  On battery: VBAT      VIN      5V      3.3V      VBUS
9  Changeover:
10 Link quality      RSSI
11 Final self-test, flight firmware version:
```
