# Aleph bring-up

For the flight controller EL0002 rev 7, alone or under the Orin carrier EL0001 v4.

| | Use it for |
| --- | --- |
| **[One command](#one-command)** | Every stack, and every flight controller on its own |
| **[Flight controller bench procedure](#flight-controller-bench-procedure)** | The first boards of a new revision or assembly run, a board that fails, or a suspected connector, CAN, microSD or battery fault |

Run all commands from the repository root. Connect one stack or board at a time.

## One command

```sh
./fsw/bringup-stacked.sh
```

It finds what is connected, flashes and tests all of it. It is made for boards that
have not shipped: it also **deletes every database on the Orin**, unbinds the
ExpressLRS receiver, and replaces any custom software. It ends in a line like this:

```text
BRINGUP_HEALTH=pass probe=83621C7327B3D3D3 imx6=fitted radio=pass orin=aleph-f861 console=pass seconds=337 record=...
```

**Read that line.** A dead IMX-6 looks like a missing one, and an Orin that never
powers up looks like a flight controller on its own. So check that `imx6=`,
`radio=` and `orin=` name everything this unit should have.

A run takes 6 minutes. The first one after a change to Rust code also compiles the
flight software, in about 15 minutes. Records are kept in `~/aleph-bringup/`.

### Before the first run

1. Flash AlephOS onto the stack's SSD, once per stack, from an x86-64 Linux
   machine: [aleph/README.md](../aleph/README.md#fresh-install--recovery-initrd-flash-over-usb-c).
2. Set up an aarch64 Linux builder for Nix on this computer, unless it is one.
3. For the radio test, make a [bench transmitter](#bench-transmitter).
4. On Linux, allow USB access without root, then plug the USB cables in again:

   ```sh
   sudo cp fsw/70-aleph.rules /etc/udev/rules.d/
   sudo udevadm control --reload && sudo udevadm trigger
   ```

### Connections

![A stack connected for bring-up](../docs/public/static/assets/aleph-bench.jpg)

[Pictures of every port](../aleph/README.md#ports).

| Cable | For |
| --- | --- |
| 4S pack, or 12-16.8 V at 3 A or more, on the flight controller's J12 | Power. **Connect it first.** USB alone does not start the Orin |
| Flight controller USB-C (J11) to this computer | Flashes and tests the flight controller |
| Carrier USB-C1 (J10, on the right edge) to this computer | Orin: SSH and deploy |
| Antenna on J16, bench Nomad on this computer's USB, 1 m away | Radio test |
| Two antennas on the Wi-Fi card, under the Orin | Wi-Fi check |
| Optional: carrier USB-C3 (J8) to a USB-A port of this computer | Orin console |
| Optional: Ethernet on J3 | Checked if it is there |
| Optional: microSD card of 4 GB or more | The flight firmware's log. **The script erases and formats it**, unless it is FAT32 already |

A USB hub or dock is fine. Nothing else may be connected, and the stack has to
lie still.

### Steps

| Step | What it does |
| --- | --- |
| `discovery` | Looks for the Orin and the bench Nomad |
| `build` | Builds the probe, self-test and ExpressLRS images |
| `g0-dfu`, `probe-check` | Flashes the debug probe (U2), sets its option bytes, checks VBUS, the Type-C lines and the USB PD contract |
| `selftest` | Flashes the stack-safe self-test onto the STM32H747 and runs it twice |
| `elrs` | Flashes ExpressLRS 4.1.0 onto the ESP32-C3 and checks that it boots |
| `radio-link` | Binds the receiver to the Nomad, checks the link, and unbinds it again |
| `microsd` | Only with a card: formats it as FAT32, the only format `sensor-fw` can use, unless it is FAT32 already. About 50 s for 64 GB. `stack-check` then requires that `sensor-fw` uses it |
| `final-selftest` | Runs the self-test once more |
| `orin-deploy`, `mcu-flash` | Deploys AlephOS, which flashes `sensor-fw` onto the STM32 over the board-to-board link |
| `orin-reboot` | Everything has to come up by itself |
| `stack-check` | Runs `aleph-status --check` on the Orin |
| `usb-c3` | Only with a cable on USB-C3: sets up its USB chip (MCP2221A) once, and logs in to the Orin over the console. [Why it switches the USB role first](../aleph/README.md#usb-c3-serial-console) |
| `clean-up` | Deletes **all** databases on the Orin, older ones included |

Without an Orin it stops after `final-selftest` and leaves the self-test on the
STM32.

### What `aleph-status --check` covers

It runs on any Aleph, as root, with the stack lying still:

- **Data in Elodin-DB:** the rates and values of both BMI270s, the BMM350, the
  BMP581, the IMX-6, the attitude filter and the power measurements. The two
  attitudes have to agree within 3 degrees in roll and pitch. Yaw is not compared:
  the BMM350 is not calibrated on the bench.
- **Links between the boards:** USB, SPI, CAN both ways, the interrupt line, and
  the UART, reset and boot lines through the flashing service.
- **Orin and carrier:** failed services, NVMe, temperatures, fan, Wi-Fi, Ethernet
  if it has a cable, supply rails, fault flags, and both USB PD controllers.

It does not cover the cameras, USB-C0, the connector pins, GPS, or
radio range.

## Flight controller bench procedure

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

Run the [one command](#one-command) without the Nomad. It must end in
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
| `LIBUSB_ERROR_ACCESS`, or permission denied on a port | On Linux, install [70-aleph.rules](70-aleph.rules), see "Before the first run" |
| No probe found | Use a USB-C **data** cable and connect one board. A probe with bad firmware and no USB needs [recovery](probe/README.md#recovery) |
| `orin=none`, but there is one | Power on J12, then carrier USB-C1. It answers after 40 s: `ping fde1:2240:a1ef::1` |
| H747 won't attach | `./fsw/selftest/flash.sh --stacked --connect-under-reset`. The script tries this itself |
| STATUS blinks red at power-up | Remove the microSD card and CAN cable. Then run `check.py` and read the `[FAIL]` lines |
| `check.py` can't use the port | Close `screen` and any other terminal on it |
| `imx6=absent`, but there is one | Power-cycle and rerun. It needs 3 s to boot. If it stays absent, check U26 and its rail (`SENS1 rail`) |
| IMX-6 reports a built-in test fault | Firmware 3.1.1.0 can give false faults in its first 10 s. The self-test reruns the check on a warm module, so a reported fault is real |
| `the STM32 bootloader does not answer` | A debugger session that died leaves the core halted: `probe-rs reset --chip STM32H747XI`, then `systemctl restart sensor-fw-flash` on the Orin |
| The Orin resets by itself | The STM32 runs firmware that leaves PA9 (UART1 TX) floating while something on the Orin has `/dev/ttyTHS1` open |
| `STACK_CHECK` fails on motion or attitude | The stack moved. Run `aleph-status --check` again on the Orin |
| The bench Nomad doesn't appear | Most often a charge-only cable |
| Flashing the Nomad fails | Connect it straight to the computer, not through a dock |
| No radio link | Check all three antennas. Give the Nomad 4.1.0 from `nomad.sh`, not stock firmware |

## Not covered

- USB PD above 5 V, which needs a USB-C charger instead of the computer: run
  `probe/check.sh` with the charger and the battery connected
- GNSS, radio range, and the microSD socket if it has no card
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
