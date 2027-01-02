+++
title = "Aleph Setup"
description = "Unbox and setup your Aleph Flight Computer."
draft = false
weight = 104
sort_by = "weight"

[extra]
lead = "Unbox and setup your Aleph Flight Computer for development"
toc = true
top = false
order = 3
icon = ""
+++

<img src="/assets/aleph-stack.jpg" alt="Aleph: the Orin carrier on top of the flight controller"/>
<br></br>

Thanks for purchasing an Aleph Flight Computer! This guide will help you get started with your new device. We'll cover:
- Assembling Aleph, and [which port is for what](#ports)
- Turning it on and connecting over USB
- Seeing its sensor data, and checking that it is healthy
- [Updating it, bringing up new stacks, and where the code is](#working-on-aleph)

This guide is for the carrier EL0001 v4 and the flight controller EL0002 rev 7.

## Unboxing & Assembly

Inside the box you'll find:
- The Aleph "carrier board", an AI-capable computer including a pre-mounted Nvidia Orin NX SoM
- The Aleph flight controller, an open-source board based on the STM32H747 microcontroller
- A XT60 to Molex Nano-Fit power cable for connecting a 4S LiPo battery

<img src="/assets/aleph-assembly.jpg" alt="The carrier with its four spacers, above the flight controller. The board-to-board connector is on the left."/>
<br></br>

Let's go ahead and stack the boards. Align the board-to-board connector and gently press the boards together, until the flight controller rests on the spacers.
Then secure it with the provided screws.

## Ports

Blue is the Orin carrier, orange the flight controller below it. Shaded labels are the ones you need for setup. Click a picture to enlarge it.

<a href="/assets/aleph-ports-front.jpg"><img src="/assets/aleph-ports-front.jpg" alt="Front and right side. Carrier: USB-C0, USB-C1, USB-C3, cameras. Flight controller: battery, USB-C, Ethernet, PWM, ExpressLRS antenna."/></a>
<br></br>

<a href="/assets/aleph-ports-rear.jpg"><img src="/assets/aleph-ports-rear.jpg" alt="Back and left side. Carrier: fan, reset and recovery buttons. Flight controller: CAN, GPIO, microSD, telemetry, I2C, RC receiver, GPS."/></a>
<br></br>

There are four USB-C ports. At the front, USB-C3 on the carrier sits right above the flight controller's own USB-C:

| Port | Board | What it does |
| --- | --- | --- |
| **USB-C1** | Carrier, right edge | SSH and the Editor. Start here |
| USB-C3 | Carrier, front | Serial console of the Orin |
| USB-C0 | Carrier, front | USB host port, for devices you plug into the Orin |
| USB-C | Flight controller, front | Debug probe and serial consoles of the flight controller |

### Connector pinouts

The connectors of the flight controller are JST GH, listed from pin 1. Logic signals are 3.3 V. Every `5V` pin is a switched output, 3 A for all of them together.

| Connector | Port | Pins |
| --- | --- | --- |
| J2 | CAN 1 (FDCAN1, and the Orin's `can0`) | 5V, L, H, GND |
| J10 | CAN 2 (FDCAN2) | 5V, L, H, GND |
| J4 | GPS (UART7) | 5V, TX `PF7`, RX `PF6`, GND |
| J7 | GPS compass (I2C4) | 5V, SCL `PH11`, SDA `PH12`, GND |
| J5 | RC receiver (UART8) | 5V, TX `PE1`, RX `PE0`, GND |
| J14 | Telemetry (UART2) | 5V, TX `PD5`, RX `PD6`, CTS `PD3`, RTS `PD4`, GND |
| J8 | GPIO | 5V, `PG3`, `PG2`, `PK2`, `PG4`, GND |
| J6 | PWM | 5V, TIM1 CH1-4 `PE9` `PE11` `PE13` `PE14`, TIM4 CH1-4 `PD12` `PD13` `PD14` `PD15`, GND |
| J9 | PWM | 5V, TIM2 CH1-4 `PA5` `PB3` `PA2` `PA3`, TIM8 CH1-4 `PI5` `PI6` `PI7` `PI2`, GND |
| J3 | Ethernet of the Orin | DA+, DA-, DB+, DB-, DC+, DC-, DD+, DD- |

{% alert(kind="warning") %}
CAN has L on pin 2 and H on pin 3. Pixhawk and DroneCAN cables have them the other way round.
{% end %}

TX and RX are named from the flight controller's side. Telemetry has the Pixhawk pinout. Ethernet needs an adapter from JST GH to RJ45, wired to the RJ45 pins 1, 2, 3, 6, 4, 5, 7, 8.

## Powering On

Both boards come with software pre-installed. You need a power source and one USB-C cable:

1. Connect a 4S LiPo battery to the battery input of the flight controller with the supplied cable. A lab supply works too: 12-16.8 V, 3 A or more. Aleph turns on by itself, and the fan starts.
2. Connect **USB-C1** to your laptop.

{% alert(kind="warning") %}
The battery input takes 12-16.8 V. Do not connect a 6S battery or any other source above that.
If you make your own cable: with the battery input on the right edge of the board's top side, plus is the pin farther from the USB-C port, marked with a triangle.
{% end %}

{% alert(kind="info") %}
The laptop cannot power Aleph: the Orin does not start from the 5 V of a USB port.
Running the stack from a USB-C charger instead of the battery input has not been verified on this revision.
{% end %}

### Connecting via SSH

Wait about 40 seconds for Aleph to start. Its USB-C1 port appears on your laptop as a network connection, where Aleph always has the same address:

```sh
ping fde1:2240:a1ef::1
ssh root@fde1:2240:a1ef::1
```

The password is `root`. On the first login, a setup guide helps you connect Aleph to WiFi and create a user. Afterwards you can also reach it over WiFi, as `aleph-<suffix>.local`.

To log in without a password from now on, run `ssh-copy-id root@fde1:2240:a1ef::1`.

{% alert(kind="info") %}
Aleph ships with root access enabled by default. We recommend disabling root access and enabling passwordless SSH keys for security.
{% end %}

### Checking Aleph and its Sensors

To see what the sensors read, and the attitude computed from them, log in and run:

```sh
aleph-status
```

To test the whole stack, keep it still and run:

```sh
aleph-status --check
```

It checks the live sensor data, the links between the two boards, and the Orin's own hardware. The last line reads `STACK_CHECK=pass`, or lists what failed.

### Connect via Elodin Editor

First install Elodin Editor using the instructions in [Quick Start](/home/quickstart#install)

Next launch Elodin. You should be greeted with a startup window. You can connect to Aleph by selecting the "Connect to IP Address" option from the menu and entering `[fde1:2240:a1ef::1]:2240` in the IP address field.
You should see Aleph's attitude follow as you move it, next to live graphs of its sensors.

<img src="/assets/aleph-connect.png" alt="screenshot of editor connecting to aleph"/>
<br></br>

<a href="/assets/aleph-editor.jpg"><img src="/assets/aleph-editor.jpg" alt="The Editor connected to Aleph: two attitudes, and live graphs of the gyros and accelerometers"/></a>
<br></br>

### Connecting via the Serial Console

**USB-C3** shows the Orin from the first boot loader to the login prompt. You need it to watch a boot, or to pick an older system in the boot menu.

{% alert(kind="notice") %}
Connect USB-C3 to a USB-A port of your laptop, or through a USB-A adapter. On a USB-C port the console does not appear.
[Why, and how to change it](https://github.com/elodin-sys/elodin/blob/main/aleph/README.md#usb-c3-serial-console).
{% end %}

**Linux/macOS**
```sh
# find the new serial device: /dev/ttyACM* on Linux, /dev/cu.usbmodem* on macOS
ls /dev/ttyACM* /dev/cu.usbmodem*
# connect to it (for example)
screen /dev/ttyACM0 115200
```

{% alert(kind="info") %}
Sometimes, such as on Ubuntu you may need to grant permissions to the device before connecting with
screen, i.e. `sudo chmod 666 /dev/ttyACM0`. The flight controller's USB-C adds two serial devices of its own.
{% end %}

**Windows**
```sh
# open device manager and look for the new COM port
# connect to the device (for example)
putty COM3 115200
```

Log in with the user `root` and the password `root`.

## Working on Aleph

Aleph's software is open source, in the [elodin repository](https://github.com/elodin-sys/elodin). Run these from its root folder, on a computer with [Nix](https://github.com/elodin-sys/elodin/blob/main/aleph/README.md#install-nix):

| You want to | Use |
| --- | --- |
| Update AlephOS and the flight controller's firmware | `cd aleph`, then `./deploy.sh root@fde1:2240:a1ef::1`. See [System Update](https://github.com/elodin-sys/elodin/blob/main/aleph/README.md#system-update) |
| Install AlephOS on an empty or broken SSD | [Fresh Install](https://github.com/elodin-sys/elodin/blob/main/aleph/README.md#fresh-install--recovery-initrd-flash-over-usb-c), from an x86-64 Linux computer |
| Bring up and test new or repaired boards | `./fsw/bringup-stacked.sh`, see below |
| Change or debug the flight controller's firmware | [Flash the Flight Controller](/home/aleph/fc-board-flash) |

### Bringing up a stack

You don't need this for an Aleph that came assembled and tested. It is for new, repaired or reworked boards: one command flashes and tests everything that is connected, in about 6 minutes.

{% alert(kind="warning") %}
This puts a stack back to its default state. It replaces the software on both boards, unbinds the ExpressLRS receiver,
and **deletes all databases recorded on the Orin**.
{% end %}

<a href="/assets/aleph-bench.jpg"><img src="/assets/aleph-bench.jpg" alt="A stack on the bench: battery input, flight controller USB-C, USB-C1, USB-C3 through a USB-A plug, Wi-Fi and ExpressLRS antennas, and a RadioMaster Nomad as bench transmitter."/></a>
<br></br>

1. If the SSD is empty, install AlephOS first (Fresh Install, above).
2. Connect power, then the flight controller's USB-C and USB-C1 to your computer. Connect the Wi-Fi antennas too. Optional: USB-C3 for the console, and an ExpressLRS antenna and a bench transmitter for the radio test.
3. Run it, and keep the stack still:

   ```sh
   ./fsw/bringup-stacked.sh
   ```
4. Read the last line. It has to say `pass`, and name everything that your stack has. A missing IMX-6, radio test or Orin does not fail the run:

   ```text
   BRINGUP_HEALTH=pass ... imx6=fitted radio=pass orin=aleph-f861 ...
   ```

[fsw/BRINGUP.md](https://github.com/elodin-sys/elodin/blob/main/fsw/BRINGUP.md) has the requirements, every step, troubleshooting, and the bench procedure for suspect boards.

### Where the code is

| Folder | What is in it |
| --- | --- |
| [aleph](https://github.com/elodin-sys/elodin/tree/main/aleph) | AlephOS: the NixOS configuration, `deploy.sh`, and the SSD installers |
| [fsw/sensor-fw](https://github.com/elodin-sys/elodin/tree/main/fsw/sensor-fw) | Default firmware of the flight controller (STM32H747) |
| [fsw/serial-bridge](https://github.com/elodin-sys/elodin/tree/main/fsw/serial-bridge), [fsw/mekf](https://github.com/elodin-sys/elodin/tree/main/fsw/mekf) | On the Orin: flight controller data into Elodin-DB, and the attitude filter |
| [fsw/aleph-status](https://github.com/elodin-sys/elodin/tree/main/fsw/aleph-status) | `aleph-status` and its stack check |
| [fsw/probe](https://github.com/elodin-sys/elodin/tree/main/fsw/probe), [fsw/selftest](https://github.com/elodin-sys/elodin/tree/main/fsw/selftest), [fsw/elrs](https://github.com/elodin-sys/elodin/tree/main/fsw/elrs) | Debug probe firmware, hardware self-test, and ExpressLRS tools |

### Working with an AI agent

The repository has instructions for coding agents, in `.cursor/skills`. Open it in Cursor and ask, for example, "bring up this stack" or "deploy to my Aleph":

- [aleph-stack-bringup](https://github.com/elodin-sys/elodin/blob/main/.cursor/skills/aleph-stack-bringup/SKILL.md): bring up and check stacks, and find out why one failed
- [elodin-aleph](https://github.com/elodin-sys/elodin/blob/main/.cursor/skills/elodin-aleph/SKILL.md): deploys, NixOS modules, flight software services, and flashing the STM32
- [elodin-db](https://github.com/elodin-sys/elodin/blob/main/.cursor/skills/elodin-db/SKILL.md): recording, querying and replicating data
