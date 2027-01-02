+++
title = "Flash the Flight Controller"
description = "Flash new firmware to the flight controller"
draft = false
weight = 105
sort_by = "weight"

[extra]
lead = "Flash and debug firmware on the flight controller"
toc = true
top = false
order = 4
icon = ""
+++


The flight controller has a built-in debug probe on [its own USB-C port](/home/aleph/setup#ports), the lower one at the front. It works as a CMSIS-DAP probe with standard tools such as
[probe-rs](https://probe.rs/docs/getting-started/installation) or [OpenOCD](https://openocd.org/), and adds two serial consoles. Its firmware is in
[fsw/probe](https://github.com/elodin-sys/elodin/tree/main/fsw/probe).

### Building and flashing from your computer

Clone the `elodin` repository, connect the flight controller's USB-C to your computer, then build and flash its default firmware:

```sh
git clone https://github.com/elodin-sys/elodin.git
cd elodin/fsw/sensor-fw
cargo rrb fw
```

The log of the firmware appears in the terminal. Close it with Ctrl-C. The
[sensor-fw README](https://github.com/elodin-sys/elodin/blob/main/fsw/sensor-fw/README.md) has the tools to install, and how to
read the data that the firmware stores on a microSD card.

### Flashing from the Orin NX via `deploy.sh`

Every deploy also flashes the STM32H7 from the Orin NX, if its firmware changed. From the `aleph/` directory:

```sh
./deploy.sh root@fde1:2240:a1ef::1                # sensor-fw, the default
./deploy.sh -c c-blinky root@fde1:2240:a1ef::1    # an LED blinker, for bring-up
```

The `sensor-fw-flash` (or `c-blinky-flash`) service on Aleph resets the STM32 into its ROM bootloader, and writes and verifies the
firmware over the board-to-board UART. It works whatever the STM32 is running.

### Verifying the Flash

On Aleph, with the stack lying still:

```sh
aleph-status --check
```

It checks the live sensor data, and every link between the boards. For more detail:

```sh
journalctl -u sensor-fw-flash -n 50 --no-pager
journalctl -u serial-bridge -n 50 --no-pager
```

### Viewing Logs in the Editor

`serial-bridge` forwards the MCU lines into Elodin-DB as `LogEntry` messages on the `aleph.stm32.log` stream.

Connect the Editor to Aleph. They are in the **STM32 log** tab.

### Manual Flashing on Aleph

If you need to bypass deploy-driven flashing and run the tool directly on the Orin NX:

```sh
sudo flash-mcu --elf <elf path>
# or, if you already have a raw binary:
sudo flash-mcu --bin <bin path>
```
