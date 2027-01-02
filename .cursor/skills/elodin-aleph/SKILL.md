---
name: elodin-aleph
description: Deploy and configure AlephOS on flight computers, write flight software services, and manage NixOS modules for the Aleph platform. Use when working with aleph/, deploying to Jetson Orin hardware, writing NixOS modules, flashing firmware, or composing a flight software stack.
---

# Elodin Aleph

Aleph is an NVIDIA Jetson Orin-based flight computer running NixOS. The `aleph/` directory contains NixOS modules, packages, and deployment tooling for composing a Linux flight software stack.

## Quick Reference

```bash
# SSH into Aleph (USB-C rightmost port)
ssh root@fde1:2240:a1ef::1          # Default password: root

# SSH over WiFi (after setup)
ssh aleph-99a2.local                 # Hostname shown by `hostname` command

# Deploy configuration changes
./deploy.sh                          # Default: $USER@fde1:2240:a1ef::1
./deploy.sh root@aleph-99a2.local    # Custom SSH target. Options go before it

# Is this stack healthy? On Aleph, lying still
aleph-status --check

# Build SD image for fresh install
nix build --accept-flake-config .#packages.aarch64-linux.sdimage
```

## Initial Setup

1. Connect USB-C to rightmost port on Aleph
2. `ssh root@fde1:2240:a1ef::1` (password: `root`)
3. Follow `aleph-setup` wizard (or run it manually)
4. Connect to WiFi: `iwctl station wlan0 connect "NetworkName"`
5. Verify: `ping google.com`

After WiFi setup, SSH directly via `aleph-XXXX.local`.

## Development Workflow

The recommended cycle for iterating on the NixOS configuration:

1. Edit files in `aleph/flake.nix`, `aleph/modules/`, or `aleph/kernel/`
2. Run `./deploy.sh` from the `aleph/` directory
3. The script builds, copies store paths, and activates the new config
4. To revert: reboot and select previous bootloader entry (requires serial console on left USB-C port)

## NixOS Module System

Configuration is in `aleph/flake.nix`, composed from modules in `aleph/modules/`:

### Hardware & Base
| Module | Purpose |
|--------|---------|
| `hardware.nix` | Forked kernel, device tree for Orin |
| `fs.nix` | SD-card image compatibility |
| `usb-eth.nix` | USB Ethernet gadget (IPv6 `fde1:2240:a1ef::1`) |
| `wifi.nix` | WiFi via iwd |
| `minimal.nix` | Minimal NixOS profile |
| `aleph-base.nix` | Base configuration |
| `aleph-dev.nix` | Dev packages (CUDA, OpenCV, git) |

### Flight Software Services
| Module | Purpose |
|--------|---------|
| `c-blinky.nix` | STM32 firmware flash-on-deploy + serial-bridge ordering |
| `elodin-db.nix` | Elodin-DB telemetry database service |
| `aleph-serial-bridge.nix` | STM32 records → Elodin-DB, Orin telemetry → STM32 |
| `mekf.nix` | MEKF attitude estimation service |
| `msp-osd.nix` | MSP DisplayPort OSD for FPV goggles |
| `udp-component-broadcast.nix` | UDP component broadcasting |
| `udp-component-receive.nix` | UDP component receiving |
| `elodinsink.nix` | GStreamer plugin for video → Elodin-DB |
| `tegrastats-bridge.nix` | Orin SoC telemetry bridge |

### Setup & Status
| Module | Purpose |
|--------|---------|
| `aleph-setup.nix` | First-time setup wizard |
| `installer.nix` | USB installer system |

## Template flake.nix

`aleph/template/flake.nix` is the starting point for user configurations. It imports Aleph modules and configures services:

```nix
# Key structure in template/flake.nix
{
  inputs.elodin.url = "github:elodin-sys/elodin";

  outputs = { self, elodin, nixpkgs }: {
    nixosConfigurations.aleph = nixpkgs.lib.nixosSystem {
      modules = [
        elodin.nixosModules.aleph-base
        elodin.nixosModules.elodin-db
        elodin.nixosModules.mekf
        # ... other modules
      ];
    };
  };
}
```

## Available FSW Applications

These Rust applications in `fsw/` run as NixOS services on Aleph:

| Application | Path | Purpose |
|-------------|------|---------|
| `c-blinky` | `fsw/c-blinky/` | STM32H747 bare-metal LED blink + UART COBS logging |
| `sensor-fw` | `fsw/sensor-fw/` | STM32H747 firmware: IMUs, IMX-6, mag, baro → USB |
| `serial-bridge` | `fsw/serial-bridge/` | Serial port → Elodin-DB (parses EL COBS frames) |
| `mekf` | `fsw/mekf/` | Sensor fusion for attitude estimation |
| `msp-osd` | `fsw/msp-osd/` | OSD telemetry display for FPV |
| `gstreamer` | `fsw/gstreamer/` | H.264 video → Elodin-DB (`elodinsink`) |
| `video-streamer` | `fsw/video-streamer/` | Video files → AV1 → Elodin-DB |
| `udp_component_broadcast` | `fsw/udp_component_broadcast/` | Real-time UDP component sharing |
| `aleph-status` | `fsw/aleph-status/` | System status display, and `--check` for the whole stack |
| `aleph-setup` | `fsw/aleph-setup/` | Interactive first-time setup |
| `blackbox` | `fsw/blackbox/` | Blackbox data processing |
| `lqr` | `fsw/lqr/` | LQR control system |

## Fresh Install / Recovery

For unbootable or corrupted systems:

1. Build SD image: `nix build --accept-flake-config .#packages.aarch64-linux.sdimage`
2. Flash to USB: `sudo dd if=aleph-os.img of=/dev/sdX bs=4M status=progress oflag=sync`
3. Boot from middle USB-C port
4. SSH via rightmost USB-C: `ssh root@fde1:2240:a1ef::1`
5. Run `aleph-installer`
6. Remove USB and reboot

## MCU Operations

```bash
# Reset the STM32 MCU
reset-mcu --app                    # Boot application firmware
reset-mcu --bootloader             # Enter ROM bootloader (BOOT0 high + NRST pulse)
reset-mcu --nrst-low               # Hold NRST low
reset-mcu --nrst-high              # Release NRST high
reset-mcu --boot0-high             # Hold BOOT0 high

# Flash firmware over the board-to-board UART
flash-mcu --bin firmware.bin       # Flash binary to 0x08000000
flash-mcu --elf firmware.elf       # Flash ELF (objcopy to bin first)
```

## Flashing and talking to the STM32H747

The Orin flashes the STM32 through its ROM UART bootloader on `/dev/ttyTHS1`. The `sensor-fw-flash` or `c-blinky-flash` service does it during `deploy.sh`, when the firmware changed. Afterwards `sensor-fw` uses USB: `/dev/serial/by-id/usb-Elodin_Aleph_Flight_Controller-if00`.

Three things make or break the bootloader (`aleph/scripts/flash-mcu.py`):

- **D+ has to be high at reset.** The ROM reads PB15, which is USB D+ to the Orin. If it is low, the ROM ignores the UART forever. The Orin's USB host pulls it low, so `flash-mcu` loads the `aleph_mcu_boot` kernel module, which releases that pull-down.
- **The sync byte has to follow within 0.3 s**, before a computer on the flight controller's USB-C captures the ROM.
- **The STM32 must not leave UART1 TX (PA9) floating** while the Orin has the port open. The Orin then receives zeros without end and its watchdog resets it. Every firmware has to drive PA9.

**GPIO mapping:** BOOT0 is gpiochip0 line 144, NRST line 106, the interrupt line from the STM32 line 85.

The carrier's GPIO expander (TCAL9539 at 0x74, I2C bus 1) comes from a device tree overlay in `aleph/modules/hardware.nix`: the kernel's own device tree describes an older carrier.

## STM32 Firmware (c-blinky)

`fsw/c-blinky/main.c` is bare-metal C for the STM32H747 CM7 core. Runs on HSI at 64MHz (no PLL). Outputs COBS-encoded EL log frames on USART1 PA9 (TX) at 115200 8N1. The `serial-bridge` service parses these frames and forwards them to elodin-db as `aleph.stm32.log`.

EL frame wire format: `0x00 | COBS(['E','L', ver=1, kind=1, level, ...msg...]) | 0x00`

Built by Nix (`aleph/pkgs/c-blinky.nix`) using `arm-none-eabi-gcc`. Produces `firmware.elf` and `firmware.bin`.

## Elodin-DB on Aleph

The `elodin-db.nix` module defaults to `dbUniqueOnBoot = true`, creating a fresh timestamped elodin-db instance on each deploy/boot at `/db/default-YYYYMMDD-HHMMSS` on port 2240. The `elodin-db-default` oneshot manages the lifecycle: it stops any old `elodin-db@*` template instances and waits for port 2240 to be free before starting the new one. The template service has `stopIfChanged = false; restartIfChanged = false` so NixOS activation never races with it. Set `dbUniqueOnBoot = false` for a single persistent `/db/default` instance.

Each fresh database records the shared asset root (`services.elodin-db.assetsDir`, default `/var/lib/elodin/assets` — the `ELODIN_ASSETS` tree seeded by the `elodin` module) as its asset source via `elodin-db run --assets` and copies in the files its schematics reference, so a HITL recording carries its schematic assets under `{db}/assets/` and is a complete, portable record: copy the `/db/default-*` directory off the vehicle and serve it anywhere with `elodin-db run`. Set `assetsDir = null` to disable ingest.

Connect from a development machine: `elodin editor <aleph-ip>:2240`. New databases open with the Aleph view, `aleph/assets/schematics/main.kdl`. Set `services.elodin-db.alephSchematic = false` for the plain Data Overview.

For SITL work against the same flight stack, `examples/betaflight-sitl/` is the reference SITL example (Betaflight lockstep over UDP, recorded to a portable DB).

## Key References

- Full setup guide: [aleph/README.md](../../../aleph/README.md)
- Template configuration: [aleph/template/flake.nix](../../../aleph/template/flake.nix)
- Sensor firmware: [fsw/sensor-fw/README.md](../../../fsw/sensor-fw/README.md)
- MSP OSD service: [fsw/msp-osd/README.md](../../../fsw/msp-osd/README.md)
