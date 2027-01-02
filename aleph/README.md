# Aleph NixOS Configuration

## Install Nix

- [Determinate Nix installer](https://determinate.systems/nix-installer) (recommended)
- [Upstream Nix installer](https://nix.dev/manual/nix/latest/installation/installing-binary#multi-user-installation)

<details>

<summary>Nix Setup</summary>

### Determinate Nix

Add your username to "trusted-users" in `/etc/nix/nix.custom.conf`:
```
# /etc/nix/nix.custom.conf
trusted-users = root <your_username>
```

Restart the nix-daemon:
```sh
# macOS:
sudo launchctl kickstart -k system/systems.determinate.nix-daemon
# Linux:
sudo systemctl restart nix-daemon.service
```

### Upstream Nix

Enable some nix experimental features and add your username to "trusted-users" in `/etc/nix/nix.conf`:
```
# /etc/nix/nix.conf
experimental-features = nix-command flakes
trusted-users = root <your_username>
```

Restart the nix-daemon:
```sh
# macOS:
sudo launchctl kickstart -k system/org.nixos.nix-daemon
# Linux:
sudo systemctl restart nix-daemon.service
```

</details>

## Ports

Blue is the Orin carrier (EL0001 v4), orange the flight controller below it (EL0002 rev 7). Shaded labels are the ones setup and bring-up need.

![Aleph ports, front and right side](../docs/public/static/assets/aleph-ports-front.jpg)

![Aleph ports, back and left side](../docs/public/static/assets/aleph-ports-rear.jpg)

The pinouts are in the [setup guide](https://docs.elodin.systems/home/aleph/setup#connector-pinouts).

There are four USB-C ports. Two of them sit right above each other at the front: USB-C3 on the carrier, and the flight controller's own. USB-C0 takes USB devices, up to USB 3 speed. A device that is already plugged in when the Orin boots runs at USB 2 speed, until you plug it in again. USB-C0 has no DisplayPort: the lanes are routed, but its USB power controller (TPS25751, U25) cannot negotiate DisplayPort.

### USB-C3: serial console

USB-C3 shows the Orin from the first boot loader to the login prompt, at 115200 baud. **Connect it to a USB-A port, or through a USB-A adapter.** On a computer's USB-C port the console does not appear: the carrier's USB power controller (TPS25751, U27) is configured to take the USB host role, and the console chip behind it can only be a device.

<details>

<summary>Use it on a USB-C port, and how to fix it for good</summary>

Until the next power-off, run this on the Orin:

```bash
i2ctransfer -f -y 1 w6@0x21 0x29 0x04 0x72 0x30 0x81 0x00   # prefer the device role
i2ctransfer -f -y 1 w6@0x21 0x08 0x04 0x53 0x57 0x55 0x46   # swap now
```

The lasting fix is a new configuration in U27's EEPROM (U28). Nobody has done this on an Aleph yet, so try it on one stack first:

1. In [TI's configuration tool](https://dev.ti.com/gallery/view/USBPD/USBCPD_Application_Customization_Tool/), choose TPS25751 and answer: source and sink (DRP) without battery charger, 15 W source, 100 W sink, prefers to sink power, USB 2, **preferred data role Device**, no BC1.2, no liquid detection, TI's vendor and product ID. Export the full flash binary.
2. On the Orin, connect the EEPROM to the I2C bus with `i2ctransfer -f -y 1 w1@0x71 0x01`. It answers at address 0x50, with two address bytes and 128-byte pages. Save its 64 KB first.
3. Compare the two. Apart from TI's firmware, only the data role should differ. The role is register 0x29: `72 c0 81 00` now, `72 30 81 00` afterwards.
4. Write the binary, read it back and compare. Disconnect the EEPROM with `i2ctransfer -f -y 1 w1@0x71 0x00`, then power-cycle the stack.

USB-C0 has the same configuration on mux channel 1 (`0x02`). Leave it alone: that port is meant to be a host.

</details>

## Initial Setup

When you receive Aleph, it comes with NixOS pre-installed. On first login you will be prompted to connect the device to WiFi and create a new user account.

### Connect Aleph to WiFi
First connect to [USB-C1](#ports), on the right edge of the carrier. This port has an Ethernet gadget enabled that will allow you to SSH into Aleph.

Run `ssh root@fde1:2240:a1ef::1`. The default password is `root`. Once logged in you will be guided through the setup. If the setup does not start, you can manually start it by running `aleph-setup`.

1. **SSH to Aleph**: Log in to Aleph using SSH. The default root password is `root`.
   ```bash
   ssh root@fde1:2240:a1ef::1
   ```
   This IPv6 address is configured in the [modules/usb-eth.nix](modules/usb-eth.nix) file.

   To log in without a password from now on, copy your key over first: `ssh-copy-id root@fde1:2240:a1ef::1`. Every Aleph has the same address here, so SSH refuses to connect to a second one (`REMOTE HOST IDENTIFICATION HAS CHANGED`). Forget the first with `ssh-keygen -R fde1:2240:a1ef::1`.

2. **Connect to WiFi**: Use [`iwctl`](https://wiki.archlinux.org/title/Iwd#Connect_to_a_network) to connect to your wireless network. The following command will prompt you for your WiFi password:
   ```bash
   iwctl station wlan0 connect "YourNetworkName"
   ```

After connecting to WiFi, Aleph will store your network credentials and reconnect automatically on subsequent boots. You can verify the connection with `ping google.com` or by checking the assigned IP address with `ip addr show wlan0`.

Once connected to WiFi, you can SSH directly to Aleph over your wireless network using its unique `.local` domain name. Find your device's hostname by running the `hostname` command (e.g., `aleph-99a2`), then connect using: `ssh aleph-99a2.local`. The USB Ethernet connection will remain available as a fallback access method with `fde1:2240:a1ef::1` as the static IPv6 address.

[![asciicast](https://asciinema.org/a/716409.svg)](https://asciinema.org/a/716409)

## System Update

This is the recommended development workflow for iterating on the NixOS configuration. It's significantly faster than the fresh install method (described below) and easier to revert in case of mistakes.

1. Ensure you can SSH into Aleph over WiFi (recommended) or via [USB-C1](#ports), which has the Ethernet gadget.

2. Modify the NixOS configuration in `flake.nix`, `kernel/`, or `modules/`.

3. Run `./deploy.sh` to deploy with default settings, or specify a custom `user@host` target:
   ```bash
   # Deploy using default settings ($USER@fde1:2240:a1ef::1)
   ./deploy.sh
   # Deploy using a custom SSH target (also accepts a ssh alias if one is set)
   ./deploy.sh root@aleph-99a2.local
   # Pass raw SSH options with the -o option, for example a ssh key
   ./deploy.sh -o "-i $HOME/.ssh/key_file -o StrictHostKeyChecking=no" root@aleph-99a2.local
   # The deploy script also accepts ssh options via the NIX_SSHOPTS environment variable
   NIX_SSHOPTS="-i $HOME/.ssh/key_file -o StrictHostKeyChecking=no" ./deploy.sh root@aleph-99a2.local
   # Flash a custom configuration with the --config option (defaults to `sensor-fw` STM firmware):
   # Options go before the target.
   ./deploy.sh -c base root@aleph-99a2.local        # base config; no STM firmware
   ./deploy.sh -c c-blinky root@aleph-99a2.local    # base + c-blinky STM FW

   # Show all available options
   ./deploy.sh --help
   ```
   **Note:** the custom configurations accepted by the deploy script are the variables named in
   `customConfigurations` and `nixosConfigurations` in `flake.nix`.

   The deploy script is also packaged and can be run as follows:
   ```
   nix run .#deploy -- -c "base" aleph-99a2.local
   ```
   **Note:** if calling the deploy script this way, you must pass options after the double-hyphen.

The deploy script will:
- Build the NixOS configuration
- Copy all necessary store paths to Aleph
- Activate the new configuration
- Create a new bootloader entry

The default system configuration for Aleph flashes `sensor-fw` STM32 firmware and ensures 
`serial-bridge` starts afterward so the flight controller's sensor data can be streamed into Elodin-DB.
To switch to a "blink sketch", set `aleph.stm.firmware = "c-blinky"` in your configuration.
All STM configurations start a `[firmware-name]-flash` one-shot service.
The service runs `flash-mcu`, which resets the STM32 into its ROM bootloader with `BOOT0` and `NRST`
(carrier GPIO9 and GPIO11), and writes and verifies the firmware over `/dev/ttyTHS1` in a few seconds.
It works whatever the STM32 is running.

`sensor-fw` then sends its data over the USB link between the STM32 and the Orin, and `serial-bridge`
writes it into Elodin-DB. STM32 log lines appear on the `aleph.stm32.log` message stream. Connect the
Editor to `[fde1:2240:a1ef::1]:2240` to see attitude, sensors and power.

To check that a whole stack is healthy, let it lie still and run:

```bash
aleph-status --check
```

Useful verification commands on Aleph:

```bash
journalctl -u c-blinky-flash -n 50 --no-pager
journalctl -u serial-bridge -n 50 --no-pager
```

To revert to the previous configuration, reboot and select the previous bootloader entry from the boot menu.

NOTE: The bootloader can only be accessed via the serial console. So, you'll need to connect [USB-C3](#usb-c3-serial-console).

## Fresh Install / Recovery (initrd flash over USB-C)

This is the recommended way to bring up a bare Aleph or recover an unbootable unit. One command flashes the UEFI bootloader (QSPI) **and** installs NixOS to the M.2 NVMe over the recovery USB-C port — NVIDIA's supported initrd-flash flow for Orin NX + NVMe.

**Host requirements:** x86_64 Linux, Nix with flakes, access to a native aarch64-linux builder, and a good USB-C cable to the recovery port.

1. Connect the carrier's [USB-C1](#ports) (J10, on the right edge) to the host. It is the recovery port, and later the SSH port. Attaching a serial console on USB-C3 (J8, 115200) is strongly recommended. It is the only place device-side flash errors are reported:
   ```bash
   screen -L -Logfile /tmp/aleph-serial.log /dev/ttyACM0 115200
   ```
   Use a USB-A port or adapter on the host. On a USB-C port the console [does not appear](#usb-c3-serial-console).

2. Put Aleph into Force Recovery mode:
   - Power off the module.
   - Hold the recovery button (SW2, on the left edge) while powering on through the flight controller's battery input: a 4S pack, or 12-16.8 V. The Orin does not start from a 5 V USB-C source.
   - Confirm the device appears as NVIDIA APX:
     ```bash
     lsusb | grep -i nvidia
     # expected: 0955:7xxx NVIDIA Corp. APX
     ```

3. From `aleph/`, build then flash as root (prefer a direct USB port; docks often break RCM uploads):
   ```bash
   nix build --accept-flake-config .#packages.x86_64-linux.flash-initrd
   sudo ./result/flash-initrd
   ```
   Each run also self-logs to `/tmp/flash-initrd-<timestamp>.log`.

4. Wait for the script to report success. The device RCM-boots a small flashing initrd (~10 s upload), writes QSPI firmware, then fetches the ESP/root images from the host over the USB ethernet gadget (`192.168.7.0/24`, 9.5 GB compressed, so allow several minutes) and writes them to NVMe before rebooting into NixOS. The image is the default system with all flight software; its first boot also flashes `sensor-fw` onto the STM32.

5. After reboot, SSH in and continue with [Initial Setup](#initial-setup). New stacks go to the [bring-up](../fsw/BRINGUP.md) instead:
   ```bash
   ssh root@fde1:2240:a1ef::1   # password: root
   ```

Subsequent updates use `./deploy.sh` as usual.

## Fresh Install / Recovery (via USB / SD card)

This method installs a minimal base NixOS image on Aleph, returning the device to its factory state. It's useful primarily for recovery when the system becomes unbootable or severely corrupted. This method requires a USB drive with at least 8GB of space.

1. Compile the SD Image from source using Nix:
   ```bash
   nix build --accept-flake-config .#packages.aarch64-linux.sdimage
   ```

2. Flash the image to a USB drive.

    ⚠️ The `dd` command can cause **PERMANENT DATA LOSS** if used incorrectly. Double-check your device name before proceeding.

    - Identify your USB drive's device name:
        - **Linux:** Run `lsblk` and look for your USB drive (e.g., `/dev/sdb`, `/dev/sdc`).
        - **macOS**: Run `diskutil list` and identify your USB drive (e.g., `/dev/disk2`). For better performance, use the raw device path (e.g., `/dev/rdisk2`).
    - Unmount the USB drive:
        - **Linux:** `sudo umount /dev/sdX*` (replace `/dev/sdX` with your device name)
        - **macOS:** `sudo diskutil unmountDisk /dev/diskX` (replace `/dev/diskX` with your device identifier)
    - Write the image to the USB drive:
      ```bash
      # Replace /dev/sdX with your actual device name
      sudo dd if=aleph-os.img of=/dev/sdX bs=4M status=progress oflag=sync
      ```
    - Safely umount and remove the USB drive.

3. Boot Aleph from the USB drive.
    - Insert the USB drive into [USB-C0](#ports) on Aleph.
    - Power Aleph through the battery input.
    - The UEFI firmware should automatically boot from USB. If not, access the boot menu by connecting via serial console and pressing ESC during boot.

4. Connect to Aleph and run the installer.
    - Connect to Aleph using [USB-C1](#ports) (Ethernet gadget).
    - SSH into Aleph (password: `root`).
      ```bash
      ssh root@fde1:2240:a1ef::1
      ```
    - Run the installer script and follow the prompts.
      ```bash
      aleph-installer
      ```

5. Remove the USB drive and reboot Aleph.

After rebooting, you can re-establish SSH connectivity and proceed with the initial setup as described in the earlier sections.

<details>

<summary>Appendix</summary>

## Manual WiFi Setup

1. **Establish Connection**: Connect to Aleph via [USB-C1](#ports), which has the Ethernet gadget. This sets up a local network connection between your computer and Aleph over USB.

2. **SSH to Aleph**: Log in to Aleph using SSH. The default root password is `root`.
   ```bash
   ssh root@fde1:2240:a1ef::1
   ```
   This IPv6 address is configured in the [modules/usb-eth.nix](modules/usb-eth.nix) file.

3. **Connect to WiFi**: Use [`iwctl`](https://wiki.archlinux.org/title/Iwd#Connect_to_a_network) to connect to your wireless network. The following command will prompt you for your WiFi password:
   ```bash
   iwctl station wlan0 connect "YourNetworkName"
   ```

After connecting to WiFi, Aleph will store your network credentials and reconnect automatically on subsequent boots. You can verify the connection with `ping google.com` or by checking the assigned IP address with `ip addr show wlan0`.

Once connected to WiFi, you'll be able to SSH directly to Aleph over your wireless network, which is more convenient for ongoing development. The USB Ethernet connection will remain available as a fallback access method.

</details>
