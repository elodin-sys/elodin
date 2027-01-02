+++
title = "Factory Reset"
description = "Reset your Aleph to factory settings."
draft = false
weight = 105
sort_by = "weight"

[extra]
lead = "Reset your Aleph to factory settings"
toc = true
top = false
order = 5
icon = ""
+++


## Carrier Board

If you have broken the OS image beyond repair, or are simply replacing the SSD. These steps will install a fresh OS onto the SSD.

If you have an x86-64 Linux computer, the [flash over USB-C](https://github.com/elodin-sys/elodin/blob/main/aleph/README.md#fresh-install--recovery-initrd-flash-over-usb-c) is easier, and needs no flash drive.

### Requirements
- A flash drive with at least 16GB of storage
- An adapter from USB A to USB C - not necessary if you are using a USB C flash drive

### Flash USB Drive

Compile the SD Image from source using Nix:

```bash
git clone git@github.com:elodin-sys/elodin.git
cd elodin/aleph
nix build --accept-flake-config .#packages.aarch64-linux.sdimage
```

Then you will need to write this image onto your flash drive. There are a number of methods to do this. The two easiest (in ascending order of difficulty) are:

1. Using balenaEtcher - https://etcher.balena.io - This is the recommended way if it works on your machine
2. Using dd - `dd if=<path to img> of=<path to your usb drive> bs=8M status=progress` - Use this with caution you can easily overwrite an entire disk you care about

### HW Setup

Now that you have a flashed USB drive, plug it into [USB-C0](/home/aleph/setup#ports) on Aleph, and power Aleph through the battery input (12-16.8 V).

It is easiest to connect to Aleph through the [serial console](/home/aleph/setup#connecting-via-the-serial-console) for the next steps, though if that is not an option you can do this over SSH on USB-C1 as well.

### Boot Device Selection

{% alert(kind="notice") %}
You can only select the boot device over serial port. If you are using ssh, skip ahead to the install commands
{% end %}

While connected to the serial port, hit the reset button on Aleph. After some time, you will see a prompt with the below text:

```
t23x_general System firmware
version 36.5.0-d0523d1d607f
ESC   to enter Setup.
F11   to enter Boot Manager Menu.
s     to enter Shell.
Enter to continue boot.
```

You want to enter the Boot manager by hitting F11. From there if the USB drive is plugged in correctly you should be able to select it.

### OS Install

Aleph should put into a NixOS install. Once it is booted login with `root:root`.

Once logged in you can run `aleph-installer` which will flash the OS image to your internal SSD.

## Flight Controller Debug Probe

The probe updates over the flight controller's USB-C. See
[fsw/probe](https://github.com/elodin-sys/elodin/blob/main/fsw/probe/README.md#recovery).
