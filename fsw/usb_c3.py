#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["hidapi>=0.14", "pyserial>=3.5"]
# ///
"""Set up the MCP2221A behind the carrier's USB-C3, and log in to the Orin through it.

usage: usb_c3.py HOSTNAME
"""

import sys
import time

import hid
import serial
from serial.tools import list_ports

USB_ID = (0x04D8, 0x00DD)
READ_FLASH, WRITE_FLASH, READ_RUNNING, RESET = 0xB0, 0xB1, 0x61, 0x70
GP_SETTINGS = 0x01
# GP0 low connects the chip to the Orin's I2C0. From the factory it blinks with
# console traffic, so make it an output that stays high.
GP0_OUTPUT_HIGH = 0x10


def wait_for(find, what: str):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if found := find():
            return found
        time.sleep(0.3)
    sys.exit(f"USB-C3: {what}")


def open_chip():
    try:
        chip = hid.device()
        chip.open(*USB_ID)
        return chip
    except OSError:
        return None


def command(chip, *request: int) -> list[int]:
    chip.write([0, *request, *[0] * (64 - len(request))])
    return chip.read(64, 2000)


def running_gp0(chip) -> int:
    return command(chip, READ_RUNNING)[22]


def set_up() -> None:
    chip = wait_for(open_chip, "no MCP2221A on USB")
    stored = command(chip, READ_FLASH, GP_SETTINGS)[4:8]
    if stored[0] != GP0_OUTPUT_HIGH:
        command(chip, WRITE_FLASH, GP_SETTINGS, GP0_OUTPUT_HIGH, *stored[1:])
        chip.write([0, RESET, 0xAB, 0xCD, 0xEF, *[0] * 60])
        chip.close()
        time.sleep(2)
        chip = wait_for(open_chip, "the MCP2221A did not come back")
    if running_gp0(chip) != GP0_OUTPUT_HIGH:
        sys.exit("USB-C3: the MCP2221A did not keep its GP0 setting")
    chip.close()


def find_port() -> str | None:
    return next((p.device for p in list_ports.comports() if (p.vid, p.pid) == USB_ID), None)


def log_in(hostname: str) -> None:
    with serial.Serial(wait_for(find_port, "no serial port"), 115200, timeout=0.3) as port:

        def until(*words: bytes) -> bytes:
            received = b""
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                received += port.read(4096)
                if any(word in received for word in words):
                    return received
            sys.exit(f"USB-C3: no {words[0].decode()!r} on the console, got {received[-200:]!r}")

        port.reset_input_buffer()
        port.write(b"\x03\r")
        if b"login:" in until(b"login:", b"]#"):
            port.write(b"root\r")
            until(b"assword:")
            port.write(b"root\r")
            until(b"]#")
        # The quotes keep the echo of the command from matching.
        port.write(b'echo "con""sole-$(hostname)"\r')
        until(f"console-{hostname}".encode())
        port.write(b"exit\r")
        port.flush()


set_up()
log_in(sys.argv[1])
print("USB-C3: MCP2221A set up, console works")
