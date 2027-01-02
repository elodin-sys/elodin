#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pyserial>=3.5"]
# ///
"""Wait for one debug probe and print its serial number, UART3 port and UART6 port."""

import sys
import time

from serial.tools import list_ports

deadline = time.monotonic() + 15
while True:
    consoles: dict[str, list[str]] = {}
    for port in list_ports.comports():
        if (port.vid, port.pid) == (0x1209, 0x0001) and port.serial_number:
            consoles.setdefault(port.serial_number, []).append(port.device)
    if len(consoles) > 1:
        sys.exit(f"connect one board at a time; found probes {', '.join(sorted(consoles))}")
    for serial, devices in consoles.items():
        if len(devices) == 2:
            # UART3 is the lower interface number, so the lower port name.
            print(serial, *sorted(devices, key=lambda d: (len(d), d)))
            sys.exit()
    if time.monotonic() > deadline:
        sys.exit("no debug probe with two consoles on USB")
    time.sleep(0.3)
