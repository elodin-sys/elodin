"""Flash the flight controller's STM32H747 from the Orin, through its ROM UART bootloader.

Resets the STM32 into the bootloader, writes and verifies the image, and starts
it. Any firmware on the STM32 will do, or none. Needs root.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import termios
import time

PORT = "/dev/ttyTHS1"
BRIDGE = "serial-bridge.service"
SYNC, ACK, NACK = b"\x7f", b"\x79", b"\x1f"
# The booted system may predate this module, so load it from the current one.
MODPROBE = ["modprobe", "-d", "/run/current-system/kernel-modules"]


def run(*cmd: str) -> None:
    subprocess.run(cmd, check=True)


def replied(fd: int, byte: bytes, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if byte in os.read(fd, 4096):
                return True
        except BlockingIOError:
            time.sleep(0.001)
    return False


def sync() -> bool:
    """Send the sync byte until the bootloader answers. It has to answer fast.

    0.3 s after reset a computer on the flight controller's USB-C can capture the
    bootloader. And the port must not stay open while the STM32 is silent: its TX
    then floats low, which floods the Orin's UART driver until the watchdog bites.
    """
    fd = os.open(PORT, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        attrs = termios.tcgetattr(fd)
        attrs[0] = attrs[1] = attrs[3] = 0
        attrs[2] = termios.CS8 | termios.PARENB | termios.CREAD | termios.CLOCAL
        attrs[4] = attrs[5] = termios.B921600
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
        termios.tcflush(fd, termios.TCIOFLUSH)
        for _ in range(6):
            os.write(fd, SYNC)
            if replied(fd, ACK, 0.04):
                break
        else:
            return False
        # A late reply leaves extra sync bytes pending as half a command. Fill it
        # up until it is rejected, so the next byte starts a new one.
        for _ in range(2):
            os.write(fd, SYNC)
            if replied(fd, NACK, 0.02):
                return True
        return False
    finally:
        termios.tcflush(fd, termios.TCIOFLUSH)
        os.close(fd)


def enter_bootloader() -> None:
    for _ in range(5):
        run("reset-mcu", "--nrst-low")
        run("reset-mcu", "--boot0-high")
        run(*MODPROBE, "aleph_mcu_boot")
        try:
            run("reset-mcu", "--nrst-high")
            if sync():
                return
        finally:
            run(*MODPROBE, "-r", "aleph_mcu_boot")
    sys.exit(f"the STM32 bootloader does not answer on {PORT}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="flash-mcu",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    image = parser.add_mutually_exclusive_group(required=True)
    image.add_argument("--bin", help="raw image for 0x08000000")
    image.add_argument("--elf")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        binary = args.bin
        if args.elf:
            binary = f"{tmp}/firmware.bin"
            run("arm-none-eabi-objcopy", "-O", "binary", args.elf, binary)

        bridge = subprocess.run(["systemctl", "is-active", "--quiet", BRIDGE]).returncode == 0
        if bridge:
            run("systemctl", "stop", BRIDGE)
        try:
            enter_bootloader()
            # -c: already synchronised. 921600 must match sync().
            flash = ["stm32flash", "-c", "-b", "921600", "-m", "8e1"]
            run(*flash, "-v", "-w", binary, "-S", "0x08000000", PORT)
        finally:
            run("reset-mcu", "--app")
            if bridge:
                run("systemctl", "start", "--no-block", BRIDGE)


if __name__ == "__main__":
    main()
