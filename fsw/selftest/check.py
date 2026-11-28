#!/usr/bin/env python3
"""Run the H747 self-test through the G0 probe's two CDC consoles."""

import argparse
import os
import re
import selectors
import termios
import time


SUMMARY = re.compile(rb"=== (\d+) passed, (\d+) failed, (\d+) warnings ===")


def open_uart(path: str) -> int:
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attrs = termios.tcgetattr(fd)
    attrs[0] = attrs[1] = attrs[3] = 0
    attrs[2] &= ~(termios.PARENB | termios.CSTOPB | termios.CSIZE)
    attrs[2] |= termios.CS8 | termios.CREAD | termios.CLOCAL
    if hasattr(termios, "CRTSCTS"):
        attrs[2] &= ~termios.CRTSCTS
    attrs[4] = attrs[5] = termios.B115200
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    return fd


def run_once(uart3: int, uart6: int, timeout: float, stacked: bool) -> tuple[int, int, int]:
    for fd in (uart3, uart6):
        termios.tcflush(fd, termios.TCIOFLUSH)

    selector = selectors.DefaultSelector()
    selector.register(uart3, selectors.EVENT_READ, "uart3")
    selector.register(uart6, selectors.EVENT_READ, "uart6")
    os.write(uart3, b"r")
    console = bytearray()
    responder = bytearray()
    ponged = False
    match = None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and match is None:
        for key, _ in selector.select(0.25):
            try:
                data = os.read(key.fd, 4096)
            except BlockingIOError:
                continue
            if not data:
                continue
            if key.data == "uart3":
                console.extend(data)
                match = SUMMARY.search(console)
            else:
                responder.extend(data)
                if not ponged and b"Aleph FC UART6 ping" in responder:
                    os.write(uart6, b"pong")
                    ponged = True
    selector.close()

    text = console.decode(errors="replace")
    print(text, end="" if text.endswith("\n") else "\n")
    if match is None:
        raise SystemExit("timed out waiting for a complete self-test summary")
    passed, failed, warnings = map(int, match.groups())
    required = [
        b"[PASS] ELRS download strap (PG5):",
        b"[PASS] ELRS reset + UART4 (PG6):",
        b"SPI_FAST_FLASH_BOOT",
        b"[PASS] UART6 (PC6/PC7): ping sent, pong received",
    ]
    if stacked:
        required += [
            b"self-test (stack-safe)",
            b"Stack-safe exclusions: CAN drive, connector/microSD drive, carrier-translator checks",
        ]
    missing = [needle.decode() for needle in required if needle not in console]
    if failed or not ponged or missing:
        raise SystemExit(
            f"self-test rejected: passed={passed} failed={failed} warnings={warnings} "
            f"uart6_pong={ponged} missing={missing}"
        )
    print(
        f"HOST_CHECK=pass passed={passed} failed={failed} warnings={warnings} "
        f"uart6_pong={str(ponged).lower()} mode={'stacked' if stacked else 'isolated'}"
    )
    return passed, failed, warnings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("uart3")
    parser.add_argument("uart6")
    parser.add_argument("--stacked", action="store_true")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    uart3 = open_uart(args.uart3)
    uart6 = open_uart(args.uart6)
    try:
        for run in range(1, args.runs + 1):
            if args.runs > 1:
                print(f"=== host run {run}/{args.runs} ===")
            run_once(uart3, uart6, args.timeout, args.stacked)
    finally:
        os.close(uart3)
        os.close(uart6)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
