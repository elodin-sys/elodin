#!/usr/bin/env python3
"""Run the H747 self-test, or one of its commands, through the G0 probe's two CDC consoles."""

import argparse
import os
import re
import selectors
import termios
import time

SUMMARY = re.compile(rb"=== (\d+) passed, (\d+) failed, (\d+) warnings ===")
IMX6_ABSENT = b"[INFO] IMX-6 (U26): not fitted"
IMX6_REQUIRED = [b"[PASS] IMX-6 (SPI2, U26):", b"[PASS] IMX-6 UART5 (PB13/PB12):"]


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


def command(
    uart3: int, uart6: int, key: str, done: re.Pattern[bytes], timeout: float
) -> tuple[bytes, re.Match[bytes], bool]:
    """Send a key and collect the console from its [CMD] echo until `done` matches.

    The echo skips output of a run that was already in progress.
    """
    for fd in (uart3, uart6):
        termios.tcflush(fd, termios.TCIOFLUSH)

    echo = f"[CMD] {key}\r\n".encode()
    selector = selectors.DefaultSelector()
    selector.register(uart3, selectors.EVENT_READ, "uart3")
    selector.register(uart6, selectors.EVENT_READ, "uart6")
    os.write(uart3, key.encode())
    console = bytearray()
    responder = bytearray()
    started = ponged = False
    match = None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and match is None:
        for ready, _ in selector.select(0.25):
            try:
                data = os.read(ready.fd, 4096)
            except BlockingIOError:
                continue
            if ready.data == "uart3":
                console.extend(data)
                if not started and echo in console:
                    del console[: console.index(echo) + len(echo)]
                    started = True
                if started:
                    match = done.search(console)
            elif started:
                responder.extend(data)
                if not ponged and b"Aleph FC UART6 ping" in responder:
                    os.write(uart6, b"pong")
                    ponged = True
    selector.close()

    text = console.decode(errors="replace")
    print(text, end="" if text.endswith("\n") else "\n")
    if match is None:
        raise SystemExit(
            f"timed out waiting for {'the end of' if started else 'an answer to'} '{key}'"
        )
    return bytes(console), match, ponged


def run_once(uart3: int, uart6: int, timeout: float, stacked: bool, imx6: str) -> None:
    console, match, ponged = command(uart3, uart6, "r", SUMMARY, timeout)
    passed, failed, warnings = map(int, match.groups())
    absent = IMX6_ABSENT in console
    required = [
        b"self-test (stack-safe) ===" if stacked else b"Flight Controller self-test ===",
        b"[PASS] ELRS download strap (PG5):",
        b"[PASS] ELRS reset + UART4 (PG6):",
        b"SPI_FAST_FLASH_BOOT",
        b"[PASS] UART6 (PC6/PC7): ping sent, pong received",
    ]
    if imx6 == "yes" or (imx6 == "auto" and not absent):
        required += IMX6_REQUIRED
    if imx6 == "no":
        required.append(IMX6_ABSENT)
    missing = [needle.decode() for needle in required if needle not in console]
    if failed or not ponged or missing:
        raise SystemExit(
            f"self-test rejected: passed={passed} failed={failed} warnings={warnings} "
            f"uart6_pong={ponged} missing={missing}"
        )
    print(
        f"HOST_CHECK=pass passed={passed} failed={failed} warnings={warnings} "
        f"uart6_pong={str(ponged).lower()} mode={'stacked' if stacked else 'isolated'} "
        f"imx6={'absent' if absent else 'fitted'}"
    )
    if absent and imx6 == "auto":
        print("NOTE: no IMX-6 detected. If this board has one, it is dead: use --imx6 yes.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uart3")
    parser.add_argument("uart6")
    parser.add_argument("--stacked", action="store_true")
    parser.add_argument(
        "--imx6",
        choices=["auto", "yes", "no"],
        default="auto",
        help="whether U26 is populated; auto accepts a board without one",
    )
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--key", help="send this command instead of running the self-test")
    parser.add_argument("--until", help="with --key, stop at this text instead of a summary")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    uart3 = open_uart(args.uart3)
    uart6 = open_uart(args.uart6)
    try:
        if args.key:
            done = re.compile(re.escape(args.until.encode())) if args.until else SUMMARY
            _, match, _ = command(uart3, uart6, args.key, done, args.timeout)
            if not args.until and int(match.group(2)):
                raise SystemExit(f"'{args.key}' reported failures")
            return 0
        for run in range(1, args.runs + 1):
            if args.runs > 1:
                print(f"=== host run {run}/{args.runs} ===")
            run_once(uart3, uart6, args.timeout, args.stacked, args.imx6)
    finally:
        os.close(uart3)
        os.close(uart6)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
