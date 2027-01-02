#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pyserial>=3.5"]
# ///
"""Bind the onboard ExpressLRS receiver to a bench Nomad and test the 2.4 GHz link.

Stick values go laptop -> Nomad -> radio -> ESP32-C3 -> STM32H747 -> probe UART6
-> laptop, and must come back unchanged. The Nomad runs the image from nomad.sh,
and the H747 the self-test. Needs probe-rs, to reset the H747.
"""

import argparse
import random
import subprocess
import time

import serial
from serial.tools import list_ports

TX, RX, HOST = 0xEE, 0xEC, 0xEF  # CRSF addresses: transmitter, receiver, us
LINK_STATS, CHANNELS, PING, INFO = 0x14, 0x16, 0x28, 0x29
ENTRY, READ, WRITE, COMMAND = 0x2B, 0x2C, 0x2D, 0x32
CENTRE, LOW, HIGH = 992, 191, 1792


def crc8(data: bytes, poly: int = 0xD5) -> int:
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ poly if crc & 0x80 else crc << 1) & 0xFF
    return crc


def frame(kind: int, payload: bytes) -> bytes:
    body = bytes([kind]) + payload
    return bytes([0xC8, len(body) + 1]) + body + bytes([crc8(body)])


def bind_command(dest: int) -> bytes:
    body = bytes([dest, HOST, 0x10, 0x01])
    return frame(COMMAND, body + bytes([crc8(bytes([COMMAND]) + body, 0xBA)]))


def channels_frame(values: list[int]) -> bytes:
    packed = sum(v << (11 * i) for i, v in enumerate(values))
    return frame(CHANNELS, packed.to_bytes(22, "little"))


def unpack_channels(payload: bytes) -> list[int]:
    packed = int.from_bytes(payload[:22], "little")
    return [(packed >> (11 * i)) & 0x7FF for i in range(16)]


class Crsf:
    def __init__(self, port: str, baud: int):
        self.port = serial.Serial(port, baud, timeout=0)
        self.buf = b""

    def send(self, data: bytes) -> None:
        self.port.write(data)

    def frames(self) -> list[tuple[int, bytes]]:
        """Every complete, valid frame received so far."""
        self.buf += self.port.read(4096)
        out = []
        while len(self.buf) >= 4:
            size = self.buf[1] + 2
            if self.buf[0] not in (0xC8, 0xEA, 0xEC) or not 4 <= size <= 64:
                self.buf = self.buf[1:]
                continue
            if len(self.buf) < size:
                break
            body = self.buf[2:size]
            if crc8(body[:-1]) != body[-1]:
                self.buf = self.buf[1:]
                continue
            out.append((body[0], body[1:-1]))
            self.buf = self.buf[size:]
        return out

    def ask(self, request: bytes, kind: int, match=lambda p: True, tries: int = 5) -> bytes:
        for _ in range(tries):
            self.send(request)
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline:
                for got, payload in self.frames():
                    if got == kind and match(payload):
                        return payload
                time.sleep(0.005)
        raise SystemExit(f"no reply to CRSF request {request.hex()}")


class Nomad(Crsf):
    def connect(self) -> None:
        # The module may have been reset by opening the port; give it time to boot.
        info = self.ask(frame(PING, bytes([0, HOST])), INFO, tries=20)[2:]
        name, rest = info.split(b"\0", 1)
        self.count = rest[12]
        print(
            f"transmitter: {name.decode()}, ExpressLRS {'.'.join(map(str, rest[9:12]))}, {self.count} settings"
        )

    def setting(self, index: int) -> dict:
        data, chunk = b"", 0
        while True:
            request = frame(READ, bytes([TX, HOST, index, chunk]))
            reply = self.ask(request, ENTRY, lambda p: p[1] == TX and p[2] == index)
            data += reply[4:]
            if reply[3] == 0:
                break
            chunk += 1
        kind = data[1] & 0x7F
        name, rest = data[2:].split(b"\0", 1)
        entry = {"index": index, "kind": kind, "name": name.decode(errors="replace")}
        if kind == 9:  # text selection
            options, rest = rest.split(b"\0", 1)
            entry |= {"options": options.decode(errors="replace").split(";"), "value": rest[0]}
        return entry

    def select(self, name: str, wanted: str) -> None:
        """Set the selection `name` to the first option that starts with `wanted`."""
        entry = next(
            (e for i in range(1, self.count + 1) if (e := self.setting(i))["name"] == name), None
        )
        if entry is None or "options" not in entry:
            raise SystemExit(f"the transmitter has no '{name}' setting")
        value = next((i for i, o in enumerate(entry["options"]) if o.startswith(wanted)), None)
        if value is None:
            raise SystemExit(f"'{name}' has no option '{wanted}': {entry['options']}")
        for _ in range(5):
            if self.setting(entry["index"])["value"] == value:
                print(f"  {name}: {entry['options'][value]}")
                return
            self.send(frame(WRITE, bytes([TX, HOST, entry["index"], value])))
            time.sleep(0.5)
        raise SystemExit(f"'{name}' did not change to '{wanted}'")


def find_nomad() -> str | None:
    """Port of a bench Nomad. Other CP2102N adapters don't answer like one."""
    for port in list_ports.comports():
        if (port.vid, port.pid) != (0x10C4, 0xEA60):
            continue
        nomad = Nomad(port.device, 460800)
        try:
            info = nomad.ask(frame(PING, bytes([0, HOST])), INFO, tries=10)
        except SystemExit:
            continue
        if b"Bench Nomad" in info:
            return port.device
    return None


def reset_h747() -> None:
    subprocess.run(["probe-rs", "reset", "--chip", "STM32H747XI"], check=True, capture_output=True)


def open_receiver(uart3: str, uart6: str) -> Crsf:
    """Restart the receiver and bridge its UART to UART6, through the self-test."""
    with serial.Serial(uart3, 115200, timeout=0.2) as console:
        console.reset_input_buffer()
        reset_h747()
        text, deadline, asked = b"", time.monotonic() + 45, False
        while time.monotonic() < deadline:
            text += console.read(4096)
            if not asked and b" warnings ===" in text:
                time.sleep(0.5)
                receiver = Crsf(uart6, 420000)
                console.write(b"c")
                asked = True
            if b"ELRS passthrough: normal boot" in text:
                return receiver
    raise SystemExit("the self-test did not open the receiver passthrough; is it on the H747?")


def pump(
    nomad: Nomad, receiver: Crsf, values: list[int], seconds: float
) -> tuple[list[list[int]], list[bytes]]:
    """Send values at 100 Hz; return the channels and link statistics the receiver sent."""
    seen, stats = [], []
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        nomad.send(channels_frame(values))
        nomad.frames()
        for kind, payload in receiver.frames():
            if kind == CHANNELS:
                seen.append(unpack_channels(payload))
            elif kind == LINK_STATS:
                stats.append(payload)
        time.sleep(0.01)
    return seen, stats


def wait_for_link(nomad: Nomad, receiver: Crsf, idle: list[int]) -> bool:
    # A newly bound receiver scans every rate; that takes about 36 s.
    deadline = time.monotonic() + 50
    while time.monotonic() < deadline:
        if pump(nomad, receiver, idle, 0.5)[0]:
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("nomad", nargs="?", help="the Nomad's serial port")
    parser.add_argument("uart3", nargs="?", help="the probe's UART3 console")
    parser.add_argument("uart6", nargs="?", help="the probe's UART6 console")
    parser.add_argument(
        "--find", action="store_true", help="only print the port of a bench Nomad, if there is one"
    )
    parser.add_argument(
        "--no-bind", action="store_true", help="the receiver is already bound to this Nomad"
    )
    parser.add_argument("--steps", type=int, default=40, help="random stick positions to check")
    parser.add_argument(
        "--min-lq", type=int, default=95, help="lowest acceptable average link quality, percent"
    )
    parser.add_argument(
        "--min-rssi", type=int, default=-75, help="lowest acceptable average RSSI, dBm"
    )
    args = parser.parse_args()
    if args.find:
        print(find_nomad() or "")
        return
    if not args.uart6:
        parser.error("needs NOMAD UART3 UART6")

    nomad = Nomad(args.nomad, 460800)
    nomad.connect()
    # A Nomad defaults to 900 MHz; the onboard receiver is 2.4 GHz only.
    nomad.select("RF Band", "2.4GHz")
    nomad.select("Packet Rate", "250Hz")

    receiver = open_receiver(args.uart3, args.uart6)
    idle = [CENTRE, CENTRE, LOW, CENTRE] + [LOW] * 12  # throttle low, disarmed
    pump(nomad, receiver, idle, 2)

    started = time.monotonic()
    for _ in range(3):  # the receiver can miss a bind, which is sent once
        if not args.no_bind:
            print("binding")
            receiver.send(bind_command(RX))
            pump(nomad, receiver, idle, 1)
            nomad.send(bind_command(TX))
        if wait_for_link(nomad, receiver, idle):
            break
    else:
        raise SystemExit("LINK=fail no link after 3 tries")
    print(f"link up after {time.monotonic() - started:.1f} s")
    pump(nomad, receiver, idle, 2)

    good, stats = 0, []
    for _ in range(args.steps):
        sticks = [random.randint(LOW, HIGH) for _ in range(4)]
        seen, more = pump(nomad, receiver, sticks + idle[4:], 0.25)
        stats += more
        # Sticks are 10 bits over the air, so allow for rounding.
        good += bool(seen) and all(abs(a - b) <= 2 for a, b in zip(seen[-1], sticks, strict=False))
    pump(nomad, receiver, idle, 0.5)
    # The Nomad stops transmitting 1 s after the last stick frame.
    reset_h747()

    if not stats:
        raise SystemExit("LINK=fail no link statistics from the receiver")
    rssi = -sum(s[0] for s in stats) / len(stats)
    lq = sum(s[2] for s in stats) / len(stats)
    snr = sum(int.from_bytes(s[3:4], signed=True) for s in stats) / len(stats)
    ok = good == args.steps and lq >= args.min_lq and rssi >= args.min_rssi
    print(
        f"LINK={'pass' if ok else 'fail'} sticks={good}/{args.steps} lq={lq:.0f}% rssi={rssi:.0f}dBm snr={snr:.0f}dB"
    )
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()
