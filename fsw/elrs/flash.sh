#!/bin/sh -eu
# Flash ExpressLRS onto the onboard ESP32-C3 through the debug probe:
# load the self-test onto the H747, put it in ELRS download passthrough
# (probe UART6 <-> H747 UART4 <-> ESP32-C3), then run esptool on UART6.
#
# usage: ./flash.sh [--unbind] UART3_PORT UART6_PORT [PROBE_SERIAL]
#   --unbind: only forget the transmitter the receiver is bound to
#   macOS: /dev/cu.usbmodem<N>3 and /dev/cu.usbmodem<N>5 (same <N>)
#   Linux: /dev/serial/by-id/usb-*<serial>*-if02 and ...-if04

UNBIND=
[ "${1:-}" != --unbind ] || { UNBIND=1; shift; }
[ $# -ge 2 ] || { sed -n 2,10p "$0"; exit 2; }
U3=$1; U6=$2; SERIAL=${3:-}
cd "$(dirname "$0")"
OPENOCD=${OPENOCD:-openocd}
ESPTOOL=${ESPTOOL:-esptool}
SELFTEST_ELF=${SELFTEST_ELF:-../selftest/build/selftest.elf}
command -v "$ESPTOOL" >/dev/null 2>&1 || ESPTOOL=esptool.py
command -v "$OPENOCD" >/dev/null 2>&1 || { echo "$OPENOCD not found" >&2; exit 1; }
command -v "$ESPTOOL" >/dev/null 2>&1 || { echo "esptool or esptool.py not found" >&2; exit 1; }
[ -r "$U3" ] && [ -w "$U3" ] || { echo "UART3 port is not read-write: $U3" >&2; exit 1; }
[ -r "$U6" ] && [ -w "$U6" ] || { echo "UART6 port is not read-write: $U6" >&2; exit 1; }
[ -s "$SELFTEST_ELF" ] || { echo "missing $SELFTEST_ELF; run ../selftest/build.sh" >&2; exit 1; }
for image in bootloader partitions boot_app0 firmware; do
    [ -s "build/$image.bin" ] || { echo "missing build/$image.bin; run ./build.sh" >&2; exit 1; }
done

ocd() {
    "$OPENOCD" -f interface/cmsis-dap.cfg \
        -c "cmsis_dap_vid_pid 0x1209 0x0001; cmsis_dap_backend usb_bulk; ${SERIAL:+adapter serial $SERIAL;} transport select swd; adapter speed 2000" \
        -f target/stm32h7x_dual_bank.cfg -c "$1"
}

# Wait for a complete passing self-test summary on UART3. With a key, enter
# passthrough and require its acknowledgement. With `normal`, also prove that
# the freshly flashed receiver took the normal (not download) boot path.
selftest_gate() {
    python3 - "$U3" "${1:-}" "${2:-}" <<'PY'
import os, re, sys, termios, time
fd = os.open(sys.argv[1], os.O_RDWR | os.O_NOCTTY)
a = termios.tcgetattr(fd); a[0] = a[1] = a[3] = 0
a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL; a[4] = a[5] = termios.B115200
a[6][termios.VMIN] = 0; a[6][termios.VTIME] = 1; termios.tcsetattr(fd, termios.TCSANOW, a)
buf, deadline = b'', time.monotonic() + 30
summary = re.compile(rb"=== (\d+) passed, (\d+) failed, (\d+) warnings ===")
match = None
while time.monotonic() < deadline:
    buf += os.read(fd, 4096)
    match = summary.search(buf)
    if match:
        break
if not match:
    sys.exit("no complete self-test summary on " + sys.argv[1])
if int(match.group(2)) != 0:
    sys.stderr.write(buf.decode(errors="replace"))
    sys.exit("self-test reported failures; refusing ELRS passthrough")
if sys.argv[3] == "normal" and not (
    b"ELRS reset + UART4" in buf and b"SPI_FAST_FLASH_BOOT" in buf
):
    sys.stderr.write(buf.decode(errors="replace"))
    sys.exit("ELRS normal boot was not observed after flashing")
if sys.argv[2]:
    os.write(fd, sys.argv[2].encode())
    deadline = time.monotonic() + 2
    expected = b"ELRS passthrough: ROM download mode"
    while time.monotonic() < deadline and expected not in buf:
        buf += os.read(fd, 4096)
    if expected not in buf:
        sys.stderr.write(buf.decode(errors="replace"))
        sys.exit("self-test did not enter ELRS ROM passthrough")
print(buf.decode(errors="replace"), end="")
PY
}

echo "== self-test onto the H747"
ocd "program $SELFTEST_ELF verify reset exit"
selftest_gate p
echo "== ESP32-C3 over $U6"
esp() {
    "$ESPTOOL" --chip esp32c3 -p "$U6" -b 115200 --before no_reset --after no_reset "$@"
}
if [ "$UNBIND" ]; then
    esp erase_region 0x9000 0x5000  # the settings (NVS) partition
else
    esp write_flash -z --flash_mode dio --flash_freq 40m --flash_size detect \
        0x0000 build/bootloader.bin 0x8000 build/partitions.bin 0xe000 build/boot_app0.bin 0x10000 build/firmware.bin
fi
echo "== reset (ESP32-C3 boots ELRS)"
ocd "init; reset run; exit"
selftest_gate "" normal
echo "done. Flash the flight firmware onto the H747 next; the self-test is still on it."
