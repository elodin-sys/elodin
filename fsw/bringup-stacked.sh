#!/usr/bin/env bash
# One physical setup for a factory rev-6 FC stacked on its Orin carrier:
# keep the Orin Ethernet-gadget and FC/debug USB-C cables connected throughout.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'EOF'
usage: ./bringup-stacked.sh

Connect one stacked rev-6 board's FC/debug USB-C. This command updates and
tests the G0 probe, H747, and onboard ExpressLRS without driving external pins.
Deploy the Orin separately with the standard script under ../aleph.

The stack-safe test skips CAN drive, connector/microSD drive, and carrier
translator checks. It does not qualify RF binding or magnetometer calibration.
EOF
}

case "${1:-}" in
  -h | --help) usage; exit 0 ;;
  "") ;;
  *) usage >&2; exit 2 ;;
esac

if [ -z "${ALEPH_BRINGUP_TOOLS:-}" ]; then
  exec nix shell \
    nixpkgs#curl nixpkgs#dfu-util nixpkgs#esptool nixpkgs#gcc-arm-embedded \
    nixpkgs#openocd nixpkgs#probe-rs-tools nixpkgs#unzip \
    --command env ALEPH_BRINGUP_TOOLS=1 "$root/bringup-stacked.sh"
fi

shopt -s nullglob
uart3_candidates=(/dev/serial/by-id/usb-Elodin_Aleph_FC_CMSIS-DAP_*-if02)
if [ "${#uart3_candidates[@]}" -ne 1 ]; then
  echo "expected exactly one rev-6 Aleph G0 UART3, found ${#uart3_candidates[@]}" >&2
  printf '  %s\n' "${uart3_candidates[@]}" >&2
  exit 1
fi
uart3="${uart3_candidates[0]}"
name="${uart3##*/}"
serial="${name#usb-Elodin_Aleph_FC_CMSIS-DAP_}"
serial="${serial%-if02}"
uart6="/dev/serial/by-id/usb-Elodin_Aleph_FC_CMSIS-DAP_${serial}-if04"
[ -e "$uart6" ] || { echo "missing matching UART6: $uart6" >&2; exit 1; }

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
report_dir="${TMPDIR:-/tmp}/aleph-bringup"
mkdir -p "$report_dir"
report="$report_dir/${stamp}-${serial}.log"
exec > >(tee "$report") 2>&1

step="initialization"
finish() {
  status=$?
  if [ "$status" -eq 0 ]; then
    echo "BRINGUP_HEALTH=pass probe=$serial report=$report"
    echo "NEXT=cd $root/../aleph && ./deploy.sh root@ALEPH"
  else
    echo "BRINGUP_HEALTH=fail status=$status step=$step probe=$serial report=$report" >&2
  fi
}
trap finish EXIT

echo "G0_SERIAL=$serial"
echo "UART3=$uart3"
echo "UART6=$uart6"

step="build"
"$root/probe/build.sh"
"$root/probe/tests/run.sh"
"$root/selftest/build.sh"
"$root/elrs/build.sh"

step="g0-dfu"
DAP_SERIAL="$serial" "$root/probe/flash.sh" dfu dap
for _ in $(seq 1 50); do
  [ -e "$uart3" ] && [ -e "$uart6" ] && break
  sleep 0.2
done
[ -e "$uart3" ] && [ -e "$uart6" ] || {
  echo "G0 consoles did not return after DFU" >&2
  exit 1
}

step="stacked-selftest"
"$root/selftest/flash.sh" --stacked
python3 "$root/selftest/check.py" "$uart3" "$uart6" --stacked --runs 2

step="elrs"
SELFTEST_ELF="$root/selftest/build/selftest-stacked.elf" \
  "$root/elrs/flash.sh" "$uart3" "$uart6" "$serial"
python3 "$root/selftest/check.py" "$uart3" "$uart6" --stacked

step="artifact-hashes"
sha256sum \
  "$root/probe/build/dap.bin" \
  "$root/selftest/build/selftest-stacked.elf" \
  "$root/elrs/build/bootloader.bin" \
  "$root/elrs/build/partitions.bin" \
  "$root/elrs/build/boot_app0.bin" \
  "$root/elrs/build/firmware.bin"
