#!/usr/bin/env bash
# One-shot bring-up of a rev 7 flight controller, stacked on its Orin carrier or
# on its own. BRINGUP.md has the full procedure this condenses.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'EOF'
usage: ./bringup-stacked.sh --imx6 yes|no [--nomad PORT]

Connect one board's FC/debug USB-C. A blank board is fine. This flashes and tests
the G0 probe, H747 and onboard ExpressLRS without driving external pins, and
leaves the self-test on the H747.

  --imx6 yes|no   whether the board has an IMX-6 (U26). Required: a dead module
                  looks like a missing one.
  --nomad PORT    also bind the receiver to a bench Nomad and test the radio link.
                  Needs an antenna on J16. See elrs/nomad.sh.

Deploy the Orin separately with the standard script under ../aleph.

Not tested here: CAN, connector pins, microSD, carrier translators, Ethernet and
the battery input. BRINGUP.md covers all but the carrier.
EOF
}

imx6=""
nomad=""
args=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    -h | --help) usage; exit 0 ;;
    --imx6) imx6="${2:-}"; shift 2 || break ;;
    --nomad) nomad="${2:-}"; [ -e "$nomad" ] || { echo "no such port: $nomad" >&2; exit 2; }; shift 2 ;;
    *) usage >&2; exit 2 ;;
  esac
done
case "$imx6" in yes | no) ;; *) usage >&2; exit 2 ;; esac

if [ -z "${ALEPH_BRINGUP_TOOLS:-}" ]; then
  exec nix shell \
    nixpkgs#curl nixpkgs#dfu-util nixpkgs#esptool nixpkgs#gcc-arm-embedded \
    nixpkgs#openocd nixpkgs#probe-rs-tools nixpkgs#python3 nixpkgs#unzip nixpkgs#uv \
    --command env ALEPH_BRINGUP_TOOLS=1 "$root/bringup-stacked.sh" "${args[@]}"
fi

report_dir="${TMPDIR:-/tmp}/aleph-bringup"
mkdir -p "$report_dir"
report="$report_dir/$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee "$report") 2>&1

step="initialization"
serial="unknown"
finish() {
  status=$?
  if [ "$status" -eq 0 ]; then
    echo "BRINGUP_HEALTH=pass probe=$serial imx6=$imx6 radio=$([ -n "$nomad" ] && echo tested || echo not-tested) seconds=$SECONDS report=$report"
    echo "NEXT=cd $root/../aleph && ./deploy.sh root@ALEPH"
  else
    echo "BRINGUP_HEALTH=fail status=$status step=$step probe=$serial report=$report" >&2
  fi
}
trap finish EXIT

begin() {
  step="$1"
  echo "=== $step (${SECONDS} s) ==="
}

find_probe() {
  local found
  found="$(uv run -q "$root/probe/ports.py")"
  read -r serial uart3 uart6 <<<"$found"
}

begin build
"$root/probe/build.sh"
"$root/selftest/build.sh"
"$root/elrs/build.sh"

# Before looking for consoles: a blank probe has none.
begin g0-dfu
"$root/probe/flash.sh" dfu dap
find_probe
echo "G0_SERIAL=$serial UART3=$uart3 UART6=$uart6"

begin probe-check
DAP_SERIAL="$serial" "$root/probe/check.sh"
find_probe

begin selftest
"$root/selftest/flash.sh" --stacked || "$root/selftest/flash.sh" --stacked --connect-under-reset
python3 "$root/selftest/check.py" "$uart3" "$uart6" --stacked --imx6 "$imx6" --runs 2

begin elrs
SELFTEST_ELF="$root/selftest/build/selftest-stacked.elf" \
  "$root/elrs/flash.sh" "$uart3" "$uart6" "$serial"

if [ -n "$nomad" ]; then
  begin radio-link
  uv run -q "$root/elrs/link_test.py" "$nomad" "$uart3" "$uart6"
fi

begin final-selftest
python3 "$root/selftest/check.py" "$uart3" "$uart6" --stacked --imx6 "$imx6"

begin artifact-hashes
sha256sum \
  "$root/probe/build/dap.bin" \
  "$root/selftest/build/selftest-stacked.elf" \
  "$root/elrs/build/bootloader.bin" \
  "$root/elrs/build/partitions.bin" \
  "$root/elrs/build/boot_app0.bin" \
  "$root/elrs/build/firmware.bin"
