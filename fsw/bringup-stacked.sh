#!/usr/bin/env bash
# One-shot bring-up of an Aleph stack, or of a flight controller on its own.
# BRINGUP.md has the bench setup and what each step proves.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ $# -gt 0 ]; then
  cat <<'EOT'
usage: ./bringup-stacked.sh

Flashes and tests whatever is connected, and ends in BRINGUP_HEALTH=pass or fail:

  Flight controller   its USB-C. Blank is fine.
  Orin and carrier    carrier USB-C1, and 12 to 16.8 V on the battery input. The Orin
                      needs AlephOS on its SSD (../aleph/README.md, "Fresh Install").
  Carrier USB-C3      optional, for the Orin's console.
  Bench Nomad         USB, for the radio test. See elrs/nomad.sh.
  microSD card        optional. ERASED and formatted, unless it is FAT32 already.

The last line says what was found, so check that nothing is missing from it.
EOT
  exit 2
fi

if [ -z "${ALEPH_BRINGUP_TOOLS:-}" ]; then
  exec nix shell \
    nixpkgs#curl nixpkgs#dfu-util nixpkgs#esptool nixpkgs#gcc-arm-embedded \
    nixpkgs#openocd nixpkgs#probe-rs-tools nixpkgs#python3 nixpkgs#unzip nixpkgs#uv \
    --command env ALEPH_BRINGUP_TOOLS=1 "$root/bringup-stacked.sh"
fi

records="$HOME/aleph-bringup"
mkdir -p "$records"
tmp="$(mktemp -d)"
log="$tmp/log"
exec > >(tee "$log") 2>&1

step="initialization"
probe="none" orin="none" imx6="unknown" radio="not-tested" card="not-tested" console="not-tested"
finish() {
  status=$?
  record="$records/$([ "$orin" = none ] && echo "$probe" || echo "$orin")-$(date +%Y%m%dT%H%M%S).log"
  result=pass
  [ "$status" -eq 0 ] || result="fail step=$step"
  echo "BRINGUP_HEALTH=$result probe=$probe imx6=$imx6 radio=$radio card=$card orin=$orin console=$console seconds=$SECONDS record=$record"
  sleep 0.2 # let tee catch up
  cp "$log" "$record"
  rm -rf "$tmp"
}
trap finish EXIT

begin() {
  step="$1"
  echo "=== $step (${SECONDS} s) ==="
}

# Every new stack has the same address, another host key, and the factory password.
address="fde1:2240:a1ef::1"
# Password first: a laptop with many keys would run out of attempts.
ssh_options="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=5 -o PreferredAuthentications=password,publickey -o NumberOfPasswordPrompts=1"
printf '#!/bin/sh\necho root\n' >"$tmp/password"
chmod +x "$tmp/password"
export SSH_ASKPASS="$tmp/password" SSH_ASKPASS_REQUIRE=force
on_orin() {
  # shellcheck disable=SC2086,SC2029 # separate options, and $@ expands here
  ssh $ssh_options "root@$address" "$@" </dev/null
}
wait_for_orin() {
  for _ in $(seq 60); do
    on_orin true 2>/dev/null && return
    sleep 2
  done
  echo "the Orin does not answer at $address" >&2
  return 1
}

find_probe() {
  local found
  found="$(uv run -q "$root/probe/ports.py")"
  read -r probe uart3 uart6 <<<"$found"
}

begin discovery
if on_orin true 2>/dev/null; then
  orin="$(on_orin hostname)"
fi
nomad="$(uv run -q "$root/elrs/link_test.py" --find)"
echo "Orin: $orin. Bench Nomad: ${nomad:-none}."

begin build
"$root/probe/build.sh"
"$root/selftest/build.sh"
"$root/elrs/build.sh"

# Before looking for consoles: a blank probe has none.
begin g0-dfu
"$root/probe/flash.sh" dfu dap
find_probe
echo "G0_SERIAL=$probe UART3=$uart3 UART6=$uart6"

begin probe-check
DAP_SERIAL="$probe" "$root/probe/check.sh"
find_probe

begin selftest
"$root/selftest/flash.sh" --stacked || "$root/selftest/flash.sh" --stacked --connect-under-reset
python3 -u "$root/selftest/check.py" "$uart3" "$uart6" --stacked --runs 2 | tee "$tmp/selftest"
imx6="$(sed -n 's/^HOST_CHECK=.*imx6=\([a-z-]*\).*/\1/p' "$tmp/selftest" | tail -1)"
if [ "$orin" = none ] && grep -q "Carrier: attached" "$tmp/selftest"; then
  begin orin-wait
  wait_for_orin
  orin="$(on_orin hostname)"
fi

begin elrs
export SELFTEST_ELF="$root/selftest/build/selftest-stacked.elf"
"$root/elrs/flash.sh" "$uart3" "$uart6" "$probe"

if [ -n "$nomad" ]; then
  begin radio-link
  uv run -q "$root/elrs/link_test.py" "$nomad" "$uart3" "$uart6"
  "$root/elrs/flash.sh" --unbind "$uart3" "$uart6" "$probe"
  radio=pass
fi

# sensor-fw can only use FAT32, and large cards are sold as exFAT.
begin microsd
python3 -u "$root/selftest/check.py" "$uart3" "$uart6" --key f --timeout 600 | tee "$tmp/card"
if grep -q "microSD card: none" "$tmp/card"; then card=none; else card=fat32; fi

begin final-selftest
python3 -u "$root/selftest/check.py" "$uart3" "$uart6" --stacked

if [ "$orin" = none ]; then
  echo "No Orin found: only the flight controller was tested. The self-test is still on it."
  exit 0
fi

begin orin-deploy
# No backup battery: until it has a network, the Orin does not know the time.
on_orin "date -u -s @$(date +%s) >/dev/null; rm -f /var/lib/mcu-flash/last-flashed-package"
(cd "$root/../aleph" && NIX_SSHOPTS="$ssh_options" ./deploy.sh "root@$address")

begin mcu-flash
# The deploy flashes only when the firmware changed. The self-test is on the STM32 now.
on_orin "test -f /var/lib/mcu-flash/last-flashed-package || systemctl restart sensor-fw-flash"

# What ships has to come up by itself.
begin orin-reboot
on_orin "systemctl reboot" || true
sleep 15
wait_for_orin

begin stack-check
sleep 20 # for the services, and for the attitude filters to settle
on_orin "date -u -s @$(date +%s) >/dev/null; aleph-status --check" | tee "$tmp/check"
if ! grep -q "imx6=$imx6 " "$tmp/check"; then
  echo "the self-test found the IMX-6 $imx6, and sensor-fw did not" >&2
  exit 1
fi
if [ "$card" != none ]; then
  if ! grep -q "microSD: card in use" "$tmp/check"; then
    card=fail
    echo "the self-test can use the microSD card, and sensor-fw cannot" >&2
    exit 1
  fi
  card=pass
fi

# Status bit 0 of the USB-C3 PD controller: a cable is connected.
usb_c3="$(on_orin "i2ctransfer -f -y 1 w1@0x21 0x1a r2")"
if ((${usb_c3#* } & 1)); then
  begin usb-c3
  # Its configuration asks a USB-C host to swap data roles, and then the host does not
  # see the MCP2221A. Until the next power-off: prefer the device role, and swap (SWUF).
  on_orin "i2ctransfer -f -y 1 w6@0x21 0x29 0x04 0x72 0x30 0x81 0x00 &&
    i2ctransfer -f -y 1 w6@0x21 0x08 0x04 0x53 0x57 0x55 0x46"
  uv run -q "$root/usb_c3.py" "$orin"
  console=pass
fi

# Leave no bench data on a stack that ships.
begin clean-up
on_orin "systemctl stop 'elodin-db@*' elodin-db-default && rm -rf /db/* && systemctl start elodin-db-default"
