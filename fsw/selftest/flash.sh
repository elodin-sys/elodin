#!/bin/sh -e
# Flashes the self-test into the STM32H747 through the onboard debug probe and
# restarts it. Use --stacked for the image that never drives external pins.
# Add --connect-under-reset if a blank or crashed part won't attach.
cd "$(dirname "$0")"
image=build/selftest.elf
if [ "${1:-}" = --stacked ]; then
    image=build/selftest-stacked.elf
    shift
fi
[ -s "$image" ] || { echo "missing $image; run ./build.sh first" >&2; exit 1; }
probe-rs download --chip STM32H747XI "$@" "$image"
probe-rs reset --chip STM32H747XI "$@"
