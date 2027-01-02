#!/bin/sh -e
# Drives the flight controller's STM32 NRST and BOOT0 from the Orin. Each line
# holds its level for as long as its gpioset runs.

chip=gpiochip0
boot0=144 # GPIO9, PAC.06
nrst=106  # GPIO11, PQ.06

release() {
  while pkill -f "gpioset .*${chip} $1="; do sleep 0.01; done
}

hold() {
  release "$1"
  gpioset --mode=signal "$chip" "$1=$2" >/dev/null 2>&1 &
}

usage() {
  echo "Usage: $0 [--app|--bootloader|--boot0-high|--release-boot0|--nrst-low|--nrst-high]"
}

case "${1:---app}" in
  --app)
    release "$boot0"
    hold "$nrst" 0
    sleep 0.1
    hold "$nrst" 1
    ;;
  --bootloader)
    hold "$nrst" 0
    hold "$boot0" 1
    sleep 0.1
    hold "$nrst" 1
    ;;
  --boot0-high) hold "$boot0" 1 ;;
  --release-boot0) release "$boot0" ;;
  --nrst-low) hold "$nrst" 0 ;;
  --nrst-high) hold "$nrst" 1 ;;
  --help) usage ;;
  *)
    usage >&2
    exit 1
    ;;
esac
