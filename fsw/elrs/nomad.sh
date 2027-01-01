#!/bin/sh -eu
# Turns a RadioMaster Nomad into the bench transmitter for link_test.py.
#
# The image is ExpressLRS 4.1.0 built with its DEBUG_TX_FREERUN option, so it
# runs from USB with no handset, and limited to 10 mW. It TRANSMITS WHENEVER IT
# HAS POWER: keep both antennas on, and reflash a release before flying with it.
#
# usage: ./nomad.sh build
#        ./nomad.sh backup PORT FILE     save the module's whole flash first
#        ./nomad.sh flash PORT           starts transmitting when done
#        ./nomad.sh restore PORT FILE    write a backup back
# Needs git, uv and the files build.sh downloads. FCC / ISM 2400 domain.
from=$PWD
cd "$(dirname "$0")"
TAG=4.1.0
SRC=build/nomad/src
ENV=Unified_ESP32_LR1121_TX_via_UART

build() {
    [ -d build/dl/fw/firmware ] || ./build.sh
    [ -d "$SRC" ] || git clone -q --depth 1 --branch "$TAG" https://github.com/ExpressLRS/ExpressLRS "$SRC"
    # The PlatformIO registry no longer has these two display libraries at the
    # versions 4.1.0 asks for. The Nomad has no display.
    perl -pi -e 's/U8g2 \@ 2\.36\.12/U8g2 @ 2.36.18/;
        s|moononournation/GFX Library for Arduino \@ 1\.6\.0|https://github.com/moononournation/Arduino_GFX.git#v1.6.0|' \
        "$SRC/src/targets/esp32-tx.ini"
    printf '%s\n' -DRegulatory_Domain_FCC_915 -DRegulatory_Domain_ISM_2400 -DDEBUG_TX_FREERUN >"$SRC/src/user_defines.txt"
    (cd "$SRC/src" && uvx --python 3.12 --with pip platformio run -e "$ENV" </dev/null)

    # Add the Nomad's pin map, capped at 10 mW, with the release's own tool.
    out=$PWD/build/nomad
    images=$out/FCC/Unified_ESP32_LR1121_TX  # where the tool looks
    mkdir -p "$images"
    cp "$SRC/src/.pio/build/$ENV"/*.bin "$images"
    cd build/dl/fw/firmware
    python3 - <<'PY'
import json
layout = json.load(open('hardware/TX/Radiomaster Nomad.json'))
layout.update(power_min=0, power_high=0, power_max=0, power_default=0)
json.dump(layout, open('hardware/TX/Elodin Bench Nomad.json', 'w'))
p = 'hardware/targets.json'; t = json.load(open(p))
nomad = dict(t['radiomaster']['tx_dual']['nomad'], product_name='Elodin Bench Nomad', lua_name='Bench Nomad',
             layout_file='Elodin Bench Nomad.json')
t.setdefault('elodin', {'name': 'Elodin'}).setdefault('tx_dual', {})['bench_nomad'] = nomad
json.dump(t, open(p, 'w'), indent=4)
PY
    python3 flasher.pyz --dir . --fdir "$out" --target elodin.tx_dual.bench_nomad --tx --domain fcc_915 --flash dir --out "$out"
    for image in bootloader partitions boot_app0; do cp "$images/$image.bin" "$out"; done
    ls -l "$out"/*.bin
}

# 460800 baud drops bytes through a USB dock.
tool() {
    port=$1; shift
    uvx esptool --chip esp32 -p "$port" -b 230400 "$@"
}

flash() {
    [ -s build/nomad/firmware.bin ] || { echo "run ./nomad.sh build first" >&2; exit 1; }
    # Erasing first clears the stored band, rate and link mode.
    tool "$1" write-flash -z --erase-all --flash-mode dio --flash-freq 40m --flash-size detect \
        0x1000 build/nomad/bootloader.bin 0x8000 build/nomad/partitions.bin \
        0xe000 build/nomad/boot_app0.bin 0x10000 build/nomad/firmware.bin
}

usage() {
    sed -n 2,12p nomad.sh
    exit 2
}

file=${3:-}
case "$file" in /* | "") ;; *) file=$from/$file ;; esac
case "${1:-}:$#" in
build:1) build ;;
backup:3) tool "$2" read-flash 0 0x400000 "$file" ;;
flash:2) flash "$2" ;;
restore:3) tool "$2" write-flash 0 "$file" ;;
*) usage ;;
esac
