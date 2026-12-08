#!/usr/bin/env bash

set -euo pipefail

naif=https://naif.jpl.nasa.gov/pub/naif
data_dir="${VOYAGER_SPICE_DIR:-$(dirname "$0")/nasa_spice_data}"
kernels=(
    generic_kernels/lsk/naif0012.tls
    generic_kernels/spk/planets/de440.bsp
    generic_kernels/pck/gm_de440.tpc
    VOYAGER/kernels/spk/vgr1_jup230.bsp
    VOYAGER/kernels/spk/Voyager_1.a54206u_V0.2_merged.bsp
    VOYAGER/kernels/spk/Voyager_2.m05016u.merged.bsp
)

if [[ "${1:-}" == "--mission" ]]; then
    kernels+=(
        VOYAGER/kernels/spk/vgr2_jup230.bsp
        VOYAGER/kernels/spk/vgr1_sat337.bsp
        VOYAGER/kernels/spk/vgr2_sat337.bsp
        VOYAGER/kernels/spk/sat337.bsp
        VOYAGER/kernels/spk/vgr2.ura182.bsp
        VOYAGER/kernels/spk/vgr2_nep097.bsp
        generic_kernels/pck/pck00011.tpc
        generic_kernels/spk/satellites/jup365.bsp
        generic_kernels/spk/satellites/sat441.bsp
        generic_kernels/spk/satellites/a_old_versions/nep050.bsp
    )
fi

mkdir -p "$data_dir"
for kernel in "${kernels[@]}"; do
    target="$data_dir/${kernel##*/}"
    if [[ ! -s "$target" ]]; then
        curl -fL --retry 2 "$naif/$kernel" -o "$target.part"
        mv "$target.part" "$target"
    fi
done
