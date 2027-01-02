#!/bin/sh -eu
# Checks the board circuits only the probe can reach (VBUS sense, the USB-C CC
# lines and their protection) and sets its option bytes once. The probe must run
# dap. README.md, "Board checks", describes the replies.

# Prints the four reply bytes, or nothing when the probe does not answer.
op() {
    openocd -f interface/cmsis-dap.cfg \
        -c "cmsis_dap_vid_pid 0x1209 0x0001; cmsis_dap_backend usb_bulk; ${DAP_SERIAL:+adapter serial $DAP_SERIAL;} transport select swd; adapter speed 1000" \
        -c "swd newdap chip cpu -expected-id 0; dap create chip.dap -chain-position chip.cpu; init; cmsis-dap cmd 0x82 $1; shutdown" 2>&1 |
        sed -n 's/.*Returned data //p'
}

fail() {
    echo "PROBE_CHECK=fail $*" >&2
    exit 1
}

status() {
    tries=0
    reply=$(op 0)
    while [ -z "$reply" ]; do
        tries=$((tries + 1))
        [ $tries -lt 20 ] || fail "the probe does not answer"
        sleep 0.5
        reply=$(op 0)
    done
    # shellcheck disable=SC2086 # four separate bytes
    set -- $reply
    vbus=$((0x$2$1))
    options=$((0x$4 & 0x19))  # NRST_MODE and nBOOT_SEL
}

status
if [ $options -ne $((0x10)) ]; then
    echo "setting the option bytes"
    [ "$(op 3 | cut -c1-2)" = 01 ] || fail "option bytes refused"
    sleep 3
    status
    [ $options -eq $((0x10)) ] || fail "option bytes did not change"
fi

# CC_FLT is high only while U31 is on and fault-free, and the source pulls up
# exactly one CC line.
typec=$(op 1)
case "$typec" in
"01 00 0"[123]" 0"[1-7] | "01 0"[123]" 00 0"[1-7]) ;;
*) fail "Type-C reply '$typec' (fault flag, CC1, CC2, PD state)" ;;
esac

# A source without USB PD has no contract, and gives 5 V
# shellcheck disable=SC2046 # four separate bytes
set -- $(op 4)
contract=$((0x$2$1))
current=$((0x$4$3))
expected=$((contract ? contract : 5000))
[ $vbus -ge $((expected * 88 / 100)) ] && [ $vbus -le $((expected * 110 / 100)) ] ||
    fail "VBUS $vbus mV, expected $expected"
echo "PROBE_CHECK=pass vbus=${vbus}mV contract=${contract}mV/${current}mA typec='$typec' option_bytes=set"
