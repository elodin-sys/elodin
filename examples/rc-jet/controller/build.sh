#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
runtime=${RC_JET_RUNTIME:-${RC_JET_CACHE:-$HOME/.cache/rc-jet-flight}/sitl}
# A staged game should use the host's loader, including when cargo
# itself comes from a Nix development shell. Respect explicit cross-linkers.
if [[ $(uname -s -m) == "Linux x86_64" && -x /usr/bin/cc ]]; then
    export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=${CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER:-/usr/bin/cc}
elif [[ $(uname -s -m) == "Darwin arm64" && -x /usr/bin/cc ]]; then
    export CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER=${CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER:-/usr/bin/cc}
    unset NIX_CFLAGS_COMPILE NIX_LDFLAGS NIX_CFLAGS_LINK DEVELOPER_DIR LDFLAGS CPPFLAGS
    export SDKROOT
    SDKROOT=$(/usr/bin/xcrun --sdk macosx --show-sdk-path)
fi
cargo build --locked --release -p rc-jet-controller
mkdir -p "$runtime/bin"
controller=$(mktemp "$runtime/bin/.rc-jet-controller.XXXXXX")
trap 'rm -f "$controller"' EXIT
install -m755 "${CARGO_TARGET_DIR:-target}/release/rc-jet-controller" "$controller"
# The Nix linker wrapper can still inject its RUNPATH into a host-linked
# binary. Mixing those libraries with the host glibc breaks packaged launches.
if [[ ${CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER:-} == /usr/bin/cc ]] &&
    readelf -d "$controller" | grep -E '(RUNPATH|RPATH).*/nix/store/' >/dev/null; then
    patchelf --remove-rpath "$controller"
    env -u LD_LIBRARY_PATH ELODIN_RC_JET_SCRIPT=neutral "$controller" </dev/null
fi
mv -f "$controller" "$runtime/bin/rc-jet-controller"
