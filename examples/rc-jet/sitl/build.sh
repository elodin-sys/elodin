#!/usr/bin/env bash
# Linux x86-64 and macOS arm64. Build stock ArduPlane SITL and the hook against the same MAVLink dialect.
set -euo pipefail
os=$(uname -s)
case "$os" in
    Linux) dylib_ext=so ;;
    Darwin) dylib_ext=dylib ;;
    *) echo "The RC Jet SITL bridge requires Linux or macOS." >&2; exit 1 ;;
esac
cd "$(dirname "$0")/../../.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --if-missing ) ]]; then
    echo "Usage: $0 [--if-missing]" >&2
    exit 2
fi
export RC_JET_RUNTIME
RC_JET_RUNTIME=$(python3 -c 'import os, sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' \
    "${RC_JET_RUNTIME:-${RC_JET_CACHE:-$HOME/.cache/rc-jet-flight}/sitl}")
build="$RC_JET_RUNTIME/build"
mkdir -p "$build" "$RC_JET_RUNTIME"/{bin,lib}

if [[ -z ${RC_JET_LOCKED:-} ]]; then
    export RC_JET_LOCKED=1
    exec python3 -c '
import fcntl, os, subprocess, sys
fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o600)
fcntl.flock(fd, fcntl.LOCK_EX)
raise SystemExit(subprocess.call(sys.argv[2:]))
' "$build/.bootstrap.lock" bash "$0" "$@"
fi

if [[ ${1:-} == --if-missing && -x $RC_JET_RUNTIME/bin/arduplane &&
    -x $RC_JET_RUNTIME/bin/rc-jet-controller && -s "$RC_JET_RUNTIME/lib/librc_jet_hook.$dylib_ext" &&
    -s $RC_JET_RUNTIME/bdx.parm ]]; then
    exit 0
fi

src="$PWD/examples/rc-jet/sitl"
ap_rel="examples/rc-jet/sitl/ardupilot"
ap="$PWD/$ap_rel"
revision=$(git ls-files --stage "$ap_rel" | awk '{print $2}')
if [[ -z $revision ]]; then
    echo "Missing git submodule entry for $ap_rel" >&2
    exit 1
fi
if [[ ! -f "$ap/waf" ]] || [[ "$(git -C "$ap" rev-parse HEAD 2>/dev/null || true)" != "$revision" ]]; then
    git submodule update --init --checkout --depth 1 "$ap_rel"
fi
if [[ "$(git -C "$ap" rev-parse HEAD)" != "$revision" ]]; then
    echo "Expected ArduPilot at $revision in $ap" >&2
    exit 1
fi
git -C "$ap" submodule update --init --recursive --depth 1 --jobs 4 -- \
    modules/waf modules/mavlink modules/DroneCAN modules/littlefs modules/lwip modules/gtest modules/gbenchmark
if ! git -C "$ap" diff --quiet HEAD --; then
    echo "Unexpected local modifications to the stock firmware in $ap" >&2
    exit 1
fi

# Keep the waf code generator's empy 3 environment separate from the simulation.
py="$build/waf-venv/bin/python"
if [[ ! -x "$py" ]]; then uv venv --python "${UV_PYTHON:-$(command -v python3)}" "$build/waf-venv"; fi
uv pip install --python "$py" empy==3.3.4 intelhex==2.3.0 lxml==5.4.0 \
    pexpect==4.9.0 pyserial==3.5 setuptools==80.9.0 pymavlink==2.4.49

jobs=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
ap_out="$build/ardupilot"

# The Nix dev shell's -isystem and hardening flags exceed Linux's 128 KiB ARG_MAX limit in gcc/cc1,
# trigger -Werror=maybe-uninitialized in ArduPilot's gen-bindings under GCC 15 + _FORTIFY_SOURCE,
# and interfere with Xcode SDK selection on macOS; SITL needs none of them.
(
    unset NIX_CFLAGS_COMPILE NIX_CFLAGS_COMPILE_FOR_TARGET NIX_HARDENING_ENABLE
    if [[ "$os" == Darwin ]]; then
        unset NIX_LDFLAGS NIX_CFLAGS_LINK SDKROOT DEVELOPER_DIR CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
        export PATH="/usr/bin:/bin:/usr/sbin:/sbin:$PATH"
        export CC=/usr/bin/clang CXX=/usr/bin/clang++
    elif [[ -x /usr/bin/g++ && -x /usr/bin/gcc ]]; then
        export PATH="/usr/bin:/bin:$PATH"
        unset NIX_LDFLAGS
        export CC=gcc CXX=g++
    fi
    waf_flags=(--board sitl --no-submodule-update --disable-scripting)
    if [[ "$os" == Linux ]]; then
        waf_flags+=(--consistent-builds)
    fi
    (
        cd "$ap"
        "$py" ./waf configure -o "$ap_out" "${waf_flags[@]}"
        "$py" ./waf -o "$ap_out" plane -j"$jobs"
    )
    hook_flags=(-shared)
    if [[ "$os" == Darwin ]]; then
        hook_flags=(-dynamiclib -Wl,-install_name,@rpath/librc_jet_hook.dylib)
    fi
    "${CXX:-g++}" -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -fPIC "${hook_flags[@]}" \
        -Ilibs/elodin-model/include \
        -isystem "$ap_out/sitl/libraries/GCS_MAVLink/include/mavlink/v2.0" \
        "$src/hook.cpp" -o "$build/librc_jet_hook.$dylib_ext"
)
install -m755 "$ap_out/sitl/bin/arduplane" "$RC_JET_RUNTIME/bin/"
install -m755 "$build/librc_jet_hook.$dylib_ext" "$RC_JET_RUNTIME/lib/"
install -m644 "$src/bdx.parm" "$RC_JET_RUNTIME/"
bash examples/rc-jet/controller/build.sh
echo "Built rc-jet with stock ArduPilot ($revision) in $RC_JET_RUNTIME"
