#!/usr/bin/env bash
# Linux x86-64. Build the firmware and hook against the same MAVLink dialect.
set -euo pipefail
if [[ $(uname -s) != Linux ]]; then
    echo "The RC Jet SITL bridge requires Linux." >&2
    exit 1
fi
cd "$(dirname "$0")/../../.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --if-missing ) ]]; then
    echo "Usage: $0 [--if-missing]" >&2
    exit 2
fi
export RC_JET_RUNTIME
RC_JET_RUNTIME=$(realpath -m "${RC_JET_RUNTIME:-${RC_JET_CACHE:-$HOME/.cache/rc-jet-flight}/sitl}")
build="$RC_JET_RUNTIME/build"
src="$PWD/examples/rc-jet/sitl"
tag=Plane-4.7.1
revision=dbe792162d06cab66c3475fd5556bf7a120f119e
ap="$build/$tag"
mkdir -p "$build" "$RC_JET_RUNTIME"/{bin,lib}
exec 9>"$build/.bootstrap.lock"
flock 9
if [[ ${1:-} == --if-missing && -x $RC_JET_RUNTIME/bin/arduplane &&
    -x $RC_JET_RUNTIME/bin/rc-jet-controller && -s $RC_JET_RUNTIME/lib/librc_jet_hook.so &&
    -s $RC_JET_RUNTIME/bdx.parm ]]; then
    exit 0
fi
if [[ ! -e "$ap" ]]; then
    git clone --depth=1 --single-branch --branch "$tag" https://github.com/ArduPilot/ardupilot.git "$ap"
fi
if [[ "$(git -C "$ap" rev-parse HEAD)" != "$revision" ]]; then
    echo "Expected ArduPilot $tag at $revision in $ap" >&2
    exit 1
fi
git -C "$ap" submodule update --init --recursive --depth=1 --jobs 4 -- \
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

# In a Nix development shell prefer the Linux host compiler for redistribution.
# A pure Nix builder can still use its shell compiler and libraries.
(
    if [[ -x /usr/bin/g++ && -x /usr/bin/gcc ]]; then
        export PATH="/usr/bin:/bin:$PATH"
        unset NIX_CFLAGS_COMPILE NIX_LDFLAGS
        export CC=gcc CXX=g++
    fi
    (
        cd "$ap"
        "$py" ./waf configure --board sitl --no-submodule-update --consistent-builds --disable-scripting
        "$py" ./waf plane -j6
    )
    "${CXX:-g++}" -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -fPIC -shared \
        -Ilibs/elodin-model/include \
        -isystem "$ap/build/sitl/libraries/GCS_MAVLink/include/mavlink/v2.0" \
        "$src/hook.cpp" -o "$build/librc_jet_hook.so"
)
install -m755 "$ap/build/sitl/bin/arduplane" "$RC_JET_RUNTIME/bin/"
install -m755 "$build/librc_jet_hook.so" "$RC_JET_RUNTIME/lib/"
install -m644 "$src/bdx.parm" "$RC_JET_RUNTIME/"
bash examples/rc-jet/controller/build.sh
echo "Built rc-jet with stock $tag ($revision) in $RC_JET_RUNTIME"
