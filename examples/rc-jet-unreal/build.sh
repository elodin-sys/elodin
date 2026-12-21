#!/usr/bin/env bash
# From the repo root. Unreal and its intermediates live in a per-user build tree.
set -euo pipefail
os=$(uname -s)
case "$os" in
    Linux)
        dylib_ext=so
        ue_platform=Linux
        default_ue="$HOME/.local/share/UnrealEngine-5.9.0"
        ;;
    Darwin)
        dylib_ext=dylib
        ue_platform=Mac
        default_ue="/Users/Shared/Epic Games/UE_5.9"
        ;;
    *)
        echo "The flight session requires Linux or macOS." >&2
        exit 1
        ;;
esac
cd "$(dirname "$0")/../.."
src="$PWD/examples/rc-jet-unreal"
export RC_JET_CACHE=${RC_JET_CACHE:-$HOME/.cache/rc-jet-flight}
export RC_JET_RUNTIME=${RC_JET_RUNTIME:-$RC_JET_CACHE/sitl}
cache=$RC_JET_CACHE
mkdir -p "$cache"
py=(uv run --no-project --no-sync --python "${VIRTUAL_ENV:-$PWD/.venv}/bin/python" python)
if [[ -n ${ELODIN_PYTHON:-} ]]; then
    py=("$ELODIN_PYTHON")
elif [[ ! -x ${VIRTUAL_ENV:-$PWD/.venv}/bin/python ]]; then
    py=(uv run --no-project --no-sync --python "$(command -v python3)" python)
fi
jobs=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

build_native() {
    if [[ ${RC_JET_PREBUILT:-0} != 1 ]]; then bash examples/rc-jet/sitl/build.sh; fi
    "${py[@]}" "$src/export.py" "$cache/model"
    if [[ -n ${ELODIN_MODEL_PACKAGER:-} ]]; then
        "$ELODIN_MODEL_PACKAGER" "$cache/model" "$cache/ElodinModel"
    else
        "${py[@]}" libs/elodin-model/package.py "$cache/model" "$cache/ElodinModel"
    fi
    # Use the native OS toolchain for game binaries even when invoked from a Nix shell.
    (
        local compiler=()
        if [[ "$os" == Darwin ]]; then
            unset NIX_CFLAGS_COMPILE NIX_LDFLAGS NIX_CFLAGS_LINK SDKROOT DEVELOPER_DIR CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
            compiler=(-DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DCMAKE_OSX_ARCHITECTURES=arm64)
        elif [[ -x /usr/bin/c++ ]]; then
            compiler=(-DCMAKE_CXX_COMPILER=/usr/bin/c++)
        fi
        cmake "${compiler[@]}" -S "$src/cpp" -B "$cache/native" -DElodinModel_DIR="$cache/ElodinModel" \
            -DCMAKE_INSTALL_PREFIX="$cache/host" -DCMAKE_BUILD_TYPE=Release
        cmake --build "$cache/native" --parallel "$jobs"
        cmake --install "$cache/native"
    )
    "${py[@]}" "$src/mesh.py" "$cache/bdx.mesh"
}

stage() {
    [[ -x $cache/host/bin/rc-jet ]] || { echo "Build the native target first." >&2; exit 1; }
    mkdir -p "$project"/{Content,Plugins,Flight/{bin,lib,include}}
    bash "$src/build-cesium.sh" "$project/Plugins" >/dev/null
    # Sources are checked in. Unreal writes its .uassets, Binaries and Saved only to the cache.
    rsync -a --delete "$src/Unreal/Source/" "$project/Source/"
    rsync -a "$src/Unreal/Config/" "$project/Config/"
    cp -p "$src/Unreal/RcJet.uproject" "$project/"
    install -m755 "$RC_JET_RUNTIME"/bin/{arduplane,rc-jet-controller} "$project/Flight/bin"
    install -m755 "$RC_JET_RUNTIME/lib/librc_jet_hook.$dylib_ext" \
        "$cache/host/lib/librc_jet_flight.$dylib_ext" "$project/Flight/lib"
    install -m644 "$src/cpp/flight.h" "$project/Flight/include"
    install -m644 "$cache/bdx.mesh" "$RC_JET_RUNTIME/bdx.parm" "$project/Flight"
}

export UE=${UE:-${UNREAL_ENGINE_ROOT:-$default_ue}}
project="$cache/RcJet"
uproject="$project/RcJet.uproject"
engine="$UE/Engine"
case "${1:-native}" in
    native) build_native ;;
    verify) build_native; "${py[@]}" "$src/verify.py" ;;
    stage) stage ;;
    game)
        stage
        if [[ "$os" == Linux ]]; then
            build_sh="$engine/Build/BatchFiles/Linux/Build.sh"
            editor_bin="$engine/Binaries/Linux/UnrealEditor"
        else
            unset NIX_CFLAGS_COMPILE NIX_LDFLAGS NIX_CFLAGS_LINK SDKROOT DEVELOPER_DIR CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
            build_sh="$engine/Build/BatchFiles/Mac/Build.sh"
            editor_bin="$engine/Binaries/Mac/UnrealEditor.app/Contents/MacOS/UnrealEditor"
        fi
        export UnrealBuildTool_BuildConfiguration__bAllowUBAExecutor=false
        export UnrealBuildTool_BuildConfiguration__bUseAdaptiveUnityBuild=false
        export UnrealBuildTool_BuildConfiguration__MaxParallelActions=12
        "$build_sh" RcJetEditor "$ue_platform" Development \
            -Project="$uproject" -NoHotReload -NoUBA -DisableAdaptiveUnity -MaxParallelActions=12
        "$editor_bin" "$uproject" -run=pythonscript \
            -script="$src/paint.py" -nullrhi -nosound -unattended -nosplash -nop4 -stdout
        test -s "$project/Content/Flight/M_BDX.uasset"
        # UAT searches PATH by filename and can mistake uv’s non-executable env file for env.
        PATH="/usr/bin:/bin:/usr/sbin:/sbin:$PATH" "$engine/Build/BatchFiles/RunUAT.sh" BuildCookRun \
            -project="$uproject" -platform="$ue_platform" -clientconfig=Development \
            -build -cook -stage -pak -archive -archivedirectory="$cache/package" \
            -map=/Engine/Maps/Entry -ubtargs="-NoUBA -DisableAdaptiveUnity -MaxParallelActions=12" \
            -unattended -nop4 -utf8output -NoDebugInfo -AdditionalCookerOptions=-NullRHI
        if [[ "$os" == Linux ]]; then
            staged_flight="$cache/package/Linux/RcJet/Binaries/Linux/Flight"
            packaged_entry="$cache/package/Linux/RcJet.sh"
            chmod +x "$staged_flight/bin/"{arduplane,rc-jet-controller}
        else
            # UAT's Mac archive copies the unstaged Binaries/Mac stub; use the staged bundle
            # containing Contents/UE (cooked paks and Flight/) and drop the App Sandbox entitlement
            # so ~/.config/rc-jet/cesium-ion-token, -UserDir and -JetCapture are readable/writable.
            packaged_entry="$cache/package/Mac/RcJet.app"
            mkdir -p "$cache/package/Mac"
            rm -rf "$packaged_entry"
            ditto "$project/Saved/StagedBuilds/Mac/RcJet.app" "$packaged_entry"
            staged_flight="$packaged_entry/Contents/UE/RcJet/Binaries/Mac/Flight"
            chmod +x "$staged_flight/bin/"{arduplane,rc-jet-controller}
            codesign --force --sign - "$packaged_entry"
        fi
        local_licenses="$cache/package/$ue_platform/Notices"
        mkdir -p "$local_licenses"
        rsync -a "$cache/ElodinModel/licenses/" "$local_licenses/ElodinModel/"
        cp "$cache/ElodinModel/"{runtime-sbom,model-manifest}.json "$local_licenses/"
        cp "$project/Plugins/CesiumForUnreal/LICENSE" "$local_licenses/CesiumForUnreal.txt"
        cp "$PWD/examples/rc-jet/sitl/ardupilot/COPYING.txt" "$local_licenses/ArduPlane.txt"
        echo "Packaged $packaged_entry. See examples/rc-jet-unreal/README.md for launch options."
        ;;
    *) echo "Usage: $0 {native|verify|stage|game}" >&2; exit 2 ;;
esac
