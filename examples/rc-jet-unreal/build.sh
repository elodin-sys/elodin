#!/usr/bin/env bash
# From the repo root. Unreal and its intermediates live in a per-user build tree.
set -euo pipefail
if [[ $(uname -s) != Linux ]]; then
    echo "The flight session requires Linux. For model-only checks see examples/rc-jet-unreal/README.md." >&2
    exit 1
fi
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
build_native() {
    if [[ ${RC_JET_PREBUILT:-0} != 1 ]]; then bash examples/rc-jet/sitl/build.sh; fi
    "${py[@]}" "$src/export.py" "$cache/model"
    if [[ -n ${ELODIN_MODEL_PACKAGER:-} ]]; then
        "$ELODIN_MODEL_PACKAGER" "$cache/model" "$cache/ElodinModel"
    else
        "${py[@]}" libs/elodin-model/package.py "$cache/model" "$cache/ElodinModel"
    fi
    # Use the native Linux loader for game binaries even from a Nix shell.
    local compiler=()
    if [[ -x /usr/bin/c++ ]]; then compiler=(-DCMAKE_CXX_COMPILER=/usr/bin/c++); fi
    cmake "${compiler[@]}" -S "$src/cpp" -B "$cache/native" -DElodinModel_DIR="$cache/ElodinModel" \
        -DCMAKE_INSTALL_PREFIX="$cache/host" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$cache/native" --parallel 4
    cmake --install "$cache/native"
    "${py[@]}" "$src/mesh.py" "$cache/bdx.mesh"
}
stage() {
    [[ -x $cache/host/bin/rc-jet ]] || { echo "Build the native target first." >&2; exit 1; }
    local plugin
    plugin=$(bash "$src/build-cesium.sh")
    mkdir -p "$project"/{Content,Plugins,Flight/{bin,lib,include}}
    # Sources are checked in. Unreal writes its .uassets, Binaries and Saved only to the cache.
    rsync -a --delete "$src/Unreal/Source/" "$project/Source/"
    rsync -a "$src/Unreal/Config/" "$project/Config/"
    cp -p "$src/Unreal/RcJet.uproject" "$project/"
    ln -sfnT "$plugin" "$project/Plugins/CesiumForUnreal"
    install -m755 "$RC_JET_RUNTIME"/bin/{arduplane,rc-jet-controller} "$project/Flight/bin"
    install -m755 "$RC_JET_RUNTIME/lib/librc_jet_hook.so" "$cache/host/lib/librc_jet_flight.so" "$project/Flight/lib"
    install -m644 "$src/cpp/flight.h" "$project/Flight/include"
    install -m644 "$cache/bdx.mesh" "$RC_JET_RUNTIME/bdx.parm" "$project/Flight"
}
export UE=${UE:-${UNREAL_ENGINE_ROOT:-$HOME/.local/share/UnrealEngine-5.9.0}}
project="$cache/RcJet"
uproject="$project/RcJet.uproject"
engine="$UE/Engine"
case "${1:-native}" in
    native) build_native ;;
    verify) build_native; "${py[@]}" "$src/verify.py" ;;
    stage) stage ;;
    game)
        stage
        # The plugin is symlinked from the build cache. The ELF loader resolves
        # its real path before looking for these editor dependencies.
        export LD_LIBRARY_PATH="$engine/Binaries/Linux:$engine/Plugins/Runtime/SunPosition/Binaries/Linux:$engine/Plugins/FX/Niagara/Binaries/Linux${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export UnrealBuildTool_BuildConfiguration__bAllowUBAExecutor=false
        export UnrealBuildTool_BuildConfiguration__bUseAdaptiveUnityBuild=false
        export UnrealBuildTool_BuildConfiguration__MaxParallelActions=12
        "$engine/Build/BatchFiles/Linux/Build.sh" RcJetEditor Linux Development \
           -Project="$uproject" -NoHotReload -NoUBA -DisableAdaptiveUnity -MaxParallelActions=12
        "$engine/Binaries/Linux/UnrealEditor" "$uproject" -run=pythonscript \
           -script="$src/paint.py" -nullrhi -nosound -unattended -nosplash -nop4 -stdout
        test -s "$project/Content/Flight/M_BDX.uasset"
        # UAT searches PATH by filename and can mistake uv’s non-executable env file for env.
        PATH="/usr/bin:/bin:$PATH" "$engine/Build/BatchFiles/RunUAT.sh" BuildCookRun -project="$uproject" \
           -platform=Linux -clientconfig=Development -build -cook -stage -pak -archive \
           -archivedirectory="$cache/package" -map=/Engine/Maps/Entry -ubtargs="-NoUBA -DisableAdaptiveUnity -MaxParallelActions=12" \
           -unattended -nop4 -utf8output -NoDebugInfo -AdditionalCookerOptions=-NullRHI
        chmod +x "$cache/package/Linux/RcJet/Binaries/Linux/Flight/bin/"{arduplane,rc-jet-controller}
        local_licenses="$cache/package/Linux/Notices"
        mkdir -p "$local_licenses"
        rsync -a "$cache/ElodinModel/licenses/" "$local_licenses/ElodinModel/"
        cp "$cache/ElodinModel/"{runtime-sbom,model-manifest}.json "$local_licenses/"
        cp "$cache/CesiumForUnreal/LICENSE" "$local_licenses/CesiumForUnreal.txt"
        cp "$RC_JET_RUNTIME/build/Plane-4.7.1/COPYING.txt" "$local_licenses/ArduPlane.txt"
        echo "Packaged $cache/package/Linux/RcJet.sh. See examples/rc-jet-unreal/README.md for launch options."
        ;;
    *) echo "Usage: $0 {native|verify|stage|game}" >&2; exit 2 ;;
esac
