#!/usr/bin/env bash
# Prepare a pinned source plugin for the project. --editor tests the editor
# modules in isolation. --package builds both editor and Linux game modules.
set -euo pipefail

usage() {
    echo "Usage: $0 [--editor|--package]" >&2
    exit 2
}
[[ $# -le 1 ]] || usage
target=
case ${1:-} in
    '') ;;
    --editor) target=-NoTargetPlatforms ;;
    --package) target=-TargetPlatforms=Linux ;;
    *) usage ;;
esac

cache=${RC_JET_CACHE:-$HOME/.cache/rc-jet-flight}
engine=${UE:-${UNREAL_ENGINE_ROOT:-$HOME/.local/share/UnrealEngine-5.9.0}}/Engine
pin=b91a4b1bd56ccad86a610043736c72f52f79b9ea
native=5b6c33be40fa2e24dc4b4d85efc3a15b109c7c41
sdk=v26_clang-20.1.8-rockylinux8
archive=CesiumForUnreal-58-SourceOnly-v2.32.0.zip
sha256=c2745323bbc1489ae1873c1520a1a9c9d88172d602e50f60122bf26b06555c11

if [[ $(uname -sm) != 'Linux x86_64' ]] ||
    [[ ! -r $engine/Build/Build.version || ! -r $engine/Config/Linux/Linux_SDK.json ]] ||
    ! grep -Eq '"MinorVersion"[[:space:]]*:[[:space:]]*9,' "$engine/Build/Build.version" ||
    ! grep -Eq '"MajorVersion"[[:space:]]*:[[:space:]]*5,' "$engine/Build/Build.version" ||
    ! grep -Eq "\"MainVersion\"[[:space:]]*:[[:space:]]*\"$sdk\"" "$engine/Config/Linux/Linux_SDK.json"; then
    echo "Set UE to the Unreal Engine 5.9 installation for Linux x86_64 ($sdk)." >&2
    exit 1
fi

mkdir -p "$cache"
cache=$(realpath "$cache")
plugin="$cache/CesiumForUnreal"
if [[ ! -d $plugin/.git ]]; then
    git init -q "$plugin"
    git -C "$plugin" remote add origin https://github.com/CesiumGS/cesium-unreal.git
fi
if ! git -C "$plugin" rev-parse --verify -q HEAD >/dev/null; then
    git -C "$plugin" fetch --depth 1 origin "$pin"
    git -C "$plugin" checkout -q --detach "$pin"
fi
if [[ $(git -C "$plugin" rev-parse HEAD) != "$pin" ||
    $(git -C "$plugin" rev-parse HEAD:extern/cesium-native) != "$native" ]]; then
    echo "Unexpected Cesium revision in $plugin. Set RC_JET_CACHE to a fresh directory." >&2
    exit 1
fi
git -C "$plugin" submodule update --init --recursive --depth 1 --jobs 8 >&2

# v2.32.0's 5.8 build has the same cesium-native commit and Linux SDK as
# this 5.9 port. Only the native headers and libraries are shared. Unreal
# compiles both plugin modules from the pinned 5.9-compatible C++ source.
zip="$cache/$archive"
if [[ ! -f $zip ]]; then
    tmp=$(mktemp "$zip.XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    curl --fail --location --silent --show-error --retry 3 \
        "https://github.com/CesiumGS/cesium-unreal/releases/download/v2.32.0/$archive" -o "$tmp"
    echo "$sha256  $tmp" | sha256sum --check --quiet
    mv "$tmp" "$zip"
elif ! echo "$sha256  $zip" | sha256sum --check --status; then
    echo "Checksum mismatch for $zip. Remove the damaged archive and retry." >&2
    exit 1
fi
third_party="$plugin/Source/ThirdParty"
if [[ ! -f $third_party/.$sha256 ||
    ! -f $third_party/include/Cesium3DTilesSelection/Tileset.h ||
    ! -f $third_party/lib/Linux-x86_64-Release/libCesium3DTilesSelection.a ]]; then
    unzip -oq "$zip" 'CesiumForUnreal/Source/ThirdParty/include/*' \
        'CesiumForUnreal/Source/ThirdParty/lib/Linux-x86_64-Release/*.a' -d "$cache"
    touch "$third_party/.$sha256"
fi

# Upstream stamps the target engine version when building each release.
descriptor="$plugin/CesiumForUnreal.uplugin"
if ! grep -q '"EngineVersion": "5\.9\.0"' "$descriptor"; then
    sed -i 's/"EngineVersion": "5\.6\.0"/"EngineVersion": "5.9.0"/' "$descriptor"
fi
if [[ -n $target ]]; then
    package=$(mktemp -d "$cache/cesium-package.XXXXXX")
    export UnrealBuildTool_BuildConfiguration__MaxParallelActions=10
    # The writable cache otherwise puts every plugin source in a separate
    # translation unit. Linux UBA can also fail renaming Clang's .o.tmp files.
    export UnrealBuildTool_BuildConfiguration__bUseAdaptiveUnityBuild=false
    export UnrealBuildTool_BuildConfiguration__bAllowUBAExecutor=false
    "$engine/Build/BatchFiles/RunUAT.sh" BuildPlugin -Plugin="$descriptor" \
        -Package="$package/CesiumForUnreal" "$target" >&2
    echo "$package/CesiumForUnreal"
else
    echo "$plugin"
fi
