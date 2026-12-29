#!/usr/bin/env bash
# Prepare the pinned CesiumForUnreal source plugin with prebuilt native libraries
# for Linux x86-64 or macOS arm64. Prints the plugin directory path.
set -euo pipefail

os=$(uname -s)
arch=$(uname -m)
cache=${RC_JET_CACHE:-$HOME/.cache/rc-jet-flight}
pin=b91a4b1bd56ccad86a610043736c72f52f79b9ea
native=5b6c33be40fa2e24dc4b4d85efc3a15b109c7c41
archive=CesiumForUnreal-58-SourceOnly-v2.32.0.zip
sha256=c2745323bbc1489ae1873c1520a1a9c9d88172d602e50f60122bf26b06555c11

case "$os:$arch" in
    Linux:x86_64)
        default_ue="$HOME/.local/share/UnrealEngine-5.9.0"
        lib_dir="Linux-x86_64-Release"
        sdk="v26_clang-20.1.8-rockylinux8"
        ;;
    Darwin:arm64)
        default_ue="/Users/Shared/Epic Games/UE_5.9"
        lib_dir="Darwin-universal-Release"
        sdk=""
        ;;
    *)
        echo "CesiumForUnreal bootstrap requires Linux x86_64 or macOS arm64." >&2
        exit 1
        ;;
esac

engine="${UE:-${UNREAL_ENGINE_ROOT:-$default_ue}}/Engine"
if [[ ! -r "$engine/Build/Build.version" ]] ||
    ! grep -Eq '"MajorVersion"[[:space:]]*:[[:space:]]*5,' "$engine/Build/Build.version" ||
    ! grep -Eq '"MinorVersion"[[:space:]]*:[[:space:]]*9,' "$engine/Build/Build.version"; then
    echo "Set UE to the Unreal Engine 5.9 installation directory." >&2
    exit 1
fi
if [[ -n $sdk ]] && ([[ ! -r "$engine/Config/Linux/Linux_SDK.json" ]] ||
    ! grep -Eq "\"MainVersion\"[[:space:]]*:[[:space:]]*\"$sdk\"" "$engine/Config/Linux/Linux_SDK.json"); then
    echo "Set UE to Unreal Engine 5.9 for Linux x86_64 ($sdk)." >&2
    exit 1
fi

check_sha256() {
    python3 -c '
import hashlib, pathlib, sys
h = hashlib.sha256()
with pathlib.Path(sys.argv[2]).open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
raise SystemExit(0 if h.hexdigest() == sys.argv[1] else 1)
' "$sha256" "$1"
}

mkdir -p "$cache"
cache=$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$cache")
plugins_dir="${1:-$cache/RcJet/Plugins}"
mkdir -p "$plugins_dir"
plugins_dir=$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$plugins_dir")
plugin="$plugins_dir/CesiumForUnreal"
if [[ -L $plugin ]]; then rm -f "$plugin"; fi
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

# v2.32.0's 5.8 archive shares the same cesium-native commit and includes both
# Linux-x86_64-Release and Darwin-universal-Release static libraries.
zip="$cache/$archive"
if [[ ! -f $zip ]]; then
    tmp=$(mktemp "$zip.XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    curl --fail --location --silent --show-error --retry 3 \
        "https://github.com/CesiumGS/cesium-unreal/releases/download/v2.32.0/$archive" -o "$tmp"
    if ! check_sha256 "$tmp"; then
        echo "Checksum mismatch for downloaded $archive." >&2
        exit 1
    fi
    mv "$tmp" "$zip"
elif ! check_sha256 "$zip"; then
    echo "Checksum mismatch for $zip. Remove the damaged archive and retry." >&2
    exit 1
fi
third_party="$plugin/Source/ThirdParty"
if [[ ! -f "$third_party/.$sha256.$lib_dir" ||
    ! -f "$third_party/include/Cesium3DTilesSelection/Tileset.h" ||
    ! -f "$third_party/lib/$lib_dir/libCesium3DTilesSelection.a" ]]; then
    unzip -oq "$zip" 'CesiumForUnreal/Source/ThirdParty/include/*' \
        "CesiumForUnreal/Source/ThirdParty/lib/$lib_dir/*.a" -d "$plugins_dir"
    touch "$third_party/.$sha256.$lib_dir"
fi

# Upstream stamps the target engine version when building each release.
descriptor="$plugin/CesiumForUnreal.uplugin"
if ! grep -q '"EngineVersion": "5\.9\.0"' "$descriptor"; then
    python3 -c '
import pathlib, sys
p = pathlib.Path(sys.argv[1])
p.write_text(p.read_text().replace("\"EngineVersion\": \"5.6.0\"", "\"EngineVersion\": \"5.9.0\""))
' "$descriptor"
fi
echo "$plugin"
