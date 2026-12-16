#!/usr/bin/env bash
# Keep Cesium requests in a private per-user cache, outside the game package.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd)
user_dir="$HOME/.cache/rc-jet-flight/unreal-user"
mkdir -p "$user_dir"
unset ELODIN_RC_JET_SCRIPT
exec "$here/RcJet.sh" -vulkan -sm5 -windowed -ResX=1280 -ResY=720 \
    -NoDefaultLog "-UserDir=$user_dir" "$@"
