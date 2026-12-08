#!/bin/bash
# Streams an H.264 test pattern into Elodin DB as the `ball.cam` video, the
# same name the simulated camera uses. A real camera pipeline that ends in
# `elodinsink msg-name=ball.cam` fills the same panel.
#
# Requires `nix develop` + `just install` (or `just install elodinsink`), or
# `nix develop .#run` (elodinsink, x264enc, gst-launch).

set -e

if ! command -v gst-inspect-1.0 >/dev/null 2>&1 || ! gst-inspect-1.0 elodinsink >/dev/null 2>&1; then
    echo "ERROR: GStreamer element elodinsink is not available." >&2
    echo "In \`nix develop\`, run \`just install\` (or \`just install elodinsink\`)." >&2
    echo "Or run from \`nix develop .#run\`, which includes the packaged plugin." >&2
    exit 1
fi

for _ in $(seq 30); do
    nc -z 127.0.0.1 2240 2>/dev/null && break
    sleep 1
done

gst-launch-1.0 \
    videotestsrc pattern=ball ! \
    clockoverlay time-format="%H:%M:%S" font-desc="Sans, 48" ! \
    video/x-raw,width=640,height=480,framerate=30/1 ! \
    videoconvert ! \
    x264enc tune=zerolatency key-int-max=30 ! \
    video/x-h264,profile=baseline ! \
    h264parse config-interval=-1 ! \
    elodinsink db-address=127.0.0.1:2240 msg-name="ball.cam"
