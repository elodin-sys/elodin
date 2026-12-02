# Read Video Example

A bouncing ball with two video panels, both read by `ctx.read_video_at` at the simulation timestamp.

- **Asset** (`archive.cam`) is an H.264 test pattern imported into the database.
- **Message** (`ball.cam`) is a sensor camera on the ball. Its frames are raw pixels in a message log.

## How It Works

On startup the example writes `examples/read-video/clip.mp4` with `ffmpeg` when that file is missing: 320×240, 25 fps, 30 seconds, H.264, no B-frames. It then imports the clip when `read-video-db/assets/videos/archive.cam.mp4` is missing:

```bash
elodin-db import-video read-video-db examples/read-video/clip.mp4 \
  --name archive.cam --start-timestamp 1000000000000000us
```

`--start-timestamp` creates the database if it does not exist and places the first frame at the simulation start. The import copies the MP4 into `assets/videos/` and writes an `i64` frame index under the name `archive.cam`.

The ball carries `world.sensor_camera(..., name="cam")`, so the render server stores RGBA frames as the message `ball.cam`.

Once a second, `post_step` prints the payload sizes:

```text
read_video_at tick=120 asset_rgba=307200 asset_annexb=543 message_rgba=307200
```

`archive.cam` is decoded to RGBA or returned as the Annex-B access unit, depending on `format`. `ball.cam` comes back as stored when `format` is `rgba`. A format that does not match the stored payload raises `ValueError`. Asset reads stop after the 30 second clip. Message reads continue for the rest of the run.

## Run It

From the repository root, inside `nix develop`, after `just install`. `ffmpeg` must be on `PATH`.

```bash
elodin editor examples/read-video/main.py
```

The editor shows the room, the test pattern, and the camera on the ball.

A headless run stops after `ELODIN_READ_VIDEO_MAX_TICKS` simulation ticks (120 ticks is one second). It exits 0 when both sources returned a frame, and 1 when either did not. 1800 ticks is 15 seconds, inside the clip:

```bash
ELODIN_READ_VIDEO_MAX_TICKS=1800 elodin run examples/read-video/main.py
```

The last line is `read_video_at summary asset=… message=… ok`.

Delete `read-video-db/` to import the clip again. The clip and the database are gitignored.
