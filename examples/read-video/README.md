# Read Video Example

A bouncing ball with two video panels, both read by `ctx.read_video_at` at the simulation timestamp.

- **Asset** (`archive.cam`) is an H.264 test pattern imported into the database.
- **Message** (`ball.cam`) is a sensor camera on the ball. Its frames are raw pixels in a message log.

## How It Works

On startup the example writes `examples/read-video/clip.mp4` with `ffmpeg` when that file is missing: 320×240, 25 fps, 30 seconds, H.264, no B-frames. It imports the clip when `read-video-db/assets/videos/archive.cam.mp4` is missing.

Create the database (or delete `read-video-db` if it already exists), then stop the server with Ctrl-C:

```bash
elodin editor examples/read-video
```

Import the clip into it:

```bash
elodin-db import-video read-video-db examples/read-video/clip.mp4 \
  --name archive.cam --start-timestamp 1000000000s
```

`--start-timestamp` places the first frame at the simulation start. The import copies the MP4 into `assets/videos/` and writes an `i64` frame index under the name `archive.cam`.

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

The editor opens three panes:

- **Room** is the bouncing ball.
- **Asset** plays `archive.cam`, the MP4 imported into the database. A working read shows the test pattern.
- **Message** plays `ball.cam`, the sensor-camera message log. A working read shows the view from the camera on the ball.

A headless run prints one line per second. 1800 ticks is 15 seconds, inside the 30 second clip:

```bash
ELODIN_READ_VIDEO_MAX_TICKS=1800 elodin run examples/read-video/main.py
```

Check the two sizes on each line in the console, the output ought to be:

```text
read_video_at tick=120 asset_rgba=307200 asset_annexb=543 message_rgba=307200
read_video_at summary asset=15 message=15 ok
```

- **Asset:** `asset_rgba=307200` is the decoded 320×240 frame, and `asset_annexb` is the Annex-B access unit (the byte count changes per frame). Both stay above 0 for the 30 second clip, then drop to 0.
- **Message:** `message_rgba=307200` is the stored RGBA frame. It stays at 307200 for the whole run.

`asset` and `message` in the summary are how many of those lines succeeded. `ok` and exit code 0 mean both counts are greater than 0. `fail` and exit code 1 mean one of them never returned a frame.

Delete `read-video-db/` to import the clip again. The clip and the database are gitignored.
