# Video Sources Example

One schematic, one video panel, three interchangeable sources. A ball carrying a
camera bounces around a room, and the editor shows the video named `ball.cam`
next to the 3D view. The same panel plays a simulated sensor camera, a live
H.264 stream, or an MP4 imported after the fact.

## How It Works

The panel names a message, not a source:

```python
ui.video_stream("ball.cam", name="Camera")
```

The editor plays whatever the database holds under that name. When a sensor
camera with that name is registered (`world.sensor_camera(entity=ball, name="cam")`
becomes `ball.cam`), the frames are raw pixels from the render server. When a
component of that name has `video.asset` metadata, the panel plays the MP4 that
`elodin-db import-video` copied to `assets/videos/` and uses the component as a
frame index. Otherwise the frames are H.264 written by `elodinsink` or
`rtsp-streamer`. The schematic you build for a simulation keeps working for a
bench test or a flight, as long as the real camera is stored under the same
name.

`VIDEO_SOURCE` picks the source. Each one records to its own database,
`./video-sources-<source>-db`:

| `VIDEO_SOURCE` | What writes `ball.cam` |
|---|---|
| `sim` (default) | `world.sensor_camera(...)`, rendered by the headless render server |
| `stream` | [`stream-video.sh`](stream-video.sh): a GStreamer test pattern through `elodinsink` |
| `none` | Nothing during the run; import an MP4 afterwards |

## Run It

From the repository root, inside `nix develop`, after `just install`:

```bash
# Simulated sensor camera
elodin editor examples/video-sources/main.py

# Live H.264 stream, standing in for a real camera
VIDEO_SOURCE=stream elodin editor examples/video-sources/main.py
```

## Import a Recorded MP4

1. Record about 15 seconds without video, then close the editor:

   ```bash
   VIDEO_SOURCE=none elodin editor examples/video-sources/main.py
   ```

2. Make a 10 second clip whose frames show their own time in seconds:

   ```bash
   ffmpeg -f lavfi -i testsrc=size=640x480:rate=30 -t 10 \
     -c:v libx264 -bf 0 -g 30 -pix_fmt yuv420p clip.mp4
   ```

3. Import it so its first frame lands 5 seconds into the recording:

   ```bash
   elodin-db import-video ./video-sources-none-db clip.mp4 --name ball.cam --offset 5s
   ```

4. Replay the recording:

   ```bash
   elodin-db run [::]:2240 ./video-sources-none-db
   # in a second terminal
   elodin editor 127.0.0.1:2240
   ```

The Camera panel shows "No video at this time" for the first 5 seconds. At 5 s
the clip's counter reads 0, and at 8 s it reads 3.

## Aligning a Real Video

- `--offset` is a duration from the database's playback start: its recorded
  start time, or its first sample when none was recorded. Suffixes are `s`,
  `ms`, `us` (or `µs`), and `ns`, for example `5s`. A bare number is
  microseconds and prints a warning.
- `--start-timestamp` places the first frame at an absolute timestamp since the
  Unix epoch, for example `1764547200s` or a µs value copied from the editor's
  TIME field. It takes the same suffixes as `--offset`. A bare number is
  microseconds.
- `--name` defaults to the file name without its extension.
- Without conversion flags, the video must be non-fragmented H.264 without
  B-frames. `import-video` copies that file unchanged and writes one `i64`
  sample index per frame. `--fps 16` converts it to 16 fps; `--reencode`
  converts it without changing frame timestamps. For a rejected file it prints
  the equivalent `ffmpeg` command. Keyframes a second or two apart keep
  scrubbing responsive.
- Import while the database is stopped. A name can hold one clip, and it
  cannot be a raw sensor camera or an existing component.
