#!/usr/bin/env python3
"""Read an imported MP4 and a sensor-camera message with ``read_video_at``.

``archive.cam`` is an H.264 test pattern copied into the database assets.
``ball.cam`` is a sensor camera; its frames are raw pixels in a message log.
Both are read at the simulation timestamp:

    elodin editor examples/read-video/main.py
    elodin run examples/read-video/main.py

The clip and database are generated next to the repo root (``read-video-db/``)
and under this directory (``clip.mp4``). Delete ``read-video-db`` to import
the clip again. ``ELODIN_READ_VIDEO_MAX_TICKS`` stops a headless run.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import elodin as el
import jax.numpy as jnp
import numpy as np
from schematic import build as build_schematic

START_US = 1_000_000_000_000_000
SIM_TIME_STEP = 1.0 / 120.0
BALL_RADIUS = 0.3
BOUNDARY = 5.0
WIDTH = 320
HEIGHT = 240
FPS = 25
CLIP_SECONDS = 30

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "read-video-db"
CLIP_PATH = Path(__file__).resolve().parent / "clip.mp4"
MAX_TICKS = os.environ.get("ELODIN_READ_VIDEO_MAX_TICKS")
MAX_TICKS = int(MAX_TICKS) if MAX_TICKS else None


def ensure_clip() -> None:
    if CLIP_PATH.exists() and CLIP_PATH.stat().st_size > 0:
        return
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size={WIDTH}x{HEIGHT}:rate={FPS}",
            "-t",
            str(CLIP_SECONDS),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-bf",
            "0",
            "-g",
            str(FPS),
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(CLIP_PATH),
        ],
        check=True,
    )


def ensure_asset() -> None:
    asset = DB_PATH / "assets" / "videos" / "archive.cam.mp4"
    if asset.exists():
        return
    if DB_PATH.exists():
        shutil.rmtree(DB_PATH)
    subprocess.run(
        [
            "elodin-db",
            "import-video",
            str(DB_PATH),
            str(CLIP_PATH),
            "--name",
            "archive.cam",
            "--start-timestamp",
            f"{START_US}us",
        ],
        check=True,
    )


@el.map
def gravity(f: el.Force, inertia: el.Inertia) -> el.Force:
    return f + el.SpatialForce(linear=inertia.mass() * jnp.array([0.0, 0.0, -9.81]))


@el.map
def bounce(p: el.WorldPos, v: el.WorldVel) -> el.WorldVel:
    pos = p.linear()
    vel = v.linear()
    hit_wall = jnp.logical_or(
        jnp.logical_and(pos[:2] > BOUNDARY, vel[:2] > 0),
        jnp.logical_and(pos[:2] < -BOUNDARY, vel[:2] < 0),
    )
    hit_ground = jnp.logical_and(pos[2] < BALL_RADIUS, vel[2] < 0)
    hit = jnp.append(hit_wall, hit_ground)
    return el.SpatialMotion(linear=jnp.where(hit, -vel * BOUNCINESS, vel))


@el.map
def damping(v: el.WorldVel, f: el.Force) -> el.Force:
    return el.SpatialForce(linear=f.force() - FRICTION * v.linear())


BOUNCINESS = 0.95
FRICTION = 0.05

# ensure_clip()
# ensure_asset()

world = el.World()
ball = world.spawn(
    el.Body(
        world_pos=el.SpatialTransform(linear=jnp.array([-2.0, -1.0, 3.0])),
        world_vel=el.SpatialMotion(linear=jnp.array([1.5, 1.0, 0.5])),
        inertia=el.SpatialInertia(mass=1.0),
    ),
    name="ball",
)
world.sensor_camera(
    entity=ball,
    name="cam",
    width=WIDTH,
    height=HEIGHT,
    fov=70.0,
    pos_offset=[0.0, 0.0, 0.5],
    rot_offset=[0.0, 20.0, 45.0],
    format="rgba",
    fps=float(FPS),
)
world.schematic(build_schematic(ball_radius=BALL_RADIUS), "read-video.kdl")

seen = {"asset": 0, "message": 0}


def post_step(tick, ctx):
    if tick == 0 or tick % 120 != 0:
        return
    asset = ctx.read_video_at("archive.cam", ctx.timestamp, "rgba")
    annexb = ctx.read_video_at("archive.cam", ctx.timestamp, "annexb")
    message = ctx.read_video_at("ball.cam", ctx.timestamp, "rgba")
    asset_n = 0 if asset is None else int(np.asarray(asset[1]).shape[0])
    annexb_n = 0 if annexb is None else int(np.asarray(annexb[1]).shape[0])
    message_n = 0 if message is None else int(np.asarray(message[1]).shape[0])
    if asset is not None and annexb is not None and annexb_n >= 4:
        seen["asset"] += 1
    if message is not None and message_n == WIDTH * HEIGHT * 4:
        seen["message"] += 1
    print(
        f"read_video_at tick={tick} "
        f"asset_rgba={asset_n} asset_annexb={annexb_n} message_rgba={message_n}",
        flush=True,
    )
    if MAX_TICKS is not None and tick >= MAX_TICKS - 120:
        ok = seen["asset"] > 0 and seen["message"] > 0
        print(
            f"read_video_at summary asset={seen['asset']} message={seen['message']} "
            f"{'ok' if ok else 'fail'}",
            flush=True,
        )


world.run(
    bounce | el.six_dof(sys=gravity | damping),
    simulation_rate=1.0 / SIM_TIME_STEP,
    generate_real_time=True,
    max_ticks=MAX_TICKS,
    post_step=post_step,
    db_path=str(DB_PATH),
    start_timestamp=START_US,
    interactive=MAX_TICKS is None,
)

if MAX_TICKS is not None and "run" in sys.argv and (seen["asset"] == 0 or seen["message"] == 0):
    sys.exit(1)
