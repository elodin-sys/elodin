#!/usr/bin/env python3
"""
Video Sources — one video panel, three ways to fill it

A ball carrying a camera bounces around a room. The schematic always shows the
video stream named ``ball.cam``; ``VIDEO_SOURCE`` picks what writes it:

  sim     a simulated sensor camera on the ball (default)
  stream  a GStreamer H.264 test pattern, standing in for a real camera
  none    nothing; import a recorded MP4 later with ``elodin-db import-video``

Each source records to its own database, ``./video-sources-<source>-db``.

Usage:
    elodin editor examples/video-sources/main.py
    VIDEO_SOURCE=stream elodin editor examples/video-sources/main.py
    VIDEO_SOURCE=none elodin editor examples/video-sources/main.py
"""

import os
from pathlib import Path

import elodin as el
import jax.numpy as jnp
from schematic import build as build_schematic

SOURCE = os.environ.get("VIDEO_SOURCE", "sim")
SIM_TIME_STEP = 1.0 / 120.0
BALL_RADIUS = 0.3
BOUNDARY = 5.0
BOUNCINESS = 0.95
FRICTION = 0.05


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


world = el.World()
balls = {
    name: world.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=jnp.array(pos)),
            world_vel=el.SpatialMotion(linear=jnp.array(vel)),
            inertia=el.SpatialInertia(mass=1.0),
        ),
        name=name,
    )
    for name, pos, vel in [
        ("ball", [-3.0, -3.0, 4.0], [2.0, 3.0, 1.0]),
        ("ball_1", [0.0, 0.0, 6.0], [1.0, -1.0, 0.0]),
        ("ball_2", [2.0, 3.0, 3.0], [-3.0, 1.0, 2.0]),
    ]
}

if SOURCE == "sim":
    world.sensor_camera(
        entity=balls["ball"],
        name="cam",
        width=640,
        height=480,
        fov=70.0,
        pos_offset=[0.0, 0.0, 0.5],
        rot_offset=[0.0, 20.0, 45.0],
        fps=30.0,
    )
elif SOURCE == "stream":
    world.recipe(
        el.s10.PyRecipe.process(
            name="camera",
            cmd="bash",
            args=[str(Path(__file__).parent / "stream-video.sh")],
        )
    )
elif SOURCE != "none":
    raise SystemExit(f"VIDEO_SOURCE must be sim, stream, or none, not {SOURCE!r}")

world.schematic(build_schematic(ball_radius=BALL_RADIUS), "video-sources.kdl")

world.run(
    bounce | el.six_dof(sys=gravity | damping),
    simulation_rate=1.0 / SIM_TIME_STEP,
    generate_real_time=True,
    db_path=f"./video-sources-{SOURCE}-db",
)
