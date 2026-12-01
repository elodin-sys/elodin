"""Typed schematic for the video-sources example.

The same `video_stream "ball.cam"` panel shows whichever source wrote that
message: a sensor camera, a live H.264 stream, or an imported MP4.
"""

from __future__ import annotations

import elodin.ui as ui

BALLS: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("ball", (0, 220, 220)),
    ("ball_1", (255, 140, 0)),
    ("ball_2", (100, 255, 100)),
)


def build(*, ball_radius: float = 0.3) -> ui.Schematic:
    return ui.schematic(
        ui.hsplit(
            ui.viewport(
                name="Room",
                pos="(0,0,0,0, 14,14,10)",
                look_at="(0,0,0,0, 0,0,1)",
                show_grid=True,
            ),
            ui.video_stream("ball.cam", name="Camera"),
        ),
        *(
            ui.object_3d(
                f"{name}.world_pos",
                mesh=ui.sphere(radius=ball_radius, color=ui.color(*rgb)),
            )
            for name, rgb in BALLS
        ),
        ui.object_3d(
            "(0,0,0,1, 0,0,0)",
            mesh=ui.plane(width=12, depth=12, color=ui.color(60, 120, 60)),
        ),
    )


if __name__ == "__main__":
    print(build().emit_kdl())
