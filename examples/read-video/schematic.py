"""Two video panels: an imported MP4 and a sensor-camera message."""

from __future__ import annotations

import elodin.ui as ui


def build(*, ball_radius: float = 0.3) -> ui.Schematic:
    return ui.schematic(
        ui.hsplit(
            ui.viewport(
                name="Room",
                pos="(0,0,0,0, 8,8,6)",
                look_at="(0,0,0,0, 0,0,1)",
                show_grid=True,
            ),
            ui.vsplit(
                ui.video_stream("archive.cam", name="Asset"),
                ui.video_stream("ball.cam", name="Message"),
            ),
        ),
        ui.object_3d(
            "ball.world_pos",
            mesh=ui.sphere(radius=ball_radius, color=ui.color(0, 220, 220)),
        ),
        ui.object_3d(
            "(0,0,0,1, 0,0,0)",
            mesh=ui.plane(width=12, depth=12, color=ui.color(60, 120, 60)),
        ),
    )
