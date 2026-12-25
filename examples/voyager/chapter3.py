import elodin as el
import jax.numpy as jnp
import spiceypy as spice
from chapter_sim import GALILEAN_SYSTEM, SystemPositions, run, sun_gm
from dynamics import heliocentric_relative_acceleration

# Use Jupiter's own GM here. The barycenter GM already includes the moons.
strengths = [float(spice.bodvrd(body, "GM", 1)[1][0]) * 1e9 for body in GALILEAN_SYSTEM]


@el.map
def gravity(pos: el.WorldPos, inertia: el.Inertia, sources: SystemPositions) -> el.Force:
    probe = pos.linear()
    sun_pull = -sun_gm * probe / jnp.linalg.norm(probe) ** 3
    jupiter_pull = sum(
        heliocentric_relative_acceleration(probe, sources[i], gm) for i, gm in enumerate(strengths)
    )
    return el.SpatialForce(linear=inertia.mass() * (sun_pull + jupiter_pull))


if __name__ == "__main__":
    run(gravity, 3)
