"""Gravity and Elodin integration for the Voyager mission demo."""

import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import elodin as el
import jax
import jax.numpy as jnp
import numpy as np
import spiceypy as spice

DAY = 86400
BODIES = (1, 2, 3, 4, 7, 8, 599, 501, 502, 503, 504, 699, *range(601, 609))
GIANT_HARMONICS = (
    (599, "IAU_JUPITER", 71_492_000.0, 0.014696514, 0.0),
    (699, "IAU_SATURN", 60_268_000.0, 0.0162907, -0.0009358),
)
CASES = (
    (-31, "1979-03-05T12:04:46.794", "1980-11-12T23:45:27.463"),
    (-32, "1979-07-09T22:28:52.806", "1981-08-26T03:23:50.181"),
)


def state(body, et, observer=10):
    return 1000 * np.asarray(spice.spkez(body, et, "ECLIPJ2000", "NONE", observer)[0])


def gm(body):
    return float(spice.bodvcd(body, "GM", 1)[1][0]) * 1e9


def harmonic(r, pole, radius, j2, j4, mass, j6=0.0, j8=0.0):
    distance = jnp.linalg.norm(r)
    unit = r / distance
    s = unit @ pole
    p2 = (3 * s**2 - 1) / 2
    p4 = (35 * s**4 - 30 * s**2 + 3) / 8
    term2 = j2 * (radius / distance) ** 2 * ((3 * p2 + 3 * s**2) * unit - 3 * s * pole)
    dp4 = (140 * s**3 - 60 * s) / 8
    term4 = j4 * (radius / distance) ** 4 * ((5 * p4 + s * dp4) * unit - dp4 * pole)
    terms = term2 + term4
    if j6:
        p6 = (231 * s**6 - 315 * s**4 + 105 * s**2 - 5) / 16
        dp6 = (1386 * s**5 - 1260 * s**3 + 210 * s) / 16
        terms += j6 * (radius / distance) ** 6 * ((7 * p6 + s * dp6) * unit - dp6 * pole)
    if j8:
        p8 = (6435 * s**8 - 12012 * s**6 + 6930 * s**4 - 1260 * s**2 + 35) / 128
        dp8 = (51480 * s**7 - 72072 * s**5 + 27720 * s**3 - 2520 * s) / 128
        terms += j8 * (radius / distance) ** 8 * ((9 * p8 + s * dp8) * unit - dp8 * pole)
    return mass * terms / distance**2


def quadrupole_acceleration(relative, rotation, radius, mass, moment):
    """Evaluate the acceleration from a degree-two gravity moment in its body frame."""
    body_position = rotation @ relative
    distance = jnp.linalg.norm(body_position)
    change = moment @ body_position
    radial = 5 * (body_position @ change) / distance**2
    return (mass * radius**2 / distance**5) * (rotation.T @ (2 * change - radial * body_position))


def gravity_acceleration(
    position, sources, poles, mass, central_gm, bodies=BODIES, harmonics=GIANT_HARMONICS, origin=10
):
    delta = sources - position
    direct = delta / jnp.linalg.norm(delta, axis=1)[:, None] ** 3
    indirect = sources / jnp.linalg.norm(sources, axis=1)[:, None] ** 3
    acceleration = -central_gm * position / jnp.linalg.norm(position) ** 3 + mass @ (
        direct - indirect
    )
    for pole, (body, _, radius, j2, j4, *higher) in zip(poles, harmonics, strict=True):
        if body == origin:
            acceleration += harmonic(position, pole, radius, j2, j4, central_gm, *higher)
            continue
        index = bodies.index(body)
        args = pole, radius, j2, j4, mass[index], *higher
        acceleration += harmonic(position - sources[index], *args) - harmonic(
            -sources[index], *args
        )
    return acceleration


def run_arc(
    initial,
    start,
    end,
    max_step,
    port,
    encounter_epoch=None,
    sample_interval=None,
    *,
    bodies=BODIES,
    harmonics=GIANT_HARMONICS,
    origin=10,
    acceleration_bias=(0.0, 0.0, 0.0),
    source_gm=None,
    pole_models=None,
    quadrupole=None,
):
    stages = 3
    source_shape, pole_shape = (stages, len(bodies), 3), (stages, len(harmonics), 3)
    axes_shape = (stages, 3, 3)
    Sources = el.Annotated[
        jax.Array, el.Component("sources", el.ComponentType(el.PrimitiveType.F64, source_shape))
    ]
    Poles = el.Annotated[
        jax.Array, el.Component("poles", el.ComponentType(el.PrimitiveType.F64, pole_shape))
    ]
    FigureAxes = el.Annotated[
        jax.Array, el.Component("figure_axes", el.ComponentType(el.PrimitiveType.F64, axes_shape))
    ]
    source_gm = {} if source_gm is None else source_gm
    mass = np.array([source_gm[body] if body in source_gm else gm(body) for body in bodies])
    pole_models = {} if pole_models is None else pole_models
    central_gm = source_gm[origin] if origin in source_gm else gm(origin)
    steps = math.ceil((end - start) / max_step)
    dt = (end - start) / steps
    trajectories = {name: [(start, value)] for name, value in initial.items()}

    if quadrupole is not None:
        figure_body, figure_frame, figure_radius, moment = quadrupole
        figure_index = bodies.index(figure_body)

    def acceleration_at(position, sources, poles, axes):
        acceleration = gravity_acceleration(
            position, sources, poles, jnp.asarray(mass), central_gm, bodies, harmonics, origin
        )
        acceleration += jnp.asarray(acceleration_bias)
        if quadrupole is not None:
            center = sources[figure_index]
            args = axes, figure_radius, mass[figure_index], moment
            correction = quadrupole_acceleration(position - center, *args)
            correction -= quadrupole_acceleration(-center, *args)
            acceleration += correction
        return acceleration

    @el.system
    def gravity(
        stage_time: el.Query[el.StageTime],
        query: el.Query[el.WorldPos, Sources, Poles, FigureAxes],
    ) -> el.Query[el.Force]:
        # Classical RK4 evaluates at the start, midpoint twice, and end of each step.
        index = jnp.rint(2 * stage_time[0] / dt).astype(jnp.int32)
        return query.map(
            el.Force,
            lambda pos, sources, poles, axes: el.SpatialForce(
                linear=acceleration_at(pos.linear(), sources[index], poles[index], axes[index])
            ),
        )

    world = el.World()
    for name, y0 in initial.items():
        world.spawn(
            [
                el.Body(
                    world_pos=el.WorldPos(linear=jnp.asarray(y0[:3])),
                    world_vel=el.WorldVel(linear=jnp.asarray(y0[3:])),
                    inertia=el.Inertia(1.0),
                ),
                el.C(Sources, np.zeros(source_shape)),
                el.C(Poles, np.zeros(pole_shape)),
                el.C(FigureAxes, np.broadcast_to(np.eye(3), axes_shape).copy()),
            ],
            name=name,
        )

    def ephemerides(et):
        positions = np.array([state(body, et, origin)[:3] for body in bodies])
        poles = np.array(
            [
                pole_models[body](et)
                if body in pole_models
                else spice.pxform(frame, "ECLIPJ2000", et)[:, 2]
                for body, frame, *_ in harmonics
            ]
        ).reshape(len(harmonics), 3)
        axes = spice.pxform("ECLIPJ2000", figure_frame, et) if quadrupole is not None else np.eye(3)
        return positions, poles, axes

    previous_end = None

    def pre_step(tick, ctx):
        nonlocal previous_end
        middle = ephemerides(start + (tick + 0.5) * dt)
        beginning = ephemerides(start) if previous_end is None else previous_end
        previous_end = ephemerides(start + (tick + 1) * dt)
        positions, poles, axes = map(np.stack, zip(beginning, middle, previous_end, strict=True))
        for name in initial:
            ctx.write_component(f"{name}.sources", positions)
            ctx.write_component(f"{name}.poles", poles)
            if quadrupole is not None:
                ctx.write_component(f"{name}.figure_axes", axes)

    def post_step(tick, ctx):
        et = start + (tick + 1) * dt
        close_to_saturn = encounter_epoch is not None and abs(et - encounter_epoch) <= 3 * 3600
        interval = 600 if encounter_epoch is not None else sample_interval
        sample = interval is not None and (tick + 1) % max(1, round(interval / dt)) == 0
        if tick != steps - 1 and not (close_to_saturn or sample):
            return
        for name in initial:
            position = np.asarray(ctx.read_component(f"{name}.world_pos"))[4:7]
            velocity = np.asarray(ctx.read_component(f"{name}.world_vel"))[3:6]
            trajectories[name].append((et, np.concatenate((position, velocity))))

    with TemporaryDirectory(prefix="voyager-saturn-") as db:
        sys.argv[1:] = ["run", f"127.0.0.1:{port}"]
        world.run(
            el.six_dof(sys=gravity, integrator=el.Integrator.Rk4),
            simulation_rate=1 / dt,
            max_ticks=steps,
            interactive=False,
            pre_step=pre_step,
            post_step=post_step,
            db_path=str(Path(db) / "db"),
            log_level="warn",
        )
    if any(
        not math.isclose(records[-1][0], end, rel_tol=0, abs_tol=1e-5)
        for records in trajectories.values()
    ):
        raise RuntimeError("Elodin stopped before the end of the arc")
    return trajectories


def distance_km(a, b):
    return float(np.linalg.norm(a[:3] - b[:3]) / 1000)


def angle_deg(a, b):
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))))
