from datetime import UTC, datetime
from pathlib import Path

import elodin as el
import jax
import jax.numpy as jnp
import numpy as np
import spiceypy as spice

SPICE_DIR = Path(__file__).resolve().parent / "nasa_spice_data"
START = "1979-02-22T00:00:00"
END = "1979-03-05T00:00:00"
TIME_STEP = 3600.0
MASS_KG = 825.0

for name in (
    "naif0012.tls",
    "gm_de440.tpc",
    "vgr1_jup230.bsp",
    "de440.bsp",
):
    kernel = SPICE_DIR / name
    if not kernel.is_file():
        raise FileNotFoundError(f"Missing {kernel}; run download_spice_data.sh first")
    spice.furnsh(str(kernel))

start_et = spice.utc2et(START)
end_et = spice.utc2et(END)
steps = round((end_et - start_et) / TIME_STEP)
sun_gm = float(spice.bodvrd("SUN", "GM", 1)[1][0]) * 1.0e9
jupiter_gm = float(spice.bodvrd("JUPITER BARYCENTER", "GM", 1)[1][0]) * 1.0e9
JupiterPosition = el.Annotated[
    jax.Array, el.Component("jupiter_position", el.ComponentType(el.PrimitiveType.F64, (3,)))
]
# Jupiter's position and velocity at the start and end of the current step.
JupiterTrack = el.Annotated[
    jax.Array, el.Component("jupiter_track", el.ComponentType(el.PrimitiveType.F64, (2, 6)))
]


GALILEAN_SYSTEM = ("JUPITER", "IO", "EUROPA", "GANYMEDE", "CALLISTO")
SystemPositions = el.Annotated[
    jax.Array, el.Component("system_positions", el.ComponentType(el.PrimitiveType.F64, (5, 3)))
]
SystemTracks = el.Annotated[
    jax.Array, el.Component("system_tracks", el.ComponentType(el.PrimitiveType.F64, (5, 2, 6)))
]


def interpolate(track, stage_time):
    # Cubic Hermite basis for [p0, v0, p1, v1]; the velocity terms scale by the step length.
    s = stage_time / TIME_STEP
    basis = jnp.stack(
        [
            2 * s**3 - 3 * s**2 + 1,
            (s**3 - 2 * s**2 + s) * TIME_STEP,
            3 * s**2 - 2 * s**3,
            (s**3 - s**2) * TIME_STEP,
        ]
    )
    return basis @ track.reshape(4, 3)


@el.system
def interpolate_jupiter(
    stage_time: el.Query[el.StageTime], q: el.Query[JupiterTrack]
) -> el.Query[JupiterPosition]:
    return q.map(JupiterPosition, lambda track: interpolate(track, stage_time[0]))


@el.system
def interpolate_system(
    stage_time: el.Query[el.StageTime], q: el.Query[SystemTracks]
) -> el.Query[SystemPositions]:
    return q.map(
        SystemPositions, lambda tracks: jax.vmap(interpolate, (0, None))(tracks, stage_time[0])
    )


def reference_state(et: float, target: str = "VOYAGER 1") -> np.ndarray:
    state, _ = spice.spkezr(target, et, "ECLIPJ2000", "NONE", "SUN")
    # SPICE uses km and km/s, but Elodin uses m and m/s
    return np.asarray(state, dtype=np.float64) * 1000.0


def run(gravity, chapter: int) -> None:
    if chapter == 3:
        kernel = SPICE_DIR / "jup365.bsp"
        if not kernel.is_file():
            raise FileNotFoundError(f"Missing {kernel}. Run download_spice_data.sh --moons first")
        spice.furnsh(str(kernel))
        track_name = "voyager1.system_tracks"
        targets = GALILEAN_SYSTEM
        positions, tracks, update = SystemPositions, SystemTracks, interpolate_system
    else:
        track_name = "voyager1.jupiter_track"
        targets = ("JUPITER BARYCENTER",)
        positions, tracks, update = JupiterPosition, JupiterTrack, interpolate_jupiter

    def source_states(et):
        states = np.stack([reference_state(et, target) for target in targets])
        return states if chapter == 3 else states[0]

    initial_sources = source_states(start_et)
    initial_state = reference_state(start_et)
    world = el.World()
    world.spawn(
        [
            el.Body(
                world_pos=el.WorldPos(linear=jnp.asarray(initial_state[:3])),
                world_vel=el.WorldVel(linear=jnp.asarray(initial_state[3:])),
                inertia=el.Inertia(MASS_KG),
            ),
            el.C(positions, initial_sources[..., :3].copy()),
            el.C(tracks, np.stack([initial_sources, initial_sources], axis=-2)),
        ],
        name="voyager1",
    )
    position_errors_km = []

    def pre_step(tick: int, ctx: el.StepContext) -> None:
        et = start_et + tick * TIME_STEP
        track = np.stack([source_states(et), source_states(et + TIME_STEP)], axis=-2)
        ctx.write_component(track_name, track)

    def post_step(tick: int, ctx: el.StepContext) -> None:
        et = start_et + (tick + 1) * TIME_STEP
        spice_state = reference_state(et)
        sim_position = np.asarray(ctx.read_component("voyager1.world_pos"))[4:7]
        sim_velocity = np.asarray(ctx.read_component("voyager1.world_vel"))[3:6]
        position_error_km = np.linalg.norm(sim_position - spice_state[:3]) / 1000.0
        position_errors_km.append(position_error_km)
        if tick != steps - 1:
            return
        velocity_error_mps = np.linalg.norm(sim_velocity - spice_state[3:])
        print(f"Final position error: {position_error_km:.3f} km")
        print(f"Final velocity error: {velocity_error_mps:.6f} m/s")
        print(f"Mean position error: {np.mean(position_errors_km):.3f} km")
        print(f"Max position error: {max(position_errors_km):.3f} km")

    print(f"Voyager 1 chapter {chapter}: {START} to {END} ({steps} hourly steps)")
    print("Other planets, SRP and thrust are omitted.")
    start_timestamp = int(datetime.fromisoformat(START).replace(tzinfo=UTC).timestamp() * 1_000_000)
    world.run(
        el.six_dof(
            sys=update | gravity,
            integrator=el.Integrator.Rk78,
        ),
        simulation_rate=1.0 / TIME_STEP,
        max_ticks=steps,
        start_timestamp=start_timestamp,
        pre_step=pre_step,
        post_step=post_step,
        db_path=f"dbs/voyager-chapter{chapter}",
        interactive=False,
    )
