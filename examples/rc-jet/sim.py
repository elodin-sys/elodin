"""BDX system composition: package-driven plant in a rotating ECEF world."""

import typing as ty
from dataclasses import field

import elodin as el
import jax
import jax.numpy as jnp
import numpy as np

from actuators import ControlCommands, ControlSurfaces, build_actuator_dynamics
from aero import (
    AeroCoefs,
    AeroForce,
    AeroValid,
    AngleOfAttack,
    DynamicPressure,
    Mach,
    Sideslip,
    VelocityBody,
    Wind,
    apply_aero_forces,
    build_aero_coefs,
    build_aero_forces,
    build_aero_validity,
    compute_aero_angles,
    compute_velocity_body,
    dynamic_pressure_and_mach,
)
from bdx_model import BdxModel
from class_d_fallbacks import ClassDFallbacks
from frames import frame_accel, gravity_accel
from ground import build_ground_contact
from propulsion import (
    FuelFlow,
    FuelMass,
    SpoolSpeed,
    Thrust,
    ThrottleCommand,
    build_apply_thrust,
    build_fuel_integration,
    build_mass_update,
    build_spool_dynamics,
    build_thrust_and_fuel_flow,
    extract_throttle_command,
)
from scenario import Numerics, Scenario
from telemetry import (
    FpvTargetInView,
    FpvTargetPixel,
    Geodetic,
    IrTargetInView,
    IrTargetPixel,
    PosENU,
    TargetRange,
    build_geodetic_telemetry,
    build_target_camera_telemetry,
    default_target_pos_ecef,
)


def _vector(name: str, elements: str):
    return ty.Annotated[
        jax.Array,
        el.Component(
            name,
            el.ComponentType(el.PrimitiveType.F64, (len(elements.split(",")),)),
            metadata={"element_names": elements},
        ),
    ]


FrameAcceleration = _vector("frame_acceleration", "x,y,z")
SpecificForce = _vector("specific_force", "forward,left,up")
Gyro = _vector("gyro", "forward,left,up")
Airspeed = ty.Annotated[
    jax.Array, el.Component("airspeed", el.ComponentType(el.PrimitiveType.F64, ()))
]
Pilot = _vector("pilot", "roll,pitch,throttle,yaw")
Status = _vector("status", "armed,fbwa,controls_live,elapsed_control_ticks")
FlightMode = _vector("flight_mode", "requested,confirmed,pending")
Instruments = _vector(
    "instruments",
    "height_agl_m,live_ticks,roll,pitch,throttle,yaw,requested_mode,confirmed_mode,mode_pending",
)
SiteInfo = _vector("site", "lat_deg,lon_deg,field_elevation_m,heading_deg")


@el.dataclass
class BDXJet(el.Archetype):
    """BDX jet subsystem states (rigid-body states live in el.Body)."""

    velocity_body: VelocityBody = field(default_factory=lambda: jnp.zeros(3))
    alpha: AngleOfAttack = field(default_factory=lambda: jnp.float64(0.0))
    beta: Sideslip = field(default_factory=lambda: jnp.float64(0.0))
    dynamic_pressure: DynamicPressure = field(default_factory=lambda: jnp.float64(0.0))
    mach: Mach = field(default_factory=lambda: jnp.float64(0.0))
    aero_coefs: AeroCoefs = field(default_factory=lambda: jnp.zeros(6))
    aero_force: AeroForce = field(default_factory=el.SpatialForce)
    aero_valid: AeroValid = field(default_factory=lambda: jnp.float64(1.0))

    spool_speed: SpoolSpeed = field(default_factory=lambda: jnp.float64(0.0))
    throttle_command: ThrottleCommand = field(default_factory=lambda: jnp.float64(0.0))
    thrust: Thrust = field(default_factory=lambda: jnp.float64(0.0))
    fuel_mass: FuelMass = field(default_factory=lambda: jnp.float64(0.0))
    fuel_flow: FuelFlow = field(default_factory=lambda: jnp.float64(0.0))

    control_surfaces: ControlSurfaces = field(default_factory=lambda: jnp.zeros(3))
    control_commands: ControlCommands = field(default_factory=lambda: jnp.zeros(4))

    frame_acceleration: FrameAcceleration = field(default_factory=lambda: jnp.zeros(3))
    specific_force: SpecificForce = field(default_factory=lambda: jnp.zeros(3))
    gyro: Gyro = field(default_factory=lambda: jnp.zeros(3))
    airspeed: Airspeed = field(default_factory=lambda: jnp.float64(0.0))
    pilot: Pilot = field(default_factory=lambda: jnp.zeros(4))
    status: Status = field(default_factory=lambda: jnp.zeros(4))
    # ArduPlane custom_mode IDs. RC8 starts in MANUAL (0) before the first heartbeat.
    flight_mode: FlightMode = field(default_factory=lambda: jnp.array([0.0, -1.0, 1.0]))
    instruments: Instruments = field(default_factory=lambda: jnp.zeros(9))
    site: SiteInfo = field(default_factory=lambda: jnp.zeros(4))
    wind: Wind = field(default_factory=lambda: jnp.zeros(3))
    geodetic: Geodetic = field(default_factory=lambda: jnp.zeros(3))
    pos_enu: PosENU = field(default_factory=lambda: jnp.zeros(3))
    ir_target_pixel: IrTargetPixel = field(default_factory=lambda: jnp.zeros(2))
    ir_target_in_view: IrTargetInView = field(default_factory=lambda: jnp.float64(0.0))
    fpv_target_pixel: FpvTargetPixel = field(default_factory=lambda: jnp.zeros(2))
    fpv_target_in_view: FpvTargetInView = field(default_factory=lambda: jnp.float64(0.0))
    target_range: TargetRange = field(default_factory=lambda: jnp.float64(0.0))


def make_jet(scenario: Scenario) -> BDXJet:
    init = scenario.initial
    tas = scenario.tas_mps
    alpha = init.alpha_rad
    return BDXJet(
        velocity_body=jnp.array([tas * jnp.cos(alpha), 0.0, -tas * jnp.sin(alpha)]),
        alpha=jnp.float64(alpha),
        spool_speed=jnp.float64(init.throttle),
        throttle_command=jnp.float64(init.throttle),
        fuel_mass=jnp.float64(init.fuel_kg),
        control_surfaces=jnp.array([init.elevator_rad, 0.0, 0.0]),
        control_commands=jnp.array([init.elevator_rad, 0.0, 0.0, init.throttle]),
        airspeed=jnp.float64(tas),
        site=jnp.array(
            [
                scenario.site.lat_deg,
                scenario.site.lon_deg,
                scenario.site.field_elevation_m,
                scenario.heading_deg,
            ]
        ),
        wind=jnp.asarray(init.wind_ecef),
    )


@el.map
def gravity_and_frame_forces(
    force: el.Force, inertia: el.Inertia, pos: el.WorldPos, vel: el.WorldVel
) -> tuple[el.Force, FrameAcceleration]:
    """Point-mass gravitation plus Coriolis/centrifugal of the rotating ECEF frame."""
    accel = gravity_accel(pos.linear()) + frame_accel(pos.linear(), vel.linear())
    return force + el.SpatialForce(linear=accel * inertia.mass()), accel


@el.map
def inertial_sample(
    pos: el.WorldPos, vel: el.WorldVel, accel: el.WorldAccel, frame: FrameAcceleration, wind: Wind
) -> tuple[SpecificForce, Gyro, Airspeed]:
    """Ideal body FLU accelerometer, ECEF-relative angular rate and true airspeed.

    Subtract exactly the gravity and rotating-frame acceleration applied during
    this integration step. Rotate into the updated attitude seen by the hook.
    """
    body_from_ecef = pos.angular().inverse()
    return (
        body_from_ecef @ (accel.linear() - frame),
        body_from_ecef @ vel.angular(),
        jnp.linalg.norm(vel.linear() - wind),
    )


@el.map
def flight_instruments(
    geodetic: Geodetic, site: SiteInfo, pilot: Pilot, status: Status, flight_mode: FlightMode
) -> Instruments:
    """Record height over the flat field, sticks and mode state used for this step.

    The hook writes the next command after integration. Keeping this sample
    separate from its writable inputs makes the one-step delay observable.
    """
    return jnp.concatenate((jnp.array([geodetic[2] - site[2], status[3]]), pilot, flight_mode))


def build_system(
    model: BdxModel, fallbacks: ClassDFallbacks, scenario: Scenario, numerics: Numerics
) -> el.System:
    dt = numerics.dt
    site = scenario.site

    non_effectors = (
        extract_throttle_command
        | compute_velocity_body
        | compute_aero_angles
        | dynamic_pressure_and_mach
        | build_actuator_dynamics(fallbacks, dt)
        | build_spool_dynamics(model, fallbacks, dt)
        | build_aero_coefs(model, fallbacks)
        | build_aero_validity(model)
        | build_aero_forces(model)
        | build_thrust_and_fuel_flow(model)
        | build_fuel_integration(model, dt)
        | build_mass_update(model, fallbacks)
    )
    effectors = (
        gravity_and_frame_forces
        | build_apply_thrust(model)
        | apply_aero_forces
        | build_ground_contact(site.field_elevation_m)
    )
    return (
        non_effectors
        | el.six_dof(sys=effectors, integrator=el.Integrator.SemiImplicit)
        | inertial_sample
        | build_geodetic_telemetry(site.lat_deg, site.lon_deg, site.field_elevation_m)
        | build_target_camera_telemetry(default_target_pos_ecef(scenario))
        | flight_instruments
    )


def build(
    model: BdxModel, fallbacks: ClassDFallbacks, scenario: Scenario, numerics: Numerics
) -> tuple[el.World, el.System, el.EntityId]:
    """Build the same aircraft for the editor, headless tests and C++ export."""
    world = el.World()
    init = scenario.initial
    jet = world.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(
                    angular=el.Quaternion(jnp.asarray(init.quat_xyzw)),
                    linear=jnp.asarray(init.pos_ecef),
                ),
                world_vel=el.SpatialMotion(linear=jnp.asarray(init.vel_ecef), angular=jnp.zeros(3)),
                inertia=el.SpatialInertia(
                    mass=model.mass.operating_empty_mass_kg + init.fuel_kg,
                    inertia=np.array(
                        [
                            fallbacks.inertia.ixx_kg_m2,
                            fallbacks.inertia.iyy_kg_m2,
                            fallbacks.inertia.izz_kg_m2,
                        ]
                    ),
                ),
            ),
            make_jet(scenario),
        ],
        name="bdx",
    )

    return world, build_system(model, fallbacks, scenario, numerics), jet


def flight_batch(world: el.World, jet: el.EntityId) -> el.BatchHandle:
    """The one-row interface shared by the live step hook and exported runtime."""
    return world.prepare_batch(
        {
            **{
                name: world.prepare_component(name, [jet])
                for name in (
                    "world_pos",
                    "world_vel",
                    "specific_force",
                    "gyro",
                    "airspeed",
                )
            },
            "command": world.prepare_component("control_commands", [jet], access="write"),
            "pilot": world.prepare_component("pilot", [jet], access="write"),
            "status": world.prepare_component("status", [jet], access="write"),
            "flight_mode": world.prepare_component("flight_mode", [jet], access="write"),
            **{
                name: world.prepare_component(name, [jet])
                for name in (
                    "wind",
                    "site",
                    "spool_speed",
                    "aero_valid",
                    "control_surfaces",
                )
            },
        }
    )
