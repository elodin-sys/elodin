"""Falcon 9 booster plant in rotating WGS84 ECEF (WHITEPAPER sections 4-10).

Phase 1 scope: the passive plant — point-mass gravity plus the rotating-frame
Coriolis/centrifugal terms, integrated by `el.six_dof`, with geodetic
telemetry. Effectors (engines, aero, TVC, RCS, fins) land in later phases.

NOTE: no `from __future__ import annotations` here — `@el.map` introspects
real annotation objects, not the stringized ForwardRefs that import creates.
"""

import math
import typing as ty

import aero
import atmosphere
import jax
import jax.numpy as jnp
import propulsion
import rcs
import sensors as sn
from schematic import build as build_schematic
from constants import (
    DECK_HALF_ALONG_M,
    DECK_HALF_CROSS_M,
    ENGINE_SHUTDOWN_TAU_S,
    ENGINE_SPINUP_TAU_S,
    ENGINE_T_SL_N,
    ENGINE_THROTTLE_TAU_S,
    FIN_MAX_DEG,
    FIN_RATE_DPS,
    FIN_TAU_S,
    G0,
    LEG_DAMPING_NS_PM,
    LEG_FRICTION_MU,
    LEG_RADIUS_M,
    LEG_STIFFNESS_NPM,
    LEG_STROKE_M,
    LOX_LOAD_KG,
    GLB_ORIGIN_STATION_M,
    LAUNCH_GROUND_ALT_M,
    LZ1_ALT_M,
    LZ1_LAT_DEG,
    LZ1_LON_DEG,
    N_ENGINES,
    PAD_ALT_M,
    PAD_LAT_DEG,
    PAD_LON_DEG,
    RCS_VALVE_TAU_S,
    RELIGHT_CAPABLE_ENGINES,
    RP1_LOAD_KG,
    SIM_RATE_HZ,
    TANK_P_NOM_PA,
    THROTTLE_MIN,
    TVC_MAX_DEG,
    TVC_RATE_DPS,
    TVC_TAU_S,
    VALVE_TAU_S,
)
from frames import (
    ecef_to_geodetic,
    ellipsoid_up,
    frame_accel,
    geodetic_to_ecef,
    gravity_accel,
    ned_basis,
)

import elodin as el

SIM_TIME_STEP = 1.0 / SIM_RATE_HZ

# Valve indices (WHITEPAPER 9.5).
VALVE_HE_INFILL_LOX = 0
VALVE_HE_VENT_LOX = 1
VALVE_HE_INFILL_RP1 = 2
VALVE_HE_VENT_RP1 = 3
VALVE_MAIN_LOX = 4
VALVE_MAIN_RP1 = 5
VALVE_TEATEB = 6
VALVE_N2_PURGE = 7
N_VALVES = 8

# TEA-TEB charges: all engines light once at liftoff; the center engine and
# its two relight-capable neighbors (indices 0-2) carry three more relights.
INITIAL_TEATEB_CHARGES = jnp.array(
    [4.0] * RELIGHT_CAPABLE_ENGINES + [1.0] * (N_ENGINES - RELIGHT_CAPABLE_ENGINES)
)

# --- Telemetry components -----------------------------------------------------
AltitudeGeodetic = ty.Annotated[
    jax.Array,
    el.Component("altitude_geodetic", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
GroundSpeed = ty.Annotated[
    jax.Array,
    el.Component("ground_speed", el.ComponentType(el.PrimitiveType.F64, (1,))),
]

# --- Propulsion components (Phase 2) -------------------------------------------
# Commanded per-engine throttle in [0 | THROTTLE_MIN..1]; written by the FSW.
EngineCmd = ty.Annotated[
    jax.Array,
    el.Component(
        "engine_cmd",
        el.ComponentType(el.PrimitiveType.F64, (N_ENGINES,)),
        metadata={"external_control": "true"},
    ),
]
# Commanded valve states in [0, 1]; written by the FSW.
ValveCmd = ty.Annotated[
    jax.Array,
    el.Component(
        "valve_cmd",
        el.ComponentType(el.PrimitiveType.F64, (N_VALVES,)),
        metadata={"external_control": "true"},
    ),
]
EngineSpool = ty.Annotated[
    jax.Array,
    el.Component("engine_spool", el.ComponentType(el.PrimitiveType.F64, (N_ENGINES,))),
]
EngineArmed = ty.Annotated[
    jax.Array,
    el.Component(
        "engine_armed",
        el.ComponentType(el.PrimitiveType.F64, (N_ENGINES,)),
        metadata={"transient": "true"},
    ),
]
TeaTebCharges = ty.Annotated[
    jax.Array,
    el.Component("teateb_charges", el.ComponentType(el.PrimitiveType.F64, (N_ENGINES,))),
]
ValveState = ty.Annotated[
    jax.Array,
    el.Component("valve_state", el.ComponentType(el.PrimitiveType.F64, (N_VALVES,))),
]
ThrustTotal = ty.Annotated[
    jax.Array,
    el.Component("thrust_total", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
MdotTotal = ty.Annotated[
    jax.Array,
    el.Component("mdot_total", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
PropellantLox = ty.Annotated[
    jax.Array,
    el.Component("propellant_lox", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
PropellantRp1 = ty.Annotated[
    jax.Array,
    el.Component("propellant_rp1", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
TankPressureLox = ty.Annotated[
    jax.Array,
    el.Component("tank_pressure_lox", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
TankPressureRp1 = ty.Annotated[
    jax.Array,
    el.Component("tank_pressure_rp1", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
InletPressureLox = ty.Annotated[
    jax.Array,
    el.Component("inlet_pressure_lox", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
InletPressureRp1 = ty.Annotated[
    jax.Array,
    el.Component("inlet_pressure_rp1", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
CgStation = ty.Annotated[
    jax.Array,
    el.Component("cg_station", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
VisualPos = ty.Annotated[
    el.SpatialTransform,
    el.Component(
        "visual_pos",
        el.ComponentType.SpatialPosF64,
        metadata={"element_names": "q0,q1,q2,q3,x,y,z"},
    ),
]
UpperStageVisualPos = ty.Annotated[
    el.SpatialTransform,
    el.Component("upper_stage_visual_pos", el.ComponentType.SpatialPosF64),
]
UpperStageVisualVelocity = ty.Annotated[
    jax.Array,
    el.Component("upper_stage_visual_velocity", el.ComponentType(el.PrimitiveType.F64, (3,))),
]
UpperStageDetached = ty.Annotated[
    jax.Array,
    el.Component("upper_stage_detached", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
AxialSpecificForce = ty.Annotated[
    jax.Array,
    el.Component("axial_specific_force", el.ComponentType(el.PrimitiveType.F64, (1,))),
]

# --- Aero / effector components (Phase 3) ---------------------------------------
# Wind profile hook (NED → ECEF); gust state is an OU process in NED.
WindEcef = ty.Annotated[
    jax.Array,
    el.Component("wind_ecef", el.ComponentType(el.PrimitiveType.F64, (3,))),
]
WindGustNed = ty.Annotated[
    jax.Array,
    el.Component(
        "wind_gust_ned",
        el.ComponentType(el.PrimitiveType.F64, (3,)),
        metadata={"transient": "true"},
    ),
]
Qbar = ty.Annotated[
    jax.Array,
    el.Component("qbar", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
Mach = ty.Annotated[
    jax.Array,
    el.Component("mach", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
# TVC gimbal (pitch, yaw) commanded by the in-sim attitude loop (rad).
TvcCmd = ty.Annotated[
    jax.Array,
    el.Component("tvc_cmd", el.ComponentType(el.PrimitiveType.F64, (2,))),
]
TvcState = ty.Annotated[
    jax.Array,
    el.Component("tvc_state", el.ComponentType(el.PrimitiveType.F64, (2,))),
]
# Grid-fin (pitch, yaw, roll) command from the FSW (rad).
FinCmd = ty.Annotated[
    jax.Array,
    el.Component(
        "fin_cmd",
        el.ComponentType(el.PrimitiveType.F64, (3,)),
        metadata={"external_control": "true"},
    ),
]
FinState = ty.Annotated[
    jax.Array,
    el.Component("fin_state", el.ComponentType(el.PrimitiveType.F64, (4,))),
]
FinDeploy = ty.Annotated[
    jax.Array,
    el.Component("fin_deploy", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
# Visual deployment prior, not a measured actuator history. Coast follows boostback.
FIN_DEPLOY_DURATION_S = 2.0


# Desired body torque for the RCS (from the in-sim attitude loop).
RcsTorqueCmd = ty.Annotated[
    jax.Array,
    el.Component("rcs_torque_cmd", el.ComponentType(el.PrimitiveType.F64, (3,))),
]
RcsLevels = ty.Annotated[
    jax.Array,
    el.Component("rcs_levels", el.ComponentType(el.PrimitiveType.F64, (rcs.N_RCS,))),
]
NitrogenKg = ty.Annotated[
    jax.Array,
    el.Component("nitrogen_kg", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
# Attitude setpoint quaternion commanded by the FSW.
AttitudeSetpoint = ty.Annotated[
    el.Quaternion,
    el.Component("attitude_setpoint", metadata={"external_control": "true"}),
]
# FSW attitude-authority enable: [tvc, rcs].
CtrlEnable = ty.Annotated[
    jax.Array,
    el.Component(
        "ctrl_enable",
        el.ComponentType(el.PrimitiveType.F64, (2,)),
        metadata={"external_control": "true"},
    ),
]
# FSW mission phase (telemetry/display only; the FSW owns the state machine).
FswPhase = ty.Annotated[
    jax.Array,
    el.Component(
        "fsw_phase",
        el.ComponentType(el.PrimitiveType.F64, (1,)),
        metadata={"external_control": "true"},
    ),
]
Landed = ty.Annotated[
    jax.Array,
    el.Component("landed", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
# --- Exhaust-effect viz channels (pre-normalized 0..1, KDL thruster inputs) ------
# The schematic binds these to the pyrotechnique-authored effects; all unit
# math stays sim-side (the apollo-lander convention). thrust_viz drives the
# Merlin plume (fraction of full-cluster sea-level thrust), smoke_viz thins
# the persistent exhaust trail with air density, pad_smoke_viz drives the
# world-fixed launch-pad clouds, and landing_smoke_viz the LZ-1 dust as the
# landing burn scours the pad.
ThrustViz = ty.Annotated[
    jax.Array,
    el.Component("thrust_viz", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
# Body-frame thrust vector × intensity: d_B · thrust_fraction from lagged
# TvcState. Editor vector thrusters orient exhaust along −intensity.
PlumeViz = ty.Annotated[
    jax.Array,
    el.Component("plume_viz", el.ComponentType(el.PrimitiveType.F64, (3,))),
]
SmokeViz = ty.Annotated[
    jax.Array,
    el.Component("smoke_viz", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
PadSmokeViz = ty.Annotated[
    jax.Array,
    el.Component("pad_smoke_viz", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
LandingSmokeViz = ty.Annotated[
    jax.Array,
    el.Component("landing_smoke_viz", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
# Attached stage-2 + payload mass; the bridge zeroes it at the FSW separation
# command (the plant models the mass event, WHITEPAPER 15).
UpperMass = ty.Annotated[
    jax.Array,
    el.Component(
        "upper_mass",
        el.ComponentType(el.PrimitiveType.F64, (1,)),
        metadata={"external_control": "true"},
    ),
]
PreviousUpperMass = ty.Annotated[
    jax.Array,
    el.Component("previous_upper_mass", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
# Launch clamp latch: 0 until cluster thrust first exceeds weight, then 1.
Lifted = ty.Annotated[
    jax.Array,
    el.Component("lifted", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
# Sim time of clamp release (s); the recorded profile's t=0 is liftoff, so
# scoring and the truth ghost index the reference by (t_sim - t_liftoff).
LiftoffTime = ty.Annotated[
    jax.Array,
    el.Component("liftoff_time", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
# Touchdown metrics latched at first ground contact (WHITEPAPER 13.2):
# [|v_up|, v_lat, tilt_deg, impact_speed ‖v‖, |ω| rad/s, TVC |δ| rad].
TouchdownMetrics = ty.Annotated[
    jax.Array,
    el.Component("touchdown_metrics", el.ComponentType(el.PrimitiveType.F64, (6,))),
]
# Descent dynamics latched during recovery (alt < 30 km, phase ≥ entry):
# [max |ω_yz| rad/s, max AoA deg, tilt_deg at landing-burn ignition,
#  lateral speed m/s when first crossing 100 m].
DescentMetrics = ty.Annotated[
    jax.Array,
    el.Component("descent_metrics", el.ComponentType(el.PrimitiveType.F64, (4,))),
]
# Wrench audits: [force_body(3), torque_body(3)] per effector (WHITEPAPER 5.3).
AeroWrench = ty.Annotated[
    jax.Array,
    el.Component("aero_wrench", el.ComponentType(el.PrimitiveType.F64, (6,))),
]
FinWrench = ty.Annotated[
    jax.Array,
    el.Component("fin_wrench", el.ComponentType(el.PrimitiveType.F64, (6,))),
]
RcsWrench = ty.Annotated[
    jax.Array,
    el.Component("rcs_wrench", el.ComponentType(el.PrimitiveType.F64, (6,))),
]
EngineWrench = ty.Annotated[
    jax.Array,
    el.Component("engine_wrench", el.ComponentType(el.PrimitiveType.F64, (6,))),
]
LegWrench = ty.Annotated[
    jax.Array,
    el.Component("leg_wrench", el.ComponentType(el.PrimitiveType.F64, (6,))),
]
# Deck-frame landing score: [along_m, cross_m, on_deck, tipped_over, peak_leg_load_N].
DeckMetrics = ty.Annotated[
    jax.Array,
    el.Component("deck_metrics", el.ComponentType(el.PrimitiveType.F64, (5,))),
]

FIN_MAX_RAD = math.radians(FIN_MAX_DEG)
FIN_RATE_RADPS = math.radians(FIN_RATE_DPS)
TVC_MAX_RAD = math.radians(TVC_MAX_DEG)
TVC_RATE_RADPS = math.radians(TVC_RATE_DPS)
N2_ISP_S = 70.0  # EST cold-gas nitrogen


@el.map
def gravity_and_frame_forces(
    force: el.Force, inertia: el.Inertia, pos: el.WorldPos, vel: el.WorldVel
) -> el.Force:
    """Gravitation + Coriolis + centrifugal, as a world-frame force (WHITEPAPER 5.1)."""
    r = pos.linear()
    v = vel.linear()
    accel = gravity_accel(r) + frame_accel(r, v)
    return force + el.SpatialForce(linear=accel * inertia.mass())


# --- Propulsion systems (Phase 2) ----------------------------------------------


@el.map
def valve_dynamics(valve_state: ValveState, valve_cmd: ValveCmd) -> ValveState:
    """Solenoid open/close response (~15 ms first-order, exact discretization)."""
    return propulsion.actuator_step(
        valve_state, jnp.clip(valve_cmd, 0.0, 1.0), SIM_TIME_STEP, VALVE_TAU_S, lo=0.0, hi=1.0
    )


def make_engine_dynamics(thrust_scale: float = 1.0, isp_scale: float = 1.0) -> el.System:
    """Per-engine ignition/spool/shutdown state (WHITEPAPER 9.3).

    An engine lights only on a commanded rising edge with a TEA-TEB charge
    available, the igniter isolation valve open, and both main propellant
    valves open. Spool tracks commanded throttle with asymmetric first-order
    time constants; thrust dies with the feed (valves or empty tanks).
    `thrust_scale`/`isp_scale` are the campaign's vehicle calibration knobs.
    """

    @el.map
    def engine_dynamics(
        pos: el.WorldPos,
        cmd: EngineCmd,
        spool: EngineSpool,
        armed: EngineArmed,
        charges: TeaTebCharges,
        valves: ValveState,
        lox: PropellantLox,
        rp1: PropellantRp1,
    ) -> tuple[EngineSpool, EngineArmed, TeaTebCharges, ThrustTotal, MdotTotal]:
        cmd_c = jnp.clip(cmd, 0.0, 1.0)
        cmd_on = cmd_c >= THROTTLE_MIN * 0.5
        feed_open = (valves[VALVE_MAIN_LOX] > 0.5) & (valves[VALVE_MAIN_RP1] > 0.5)
        teateb_open = valves[VALVE_TEATEB] > 0.5
        prop_ok = (lox[0] > 0.0) & (rp1[0] > 0.0)

        lighting = cmd_on & (armed < 0.5) & (charges >= 1.0) & feed_open & teateb_open & prop_ok
        charges_next = charges - jnp.where(lighting, 1.0, 0.0)
        armed_next = jnp.where(cmd_on & ((armed > 0.5) | lighting), 1.0, 0.0)

        burn_ok = (armed_next > 0.5) & feed_open & prop_ok
        target = jnp.where(burn_ok, jnp.maximum(cmd_c, THROTTLE_MIN), 0.0)
        # Three regimes: slow turbopump spin-up from cold, fast throttle
        # response once running, fast shutdown (WHITEPAPER 9.3).
        running = spool > 0.5 * THROTTLE_MIN
        tau = jnp.where(
            target > spool,
            jnp.where(running, ENGINE_THROTTLE_TAU_S, ENGINE_SPINUP_TAU_S),
            ENGINE_SHUTDOWN_TAU_S,
        )
        spool_next = propulsion.actuator_step(spool, target, SIM_TIME_STEP, tau, lo=0.0, hi=1.0)

        _, _, alt = ecef_to_geodetic(pos.linear())
        p_amb = atmosphere.pressure(jnp.maximum(alt, 0.0))
        lit = spool_next > 1e-3
        thrust_per = jnp.where(
            lit, propulsion.engine_thrust_per_engine(spool_next, p_amb) * thrust_scale, 0.0
        )
        mdot = propulsion.cluster_mdot(jnp.where(lit, 1.0, 0.0), spool_next) * (
            thrust_scale / isp_scale
        )
        return (
            spool_next,
            armed_next,
            charges_next,
            jnp.array([jnp.sum(thrust_per)]),
            jnp.array([jnp.sum(mdot)]),
        )

    return engine_dynamics


@el.map
def mass_props(
    mdot: MdotTotal,
    lox: PropellantLox,
    rp1: PropellantRp1,
    thrust: ThrustTotal,
    upper: UpperMass,
    previous_upper: PreviousUpperMass,
    previous_cg: CgStation,
    pos: el.WorldPos,
    vel: el.WorldVel,
) -> tuple[
    PropellantLox,
    PropellantRp1,
    el.Inertia,
    CgStation,
    AxialSpecificForce,
    PreviousUpperMass,
    el.WorldPos,
    el.WorldVel,
]:
    """Deplete propellant and rebuild mass/CG/inertia from the cylinder stack
    (including the attached stage 2 + payload until separation)."""
    mdot_lox, mdot_rp1 = propulsion.split_mdot(mdot[0])
    lox_next = jnp.maximum(lox[0] - mdot_lox * SIM_TIME_STEP, 0.0)
    rp1_next = jnp.maximum(rp1[0] - mdot_rp1 * SIM_TIME_STEP, 0.0)
    mass, cg, inertia_diag = propulsion.stack_mass_props(
        lox_next, rp1_next, jnp.maximum(upper[0], 0.0)
    )
    separating = (previous_upper[0] > 0.0) & (upper[0] <= 0.0)
    pos, vel = rebase_separation_center(pos, vel, previous_cg[0], cg, separating)
    return (
        jnp.array([lox_next]),
        jnp.array([rp1_next]),
        el.SpatialInertia(mass, inertia_diag),
        jnp.array([cg]),
        jnp.array([thrust[0] / mass]),
        upper,
        pos,
        vel,
    )


def rebase_separation_center(pos, vel, old_cg, new_cg, separating):
    """Changing the CoM reference must not teleport rigid-body material points."""
    shift = pos.angular() @ jnp.array([jnp.where(separating, new_cg - old_cg, 0.0), 0.0, 0.0])
    return (
        el.SpatialTransform(angular=pos.angular(), linear=pos.linear() + shift),
        el.SpatialMotion(
            angular=vel.angular(), linear=vel.linear() + jnp.cross(vel.angular(), shift)
        ),
    )


@el.map
def tank_dynamics(
    p_lox: TankPressureLox,
    p_rp1: TankPressureRp1,
    lox: PropellantLox,
    rp1: PropellantRp1,
    mdot: MdotTotal,
    valves: ValveState,
    axial: AxialSpecificForce,
    cg: CgStation,
) -> tuple[TankPressureLox, TankPressureRp1, InletPressureLox, InletPressureRp1]:
    """Ullage pressures + engine-inlet pressures with acceleration head."""
    mdot_lox, mdot_rp1 = propulsion.split_mdot(mdot[0])
    p_lox_next = propulsion.tank_pressure_step(
        p_lox[0],
        lox[0],
        mdot_lox,
        propulsion.V_TANK_LOX_M3,
        propulsion.RHO_LOX,
        valves[VALVE_HE_INFILL_LOX],
        valves[VALVE_HE_VENT_LOX],
        SIM_TIME_STEP,
    )
    p_rp1_next = propulsion.tank_pressure_step(
        p_rp1[0],
        rp1[0],
        mdot_rp1,
        propulsion.V_TANK_RP1_M3,
        propulsion.RHO_RP1,
        valves[VALVE_HE_INFILL_RP1],
        valves[VALVE_HE_VENT_RP1],
        SIM_TIME_STEP,
    )
    inlet_lox = propulsion.inlet_pressure(
        p_lox_next,
        lox[0],
        propulsion.RHO_LOX,
        propulsion.LOX_TANK_BOTTOM_M,
        cg[0],
        axial[0],
        mdot_lox,
    )
    inlet_rp1 = propulsion.inlet_pressure(
        p_rp1_next,
        rp1[0],
        propulsion.RHO_RP1,
        propulsion.RP1_TANK_BOTTOM_M,
        cg[0],
        axial[0],
        mdot_rp1,
    )
    return (
        jnp.array([p_lox_next]),
        jnp.array([p_rp1_next]),
        jnp.array([inlet_lox]),
        jnp.array([inlet_rp1]),
    )


# --- Effector wrenches (Phase 3) -------------------------------------------------


@el.map
def tvc_actuators(tvc_state: TvcState, tvc_cmd: TvcCmd) -> TvcState:
    return propulsion.actuator_step(
        tvc_state,
        jnp.clip(tvc_cmd, -TVC_MAX_RAD, TVC_MAX_RAD),
        SIM_TIME_STEP,
        TVC_TAU_S,
        rate_limit=TVC_RATE_RADPS,
        lo=-TVC_MAX_RAD,
        hi=TVC_MAX_RAD,
    )


def fin_deployment_step(angle, phase):
    return jnp.minimum(
        jnp.pi / 2.0,
        angle
        + jnp.where(phase[0] >= 7.0, SIM_TIME_STEP * jnp.pi / (2.0 * FIN_DEPLOY_DURATION_S), 0.0),
    )


@el.map
def fin_deployment(angle: FinDeploy, phase: FswPhase) -> FinDeploy:
    return fin_deployment_step(angle, phase)


@el.map
def fin_actuators(fin_state: FinState, fin_cmd: FinCmd) -> FinState:
    deltas_cmd = aero.fin_mix(jnp.clip(fin_cmd, -FIN_MAX_RAD, FIN_MAX_RAD))
    return propulsion.actuator_step(
        fin_state,
        jnp.clip(deltas_cmd, -FIN_MAX_RAD, FIN_MAX_RAD),
        SIM_TIME_STEP,
        FIN_TAU_S,
        rate_limit=FIN_RATE_RADPS,
        lo=-FIN_MAX_RAD,
        hi=FIN_MAX_RAD,
    )


@el.map
def engine_wrench(thrust: ThrustTotal, tvc: TvcState, cg: CgStation) -> EngineWrench:
    """Cluster thrust through the TVC gimbal, applied at the engine plane
    (WHITEPAPER 10.2): d_B ~ (1, delta_yaw, -delta_pitch) normalized."""
    d = jnp.array([1.0, tvc[1], -tvc[0]])
    d = d / jnp.linalg.norm(d)
    force = thrust[0] * d
    lever = jnp.array([-cg[0], 0.0, 0.0])  # engine plane is station 0
    torque = jnp.cross(lever, force)
    return jnp.concatenate([force, torque])


@el.map
def rcs_dynamics(
    levels: RcsLevels,
    torque_cmd: RcsTorqueCmd,
    cg: CgStation,
    n2: NitrogenKg,
) -> tuple[RcsLevels, RcsWrench, NitrogenKg]:
    """Allocate desired torque to thrusters, apply valve dynamics, meter N2."""
    have_gas = n2[0] > 0.0
    cmd_levels = jnp.where(have_gas, rcs.allocate_torque(torque_cmd, cg[0]), jnp.zeros(rcs.N_RCS))
    levels_next = propulsion.actuator_step(
        levels, cmd_levels, SIM_TIME_STEP, RCS_VALVE_TAU_S, lo=0.0, hi=1.0
    )
    force, torque = rcs.rcs_wrench(levels_next, cg[0])
    thrust_sum = jnp.sum(levels_next) * rcs.RCS_THRUST_PER_THRUSTER_N
    n2_next = jnp.maximum(n2[0] - thrust_sum / (N2_ISP_S * G0) * SIM_TIME_STEP, 0.0)
    return levels_next, jnp.concatenate([force, torque]), jnp.array([n2_next])


def make_wind_model(
    wind_north_mps: float = 0.0,
    wind_east_mps: float = 0.0,
    wind_down_mps: float = 0.0,
    gust_sigma_mps: float = 0.0,
    gust_tau_s: float = 5.0,
) -> el.System:
    """Steady NED wind + first-order gust, rotated into WindEcef."""
    steady = jnp.array([wind_north_mps, wind_east_mps, wind_down_mps])
    sigma = float(gust_sigma_mps)
    tau = max(float(gust_tau_s), 0.5)

    @el.map
    def wind_model(
        pos: el.WorldPos, wind: WindEcef, gust: WindGustNed, tick: sn.SensorTick
    ) -> tuple[WindEcef, WindGustNed]:
        r = pos.linear()
        lat, lon, alt = ecef_to_geodetic(r)
        ned = ned_basis(lat, lon)
        # Mild shear: stronger near the surface for landing stress.
        shear = jnp.clip(1.0 + 0.15 * (500.0 - jnp.minimum(alt, 500.0)) / 500.0, 1.0, 1.15)
        key = jax.random.fold_in(jax.random.key(20170814), tick[0].astype(jnp.int32))
        noise = jax.random.normal(key, (3,))
        alpha = jnp.exp(-SIM_TIME_STEP / tau)
        innov = sigma * jnp.sqrt(jnp.maximum(1.0 - alpha * alpha, 0.0)) * noise
        gust_next = jnp.where(sigma > 1e-6, alpha * gust + innov, jnp.zeros(3))
        wind_ned = steady * shear + gust_next
        wind_ecef = ned[0] * wind_ned[0] + ned[1] * wind_ned[1] + ned[2] * wind_ned[2]
        return wind_ecef, gust_next

    return wind_model


def make_aero_dynamics(ca_scale: float = 1.0, cn_scale: float = 1.0) -> el.System:
    """Air data + body aero + grid fins, with plume dominance (WHITEPAPER 7-8).
    `ca_scale`/`cn_scale` are the campaign's aero calibration knobs."""

    @el.map
    def aero_dynamics(
        pos: el.WorldPos,
        vel: el.WorldVel,
        wind: WindEcef,
        thrust: ThrustTotal,
        fins: FinState,
        cg: CgStation,
    ) -> tuple[Qbar, Mach, AeroWrench, FinWrench]:
        _, _, alt = ecef_to_geodetic(pos.linear())
        alt = jnp.maximum(alt, 0.0)
        rho = atmosphere.density(alt)
        a_sound = atmosphere.speed_of_sound(alt)
        v_air_ecef = vel.linear() - wind
        v_air_body = pos.angular().inverse() @ v_air_ecef
        omega_body = pos.angular().inverse() @ vel.angular()
        speed = jnp.linalg.norm(v_air_body)
        qbar = 0.5 * rho * speed**2
        mach = speed / a_sound
        f_aero, t_aero = aero.body_aero_wrench(
            v_air_body,
            mach,
            qbar,
            cg[0],
            omega_body=omega_body,
            ca_scale=ca_scale,
            cn_scale=cn_scale,
        )
        kappa = aero.plume_dominance(thrust[0], qbar)
        f_aero = f_aero * (1.0 - kappa)
        t_aero = t_aero * (1.0 - kappa)
        f_fin, t_fin = aero.fin_wrench(fins, mach, qbar, cg[0])
        return (
            jnp.array([qbar]),
            jnp.array([mach]),
            jnp.concatenate([f_aero, t_aero]),
            jnp.concatenate([f_fin, t_fin]),
        )

    return aero_dynamics


@el.map
def apply_body_wrenches(
    engine: EngineWrench,
    aero_w: AeroWrench,
    fin_w: FinWrench,
    rcs_w: RcsWrench,
    leg_w: LegWrench,
    force: el.Force,
    pos: el.WorldPos,
) -> el.Force:
    """Sum all body-frame effector wrenches and rotate into the world frame."""
    total = engine + aero_w + fin_w + rcs_w + leg_w
    q = pos.angular()
    return force + el.SpatialForce(linear=q @ total[:3], torque=q @ total[3:])


# --- In-sim attitude inner loop (Phase 5, WHITEPAPER 11.6) --------------------------
# Inertia-scaled quaternion-error PD: tau = I (wn^2 err - 2 zeta wn omega).
ATT_WN_TVC = 0.9  # rad/s, powered flight (ascent / entry)
ATT_WN_TVC_LANDING = 1.7  # rad/s, LandingBurn — tighter terminal divert
ATT_ZETA_TVC = 0.9
ATT_WN_RCS = 0.35  # rad/s, coast/flip
ATT_ZETA_RCS = 0.8


@el.map
def attitude_control(
    pos: el.WorldPos,
    vel: el.WorldVel,
    setpoint: AttitudeSetpoint,
    enable: CtrlEnable,
    inertia: el.Inertia,
    thrust: ThrustTotal,
    cg: CgStation,
    phase: FswPhase,
) -> tuple[TvcCmd, RcsTorqueCmd]:
    """Execute the FSW attitude setpoint at 1000 Hz: TVC takes pitch/yaw when
    engines burn, the RCS takes roll always and all axes unpowered."""
    q = pos.angular()
    q_err = q.inverse() * setpoint
    err = q_err.vector()
    sign = jnp.where(err[3] >= 0.0, 1.0, -1.0)
    err_vec = sign * err[:3]
    omega_body = q.inverse() @ vel.angular()
    i_diag = inertia.inertia_diag()

    tvc_on = (enable[0] > 0.5) & (thrust[0] > 2.0e5)
    rcs_on = enable[1] > 0.5
    landing_burn = (phase[0] >= 10.0) & (phase[0] < 11.0)
    wn_tvc = jnp.where(landing_burn, ATT_WN_TVC_LANDING, ATT_WN_TVC)

    wn = jnp.where(tvc_on, wn_tvc, ATT_WN_RCS)
    zeta = jnp.where(tvc_on, ATT_ZETA_TVC, ATT_ZETA_RCS)
    torque_des = i_diag * (wn**2 * err_vec - 2.0 * zeta * wn * omega_body)

    # TVC: tau_y = -cg T dp, tau_z = -cg T dy  (engine_wrench geometry).
    lever = jnp.maximum(cg[0] * thrust[0], 1.0)
    tvc_cmd = jnp.where(
        tvc_on,
        jnp.array([-torque_des[1] / lever, -torque_des[2] / lever]),
        jnp.zeros(2),
    )
    # RCS: roll always (single-axis engines have no roll arm); everything
    # when the engines are off. A deadband (~1 deg attitude, ~0.6 deg/s rate)
    # keeps the cold-gas valves shut near the setpoint — continuous chatter
    # would drain the nitrogen budget long before the landing burn.
    in_deadband = (jnp.linalg.norm(err_vec) < 0.009) & (jnp.linalg.norm(omega_body) < 0.01)
    rcs_torque = jnp.where(
        tvc_on,
        jnp.array([torque_des[0], 0.0, 0.0]),
        torque_des,
    )
    rcs_torque = jnp.where(rcs_on & ~in_deadband, rcs_torque, jnp.zeros(3))
    return tvc_cmd, rcs_torque


def _leg_pad_offsets_body(cg_station_m: jax.Array) -> jax.Array:
    """Four pad positions relative to CoM (body frame), ~10 m radius at 90°."""
    angles = (jnp.arange(4) + 0.5) * (0.5 * jnp.pi)
    pads_engine = jnp.stack(
        [
            jnp.zeros(4),
            LEG_RADIUS_M * jnp.cos(angles),
            LEG_RADIUS_M * jnp.sin(angles),
        ],
        axis=1,
    )
    return pads_engine - jnp.array([cg_station_m[0], 0.0, 0.0])


@el.map
def leg_contact_wrench(
    pos: el.WorldPos,
    vel: el.WorldVel,
    cg: CgStation,
    lifted: Lifted,
    landed: Landed,
) -> LegWrench:
    """4-pad spring-damper + friction contact wrench (body frame)."""
    r = pos.linear()
    _, _, alt = ecef_to_geodetic(r)
    # Legs only near LZ-1 — never on the launch pad after liftoff.
    near_lz = jnp.linalg.norm(r - lz1_ecef()) < 5_000.0
    inactive = (lifted[0] < 0.5) | (landed[0] > 0.5) | ~near_lz | (alt > 200.0)
    q = pos.angular()
    v = vel.linear()
    omega_body = q.inverse() @ vel.angular()
    lat, lon, _ = ecef_to_geodetic(r)
    sin_lat, cos_lat = jnp.sin(lat), jnp.cos(lat)
    sin_lon, cos_lon = jnp.sin(lon), jnp.cos(lon)
    up = jnp.array([cos_lat * cos_lon, cos_lat * sin_lon, sin_lat])
    pads = _leg_pad_offsets_body(cg)

    def one_pad(offset_body):
        offset_world = q @ offset_body
        pad_r = r + offset_world
        _, _, pad_alt = ecef_to_geodetic(pad_r)
        depth = jnp.clip(LZ1_ALT_M - pad_alt, 0.0, LEG_STROKE_M)
        v_pad = v + jnp.cross(q @ omega_body, offset_world)
        v_n = jnp.dot(v_pad, up)
        # Compression-only damper (no stick-to-ground suction).
        f_n = LEG_STIFFNESS_NPM * depth + LEG_DAMPING_NS_PM * jnp.maximum(-v_n, 0.0)
        f_n = jnp.where(depth > 0.0, f_n, 0.0)
        v_t = v_pad - v_n * up
        v_t_mag = jnp.linalg.norm(v_t)
        f_t = jnp.where(
            v_t_mag > 0.05,
            -LEG_FRICTION_MU * f_n * (v_t / v_t_mag),
            jnp.zeros(3),
        )
        f_world = f_n * up + f_t
        f_body = q.inverse() @ f_world
        tau_body = jnp.cross(offset_body, f_body)
        return f_body, tau_body, f_n

    forces, torques, loads = jax.vmap(one_pad)(pads)
    wrench = jnp.concatenate([jnp.sum(forces, axis=0), jnp.sum(torques, axis=0)])
    return jnp.where(inactive, jnp.zeros(6), wrench)


@el.map
def ground_contact(
    pos: el.WorldPos,
    vel: el.WorldVel,
    landed: Landed,
    metrics: TouchdownMetrics,
    deck: DeckMetrics,
    lifted: Lifted,
    tvc: TvcState,
    cg: CgStation,
) -> tuple[el.WorldPos, el.WorldVel, Landed, TouchdownMetrics, DeckMetrics]:
    """4-pad contact: latch impact metrics, tip-over / deck-frame score, then
    settle upright and pin once the legs have absorbed the residual energy."""
    r = pos.linear()
    q = pos.angular()
    v = vel.linear()
    lat, lon, alt = ecef_to_geodetic(r)
    sin_lat, cos_lat = jnp.sin(lat), jnp.cos(lat)
    sin_lon, cos_lon = jnp.sin(lon), jnp.cos(lon)
    up = jnp.array([cos_lat * cos_lon, cos_lat * sin_lon, sin_lat])

    along = PAD_TRACK_DIR
    along = along - jnp.dot(along, up) * up
    along = along / jnp.maximum(jnp.linalg.norm(along), 1e-9)
    cross = jnp.cross(up, along)

    pads = _leg_pad_offsets_body(cg)

    def pad_alt(offset_body):
        pad_r = r + q @ offset_body
        return ecef_to_geodetic(pad_r)[2]

    pad_alts = jax.vmap(pad_alt)(pads)
    n_contact = jnp.sum(pad_alts <= LZ1_ALT_M)
    near_lz = jnp.linalg.norm(r - lz1_ecef()) < 5_000.0
    legs_live = (lifted[0] > 0.5) & near_lz & (alt < 200.0)
    any_contact = jnp.logical_and(legs_live, n_contact >= 1.0)
    was_landed = landed[0] > 0.5
    first_contact = (~was_landed) & any_contact & (metrics[3] <= 0.0)

    v_up = jnp.dot(v, up)
    v_lat = jnp.linalg.norm(v - v_up * up)
    impact = jnp.linalg.norm(v)
    omega = jnp.linalg.norm(vel.angular())
    tvc_mag = jnp.linalg.norm(tvc)
    body_x = q @ jnp.array([1.0, 0.0, 0.0])
    tilt_deg = jnp.rad2deg(jnp.arccos(jnp.clip(jnp.dot(body_x, up), -1.0, 1.0)))
    speed = jnp.linalg.norm(v)

    # Tip-over: CoM ground projection outside support radius, or extreme tilt.
    pad_world = jax.vmap(lambda o: r + q @ o)(pads)
    pad_cent = jnp.sum(
        jnp.where(pad_alts[:, None] <= LZ1_ALT_M, pad_world, jnp.zeros_like(pad_world)), axis=0
    ) / jnp.maximum(n_contact, 1.0)
    com_ground = r - alt * up
    cent_ground = pad_cent - jnp.dot(pad_cent, up) * up
    com_from_cent = com_ground - cent_ground
    com_from_cent = com_from_cent - jnp.dot(com_from_cent, up) * up
    outside_support = (n_contact >= 3.0) & (jnp.linalg.norm(com_from_cent) > LEG_RADIUS_M * 1.15)
    tipped = jnp.logical_or(
        deck[3] > 0.5,
        jnp.logical_and(any_contact, jnp.logical_or(outside_support, tilt_deg > 40.0)),
    )

    lz = lz1_ecef()
    miss = com_ground - lz
    miss = miss - jnp.dot(miss, up) * up
    along_m = jnp.dot(miss, along)
    cross_m = jnp.dot(miss, cross)
    on_deck = (
        (jnp.abs(along_m) <= DECK_HALF_ALONG_M)
        & (jnp.abs(cross_m) <= DECK_HALF_CROSS_M)
        & any_contact
    )
    peak_load = jnp.maximum(
        deck[4], LEG_STIFFNESS_NPM * jnp.max(jnp.maximum(LZ1_ALT_M - pad_alts, 0.0))
    )
    deck_at_contact = jnp.array(
        [
            along_m,
            cross_m,
            jnp.where(on_deck, 1.0, 0.0),
            jnp.where(tipped, 1.0, 0.0),
            peak_load,
        ]
    )
    deck_next = jnp.where(
        first_contact,
        deck_at_contact,
        jnp.array(
            [
                deck[0],
                deck[1],
                jnp.maximum(deck[2], jnp.where(on_deck, 1.0, 0.0)),
                jnp.where(tipped, 1.0, deck[3]),
                peak_load,
            ]
        ),
    )

    # Settle: low residual energy with pads down → upright pin (flat on deck).
    settle = (
        legs_live
        & (n_contact >= 3.0)
        & (speed < 0.8)
        & (jnp.abs(v_up) < 0.5)
        & (tilt_deg < 8.0)
        & ~tipped
    )
    landed_now = jnp.logical_or(was_landed, settle)

    latched = jnp.where(
        first_contact,
        jnp.array([jnp.abs(v_up), v_lat, tilt_deg, impact, omega, tvc_mag]),
        metrics,
    )
    # Preserve first-contact tilt/rate even after the settled body is pinned.

    x = jnp.array([1.0, 0.0, 0.0])
    axis = jnp.cross(x, up)
    axis_n = jnp.linalg.norm(axis)
    axis = jnp.where(axis_n > 1e-9, axis / axis_n, jnp.array([0.0, 1.0, 0.0]))
    angle = jnp.arccos(jnp.clip(jnp.dot(x, up), -1.0, 1.0))
    q_up = el.Quaternion.from_axis_angle(axis, angle)

    do_pin = landed_now & ~tipped
    pinned_pos = jnp.where(do_pin, r - (alt - (LZ1_ALT_M + cg[0])) * up, r)
    pinned_lin = jnp.where(do_pin, jnp.zeros(3), v)
    pinned_ang = jnp.where(do_pin, jnp.zeros(3), vel.angular())
    q_out = el.Quaternion.from_array(jnp.where(do_pin, q_up.vector(), q.vector()))
    return (
        el.SpatialTransform(angular=q_out, linear=pinned_pos),
        el.SpatialMotion(angular=pinned_ang, linear=pinned_lin),
        jnp.array([jnp.where(landed_now & ~tipped, 1.0, 0.0)]),
        latched,
        deck_next,
    )


@el.map
def booster_visual_pose(pos: el.WorldPos, cg: CgStation) -> VisualPos:
    r = pos.linear()
    q = pos.angular()
    offset = q @ jnp.array([GLB_ORIGIN_STATION_M - cg[0], 0.0, 0.0])
    return el.SpatialTransform(angular=q, linear=r + offset)


def upper_stage_visual_step(pose, velocity, upper_mass, previous, drift, detached):
    """Scenery only: ballistic drift with a 1 m/s axial separation push.

    This is not second-stage flight dynamics or reconstructed telemetry.
    Freeze the last attached orientation; never follow the booster flip.
    """
    attached = upper_mass[0] > 0.0
    first = (~attached) & (detached[0] < 0.5)
    push = previous.angular() @ jnp.array([1.0, 0.0, 0.0])
    released_drift = drift + jnp.where(first, push, 0.0)
    acceleration = gravity_accel(previous.linear()) + frame_accel(previous.linear(), released_drift)
    drift_next = jnp.where(
        attached, velocity.linear(), released_drift + acceleration * SIM_TIME_STEP
    )
    position = jnp.where(
        attached,
        pose.linear(),
        previous.linear() + 0.5 * (released_drift + drift_next) * SIM_TIME_STEP,
    )
    attitude = el.Quaternion.from_array(
        jnp.where(attached, pose.angular().vector(), previous.angular().vector())
    )
    return (
        el.SpatialTransform(angular=attitude, linear=position),
        drift_next,
        jnp.where(attached, jnp.zeros(1), jnp.ones(1)),
    )


@el.map
def upper_stage_visual_pose(
    pose: VisualPos,
    world_pos: el.WorldPos,
    velocity: el.WorldVel,
    upper_mass: UpperMass,
    previous: UpperStageVisualPos,
    drift: UpperStageVisualVelocity,
    detached: UpperStageDetached,
) -> tuple[UpperStageVisualPos, UpperStageVisualVelocity, UpperStageDetached]:
    origin_velocity = el.SpatialMotion(
        angular=velocity.angular(),
        linear=velocity.linear()
        + jnp.cross(velocity.angular(), pose.linear() - world_pos.linear()),
    )
    return upper_stage_visual_step(pose, origin_velocity, upper_mass, previous, drift, detached)


@el.map
def descent_metrics_latch(
    pos: el.WorldPos,
    vel: el.WorldVel,
    phase: FswPhase,
    metrics: DescentMetrics,
) -> DescentMetrics:
    """Latch recovery smoothness / divert metrics for MC scoring."""
    r = pos.linear()
    lat, lon, alt = ecef_to_geodetic(r)
    sin_lat, cos_lat = jnp.sin(lat), jnp.cos(lat)
    sin_lon, cos_lon = jnp.sin(lon), jnp.cos(lon)
    up = jnp.array([cos_lat * cos_lon, cos_lat * sin_lon, sin_lat])
    v = vel.linear()
    body_x = pos.angular() @ jnp.array([1.0, 0.0, 0.0])
    omega_body = pos.angular().inverse() @ vel.angular()
    omega_yz = jnp.linalg.norm(omega_body[1:])
    speed = jnp.linalg.norm(v)
    v_hat = v / jnp.maximum(speed, 1e-6)
    # Engines-first AoA: angle between body +X and −velocity (retrograde).
    aoa_deg = jnp.rad2deg(jnp.arccos(jnp.clip(jnp.dot(body_x, -v_hat), -1.0, 1.0)))
    tilt_deg = jnp.rad2deg(jnp.arccos(jnp.clip(jnp.dot(body_x, up), -1.0, 1.0)))
    v_up = jnp.dot(v, up)
    v_lat = jnp.linalg.norm(v - v_up * up)

    # metrics[0]/[1] seed at 0; [2]/[3] use -1 as "not yet latched".
    # Smoothness window: aero descent below 30 km (the fin/aero limit-cycle
    # regime). Landing-burn divert AoA is intentional and scored via ignition
    # tilt + touchdown metrics instead.
    in_aero = (phase[0] >= 9.0) & (phase[0] < 10.0) & (alt < 30_000.0) & (speed > 1.0)
    max_omega = jnp.maximum(jnp.maximum(metrics[0], 0.0), jnp.where(in_aero, omega_yz, 0.0))
    max_aoa = jnp.maximum(jnp.maximum(metrics[1], 0.0), jnp.where(in_aero, aoa_deg, 0.0))

    entering_burn = (phase[0] >= 10.0) & (phase[0] < 11.0) & (metrics[2] < 0.0)
    ign_tilt = jnp.where(entering_burn, tilt_deg, metrics[2])

    cross_100 = (alt <= 100.0) & (alt > 0.0) & (phase[0] >= 10.0) & (metrics[3] < 0.0)
    vlat_100 = jnp.where(cross_100, v_lat, metrics[3])

    return jnp.array([max_omega, max_aoa, ign_tilt, vlat_100])


@el.system
def pad_clamp(
    tick: el.Query[el.SimulationTick],
    q: el.Query[el.WorldPos, el.WorldVel, Lifted, LiftoffTime, ThrustTotal, el.Inertia, CgStation],
) -> el.Query[el.WorldPos, el.WorldVel, Lifted, LiftoffTime]:
    """Hold-down clamps: pin the stack to the pad until thrust exceeds
    weight, then release for good (the real T-0 release condition), latching
    the release time for liftoff-referenced truth comparison."""
    t_s = tick[0] * SIM_TIME_STEP
    pad = pad_ecef()
    up = jnp.asarray(PAD_UP)

    def update(pos, vel, lifted, t_liftoff, thrust, inertia, cg):
        r = pos.linear()
        weight = inertia.mass() * 9.79
        was_lifted = lifted[0] > 0.5
        release = jnp.logical_or(was_lifted, thrust[0] > weight)
        first = jnp.logical_and(~was_lifted, release)
        pin = pad + up * cg[0]
        held_pos = el.SpatialTransform(angular=pos.angular(), linear=jnp.where(release, r, pin))
        held_vel = el.SpatialMotion(
            angular=jnp.where(release, vel.angular(), jnp.zeros(3)),
            linear=jnp.where(release, vel.linear(), jnp.zeros(3)),
        )
        return (
            held_pos,
            held_vel,
            jnp.array([jnp.where(release, 1.0, 0.0)]),
            jnp.where(first, jnp.array([t_s]), t_liftoff),
        )

    return q.map((el.WorldPos, el.WorldVel, Lifted, LiftoffTime), update)


# --- Sensors (Phase 4, WHITEPAPER 12) ---------------------------------------------


@el.map
def imu_model(
    tick: sn.SensorTick,
    pos: el.WorldPos,
    vel: el.WorldVel,
    inertia: el.Inertia,
    engine: EngineWrench,
    aero_w: AeroWrench,
    fin_w: FinWrench,
    rcs_w: RcsWrench,
    leg_w: LegWrench,
) -> tuple[sn.SensorTick, sn.ImuAccel, sn.ImuGyro]:
    """Specific force = summed non-gravitational body force / mass; gyro
    measures the inertial rate (frame rate + Earth rate) — WHITEPAPER 12.1."""
    count = tick[0] + 1.0
    f_body = (engine[:3] + aero_w[:3] + fin_w[:3] + rcs_w[:3] + leg_w[:3]) / inertia.mass()
    q_inv = pos.angular().inverse()
    gyro = q_inv @ (vel.angular() + sn.OMEGA_E_VEC)
    accel_meas = f_body + sn._noise(count, 1, (3,), sn.IMU_ACCEL_SIGMA)
    gyro_meas = gyro + sn._noise(count, 2, (3,), sn.IMU_GYRO_SIGMA)
    return jnp.array([count]), accel_meas, gyro_meas


@el.map
def gps_model(
    tick: sn.SensorTick,
    timer: sn.GpsTimer,
    pos: el.WorldPos,
    vel: el.WorldVel,
    mach: Mach,
    thrust: ThrustTotal,
    gps_pos: sn.GpsPos,
    gps_vel: sn.GpsVel,
    count: sn.GpsCount,
) -> tuple[sn.GpsTimer, sn.GpsPos, sn.GpsVel, sn.GpsCount]:
    """25 Hz ECEF position/velocity, timer-accumulator + hold, with the
    retropropulsion plasma blackout (WHITEPAPER 12.2)."""
    t = timer[0] + SIM_TIME_STEP
    fired = t >= sn.GPS_DT_S
    t = jnp.where(fired, t - sn.GPS_DT_S, t)
    blackout = (mach[0] > sn.BLACKOUT_MACH_MIN) & (thrust[0] > sn.BLACKOUT_THRUST_MIN_N)
    fresh = fired & ~blackout
    n = count[0] + jnp.where(fresh, 1.0, 0.0)
    pos_meas = pos.linear() + sn._noise(n, 3, (3,), sn.GPS_POS_SIGMA)
    vel_meas = vel.linear() + sn._noise(n, 4, (3,), sn.GPS_VEL_SIGMA)
    return (
        jnp.array([t]),
        jnp.where(fresh, pos_meas, gps_pos),
        jnp.where(fresh, vel_meas, gps_vel),
        jnp.array([n]),
    )


@el.map
def radar_altimeter_model(
    timer: sn.RadarTimer,
    pos: el.WorldPos,
    cg: CgStation,
    rng_prev: sn.RadarRange,
    count: sn.RadarCount,
) -> tuple[sn.RadarTimer, sn.RadarRange, sn.RadarCount]:
    """Boresight range from the engine-plane antenna to the shared ground surface."""
    t = timer[0] + SIM_TIME_STEP
    fired = t >= sn.RADAR_DT_S
    t = jnp.where(fired, t - sn.RADAR_DT_S, t)
    r = pos.linear()
    lat, lon, alt = ecef_to_geodetic(r)
    sin_lat, cos_lat = jnp.sin(lat), jnp.cos(lat)
    sin_lon, cos_lon = jnp.sin(lon), jnp.cos(lon)
    up = jnp.array([cos_lat * cos_lon, cos_lat * sin_lon, sin_lat])
    bore_world = pos.angular() @ jnp.array([-1.0, 0.0, 0.0])
    cos_tilt = jnp.dot(bore_world, -up)
    h_ant = alt - cg[0] * jnp.maximum(cos_tilt, 1e-3)
    near_lz = jnp.linalg.norm(r - lz1_ecef()) < 5_000.0
    h_terr = jnp.where(near_lz, LZ1_ALT_M, LAUNCH_GROUND_ALT_M)
    slant = jnp.maximum(h_ant - h_terr, 0.0) / jnp.maximum(cos_tilt, 1e-3)
    n = count[0] + jnp.where(fired, 1.0, 0.0)
    valid = (cos_tilt > sn.RADAR_FOV_COS) & (slant <= sn.RADAR_MAX_RANGE_M)
    meas = jnp.where(valid, slant + sn._noise(n, 5, (), sn.RADAR_SIGMA_M), -1.0)
    return (
        jnp.array([t]),
        jnp.where(fired, jnp.array([meas]), rng_prev),
        jnp.array([n]),
    )


@el.map
def pressure_transducers(
    tick: sn.SensorTick,
    p_lox: TankPressureLox,
    p_rp1: TankPressureRp1,
    i_lox: InletPressureLox,
    i_rp1: InletPressureRp1,
) -> sn.PressureMeas:
    truth = jnp.array([p_lox[0], p_rp1[0], i_lox[0], i_rp1[0]])
    return truth + sn._noise(tick[0], 6, (4,), sn.PRESSURE_SIGMA_PA)


@el.map
def display_model(pos: el.WorldPos, vel: el.WorldVel) -> tuple[sn.DisplaySpeed, sn.DisplayAlt]:
    """The webcast observables: ground-relative speed quantized to 1 km/h,
    geodetic altitude quantized to 0.1 km (WHITEPAPER 12.3)."""
    speed = jnp.linalg.norm(vel.linear())
    _, _, alt = ecef_to_geodetic(pos.linear())
    return (
        jnp.array([jnp.round(speed / sn.DISPLAY_SPEED_STEP) * sn.DISPLAY_SPEED_STEP]),
        jnp.array([jnp.round(alt / sn.DISPLAY_ALT_STEP) * sn.DISPLAY_ALT_STEP]),
    )


def sensor_systems() -> el.System:
    return imu_model | gps_model | radar_altimeter_model | pressure_transducers | display_model


@el.map
def derive_geodetic_telemetry(
    pos: el.WorldPos, vel: el.WorldVel
) -> tuple[AltitudeGeodetic, GroundSpeed]:
    """The two webcast observables: geodetic altitude and ground-relative speed."""
    _, _, alt = ecef_to_geodetic(pos.linear())
    return (
        jnp.array([alt]),
        jnp.array([jnp.linalg.norm(vel.linear())]),
    )


# Exhaust plume scours pads/kicks smoke while the booster is within this
# range of the surface point (matched to the pyrotechnique pad_smoke activity
# window, which dies as the pad falls ~300 m behind).
PLUME_GROUND_EFFECT_RANGE_M = 300.0


@el.map
def effect_visualization(
    pos: el.WorldPos, thrust: ThrustTotal, tvc: TvcState
) -> tuple[ThrustViz, PlumeViz, SmokeViz, PadSmokeViz, LandingSmokeViz]:
    """Physics-driven exhaust-effect intensities (0..1) for the schematic.

    - thrust_viz: cluster thrust / full 9-engine sea-level thrust. Full during
      ascent, ~0.1-0.35 during the 1-3 engine recovery burns, where the
      property-driven effects render a shorter, dimmer plume.
    - plume_viz: body-frame thrust vector d_B · thrust_fraction from lagged
      TvcState (W6). The editor's vector thruster path orients exhaust along
      −intensity, so this must be thrust (not exhaust).
    - smoke_viz: thrust x ambient density ratio — the persistent trail thins
      and vanishes as the booster leaves the dense atmosphere (and its
      condensation regime), like the webcast footage.
    - pad_smoke_viz / landing_smoke_viz: thrust x proximity to LC-39A / LZ-1;
      ground clouds churn only while the plume actually reaches the pad.
    """
    r = pos.linear()
    _, _, alt = ecef_to_geodetic(r)
    thrust_fraction = jnp.clip(thrust[0] / (N_ENGINES * ENGINE_T_SL_N), 0.0, 1.0)
    density_ratio = jnp.clip(atmosphere.density(jnp.maximum(alt, 0.0)) / 1.225, 0.0, 1.0)
    # Match engine_wrench gimbal: d_B ~ (1, δ_yaw, −δ_pitch). Editor flips to exhaust.
    d_b = jnp.array([1.0, tvc[1], -tvc[0]])
    d_b = d_b / jnp.linalg.norm(d_b)
    plume_viz = d_b * thrust_fraction

    def ground_effect(site_ecef):
        distance = jnp.linalg.norm(r - site_ecef)
        proximity = jnp.clip(1.0 - distance / PLUME_GROUND_EFFECT_RANGE_M, 0.0, 1.0)
        return thrust_fraction * jnp.sqrt(proximity)

    return (
        jnp.array([thrust_fraction]),
        plume_viz,
        jnp.array([thrust_fraction * density_ratio]),
        jnp.array([ground_effect(pad_ecef())]),
        jnp.array([ground_effect(lz1_ecef())]),
    )


def pad_ecef() -> jnp.ndarray:
    return geodetic_to_ecef(math.radians(PAD_LAT_DEG), math.radians(PAD_LON_DEG), PAD_ALT_M)


def lz1_ecef() -> jnp.ndarray:
    return geodetic_to_ecef(math.radians(LZ1_LAT_DEG), math.radians(LZ1_LON_DEG), LZ1_ALT_M)


# Pad-local basis for the truth-ghost track and initial attitude.
_PAD_LAT_RAD = math.radians(PAD_LAT_DEG)
_PAD_LON_RAD = math.radians(PAD_LON_DEG)
PAD_UP = ellipsoid_up(_PAD_LAT_RAD, _PAD_LON_RAD)
_PAD_NED = ned_basis(_PAD_LAT_RAD, _PAD_LON_RAD)
# Ascent ground-track azimuth ~45 deg (northeast, ISS inclination class). EST.
PAD_TRACK_DIR = (_PAD_NED[0] + _PAD_NED[1]) / jnp.linalg.norm(_PAD_NED[0] + _PAD_NED[1])


def upright_attitude() -> el.Quaternion:
    """Body +X along the pad's geodetic up (launch attitude)."""
    up = jnp.asarray(PAD_UP)
    x = jnp.array([1.0, 0.0, 0.0])
    axis = jnp.cross(x, up)
    axis = axis / jnp.linalg.norm(axis)
    angle = jnp.arccos(jnp.clip(jnp.dot(x, up), -1.0, 1.0))
    return el.Quaternion.from_axis_angle(axis, angle)


def surface_attitude(lat_deg: float, lon_deg: float) -> el.Quaternion:
    """Point body +Y along local geodetic up."""
    up = ellipsoid_up(math.radians(lat_deg), math.radians(lon_deg))
    y = jnp.array([0.0, 1.0, 0.0])
    axis = jnp.cross(y, up)
    axis = axis / jnp.linalg.norm(axis)
    angle = jnp.arccos(jnp.clip(jnp.dot(y, up), -1.0, 1.0))
    return el.Quaternion.from_axis_angle(axis, angle)


# --- Truth ghost + scoring (Phase 4) ----------------------------------------------
TruthMarker = ty.Annotated[
    jax.Array,
    el.Component("truth_marker", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
# [sum speed_err^2, sum alt_err^2, samples] accumulated in-sim (WHITEPAPER 13.2).
ScoreState = ty.Annotated[
    jax.Array,
    el.Component("score_state", el.ComponentType(el.PrimitiveType.F64, (3,))),
]


@el.dataclass
class StaticSceneObject(el.Archetype):
    world_pos: el.WorldPos


def truth_ghost_components(ref) -> list:
    return [
        StaticSceneObject(el.WorldPos(angular=upright_attitude(), linear=pad_ecef())),
        el.C(TruthMarker, jnp.array([1.0])),
        el.C(AltitudeGeodetic, jnp.array([0.0])),
        el.C(GroundSpeed, jnp.array([0.0])),
    ]


def make_truth_playback(ref, display_lag_s: float = 0.0) -> el.System:
    """Kinematic replay of the recorded flight on the ghost entity.

    `display_lag_s` models the webcast overlay latency (WHITEPAPER 12.3):
    the recorded series lags reality, so reality at liftoff-relative time t
    corresponds to data sample (t + lag).

    Two-leg ground track (viz aid): the webcast gives only a signed 1-D
    downrange scalar. Ascent is plotted along the ascent azimuth; after the
    boostback reversal the horizontal position lerps from the reversal
    ground point to LZ-1 so the ghost touches down at the landing target.
    """
    lag = float(display_lag_s)
    ref_t = jnp.asarray(ref.time_s)
    ref_speed = jnp.asarray(ref.speed_mps)
    ref_alt = jnp.asarray(ref.altitude_m)
    ref_dr = jnp.asarray(ref.downrange_m)
    pad = pad_ecef()
    lz1 = lz1_ecef()
    up = jnp.asarray(PAD_UP)
    track = jnp.asarray(PAD_TRACK_DIR)
    ghost_att = upright_attitude()
    dr_peak = float(jnp.max(ref_dr))
    dr_final = float(ref_dr[-1])
    # Horizontal pad→LZ-1 (drop the local-up component).
    lz1_delta = lz1 - pad
    lz1_horiz = lz1_delta - up * jnp.dot(lz1_delta, up)
    reversal_horiz = track * dr_peak

    @el.system
    def truth_playback(
        tick: el.Query[el.SimulationTick],
        lifted_q: el.Query[Lifted],
        liftoff_q: el.Query[LiftoffTime],
        truth: el.Query[TruthMarker],
    ) -> el.Query[el.WorldPos, AltitudeGeodetic, GroundSpeed]:
        # Reference t=0 is liftoff (clamp release), not sim start.
        t_s = tick[0] * SIM_TIME_STEP
        lifted = jnp.asarray(lifted_q[0]).reshape(())
        t_liftoff = jnp.asarray(liftoff_q[0]).reshape(())
        t_ref = jnp.where(lifted > 0.5, t_s - t_liftoff + lag, lag)
        alt = jnp.interp(t_ref, ref_t, ref_alt)
        speed = jnp.interp(t_ref, ref_t, ref_speed)
        downrange = jnp.interp(t_ref, ref_t, ref_dr)
        # After reversal (downrange falling from its peak), lerp to LZ-1.
        denom = jnp.maximum(dr_peak - dr_final, 1.0)
        progress = jnp.clip((dr_peak - downrange) / denom, 0.0, 1.0)
        after = downrange < (dr_peak - 1.0)
        horiz_ascent = track * downrange
        horiz_return = (1.0 - progress) * reversal_horiz + progress * lz1_horiz
        horiz = jnp.where(after, horiz_return, horiz_ascent)
        pose = el.SpatialTransform(angular=ghost_att, linear=pad + up * alt + horiz)
        return truth.map(
            (el.WorldPos, AltitudeGeodetic, GroundSpeed),
            lambda _m: (pose, jnp.array([alt]), jnp.array([speed])),
        )

    return truth_playback


def make_display_scoring(ref, display_lag_s: float = 0.0) -> el.System:
    """Accumulate display-space squared errors vs the recorded profile."""
    lag = float(display_lag_s)
    ref_t = jnp.asarray(ref.time_s)
    ref_speed = jnp.asarray(ref.speed_mps)
    ref_alt = jnp.asarray(ref.altitude_m)
    t_end = float(ref.t_end)

    @el.system
    def display_scoring(
        tick: el.Query[el.SimulationTick],
        q: el.Query[sn.DisplaySpeed, sn.DisplayAlt, Lifted, LiftoffTime, ScoreState],
    ) -> el.Query[ScoreState]:
        t_s = tick[0] * SIM_TIME_STEP

        def update(speed, alt, lifted, t_liftoff, score):
            t_ref = t_s - t_liftoff[0] + lag
            in_window = (lifted[0] > 0.5) & (t_ref >= lag) & (t_ref <= t_end)
            err_v = speed[0] - jnp.interp(t_ref, ref_t, ref_speed)
            err_h = alt[0] - jnp.interp(t_ref, ref_t, ref_alt)
            return jnp.where(
                in_window,
                score + jnp.array([err_v**2, err_h**2, 1.0]),
                score,
            )

        return q.map(ScoreState, update)

    return display_scoring


def build_passive(
    init_pos_ecef,
    init_vel_ecef,
    init_attitude: el.Quaternion | None = None,
    init_angular_vel=None,
    mass_kg: float = 30_000.0,
    inertia_diag=None,
    integrator: el.Integrator = el.Integrator.SemiImplicit,
) -> tuple[el.World, el.System]:
    """A single passive booster body — the verification-ladder test article."""
    world = el.World()
    if init_attitude is None:
        init_attitude = el.Quaternion.identity()
    if init_angular_vel is None:
        init_angular_vel = jnp.zeros(3)
    if inertia_diag is None:
        inertia_diag = jnp.array([1.0, 1.0, 1.0]) * mass_kg
    world.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(
                    angular=init_attitude, linear=jnp.asarray(init_pos_ecef, dtype=jnp.float64)
                ),
                world_vel=el.SpatialMotion(
                    angular=jnp.asarray(init_angular_vel, dtype=jnp.float64),
                    linear=jnp.asarray(init_vel_ecef, dtype=jnp.float64),
                ),
                inertia=el.SpatialInertia(mass_kg, jnp.asarray(inertia_diag, dtype=jnp.float64)),
            ),
            el.C(AltitudeGeodetic, jnp.array([0.0])),
            el.C(GroundSpeed, jnp.array([0.0])),
        ],
        name="booster",
    )
    system = (
        el.six_dof(sys=gravity_and_frame_forces, integrator=integrator) | derive_geodetic_telemetry
    )
    return world, system


N2_INITIAL_KG = 800.0  # EST cold-gas budget (flip + coast + descent attitude)


IR_CAM_EFFECT_PARAMS = {
    "palette": "white_hot",
    # scene
    "t_air_c": 30.0,
    "t_sky_zenith_c": -50.0,
    "t_base_c": 45.0,
    "sun_gain": 10.0,
    "transmission_km": 8.0,
    "clutter_sigma_c": 0.0,
    "clutter_scale_m": 1.0,
    "clutter_gain": 0.5,
    "clutter_octaves": 1,
    # detector
    "dde": 0.6,
    "mtf_blur_px": 0.65,
    "vignette": 0.1,
    "sky_offset_dn": 2.0,
    "temporal_noise_sigma_dn": 2.526,
    "column_fpn_sigma_dn": 0.25,
    "dead_pixel_ppm": 0.0,
    "agc": {
        "mode": "auto",
        "min_c": 20.0,
        "max_c": 60.0,
        "gamma": 1.0,
        "low": 0.01,
        "high": 0.99,
        "target_median": 0.35,
        "hot_tail_median": 0.5,
        "smoothing": 0.9,
        "min_span_c": 2.0,
        "max_span_c": 120.0,
        "gamma_range": [0.25, 4.0],
        "min_ground_fraction": 0.02,
        "stats_range_c": [-60.0, 140.0],
        "update_hz": 10.0,
    },
}


def booster_propulsion_components(lox_kg: float = LOX_LOAD_KG, rp1_kg: float = RP1_LOAD_KG) -> list:
    """The propulsion/effector component set for the booster entity."""
    return [
        el.C(EngineCmd, jnp.zeros(N_ENGINES)),
        el.C(ValveCmd, jnp.zeros(N_VALVES)),
        el.C(EngineSpool, jnp.zeros(N_ENGINES)),
        el.C(EngineArmed, jnp.zeros(N_ENGINES)),
        el.C(TeaTebCharges, INITIAL_TEATEB_CHARGES),
        el.C(ValveState, jnp.zeros(N_VALVES)),
        el.C(ThrustTotal, jnp.array([0.0])),
        el.C(MdotTotal, jnp.array([0.0])),
        el.C(PropellantLox, jnp.array([lox_kg])),
        el.C(PropellantRp1, jnp.array([rp1_kg])),
        el.C(TankPressureLox, jnp.array([TANK_P_NOM_PA])),
        el.C(TankPressureRp1, jnp.array([TANK_P_NOM_PA])),
        el.C(InletPressureLox, jnp.array([TANK_P_NOM_PA])),
        el.C(InletPressureRp1, jnp.array([TANK_P_NOM_PA])),
        el.C(CgStation, jnp.array([propulsion.DRY_CG_STATION_M])),
        el.C(AxialSpecificForce, jnp.array([0.0])),
        el.C(WindEcef, jnp.zeros(3)),
        el.C(WindGustNed, jnp.zeros(3)),
        el.C(Qbar, jnp.array([0.0])),
        el.C(Mach, jnp.array([0.0])),
        el.C(TvcCmd, jnp.zeros(2)),
        el.C(TvcState, jnp.zeros(2)),
        el.C(FinCmd, jnp.zeros(3)),
        el.C(FinState, jnp.zeros(4)),
        el.C(FinDeploy, jnp.zeros(1)),
        el.C(RcsTorqueCmd, jnp.zeros(3)),
        el.C(RcsLevels, jnp.zeros(rcs.N_RCS)),
        el.C(NitrogenKg, jnp.array([N2_INITIAL_KG])),
        el.C(AeroWrench, jnp.zeros(6)),
        el.C(FinWrench, jnp.zeros(6)),
        el.C(RcsWrench, jnp.zeros(6)),
        el.C(EngineWrench, jnp.zeros(6)),
        el.C(LegWrench, jnp.zeros(6)),
        el.C(AttitudeSetpoint, upright_attitude()),
        el.C(CtrlEnable, jnp.zeros(2)),
        el.C(FswPhase, jnp.array([0.0])),
        el.C(Landed, jnp.array([0.0])),
        el.C(DeckMetrics, jnp.zeros(5)),
        el.C(ThrustViz, jnp.array([0.0])),
        el.C(PlumeViz, jnp.zeros(3)),
        el.C(SmokeViz, jnp.array([0.0])),
        el.C(PadSmokeViz, jnp.array([0.0])),
        el.C(LandingSmokeViz, jnp.array([0.0])),
        *sn.sensor_components(),
    ]


def propulsion_systems(
    thrust_scale: float = 1.0,
    isp_scale: float = 1.0,
    ca_scale: float = 1.0,
    cn_scale: float = 1.0,
    wind_north_mps: float = 0.0,
    wind_east_mps: float = 0.0,
    wind_down_mps: float = 0.0,
    gust_sigma_mps: float = 0.0,
) -> el.System:
    """Non-effector plant pipeline: attitude inner loop -> valves/actuators ->
    engines -> mass -> tanks -> effector wrenches."""
    return (
        attitude_control
        | valve_dynamics
        | tvc_actuators
        | fin_actuators
        | fin_deployment
        | make_engine_dynamics(thrust_scale, isp_scale)
        | mass_props
        | tank_dynamics
        | rcs_dynamics
        | engine_wrench
        | leg_contact_wrench
        | make_wind_model(wind_north_mps, wind_east_mps, wind_down_mps, gust_sigma_mps)
        | make_aero_dynamics(ca_scale, cn_scale)
    )


def build_powered(
    init_pos_ecef,
    init_vel_ecef,
    init_attitude: el.Quaternion | None = None,
    lox_kg: float = LOX_LOAD_KG,
    rp1_kg: float = RP1_LOAD_KG,
    upper_kg: float = 0.0,
    thrust_scale: float = 1.0,
    isp_scale: float = 1.0,
    ca_scale: float = 1.0,
    cn_scale: float = 1.0,
    wind_north_mps: float = 0.0,
    wind_east_mps: float = 0.0,
    wind_down_mps: float = 0.0,
    gust_sigma_mps: float = 0.0,
    extra_systems: el.System | None = None,
    integrator: el.Integrator = el.Integrator.SemiImplicit,
) -> tuple[el.World, el.System]:
    """Booster with the full powered plant (engines + TVC + aero + fins + RCS).

    `extra_systems` runs before the plant each tick — open-loop test scripts
    drive EngineCmd/ValveCmd/RcsTorqueCmd/FinCmd through it.
    """
    world = el.World()
    if init_attitude is None:
        init_attitude = el.Quaternion.identity()
    mass0, cg0, inertia0 = propulsion.stack_mass_props(lox_kg, rp1_kg, upper_kg)
    # The hold-down clamp only applies to pad starts; test articles spawned
    # aloft are born released.
    on_pad = float(jnp.linalg.norm(jnp.asarray(init_pos_ecef) - pad_ecef())) < 100.0
    vis_off = init_attitude @ jnp.array([GLB_ORIGIN_STATION_M - float(cg0), 0.0, 0.0])
    vis_lin = jnp.asarray(init_pos_ecef, dtype=jnp.float64) + vis_off
    upper_stage_visual_components = []
    if upper_kg > 0.0:
        upper_stage_visual_components = [
            el.C(UpperStageVisualPos, el.SpatialTransform(angular=init_attitude, linear=vis_lin)),
            el.C(UpperStageVisualVelocity, jnp.asarray(init_vel_ecef, dtype=jnp.float64)),
            el.C(UpperStageDetached, jnp.zeros(1)),
        ]
    booster = world.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(
                    angular=init_attitude, linear=jnp.asarray(init_pos_ecef, dtype=jnp.float64)
                ),
                world_vel=el.SpatialMotion(linear=jnp.asarray(init_vel_ecef, dtype=jnp.float64)),
                inertia=el.SpatialInertia(float(mass0), inertia0),
            ),
            el.C(VisualPos, el.SpatialTransform(angular=init_attitude, linear=vis_lin)),
            *upper_stage_visual_components,
            el.C(AltitudeGeodetic, jnp.array([0.0])),
            el.C(GroundSpeed, jnp.array([0.0])),
            el.C(ScoreState, jnp.zeros(3)),
            el.C(UpperMass, jnp.array([upper_kg])),
            el.C(PreviousUpperMass, jnp.array([upper_kg])),
            el.C(Lifted, jnp.array([0.0 if on_pad else 1.0])),
            el.C(LiftoffTime, jnp.array([0.0])),
            el.C(TouchdownMetrics, jnp.zeros(6)),
            el.C(DescentMetrics, jnp.array([0.0, 0.0, -1.0, -1.0])),
            *booster_propulsion_components(lox_kg, rp1_kg),
        ],
        name="booster",
    )
    # Look aft from above the grid fins, with the two near-side fins framing
    # the booster. Roll the image so their steering motion reads left/right.
    world.sensor_camera(
        entity=booster,
        name="ir_cam",
        width=640,
        height=480,
        fov=75.0,
        near=0.1,
        far=1_000_000.0,
        pos_offset=[30.0, 4.0, 0.0],
        rot_offset=[-90.0, -35.0, 180.0],
        fps=20.0,
        cinematic=True,
        render_local=True,
        effect="lwir",
        ev100=13.5,
        effect_params=IR_CAM_EFFECT_PARAMS,
    )
    effectors = gravity_and_frame_forces | apply_body_wrenches
    plant = (
        propulsion_systems(
            thrust_scale,
            isp_scale,
            ca_scale,
            cn_scale,
            wind_north_mps,
            wind_east_mps,
            wind_down_mps,
            gust_sigma_mps,
        )
        | el.six_dof(sys=effectors, integrator=integrator)
        | pad_clamp
        | ground_contact
        | booster_visual_pose
    )
    if upper_kg > 0.0:
        plant = plant | upper_stage_visual_pose
    plant = plant | descent_metrics_latch
    system = (extra_systems | plant) if extra_systems is not None else plant
    return world, system | derive_geodetic_telemetry | effect_visualization | sensor_systems()


def build_mission(
    ref,
    lox_kg: float = LOX_LOAD_KG,
    rp1_kg: float = RP1_LOAD_KG,
    upper_kg: float = 0.0,
    thrust_scale: float = 1.0,
    isp_scale: float = 1.0,
    ca_scale: float = 1.0,
    cn_scale: float = 1.0,
    wind_north_mps: float = 0.0,
    wind_east_mps: float = 0.0,
    wind_down_mps: float = 0.0,
    gust_sigma_mps: float = 0.0,
    display_lag_s: float = 0.0,
    extra_systems: el.System | None = None,
    integrator: el.Integrator = el.Integrator.SemiImplicit,
) -> tuple[el.World, el.System]:
    """The full mission world: booster upright on the pad, truth ghost
    replaying `ref`, display scoring accumulating in-sim."""
    _, cg0, _ = propulsion.stack_mass_props(lox_kg, rp1_kg, upper_kg)
    world, system = build_powered(
        pad_ecef() + jnp.asarray(PAD_UP) * cg0,
        jnp.zeros(3),
        init_attitude=upright_attitude(),
        lox_kg=lox_kg,
        rp1_kg=rp1_kg,
        upper_kg=upper_kg,
        thrust_scale=thrust_scale,
        isp_scale=isp_scale,
        ca_scale=ca_scale,
        cn_scale=cn_scale,
        wind_north_mps=wind_north_mps,
        wind_east_mps=wind_east_mps,
        wind_down_mps=wind_down_mps,
        gust_sigma_mps=gust_sigma_mps,
        extra_systems=extra_systems,
        integrator=integrator,
    )
    world.spawn(truth_ghost_components(ref), name="booster_truth")
    world.spawn(
        StaticSceneObject(el.WorldPos(linear=jnp.zeros(3))),
        name="earth",
    )
    # Spawn surface-fixed launch and landing anchors.
    pad_att = surface_attitude(PAD_LAT_DEG, PAD_LON_DEG)
    lz1_att = surface_attitude(LZ1_LAT_DEG, LZ1_LON_DEG)
    world.spawn(
        StaticSceneObject(el.WorldPos(angular=pad_att, linear=pad_ecef())),
        name="pad",
    )
    world.spawn(
        StaticSceneObject(el.WorldPos(angular=lz1_att, linear=lz1_ecef())),
        name="lz1",
    )
    world.schematic(build_schematic(include_upper_stage=upper_kg > 0.0), "falcon9.kdl")
    return world, system | make_truth_playback(ref, display_lag_s) | make_display_scoring(
        ref, display_lag_s
    )
