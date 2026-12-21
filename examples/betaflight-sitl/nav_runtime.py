"""Elodin components for navigator telemetry.

Spawned only for shadow and vision runs, so the default scripted database
schema stays unchanged. Guidance does not read these components back.
"""

import typing as ty
from dataclasses import dataclass, field

import elodin as el
import jax
import jax.numpy as jnp

NavEst = ty.Annotated[
    jax.Array,
    el.Component(
        "nav_est",
        el.ComponentType(el.PrimitiveType.F64, (10,)),
        metadata={
            "priority": 80,
            "element_names": "x,y,z,vx,vy,vz,qx,qy,qz,qw",
            "external_control": "true",
        },
    ),
]
NavGate = ty.Annotated[
    jax.Array,
    el.Component(
        "nav_gate",
        el.ComponentType(el.PrimitiveType.F64, (6,)),
        metadata={
            "priority": 79,
            "element_names": "x,y,z,yaw,track_code,age_s",
            "external_control": "true",
        },
    ),
]
NavDiag = ty.Annotated[
    jax.Array,
    el.Component(
        "nav_diag",
        el.ComponentType(el.PrimitiveType.F64, (5,)),
        metadata={
            "priority": 78,
            "element_names": "ready,last_nis,rejected_streak,relative_sigma_horizontal_m,step_compute_us",
            "external_control": "true",
        },
    ),
]
GateDet = ty.Annotated[
    jax.Array,
    el.Component(
        "gate_det",
        el.ComponentType(el.PrimitiveType.F64, (4,)),
        metadata={
            "priority": 77,
            "element_names": "azimuth_rad,elevation_rad,range_m,confidence",
            "external_control": "true",
            "unset_sentinel": "-1",
        },
    ),
]
GateRelEst = ty.Annotated[
    jax.Array,
    el.Component(
        "gate_rel_est",
        el.ComponentType(el.PrimitiveType.F64, (6,)),
        metadata={
            "priority": 76,
            "element_names": "px,py,pz,vx,vy,vz",
            "external_control": "true",
        },
    ),
]


@dataclass
class NavTelemetry(el.Archetype):
    """Navigator outputs attached to the ``drone`` entity."""

    nav_est: NavEst = field(default_factory=lambda: jnp.zeros(10))
    nav_gate: NavGate = field(default_factory=lambda: jnp.zeros(6))
    nav_diag: NavDiag = field(default_factory=lambda: jnp.zeros(5))
    gate_det: GateDet = field(default_factory=lambda: jnp.array([0.0, 0.0, -1.0, 0.0]))
    gate_rel_est: GateRelEst = field(default_factory=lambda: jnp.zeros(6))
