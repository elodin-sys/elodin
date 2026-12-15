# ruff: noqa: F403
# ruff: noqa: F405
import logging
import os
import code
import datetime
import hashlib
import inspect
import json
import shutil
import re
import readline
import rlcompleter
import sys
import sysconfig
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Callable,
    Generic,
    Optional,
    Protocol,
    Tuple,
    Type,
    TypeVar,
    Union,
)

# XLA:CPU AOT cache loads emit spurious feature-mismatch errors on Sapphire Rapids.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import jax  # noqa: E402
import numpy  # noqa: E402
from jax.tree_util import tree_flatten, tree_unflatten  # noqa: E402
from typing_extensions import TypeVarTuple, Unpack  # noqa: E402

import elodin.jaxsim  # noqa: E402

from .elodin import *  # noqa: E402
from . import determinism as determinism  # noqa: E402
from . import monte_carlo as monte_carlo  # noqa: E402
from . import ui as ui  # noqa: E402
from .terrain import (  # noqa: E402
    Terrain as Terrain,
    TerrainRegion as TerrainRegion,
    TerrainHeightmap as TerrainHeightmap,
    TerrainSample as TerrainSample,
    terrain_heightmap as terrain_heightmap,
)

__doc__ = elodin.__doc__

jax.config.update("jax_enable_x64", True)
# World construction is eager jax.numpy; keep its XLA kernels across processes.
if jax.config.jax_compilation_cache_dir is None:
    _kernels = os.path.join(_get_cache_dir(), "jax-kernels")
    try:
        os.makedirs(_kernels, exist_ok=True)
    except OSError:
        pass
    # JAX warns once per kernel when it cannot write, so leave an unwritable cache off.
    if os.access(_kernels, os.W_OK):
        jax.config.update("jax_compilation_cache_dir", _kernels)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
# Only lower to StableHLO; silence JAX's CUDA-fallback warning.
logging.getLogger("jax._src.xla_bridge").setLevel(logging.ERROR)

# Files the script opens for reading, which elodin.stablehlo adds to its reuse key.
# Files created or truncated by this process before any read are outputs, not inputs.
_world_inputs: set[str] = set()
_world_outputs: set[str] = set()


def _record_world_input(event: str, args: tuple) -> None:
    if event != "open":
        return
    # An audit hook that raises would fail the open itself.
    try:
        path, mode, flags = args
        if isinstance(path, int):
            return
        resolved = os.path.abspath(os.fsdecode(path))
        if isinstance(mode, str):
            replacing = "w" in mode or (
                ("x" in mode or "a" in mode) and not os.path.exists(resolved)
            )
            reading = "r" in mode
        else:
            acc = flags & os.O_ACCMODE
            replacing = bool(flags & os.O_TRUNC) or (
                bool(flags & (os.O_CREAT | os.O_EXCL)) and not os.path.exists(resolved)
            )
            reading = acc != os.O_WRONLY
        if replacing:
            if resolved not in _world_inputs:
                _world_outputs.add(resolved)
        elif reading and resolved not in _world_outputs:
            _world_inputs.add(resolved)
    except Exception:
        pass


if os.environ.get("ELODIN_LOWER_CACHE") != "0":
    sys.addaudithook(_record_world_input)

Self = TypeVar("Self")

SIMULATION_SOURCE_DIR = "simulation_source"


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _is_excluded_python_source(path: Path) -> bool:
    parts = set(path.parts)
    if "__pycache__" in parts:
        return True
    if any(part in parts for part in (".venv", "venv", "site-packages", "dist-packages")):
        return True
    stdlib = sysconfig.get_paths().get("stdlib")
    if stdlib and _is_relative_to(path, Path(stdlib).resolve()):
        return True
    return False


def _project_python_sources(project_root: Path) -> list[Path]:
    sources: set[Path] = set()
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if not file:
            continue
        path = Path(file)
        if path.suffix != ".py":
            continue
        try:
            path = path.resolve()
        except OSError:
            continue
        if not path.exists() or not _is_relative_to(path, project_root):
            continue
        if _is_excluded_python_source(path):
            continue
        sources.add(path)
    return sorted(sources)


def _simulation_source_entrypoint(caller_filename: str) -> str:
    candidates = [
        getattr(sys.modules.get("__main__"), "__file__", None),
        sys.argv[0] if sys.argv else None,
        caller_filename,
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.suffix != ".py":
            continue
        try:
            path = path.resolve()
        except OSError:
            continue
        if path.exists():
            return str(path)
    return caller_filename


def _capture_simulation_source(db_path: str, entrypoint: str) -> None:
    try:
        entrypoint_path = Path(entrypoint).resolve()
    except OSError:
        return
    if not entrypoint_path.exists():
        return

    project_root = entrypoint_path.parent
    sources = _project_python_sources(project_root)
    if entrypoint_path.suffix == ".py" and not _is_excluded_python_source(entrypoint_path):
        sources = sorted(set(sources) | {entrypoint_path})

    source_root = Path(db_path) / SIMULATION_SOURCE_DIR
    files_root = source_root / "files"
    files = []
    for source in sources:
        rel = source.relative_to(project_root)
        dest = files_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        data = source.read_bytes()
        files.append(
            {
                "path": rel.as_posix(),
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
        )

    source_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": 1,
        "entrypoint": entrypoint_path.name,
        "project_root": str(project_root),
        "captured_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "files": files,
    }
    (source_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _system_name(func) -> str:
    return f"{func.__module__}.{func.__qualname__}"


def system(func=None, *, name: Optional[str] = None) -> System:
    """`name` identifies the system in compiled code and timing; it defaults to the function's
    module and qualified name."""
    if func is None:
        return lambda func: system(func, name=name)
    name = name or _system_name(func)
    sig = inspect.signature(func)
    # TODO(sphw): use varadict function
    params = sig.parameters
    input_ids = []
    edge_ids = []
    for _, p in params.items():
        input_ids.extend(p.annotation.component_ids(p.annotation))
        if getattr(p.annotation, "edge_ids", None) is not None:
            edge_ids.extend(p.annotation.edge_ids(p.annotation))
    output_ids = []
    return_annotation = sig.return_annotation
    if return_annotation is not inspect._empty:
        output_ids.extend(sig.return_annotation.component_ids(return_annotation))

    def outer(builder):
        def inner(*args):
            new_args = []
            for _, p in params.items():
                new_args.append(p.annotation.from_builder(p.annotation, builder, args))
            output = func(*new_args)
            return output.output(builder, args)

        inner.__name__ = inner.__qualname__ = name
        return inner

    return PyFnSystem(outer, input_ids, output_ids, edge_ids, name).system()


T = TypeVar("T")
S = TypeVarTuple("S")
A = TypeVarTuple("A")
B = TypeVarTuple("B")

PreCommit = Callable[[int, WorldStepContext], None] | NativeStepHook
"""A `pre_commit` hook; a list of them runs in order."""

# Entities per traced call of `Query.map` when the Cranelift backend has workers. Even, so the
# kernels pair lanes as in one whole-column call and outputs keep their bits.
MAP_CHUNK = 2


class Query(Generic[Unpack[A]]):
    bufs: list[jax.Array]
    component_data: list[Component]
    component_classes: list[type[Any]]
    inner: QueryInner

    def __init__(
        self,
        inner: QueryInner,
        component_data: list[Component],
        component_classes: list[type[Any]],
        cranelift: bool = False,
        workers: int = 1,
    ):
        self.bufs = inner.arrays()
        self.inner = inner
        self.component_data = component_data
        self.component_classes = component_classes
        self.batch1 = getattr(inner, "batch1", False)
        self.cranelift = cranelift
        self.workers = workers

    def map(
        self,
        out_tps: Union[Tuple[Annotated[Any, Component], ...], Annotated[Any, Component]],
        f: Callable[[Unpack[A]], Union[Tuple[Unpack[S]], T]],
    ) -> "Query[Unpack[S]]":
        """This maps a query to another query via a given function f.

        It will convert `jax.lax.cond` which only evaluates one consequent to
        `jax.lax.select` which always evaluates both consequents. If one of the
        consequents is seldom needed and expensive, or `f` is large, consider
        using `map_seq`. With workers on Cranelift, chunks of entities run in
        parallel.
        """
        out_tps_tuple: Tuple[Annotated[Any, Component], ...] = (
            (out_tps,) if not isinstance(out_tps, tuple) else out_tps
        )

        def per_entity(b):
            return f(*[from_array(cls, x) for (x, cls) in zip(b, self.component_classes)])  # type: ignore

        if self.batch1:
            buf = f(
                *[from_array(cls, x) for (x, cls) in zip(self.bufs, self.component_classes)]  # type: ignore
            )
        elif self.cranelift and self.workers > 1 and self.bufs and len(self.bufs[0]) > MAP_CHUNK:
            # Names the compiled chunk function after `f` in profiles.
            per_entity.__name__ = getattr(f, "__name__", "map")
            chunk = jax.jit(jax.vmap(per_entity))
            parts = [
                chunk([b[i : i + MAP_CHUNK] for b in self.bufs])
                for i in range(0, len(self.bufs[0]), MAP_CHUNK)
            ]
            buf = jax.tree_util.tree_map(lambda *xs: jax.numpy.concatenate(xs), *parts)
        else:
            buf = jax.vmap(per_entity, in_axes=0, out_axes=0)(self.bufs)
        (bufs, _) = tree_flatten(buf)
        inner = None
        component_data = []
        component_classes = []
        for out_tp, buf in zip(out_tps_tuple, bufs):
            this_inner = self.inner.map(buf, Component.of(out_tp))  # type: ignore
            if inner is None:
                inner = this_inner
            else:
                inner = inner.join_query(this_inner)
            component_data += [Component.of(out_tp)]  # type: ignore
            component_classes += [out_tp]
        if inner is None:
            raise Exception("query returned no components")
        return Query(inner, component_data, component_classes, self.cranelift, self.workers)

    def map_seq(
        self,
        out_tps: Union[Tuple[Annotated[Any, Component], ...], Annotated[Any, Component]],
        f: Callable[[Unpack[A]], Union[Tuple[Unpack[S]], T]],
    ) -> "Query[Unpack[S]]":
        """This maps a query to another query via a given function f sequentially.

        It will not convert `jax.lax.cond` which only evaluates one consequent
        to `jax.lax.select` which always evaluates both consequents. On Cranelift
        `f` compiles once and runs for each entity, which is faster than `map`
        when `f` is large, such as a filter update.
        """
        out_tps_tuple: Tuple[Annotated[Any, Component], ...] = (
            (out_tps,) if not isinstance(out_tps, tuple) else out_tps
        )

        if self.batch1:
            result = f(*[from_array(cls, b) for (b, cls) in zip(self.bufs, self.component_classes)])
            (bufs, _) = tree_flatten(result)
        else:
            batch_size = self.bufs[0].shape[0] if len(self.bufs) > 0 else 0

            def call_single(idx):
                args = [
                    from_array(cls, b[idx]) for (b, cls) in zip(self.bufs, self.component_classes)
                ]
                return f(*args)

            if batch_size == 0:
                bufs = []
            elif batch_size == 1:
                result = call_single(0)
                flat, _ = tree_flatten(result)
                bufs = [jax.numpy.expand_dims(b, axis=0) for b in flat]
            elif self.cranelift:

                def per_entity(*entity_inputs):
                    return f(
                        *[
                            from_array(cls, x)
                            for (x, cls) in zip(entity_inputs, self.component_classes)
                        ]
                    )

                # Names the one compiled per-entity function after `f` in profiles.
                per_entity.__name__ = getattr(f, "__name__", "per_entity")
                call = jax.jit(per_entity)
                rows = [
                    tree_flatten(call(*[b[i] for b in self.bufs]))[0] for i in range(batch_size)
                ]
                bufs = [jax.numpy.stack(leaves) for leaves in zip(*rows)]
            else:

                def scan_body(carry, entity_inputs):
                    args = [
                        from_array(cls, x)
                        for (x, cls) in zip(entity_inputs, self.component_classes)
                    ]
                    result = f(*args)
                    flat, _ = tree_flatten(result)
                    return carry, flat

                _, output_flat = jax.lax.scan(scan_body, None, self.bufs)
                bufs = list(output_flat)
        inner = None
        component_data = []
        component_classes = []
        for out_tp, buf in zip(out_tps_tuple, bufs):
            this_inner = self.inner.map(buf, Component.of(out_tp))  # type: ignore
            if inner is None:
                inner = this_inner
            else:
                inner = inner.join_query(this_inner)
            component_data += [Component.of(out_tp)]  # type: ignore
            component_classes += [out_tp]
        if inner is None:
            raise Exception("query returned no components")
        return Query(inner, component_data, component_classes, self.cranelift, self.workers)

    def join(self, other: "Query[Unpack[A]]") -> "Query[Any]":
        return Query(
            self.inner.join_query(other.inner),
            self.component_data + other.component_data,
            self.component_classes + other.component_classes,
            self.cranelift,
            self.workers,
        )

    @staticmethod
    def component_ids(new_tp: type[Any]) -> list[str]:
        t_args = typing.get_args(new_tp)
        ids = []
        for t_arg in t_args:
            ids.append(Component.name(t_arg))
        return ids

    @staticmethod
    def from_builder(new_tp: type[Any], builder: SystemBuilder, args: list[Any]) -> "Query[Any]":
        t_args = typing.get_args(new_tp)
        ids = []
        component_data = []
        component_classes = []
        for t_arg in t_args:
            component_data.append(Component.of(t_arg))
            component_classes.append(t_arg)
            ids.append(Component.name(t_arg))
        return Query(
            QueryInner.from_builder(builder, ids, args),
            component_data,
            component_classes,
            builder.cranelift,
            builder.workers,
        )

    def output(self, builder: SystemBuilder, args: list[Any]) -> Any:
        return self.inner.output(builder, args)

    def __getitem__(self, index: int) -> Any:
        if len(self.bufs) > 1:
            raise Exception("Cannot index into a query with multiple inputs")
        cls = self.component_classes[0]
        buf = self.bufs[0]
        if self.batch1:
            return from_array(cls, buf)
        return from_array(cls, buf[index])


def map(
    func: Optional[
        Callable[..., Union[Tuple[Annotated[Any, Component], ...], Annotated[Any, Component]]]
    ] = None,
    *,
    name: Optional[str] = None,
) -> System:
    """Runs `func` for each entity; `name` is as for `system`."""
    if func is None:
        return lambda func: map(func, name=name)
    sig = inspect.signature(func)
    tys = list(sig.parameters.values())
    query = Query[tuple(ty.annotation for ty in tys)]  # type: ignore
    return_ty = sig.return_annotation
    if isinstance(return_ty, types.GenericAlias):
        return_ty = tuple(return_ty.__args__)

    def inner(q: query) -> Query[return_ty]:  # type: ignore
        return q.map(return_ty, func)

    return system(inner, name=name or _system_name(func))


def map_seq(
    func: Optional[
        Callable[..., Union[Tuple[Annotated[Any, Component], ...], Annotated[Any, Component]]]
    ] = None,
    *,
    name: Optional[str] = None,
) -> System:
    """Like @map but uses sequential execution instead of vmap.

    This preserves jax.lax.cond semantics (only one branch executes).
    Use when one branch of a conditional is expensive and rarely needed, or
    when the function is large: on Cranelift it compiles once and runs for
    each entity.
    """
    if func is None:
        return lambda func: map_seq(func, name=name)
    sig = inspect.signature(func)
    tys = list(sig.parameters.values())
    query = Query[tuple(ty.annotation for ty in tys)]  # type: ignore
    return_ty = sig.return_annotation
    if isinstance(return_ty, types.GenericAlias):
        return_ty = tuple(return_ty.__args__)

    def inner(q: query) -> Query[return_ty]:  # type: ignore
        return q.map_seq(return_ty, func)

    return system(inner, name=name or _system_name(func))


def from_array(cls, arr):
    if hasattr(cls, "__origin__"):
        cls = cls.__origin__
    if cls is jax.Array:
        return arr
    else:
        return cls.from_array(arr)


E = TypeVar("E")


class RevEdge: ...


class TotalEdge: ...


class GraphQuery(Generic[E]):
    bufs: dict[int, Tuple[list[jax.Array], list[jax.Array]]]
    inner: GraphQueryInner

    def __init__(
        self,
        inner: GraphQueryInner,
    ):
        self.inner = inner

    @staticmethod
    def from_builder(new_tp: type[Any], builder: SystemBuilder, _: list[Any]) -> "GraphQuery[E]":
        t_args = typing.get_args(new_tp)
        edge_ty = t_args[0]
        if isinstance(edge_ty, type(TotalEdge)):
            return GraphQuery(GraphQueryInner.from_builder_total_edge(builder))
        edge_id = Component.name(edge_ty)
        reverse = False
        if len(edge_ty.__metadata__) > 1 and edge_ty.__metadata__[1] is RevEdge:
            reverse = True
        return GraphQuery(
            GraphQueryInner.from_builder(builder, edge_id, reverse),
        )

    @staticmethod
    def component_ids(_: type[Any]) -> list[str]:
        return []

    @staticmethod
    def edge_ids(new_tp: type[Any]) -> list[str]:
        t_args = typing.get_args(new_tp)
        ids = []
        for t_arg in t_args:
            if t_arg is not TotalEdge:
                ids.append(Component.name(t_arg))
        return ids

    def edge_fold(
        self,
        left_query: Query[Unpack[A]],
        right_query: Query[Unpack[B]],
        return_type: Annotated[Any, Component],
        init_value: T,
        fold_fn: Callable[..., T],
    ) -> "Query[T]":
        def _concat_outputs(
            existing: list[jax.typing.ArrayLike],
            new: list[jax.typing.ArrayLike],
        ) -> list[jax.typing.ArrayLike]:
            if not existing:
                return new
            merged: list[jax.typing.ArrayLike] = []
            for x, y in zip(existing, new):
                x_ndim = x.ndim
                y_ndim = y.ndim
                if x_ndim == 0 and y_ndim == 0:
                    merged.append(jax.numpy.stack([x, y]))
                elif x_ndim == y_ndim:
                    merged.append(jax.numpy.concatenate([x, y], axis=0))
                elif x_ndim + 1 == y_ndim:
                    merged.append(
                        jax.numpy.concatenate([jax.numpy.expand_dims(x, axis=0), y], axis=0)
                    )
                elif y_ndim + 1 == x_ndim:
                    merged.append(
                        jax.numpy.concatenate([x, jax.numpy.expand_dims(y, axis=0)], axis=0)
                    )
                else:
                    raise ValueError("graph edge_fold produced incompatible output ranks")
            return merged

        out_bufs: list[jax.typing.ArrayLike] = []
        bufs = self.inner.arrays(left_query.inner, right_query.inner)
        init_value_flat, init_value_tree = tree_flatten(init_value)
        for edge_count, (f, to) in bufs.items():
            source_singleton = left_query.batch1 or all(
                bucket.ndim == original.ndim - 1 for bucket, original in zip(f, left_query.bufs)
            )

            if source_singleton:
                left_args = [
                    from_array(data, x) for (x, data) in zip(f, left_query.component_classes)
                ]

                if edge_count == 0:
                    new_bufs = list(init_value_flat)
                elif edge_count == 1:
                    args = left_args + [
                        from_array(data, x) for (x, data) in zip(to, right_query.component_classes)
                    ]
                    folded = fold_fn(init_value, *args)
                    (new_bufs, _) = tree_flatten(folded)
                else:

                    def scan_inner(xs, to):
                        xs = tree_unflatten(init_value_tree, xs)
                        args = left_args + [
                            from_array(data, x)
                            for (x, data) in zip(to, right_query.component_classes)
                        ]
                        o = fold_fn(xs, *args)
                        o_flat, _ = tree_flatten(o)
                        return (o_flat, 0)

                    new_bufs = list(jax.lax.scan(scan_inner, init_value_flat, to)[0])
            else:

                def vmap_inner(a):
                    (f, to) = a

                    def scan_inner(xs, to):
                        xs = tree_unflatten(init_value_tree, xs)
                        args = [
                            from_array(data, x)
                            for (x, data) in zip(f, left_query.component_classes)
                        ] + [
                            from_array(data, x)
                            for (x, data) in zip(to, right_query.component_classes)
                        ]
                        o = fold_fn(xs, *args)
                        o_flat, _ = tree_flatten(o)
                        return (o_flat, 0)

                    scan_out = jax.lax.scan(scan_inner, init_value_flat, to)[0]
                    return scan_out

                buf = jax.vmap(vmap_inner)((f, to))
                (new_bufs, _) = tree_flatten(buf)

            out_bufs = _concat_outputs(out_bufs, list(new_bufs))
        component_data = Component.of(return_type)
        return Query(
            self.inner.map(
                left_query.inner,
                right_query.inner,
                out_bufs[0],
                component_data,
            ),
            [component_data],
            [return_type],
        )


snake_case_pattern = re.compile(r"(?<!^)(?=[A-Z])")


class Archetype(Protocol):
    @classmethod
    def archetype_name(cls) -> str:
        return snake_case_pattern.sub("_", cls.__name__).lower()

    def component_data(self) -> list[Component]:
        return [Component.of(v) for v in typing.get_type_hints(self, include_extras=True).values()]

    def arrays(self) -> list[numpy.ndarray]:
        return [
            numpy.asarray(tree_flatten(v)[0][0])
            for (a, v) in self.__dict__.items()
            if not a.startswith("__") and not callable(getattr(self, a))
        ]


jax.tree_util.register_pytree_node(
    SpatialTransform,
    SpatialTransform.flatten,
    SpatialTransform.unflatten,
)
jax.tree_util.register_pytree_node(SpatialMotion, SpatialMotion.flatten, SpatialMotion.unflatten)
jax.tree_util.register_pytree_node(SpatialForce, SpatialForce.flatten, SpatialForce.unflatten)
jax.tree_util.register_pytree_node(
    SpatialInertia,
    SpatialInertia.flatten,
    SpatialInertia.unflatten,
)
jax.tree_util.register_pytree_node(Quaternion, Quaternion.flatten, Quaternion.unflatten)
jax.tree_util.register_pytree_node(Edge, Edge.flatten, Edge.unflatten)

WorldPos = Annotated[
    SpatialTransform,
    Component(
        "world_pos",
        metadata={"element_names": "q0,q1,q2,q3,x,y,z", "priority": 5},
    ),
]
WorldVel = Annotated[
    SpatialMotion,
    Component(
        "world_vel",
        metadata={"element_names": "ωx,ωy,ωz,x,y,z", "priority": 5},
    ),
]
WorldAccel = Annotated[
    SpatialMotion,
    Component(
        "world_accel",
        metadata={"element_names": "αx,αy,αz,x,y,z", "priority": 5},
    ),
]
Force = Annotated[
    SpatialForce,
    Component(
        "force",
        metadata={"element_names": "τx,τy,τz,x,y,z", "priority": 5},
    ),
]
Inertia = Annotated[
    SpatialInertia,
    Component("inertia", metadata={"priority": 5}),
]
StepError = Annotated[
    jax.Array,
    Component(
        "step_error",
        ComponentType(PrimitiveType.F64, (4,)),
        metadata={"element_names": "θ,x,ω,v", "priority": 5},
    ),
]
Seed = Annotated[jax.Array, Component("seed", ComponentType.U64, metadata={"priority": 5})]
SimulationTick = Annotated[
    jax.Array, Component("tick", ComponentType.F64, metadata={"priority": 7})
]
SimulationTimeStep = Annotated[
    jax.Array,
    Component("simulation_time_step", ComponentType.F64, metadata={"priority": 8}),
]
StageTime = Annotated[
    jax.Array,
    Component("stage_time", ComponentType.F64, metadata={"priority": 8}),
]
Camera = Annotated[
    jax.Array,
    Component(
        "camera",
        ComponentType(PrimitiveType.U64, (1,)),
    ),
]


class C:
    def __init__(self, tys: Union[tuple[Type], Type], values: Union[tuple[Any], Any]):
        if isinstance(tys, tuple) and isinstance(values, tuple):
            self.data = [Component.of(ty) for ty in tys]  # type: ignore
            self.bufs = [numpy.asarray(tree_flatten(v)[0][0]) for v in values]
        else:
            self.data = [Component.of(tys)]  # type: ignore
            self.bufs = [numpy.asarray(tree_flatten(values)[0][0])]

    @classmethod
    def archetype_name(cls) -> str:
        return snake_case_pattern.sub("_", cls.__name__).lower()

    def arrays(self):
        return self.bufs

    def component_data(self):
        return self.data


@dataclass
class Body(Archetype):
    world_pos: WorldPos = SpatialTransform()
    world_vel: WorldVel = SpatialMotion()
    inertia: Inertia = SpatialInertia(mass=1.0)
    force: Force = SpatialForce()
    world_accel: WorldAccel = SpatialMotion()


class World(WorldBuilder):
    def run(
        self,
        system: System,
        simulation_rate: float = 120.0,
        generate_real_time: bool = False,
        telemetry_rate: Optional[float] = None,
        default_playback_speed: float = 1.0,
        max_ticks: Optional[int] = None,
        optimize: bool = False,
        is_canceled: Optional[callable] = None,
        pre_step: Optional[callable] = None,
        post_step: Optional[callable] = None,
        db_path: Optional[str] = None,
        interactive: bool = True,
        start_timestamp: Optional[int] = None,
        log_level: Optional[str] = None,
        backend: str = "cranelift",
        on_receipt: Optional[Callable[[dict], None]] = None,
        workers: int = 1,
        pre_commit: Optional[PreCommit | list[PreCommit]] = None,
        timing: Optional[Timing] = None,
        synchronous_commits: bool = False,
        determinism_trace: Optional[DeterminismTrace] = None,
        tick_exchange: Optional[TickExchange] = None,
    ):
        current_frame = inspect.currentframe()
        if current_frame is None:
            raise Exception("No current frame")
        frame = current_frame.f_back
        if frame is None:
            raise Exception("No previous frame")
        db_path = db_path if db_path is not None else os.environ.get("ELODIN_DB_PATH")
        simulation_source_entrypoint = _simulation_source_entrypoint(frame.f_code.co_filename)
        addr = super().run(
            system,
            simulation_rate,
            generate_real_time,
            telemetry_rate,
            default_playback_speed,
            max_ticks,
            optimize,
            is_canceled,
            pre_step,
            post_step,
            db_path,
            interactive,
            start_timestamp,
            log_level,
            backend,
            simulation_source_entrypoint,
            on_receipt,
            workers,
            pre_commit,
            timing,
            synchronous_commits,
            determinism_trace,
            tick_exchange,
        )
        locals = frame.f_locals
        if not interactive and addr is not None:
            from . import db as _db

            locals["client"] = _db.Client.connect(addr)
            readline.set_completer(rlcompleter.Completer(locals).complete)
            readline.parse_and_bind("tab: complete")
            code.InteractiveConsole(locals=locals).interact()

    def build(
        self,
        system: System,
        simulation_rate: float = 120.0,
        generate_real_time: bool = False,
        telemetry_rate: Optional[float] = None,
        default_playback_speed: float = 1.0,
        max_ticks: Optional[int] = None,
        optimize: bool = False,
        db_path: Optional[str] = None,
        backend: str = "cranelift",
        start_timestamp: Optional[int] = None,
        workers: int = 1,
        timing: Optional[Timing] = None,
    ) -> Exec:
        return super().build(
            system,
            simulation_rate,
            generate_real_time,
            telemetry_rate,
            default_playback_speed,
            max_ticks,
            optimize,
            db_path,
            backend,
            start_timestamp,
            workers,
            timing,
        )

    def to_jax(
        self,
        system: System,
        simulation_rate: float = 120.0,
        default_playback_speed: float = 1.0,
        max_ticks: Optional[int] = None,
        workers: Optional[int] = None,
    ) -> jaxsim.JaxSim:
        """With `workers`, systems trace as `World.run(workers=...)` runs them on the Cranelift
        backend, so the step reproduces its bits; `export_model` compiles for that count."""
        (
            obj,
            ins,
            outs,
            state,
            dictionary,
            entity_dict,
            component_entity_dict,
            component_metadata_dict,
        ) = super().to_jax_func(system, simulation_rate, default_playback_speed, max_ticks, workers)
        return jaxsim.JaxSim(
            obj,
            ins,
            outs,
            state,
            dictionary,
            entity_dict,
            component_entity_dict,
            workers=workers or 1,
            simulation_rate=simulation_rate,
            component_metadata=component_metadata_dict,
        )

    def export_model(
        self,
        system: System,
        path: str | os.PathLike,
        simulation_rate: float = 120.0,
        default_playback_speed: float = 1.0,
        max_ticks: Optional[int] = None,
        workers: Optional[int] = None,
        interfaces: Optional[dict[str, BatchHandle]] = None,
        cpu: str = "native",
    ) -> jaxsim.JaxSim:
        """Build and export a passive native model; the caller owns its schedule and I/O."""
        sim = self.to_jax(
            system,
            simulation_rate=simulation_rate,
            default_playback_speed=default_playback_speed,
            max_ticks=max_ticks,
            workers=workers,
        )
        sim.export_model(path, interfaces=interfaces, cpu=cpu)
        return sim
