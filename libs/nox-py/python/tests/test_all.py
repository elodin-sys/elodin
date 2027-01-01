import os
import subprocess
import sys
import textwrap
import types
import typing as ty
from dataclasses import dataclass

import elodin as el
import jax
import jax.numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from jax import random

X = ty.Annotated[jax.Array, el.Component("x", el.ComponentType.F64)]
Y = ty.Annotated[jax.Array, el.Component("y", el.ComponentType.F64)]
Effect = ty.Annotated[jax.Array, el.Component("e", el.ComponentType.F64)]

E = ty.Annotated[el.Edge, el.Component("test_edge")]


def test_basic_system():
    @el.system
    def foo(x: el.Query[X]) -> el.Query[X]:
        return x.map(X, lambda x: x * 2)

    @el.system
    def bar(q: el.Query[X, Y]) -> el.Query[X]:
        return q.map(X, lambda x, y: x * y)

    @el.map
    def baz(x: X, z: Effect) -> X:
        return x + z

    @dataclass
    class Test(el.Archetype):
        x: X
        y: Y

    @dataclass
    class EffectArchetype(el.Archetype):
        e: Effect

    sys = foo.pipe(bar).pipe(baz)
    w = el.World()
    w.spawn(Test(np.array([1.0]), np.array([500.0])), "e1")
    w.spawn(
        [
            Test(np.array([15.0]), np.array([500.0])),
            EffectArchetype(np.array([15.0])),
        ],
        "e2",
    )
    exec = w.build(sys)
    exec.run()
    exec.run()
    df = exec.history(["e1.x", "e2.x", "e1.y", "e2.y"])
    print(df)

    expected_df = pl.DataFrame(
        {
            "e1.x": [1.0, 1000.0, 1000000.0],
            "e2.x": [15.0, 15015.0, 15015015.0],
            "e1.y": [500.0, 500.0, 500.0],
            "e2.y": [500.0, 500.0, 500.0],
        }
    )
    assert_frame_equal(df.drop("time"), expected_df)


def test_six_dof():
    w = el.World()
    w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=np.array([0.0, 0.0, 0.0])),
            world_vel=el.SpatialMotion(linear=np.array([1.0, 0.0, 0.0])),
            inertia=el.SpatialInertia(1.0),
        ),
        "e1",
    )
    sys = el.six_dof(1.0 / 60.0)
    exec = w.build(sys)
    exec.run()
    df = exec.history("e1.world_pos")
    x = df["e1.world_pos"][-1]
    assert np.allclose(x.to_numpy()[:4], np.array([0.0, 0.0, 0.0, 1.0]))
    assert np.allclose(x.to_numpy()[4:], np.array([0.01666667, 0.0, 0.0]))


def test_spatial_integration():
    @el.map
    def integrate_velocity(world_pos: el.WorldPos, world_vel: el.WorldVel) -> el.WorldPos:
        linear = world_pos.linear() + world_vel.linear()
        angular = world_pos.angular().integrate_body(world_vel.angular())
        return el.SpatialTransform(linear=linear, angular=angular)

    sys = integrate_velocity
    w = el.World()
    w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(
                linear=np.array([0.0, 0.0, 0.0]),
            ),
            world_vel=el.SpatialMotion(
                linear=np.array([1.0, 0.0, 0.0]),
                angular=np.array([np.pi / 2, 0.0, 0.0]),
            ),
            inertia=el.SpatialInertia(1.0),
        ),
        "e1",
    )
    exec = w.build(sys)
    exec.run()
    exec.run()
    df = exec.history("e1.world_pos")
    pos = df["e1.world_pos"][-1]
    assert (pos[4:] == [2.0, 0.0, 0.0]).all()
    assert np.allclose(pos.to_numpy()[:4], np.array([0.97151626, 0.0, 0.0, 0.23697292]))


def test_graph():
    @dataclass
    class Test(el.Archetype):
        x: X

    @dataclass
    class EdgeArchetype(el.Archetype):
        edge: E

    @el.system
    def fold_test(graph: el.GraphQuery[E], x: el.Query[X]) -> el.Query[X]:
        return graph.edge_fold(x, x, X, np.array(5.0), lambda x, a, b: x + a + b)

    w = el.World()
    a = w.spawn(Test(np.array([1.0])), "e1")
    b = w.spawn(Test(np.array([2.0])), "e2")
    c = w.spawn(Test(np.array([2.0])), "e3")
    print(a, b, c)
    w.spawn(EdgeArchetype(el.Edge(a, b)))
    w.spawn(EdgeArchetype(el.Edge(a, c)))
    w.spawn(EdgeArchetype(el.Edge(b, c)))
    exec = w.build(fold_test)
    exec.run()
    df = exec.history(["e1.x", "e2.x", "e3.x"])
    expected_df = pl.DataFrame({"e1.x": [1.0, 11.0], "e2.x": [2.0, 9.0], "e3.x": [2.0, 2.0]})
    assert_frame_equal(df.drop("time"), expected_df)


def test_seed():
    @el.system
    def foo(x: el.Query[X]) -> el.Query[X]:
        return x.map(X, lambda x: x * 2)

    @el.system
    def bar(q: el.Query[X, Y]) -> el.Query[X]:
        return q.map(X, lambda x, y: x * y)

    @el.system
    def seed_mul(s: el.Query[el.Seed], q: el.Query[X]) -> el.Query[X]:
        return q.map(X, lambda x: x * s[0])

    @el.system
    def seed_sample(s: el.Query[el.Seed], q: el.Query[X, Y]) -> el.Query[Y]:
        def sample_inner(x, y):
            key = random.key(s[0])
            key = random.fold_in(key, x)
            scaler = random.uniform(key, minval=1.0, maxval=2.0)
            return y * scaler

        return q.map(Y, sample_inner)

    @dataclass
    class Globals(el.Archetype):
        seed: el.Seed

    @dataclass
    class Test(el.Archetype):
        x: X
        y: Y

    sys = foo.pipe(bar).pipe(seed_mul).pipe(seed_sample)
    w = el.World()
    w.spawn(Globals(seed=np.array(2)))
    w.spawn(Test(np.array(1.0), np.array(500.0)), "e1")
    w.spawn(Test(np.array(15.0), np.array(500.0)), "e2")
    exec = w.build(sys)
    exec.run()
    df = exec.history(["e1.x", "e2.x", "e1.y", "e2.y"])
    e1x = df["e1.x"][-1]
    e2x = df["e2.x"][-1]
    e1y = df["e1.y"][-1]
    e2y = df["e2.y"][-1]
    assert np.isclose(e1x, 2000.0)
    assert np.isclose(e2x, 30000.0)
    assert e1y >= 500.0 and e1y <= 1000.0
    assert e2y >= 500.0 and e2y <= 1000.0


def test_archetype_name():
    @dataclass
    class TestArchetype(el.Archetype):
        x: X

    assert TestArchetype.archetype_name() == "test_archetype"
    assert el.Body.archetype_name() == "body"


def test_spatial_vector_algebra():
    @el.map
    def double_vec(v: el.WorldVel) -> el.WorldVel:
        return v + v

    w = el.World()
    w.spawn(el.Body(world_vel=el.SpatialMotion(linear=np.array([1.0, 0.0, 0.0]))), "e1")
    exec = w.build(double_vec)
    exec.run()
    df = exec.history("e1.world_vel")
    expected_df = pl.DataFrame(
        {
            "e1.world_vel": [
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            ]
        },
        schema={
            "e1.world_vel": pl.Array(pl.Float64, 6),
        },
    )
    assert_frame_equal(df.drop("time"), expected_df)


def test_six_dof_ang_vel_int():
    w = el.World()
    w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=np.array([0.0, 0.0, 0.0])),
            world_vel=el.SpatialMotion(angular=np.array([0.0, 0.0, 1.0])),
            inertia=el.SpatialInertia(1.0),
        ),
        "e1",
    )
    sys = el.six_dof(1.0 / 120.0)
    exec = w.build(sys)
    exec.run(120)
    df = exec.history("e1.world_pos")
    x = df["e1.world_pos"][-1]
    # value from Julia and Simulink
    assert np.isclose(
        x.to_numpy(),
        np.array([0.0, 0.0, 0.479425538604203, 0.8775825618903728, 0.0, 0.0, 0.0]),
        rtol=1e-5,
    ).all()

    w = el.World()
    w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=np.array([0.0, 0.0, 0.0])),
            world_vel=el.SpatialMotion(angular=np.array([0.0, 1.0, 0.0])),
            inertia=el.SpatialInertia(1.0),
        ),
        "e1",
    )
    sys = el.six_dof(1.0 / 120.0)
    exec = w.build(sys)
    exec.run(120)
    df = exec.history("e1.world_pos")
    x = df["e1.world_pos"][-1]
    # value from Julia and Simulink
    assert np.isclose(
        x.to_numpy(),
        np.array([0.0, 0.479425538604203, 0.0, 0.8775825618903728, 0.0, 0.0, 0.0]),
        rtol=1e-5,
    ).all()

    w = el.World()
    w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=np.array([0.0, 0.0, 0.0])),
            world_vel=el.SpatialMotion(angular=np.array([1.0, 1.0, 0.0])),
            inertia=el.SpatialInertia(1.0),
        ),
        "e1",
    )
    sys = el.six_dof(1.0 / 120.0)
    exec = w.build(sys)
    exec.run(120)
    df = exec.history("e1.world_pos")
    x = df["e1.world_pos"][-1]
    print(x.to_numpy())
    # value from Julia and Simulink
    assert np.isclose(
        x.to_numpy(),
        np.array([0.45936268493243, 0.45936268493243, 0.0, 0.76024459707606, 0.0, 0.0, 0.0]),
        rtol=1e-5,
    ).all()


# def test_six_dof_torque():
#     @el.map
#     def constant_torque(_: el.Force) -> el.Force:
#         return el.SpatialForce(torque=np.array([1.0, 0.0, 0.0]))

#     w = el.World()
#     w.spawn(
#         el.Body(
#             world_pos=el.WorldPos(linear=np.array([0.0, 0.0, 0.0])),
#             world_vel=el.WorldVel(angular=np.array([0.0, 0.0, 0.0])),
#             inertia=el.SpatialInertia(1.0),
#         )
#     )
#     w.spawn(
#         el.Body(
#             world_pos=el.WorldPos(linear=np.array([0.0, 0.0, 0.0])),
#             world_vel=el.WorldVel(angular=np.array([0.0, 0.0, 0.0])),
#             inertia=el.SpatialInertia(1.0, np.array([0.5, 0.75, 0.25])),
#         )
#     )
#     sys = el.six_dof(1.0 / 120.0, constant_torque)
#     exec = w.build(sys)
#     for _ in range(120):
#         exec.run()
#     x = exec.column_array(el.Component.id(el.WorldPos))
#     assert np.isclose(
#         x.to_numpy()[0],
#         np.array([0.24740395925454, 0.0, 0.0, 0.96891242171064, 0.0, 0.0, 0.0]),
#         rtol=1e-5,
#     ).all()  # values taken from simulink
#     x = exec.column_array(el.Component.id(el.WorldVel))
#     assert np.isclose(
#         x.to_numpy()[0], np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), rtol=1e-5
#     ).all()  # values taken from simulink

#     x = exec.column_array(el.Component.id(el.WorldPos))
#     print(x.to_numpy()[1])
#     assert np.isclose(
#         x.to_numpy()[1],
#         np.array([0.47942553860408, 0.0, 0.0, 0.87758256189044, 0.0, 0.0, 0.0]),
#         rtol=1e-4,
#     ).all()  # values taken from simulink
#     x = exec.column_array(el.Component.id(el.WorldVel))
#     assert np.isclose(
#         x.to_numpy()[1], np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0]), rtol=1e-5
#     ).all()  # values taken from simulink


def test_six_dof_force():
    w = el.World()
    w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=np.array([0.0, 0.0, 0.0])),
            world_vel=el.SpatialMotion(angular=np.array([0.0, 0.0, 0.0])),
            inertia=el.SpatialInertia(1.0),
        ),
        "e1",
    )

    @el.map
    def constant_force(_: el.Force) -> el.Force:
        print("constant force")
        return el.SpatialForce(linear=np.array([1.0, 0.0, 0.0]))

    sys = el.six_dof(1.0 / 120.0, constant_force)
    exec = w.build(sys)
    exec.run(120)
    df = exec.history(["e1.world_pos", "e1.world_vel", "e1.world_accel"])
    assert np.isclose(
        df["e1.world_pos"][-1].to_numpy(), np.array([0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0]), rtol=1e-5
    ).all()  # values taken from simulink


def test_skew():
    arr = np.array([1.0, 2.0, 3.0])
    assert np.isclose(
        el.skew(arr),
        np.array(
            [
                [0.0, -3.0, 2.0],
                [3.0, 0.0, -1.0],
                [-2.0, 1.0, 0.0],
            ]
        ),
    ).all()


def test_external_control_waiting():
    """Test that Exec.run waits for external control components to be updated."""
    import typing as ty

    # Define external control component
    ExternalControl = ty.Annotated[
        jax.Array,
        el.Component(
            "external_control", el.ComponentType.F64, metadata={"external_control": "true"}
        ),
    ]

    # Define a simple system that uses the external control
    @el.map
    def use_external_control(x: X, ext: ExternalControl) -> X:
        return x + ext

    @dataclass
    class TestWithExternal(el.Archetype):
        x: X
        external_control: ExternalControl

    # Create world and spawn entity
    w = el.World()
    w.spawn(TestWithExternal(np.array(1.0), np.array(0.0)), "e1")

    # Build and run the system
    exec = w.build(use_external_control)

    # Run a few ticks - should work normally
    exec.run(3)

    # Check that the system ran
    df = exec.history("e1.x")
    assert len(df) == 1
    assert np.isclose(df["e1.x"][-1], 1.0)  # Should be 1.0 + 0.0

    print("External control waiting test passed!")


def test_transient_component_not_recorded(tmp_path):
    S = ty.Annotated[
        jax.Array,
        el.Component("s", el.ComponentType.F64, metadata={"transient": "true"}),
    ]

    @el.map
    def step(x: X, s: S) -> tuple[X, S]:
        return x + s, s + 1

    @dataclass
    class State(el.Archetype):
        x: X
        s: S

    world = el.World()
    world.spawn(State(np.array(0.0), np.array(0.0)), "e1")
    exec = world.build(step)
    exec.run(4)

    history = exec.history("e1.x")
    assert np.isclose(history["e1.x"][-1], 6.0)

    exec.save_archive(str(tmp_path), "csv")
    assert (tmp_path / "e1.x.csv").is_file()
    assert not (tmp_path / "e1.s.csv").exists()


def test_last_receipt_covers_the_latest_run():
    @el.map
    def double(x: X) -> X:
        return x * 2

    w = el.World()
    w.spawn(el.C(X, np.array(1.0)), "e1")
    exec = w.build(double)
    assert exec.last_receipt() is None
    exec.run(5)
    receipt = exec.last_receipt()
    assert receipt["schema"] == "elodin.run_receipt.v1"
    assert receipt["percentile_source"] == "exact"
    assert receipt["cycles"] == 5
    assert receipt["world_run"]["count"] == 5
    assert receipt["world_run"]["p50_ns"] <= receipt["world_run"]["max_ns"]
    assert receipt["backend"]["invocations"] == 5
    assert receipt["sync"]["rows_committed"] >= 5
    assert receipt["timing"] == "summary" and "systems" in receipt["unavailable"]


def test_systems_timing_reports_compiled_function_times():
    X = ty.Annotated[jax.Array, el.Component("timed", el.ComponentType.F64)]

    @el.map
    def double(x: X) -> X:
        return x * 2.0

    w = el.World()
    w.spawn(el.C(X, np.array(1.0)), "e1")
    exec = w.build(double, timing=el.Timing.systems())
    exec.run(5)
    receipt = exec.last_receipt()
    assert receipt["timing"] == "systems" and "systems" not in receipt["unavailable"]
    main = next(f for f in receipt["systems"]["functions"] if f["name"] == "main")
    assert main["calls"] == 5 and receipt["systems"]["probe_pair_ns"] > 0


@pytest.mark.parametrize(
    "conflicting_key", ["external_control", "wait_for_write", "record_every_tick"]
)
def test_transient_rejects_incompatible_metadata(conflicting_key):
    Invalid = ty.Annotated[
        jax.Array,
        el.Component(
            "invalid",
            el.ComponentType.F64,
            metadata={"transient": "true", conflicting_key: "true"},
        ),
    ]

    @dataclass
    class InvalidState(el.Archetype):
        invalid: Invalid

    world = el.World()
    with pytest.raises(
        ValueError,
        match=f"component 'invalid' cannot be both transient and {conflicting_key}",
    ):
        world.spawn(InvalidState(np.array(0.0)), "e1")


def test_systems_carry_their_names_into_compiled_code(tmp_path):
    script = tmp_path / "named.py"
    script.write_text(
        textwrap.dedent(
            """\
            import typing as ty
            import elodin as el
            import jax
            import numpy as np

            X = ty.Annotated[jax.Array, el.Component("nx", el.ComponentType.F64)]

            @el.map
            def drift(x: X) -> X:
                return x * 1.5

            @el.map(name="custom")
            def wobble(x: X) -> X:
                return x - 0.1

            world = el.World()
            world.spawn(el.C(X, np.array(1.0)), "e1")
            world.build(drift.pipe(wobble)).run(1)
            """
        )
    )
    env = {**os.environ, "ELODIN_CRANELIFT_DEBUG_DIR": str(tmp_path / "debug")}
    subprocess.run([sys.executable, str(script)], env=env, check=True, capture_output=True)
    mlir = (tmp_path / "debug" / "stablehlo.mlir").read_text()
    assert "@__main__.drift" in mlir and "@custom" in mlir


def test_sim_launched_under_a_stale_plan_rewrites_it_and_exits(tmp_path):
    script = tmp_path / "sidecar.py"
    script.write_text(
        textwrap.dedent(
            """\
            import elodin as el

            world = el.World()
            world.spawn(el.Body(), name="body")
            world.recipe(el.s10.PyRecipe.process(name="sidecar", cmd="true"))
            world.run(el.six_dof())
            """
        )
    )
    plan = tmp_path / "plan.toml"
    env = {**os.environ, "ELODIN_PLAN": str(plan)}
    launch = [sys.executable, str(script), "run", "127.0.0.1:0", "--no-s10"]
    assert subprocess.run(launch, env=env, capture_output=True).returncode == 75
    assert "sidecar" in plan.read_text()


def test_lowering_is_reused_until_a_source_or_a_read_file_changes(monkeypatch, tmp_path):
    from elodin import stablehlo

    source = tmp_path / "probe.py"
    source.write_text("SCALE = 2.0\n")
    data = tmp_path / "table.txt"
    data.write_text("1.0\n")
    el._world_outputs.discard(os.path.abspath(str(data)))
    # Append and failed exclusive create preserve prior content, so a later read tracks the file.
    with data.open("a"):
        pass
    with pytest.raises(FileExistsError):
        data.open("x")
    data.read_text()
    generated = tmp_path / "generated.toml"
    generated.write_text("v = 1\n")
    generated.read_text()
    monkeypatch.setitem(sys.modules, "probe", types.SimpleNamespace(__file__=str(source)))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("ELODIN_LOWER_CACHE_IGNORE_ENV", "IGNORED_OUT_PATH")
    monkeypatch.setenv("IGNORED_OUT_PATH", "/tmp/run1")
    args = (lambda x: x * 2.0, [np.zeros(3)])
    monkeypatch.setattr(stablehlo, "_first_lowered", args[0])
    lowerings = []
    lower = stablehlo.lower_to_stablehlo
    monkeypatch.setattr(
        stablehlo, "lower_to_stablehlo", lambda *args: lowerings.append(args) or lower(*args)
    )

    first = stablehlo.lower_system_to_stablehlo(*args)
    assert stablehlo.lower_system_to_stablehlo(*args) == first
    assert len(lowerings) == 1

    # Self-written files and ignored output env vars do not invalidate the cache.
    generated.write_text("v = 200\n")
    monkeypatch.setenv("IGNORED_OUT_PATH", "/tmp/run2")
    monkeypatch.setenv("ELODIN_TERRAIN_WORKERS", "8")
    assert stablehlo.lower_system_to_stablehlo(*args) == first
    assert len(lowerings) == 1

    source.write_text("SCALE = 3.0\n")
    stablehlo.lower_system_to_stablehlo(*args)
    assert len(lowerings) == 2

    data.write_text("10.0\n")
    stablehlo.lower_system_to_stablehlo(*args)
    assert len(lowerings) == 3

    other = lambda x: x * 3.0  # noqa: E731
    assert stablehlo.lower_system_to_stablehlo(other, args[1]) != first
    assert len(lowerings) == 4


def test_lowering_cache_skips_monte_carlo_and_miss_reads_only_key(monkeypatch, tmp_path):
    import hashlib
    from pathlib import Path
    from elodin import stablehlo

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    func = lambda x: x * 2.0  # noqa: E731
    monkeypatch.setattr(stablehlo, "_first_lowered", func)
    args = (func, [np.zeros(3)])

    # Inside Monte Carlo the lowering cache stays off by default.
    monkeypatch.setenv("ELODIN_MONTE_CARLO_CONTEXT", str(tmp_path / "mc.json"))
    assert "func.func public @main" in stablehlo.lower_system_to_stablehlo(*args)
    entry = hashlib.sha256(os.path.abspath(sys.argv[0]).encode()).hexdigest()[:16]
    slot = Path(el._get_cache_dir(), "stablehlo", entry)
    assert not slot.exists()

    # On a key mismatch, only line 1 is read (non-UTF-8 body bytes would raise if read).
    monkeypatch.delenv("ELODIN_MONTE_CARLO_CONTEXT")
    slot.parent.mkdir(parents=True, exist_ok=True)
    slot.write_bytes(b"stale-key\n\xff\xfe\xfd")
    fresh = stablehlo.lower_system_to_stablehlo(*args)
    assert "func.func public @main" in fresh
    assert stablehlo.lower_system_to_stablehlo(*args) == fresh


def test_lowering_succeeds_when_the_cache_cannot_be_written(monkeypatch, tmp_path):
    from elodin import stablehlo

    blocked = tmp_path / "not-a-directory"
    blocked.write_text("")
    monkeypatch.setenv("XDG_CACHE_HOME", str(blocked))
    func = lambda x: x * 2.0  # noqa: E731
    monkeypatch.setattr(stablehlo, "_first_lowered", func)
    assert "func.func public @main" in stablehlo.lower_system_to_stablehlo(func, [np.zeros(3)])


def test_lowering_cache_externalizes_large_constants_and_preserves_debug_dumps(
    monkeypatch, tmp_path
):
    import hashlib
    from pathlib import Path
    import numpy as onp
    from elodin import stablehlo

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    const_dir = tmp_path / "const-cache"
    monkeypatch.setenv("ELODIN_CACHE_DIR", str(const_dir))
    monkeypatch.delenv("ELODIN_CRANELIFT_DEBUG_DIR", raising=False)
    monkeypatch.delenv("ELODIN_MONTE_CARLO_CONTEXT", raising=False)

    table = onp.linspace(1.0, 2.0, 150_000, dtype=onp.float64)

    def lookup(idx):
        return np.asarray(table)[idx]

    sample_idx = np.array(12345, dtype=np.int32)
    monkeypatch.setattr(stablehlo, "_first_lowered", lookup)
    lowerings = []
    real_lower = stablehlo.lower_to_stablehlo
    monkeypatch.setattr(
        stablehlo, "lower_to_stablehlo", lambda *a: lowerings.append(a) or real_lower(*a)
    )

    first = stablehlo.lower_system_to_stablehlo(lookup, [sample_idx])
    assert len(lowerings) == 1
    assert 'dense<"elodin-const:' in first
    entry = hashlib.sha256(os.path.abspath(sys.argv[0]).encode()).hexdigest()[:16]
    slot = Path(el._get_cache_dir(), "stablehlo", entry)
    assert slot.stat().st_size < 64 * 1024
    bins = list(const_dir.glob("*.bin"))
    assert len(bins) == 1
    assert bins[0].stat().st_size == table.nbytes

    # Second launch hits cache without lowering.
    second = stablehlo.lower_system_to_stablehlo(lookup, [sample_idx])
    assert second == first
    assert len(lowerings) == 1

    # ELODIN_LOWER_CACHE=verify succeeds against externalized cached MLIR.
    monkeypatch.setenv("ELODIN_LOWER_CACHE", "verify")
    verified = stablehlo.lower_system_to_stablehlo(lookup, [sample_idx])
    assert verified == first
    assert len(lowerings) == 2
    monkeypatch.delenv("ELODIN_LOWER_CACHE")

    # Deleting the const-cache .bin triggers a clean miss and rebuilds it.
    bins[0].unlink()
    rebuilt = stablehlo.lower_system_to_stablehlo(lookup, [sample_idx])
    assert rebuilt == first
    assert len(lowerings) == 3
    assert len(list(const_dir.glob("*.bin"))) == 1

    # ELODIN_CRANELIFT_DEBUG_DIR bypasses externalization and writes standalone inline hex MLIR.
    debug_dir = tmp_path / "debug"
    monkeypatch.setenv("ELODIN_CRANELIFT_DEBUG_DIR", str(debug_dir))
    raw = stablehlo.lower_system_to_stablehlo(lookup, [sample_idx])
    assert len(lowerings) == 4
    assert 'dense<"elodin-const:' not in raw
    assert 'dense<"0x' in raw
    dumped = (debug_dir / "stablehlo.mlir").read_text()
    assert 'dense<"elodin-const:' not in dumped
    assert 'dense<"0x' in dumped
    assert (debug_dir / "compile_context.json").is_file()

    # An unwritable const-cache returns raw MLIR without writing an un-externalized slot.
    monkeypatch.delenv("ELODIN_CRANELIFT_DEBUG_DIR")
    slot.unlink()
    blocked_const = tmp_path / "blocked-const-cache"
    blocked_const.write_text("")
    monkeypatch.setenv("ELODIN_CACHE_DIR", str(blocked_const))
    fallback = stablehlo.lower_system_to_stablehlo(lookup, [sample_idx])
    assert 'dense<"0x' in fallback
    assert not slot.exists()


def test_typed_recording_rejects_conflicting_metadata():
    with pytest.raises(ValueError, match="record_every_tick"):
        el.Component(
            "typed",
            el.ComponentType.F64,
            metadata={"record_every_tick": "true"},
            recording=el.Recording.on_change(),
        )
    with pytest.raises(ValueError, match="at least 1"):
        el.Recording.every(0)
    el.Component(
        "typed",
        el.ComponentType.F64,
        metadata={"record_every_tick": "true"},
        recording=el.Recording.every_commit(),
    )


def test_rejected_transient_metadata_does_not_mutate_world():
    Invalid = ty.Annotated[
        jax.Array,
        el.Component(
            "invalid",
            el.ComponentType.F64,
            metadata={"transient": "true", "external_control": "true"},
        ),
    ]

    @dataclass
    class InvalidState(el.Archetype):
        x: X
        invalid: Invalid

    @dataclass
    class ValidState(el.Archetype):
        x: X

    @el.map
    def increment(x: X) -> X:
        return x + 1

    world = el.World()
    with pytest.raises(ValueError):
        world.spawn(InvalidState(np.array(1.0), np.array(0.0)), "invalid")

    world.spawn(ValidState(np.array(2.0)), "e1")
    exec = world.build(increment)
    exec.run()

    history = exec.history("e1.x")
    expected = pl.DataFrame({"e1.x": [2.0, 3.0]})
    assert_frame_equal(history.drop("time"), expected)


def test_map_seq_single_entity():
    """Test map_seq with a single entity (batch_size == 1)."""

    @el.system
    def double_x_seq(q: el.Query[X]) -> el.Query[X]:
        return q.map_seq(X, lambda x: x * 2)

    @dataclass
    class Test(el.Archetype):
        x: X

    w = el.World()
    w.spawn(Test(np.array(5.0)), "e1")
    exec = w.build(double_x_seq)
    exec.run()
    exec.run()
    df = exec.history("e1.x")

    expected_df = pl.DataFrame({"e1.x": [5.0, 10.0, 20.0]})
    assert_frame_equal(df.drop("time"), expected_df)


def test_map_seq_multiple_entities():
    """Test map_seq with multiple entities (batch_size > 1)."""

    @el.system
    def double_x_seq(q: el.Query[X]) -> el.Query[X]:
        return q.map_seq(X, lambda x: x * 2)

    @dataclass
    class Test(el.Archetype):
        x: X

    w = el.World()
    w.spawn(Test(np.array(1.0)), "e1")
    w.spawn(Test(np.array(2.0)), "e2")
    w.spawn(Test(np.array(3.0)), "e3")
    exec = w.build(double_x_seq)
    exec.run()
    exec.run()
    df = exec.history(["e1.x", "e2.x", "e3.x"])

    expected_df = pl.DataFrame(
        {
            "e1.x": [1.0, 2.0, 4.0],
            "e2.x": [2.0, 4.0, 8.0],
            "e3.x": [3.0, 6.0, 12.0],
        }
    )
    assert_frame_equal(df.drop("time"), expected_df)


def test_map_seq_multiple_outputs():
    """Test map_seq with multiple output components."""

    @el.system
    def swap_xy_seq(q: el.Query[X, Y]) -> el.Query[X, Y]:
        return q.map_seq((X, Y), lambda x, y: (y, x))

    @dataclass
    class Test(el.Archetype):
        x: X
        y: Y

    w = el.World()
    w.spawn(Test(np.array(1.0), np.array(10.0)), "e1")
    w.spawn(Test(np.array(2.0), np.array(20.0)), "e2")
    exec = w.build(swap_xy_seq)
    exec.run()
    df = exec.history(["e1.x", "e1.y", "e2.x", "e2.y"])

    expected_df = pl.DataFrame(
        {
            "e1.x": [1.0, 10.0],
            "e1.y": [10.0, 1.0],
            "e2.x": [2.0, 20.0],
            "e2.y": [20.0, 2.0],
        }
    )
    assert_frame_equal(df.drop("time"), expected_df)


def test_map_vs_map_seq_results_match_batch_size_1():
    """Test that map and map_seq produce the same results with batch_size == 1."""

    @el.system
    def compute_with_map(q: el.Query[X, Y]) -> el.Query[X]:
        return q.map(X, lambda x, y: x * y + 1.0)

    @el.system
    def compute_with_map_seq(q: el.Query[X, Y]) -> el.Query[X]:
        return q.map_seq(X, lambda x, y: x * y + 1.0)

    @dataclass
    class Test(el.Archetype):
        x: X
        y: Y

    # Test with map - single entity
    w1 = el.World()
    w1.spawn(Test(np.array(2.0), np.array(3.0)), "e1")
    exec1 = w1.build(compute_with_map)
    exec1.run()
    exec1.run()
    df1 = exec1.history(["e1.x"])

    # Test with map_seq - single entity
    w2 = el.World()
    w2.spawn(Test(np.array(2.0), np.array(3.0)), "e1")
    exec2 = w2.build(compute_with_map_seq)
    exec2.run()
    exec2.run()
    df2 = exec2.history(["e1.x"])

    # Results should match: 2*3+1=7, then 7*3+1=22
    assert_frame_equal(df1.drop("time"), df2.drop("time"))
    expected_df = pl.DataFrame({"e1.x": [2.0, 7.0, 22.0]})
    assert_frame_equal(df1.drop("time"), expected_df)


def test_map_vs_map_seq_results_match_batch_size_2():
    """Test that map and map_seq produce the same results with batch_size == 2."""

    @el.system
    def compute_with_map(q: el.Query[X, Y]) -> el.Query[X]:
        return q.map(X, lambda x, y: x * y + 1.0)

    @el.system
    def compute_with_map_seq(q: el.Query[X, Y]) -> el.Query[X]:
        return q.map_seq(X, lambda x, y: x * y + 1.0)

    @dataclass
    class Test(el.Archetype):
        x: X
        y: Y

    # Test with map - two entities
    w1 = el.World()
    w1.spawn(Test(np.array(2.0), np.array(3.0)), "e1")
    w1.spawn(Test(np.array(4.0), np.array(5.0)), "e2")
    exec1 = w1.build(compute_with_map)
    exec1.run()
    df1 = exec1.history(["e1.x", "e2.x"])

    # Test with map_seq - two entities
    w2 = el.World()
    w2.spawn(Test(np.array(2.0), np.array(3.0)), "e1")
    w2.spawn(Test(np.array(4.0), np.array(5.0)), "e2")
    exec2 = w2.build(compute_with_map_seq)
    exec2.run()
    df2 = exec2.history(["e1.x", "e2.x"])

    # Results should match: e1: 2*3+1=7, e2: 4*5+1=21
    assert_frame_equal(df1.drop("time"), df2.drop("time"))
    expected_df = pl.DataFrame({"e1.x": [2.0, 7.0], "e2.x": [4.0, 21.0]})
    assert_frame_equal(df1.drop("time"), expected_df)


def test_map_vs_map_seq_results_match_batch_size_0():
    """Test that map and map_seq handle batch_size == 0 (no matching entities).

    Currently, elodin's Rust backend panics when building a system that queries
    for a component that no entity has. This test documents that behavior.
    """
    # Define a component that no entity will have
    Z = ty.Annotated[jax.Array, el.Component("z_unused", el.ComponentType.F64)]

    @el.system
    def compute_with_map(q: el.Query[Z]) -> el.Query[Z]:
        return q.map(Z, lambda z: z * 2.0)

    @el.system
    def compute_with_map_seq(q: el.Query[Z]) -> el.Query[Z]:
        return q.map_seq(Z, lambda z: z * 2.0)

    @dataclass
    class Test(el.Archetype):
        x: X  # Only has X, not Z

    # Test with map - no entities have Z component
    # Elodin's Rust backend currently panics when no entities have the queried component
    w1 = el.World()
    w1.spawn(Test(np.array(1.0)), "e1")
    map_raised = False
    try:
        _ = w1.build(compute_with_map)
    except BaseException as e:
        # pyo3_runtime.PanicException is a BaseException subclass
        if "PanicException" in type(e).__name__:
            map_raised = True
        else:
            raise
    assert map_raised, "Expected PanicException when no entities have the queried component"

    # Test with map_seq - same behavior expected
    w2 = el.World()
    w2.spawn(Test(np.array(1.0)), "e1")
    map_seq_raised = False
    try:
        _ = w2.build(compute_with_map_seq)
    except BaseException as e:
        if "PanicException" in type(e).__name__:
            map_seq_raised = True
        else:
            raise
    assert map_seq_raised, "Expected PanicException when no entities have the queried component"


def test_map_vs_map_seq_with_multiple_outputs():
    """Test that map and map_seq match with multiple output components."""

    @el.system
    def compute_with_map(q: el.Query[X, Y]) -> el.Query[X, Y]:
        return q.map((X, Y), lambda x, y: (x + y, x * y))

    @el.system
    def compute_with_map_seq(q: el.Query[X, Y]) -> el.Query[X, Y]:
        return q.map_seq((X, Y), lambda x, y: (x + y, x * y))

    @dataclass
    class Test(el.Archetype):
        x: X
        y: Y

    # Test with map - three entities
    w1 = el.World()
    w1.spawn(Test(np.array(1.0), np.array(2.0)), "e1")
    w1.spawn(Test(np.array(3.0), np.array(4.0)), "e2")
    w1.spawn(Test(np.array(5.0), np.array(6.0)), "e3")
    exec1 = w1.build(compute_with_map)
    exec1.run()
    df1 = exec1.history(["e1.x", "e1.y", "e2.x", "e2.y", "e3.x", "e3.y"])

    # Test with map_seq - three entities
    w2 = el.World()
    w2.spawn(Test(np.array(1.0), np.array(2.0)), "e1")
    w2.spawn(Test(np.array(3.0), np.array(4.0)), "e2")
    w2.spawn(Test(np.array(5.0), np.array(6.0)), "e3")
    exec2 = w2.build(compute_with_map_seq)
    exec2.run()
    df2 = exec2.history(["e1.x", "e1.y", "e2.x", "e2.y", "e3.x", "e3.y"])

    # Results should match
    assert_frame_equal(df1.drop("time"), df2.drop("time"))
    # e1: x=1+2=3, y=1*2=2
    # e2: x=3+4=7, y=3*4=12
    # e3: x=5+6=11, y=5*6=30
    expected_df = pl.DataFrame(
        {
            "e1.x": [1.0, 3.0],
            "e1.y": [2.0, 2.0],
            "e2.x": [3.0, 7.0],
            "e2.y": [4.0, 12.0],
            "e3.x": [5.0, 11.0],
            "e3.y": [6.0, 30.0],
        }
    )
    assert_frame_equal(df1.drop("time"), expected_df)


def test_map_seq_preserves_cond_semantics():
    """Test that map_seq preserves jax.lax.cond semantics.

    With map (vmap), jax.lax.cond becomes jax.lax.select which evaluates
    both branches. With map_seq, only one branch should execute.

    We verify this by checking that the computation produces correct results
    when using jax.lax.cond inside the mapped function.
    """
    import jax.lax as lax

    # Counter component to track which branch was "logically" taken
    BranchTaken = ty.Annotated[jax.Array, el.Component("branch_taken", el.ComponentType.F64)]

    @el.system
    def cond_with_map_seq(q: el.Query[X]) -> el.Query[X, BranchTaken]:
        def conditional_compute(x):
            # If x > 5, multiply by 2, else multiply by 10
            def true_branch(_):
                return x * 2.0

            def false_branch(_):
                return x * 10.0

            result = lax.cond(x > 5.0, true_branch, false_branch, operand=None)
            branch_taken = lax.cond(x > 5.0, lambda _: 1.0, lambda _: 0.0, operand=None)
            return result, branch_taken

        return q.map_seq((X, BranchTaken), conditional_compute)

    @dataclass
    class Test(el.Archetype):
        x: X
        branch_taken: BranchTaken

    w = el.World()
    w.spawn(Test(np.array(3.0), np.array(0.0)), "e1")  # x <= 5, should take false branch
    w.spawn(Test(np.array(10.0), np.array(0.0)), "e2")  # x > 5, should take true branch
    exec = w.build(cond_with_map_seq)
    exec.run()
    df = exec.history(["e1.x", "e2.x", "e1.branch_taken", "e2.branch_taken"])

    # e1: 3.0 <= 5, so false branch: 3.0 * 10 = 30.0
    # e2: 10.0 > 5, so true branch: 10.0 * 2 = 20.0
    assert np.isclose(df["e1.x"][-1], 30.0)
    assert np.isclose(df["e2.x"][-1], 20.0)
    assert np.isclose(df["e1.branch_taken"][-1], 0.0)  # false branch
    assert np.isclose(df["e2.branch_taken"][-1], 1.0)  # true branch


def test_map_with_cond_also_works():
    """Test that map with jax.lax.cond also produces correct results.

    Even though vmap converts cond to select (evaluating both branches),
    the final result should still be correct.
    """
    import jax.lax as lax

    BranchTaken = ty.Annotated[jax.Array, el.Component("branch_taken", el.ComponentType.F64)]

    @el.system
    def cond_with_map(q: el.Query[X]) -> el.Query[X, BranchTaken]:
        def conditional_compute(x):
            def true_branch(_):
                return x * 2.0

            def false_branch(_):
                return x * 10.0

            result = lax.cond(x > 5.0, true_branch, false_branch, operand=None)
            branch_taken = lax.cond(x > 5.0, lambda _: 1.0, lambda _: 0.0, operand=None)
            return result, branch_taken

        return q.map((X, BranchTaken), conditional_compute)

    @dataclass
    class Test(el.Archetype):
        x: X
        branch_taken: BranchTaken

    w = el.World()
    w.spawn(Test(np.array(3.0), np.array(0.0)), "e1")
    w.spawn(Test(np.array(10.0), np.array(0.0)), "e2")
    exec = w.build(cond_with_map)
    exec.run()
    df = exec.history(["e1.x", "e2.x", "e1.branch_taken", "e2.branch_taken"])

    # Results should be the same as map_seq
    assert np.isclose(df["e1.x"][-1], 30.0)
    assert np.isclose(df["e2.x"][-1], 20.0)
    assert np.isclose(df["e1.branch_taken"][-1], 0.0)
    assert np.isclose(df["e2.branch_taken"][-1], 1.0)


def test_map_seq_decorator():
    """Test the @el.map_seq decorator syntax."""

    @el.map_seq
    def double_x(x: X) -> X:
        return x * 2

    @dataclass
    class Test(el.Archetype):
        x: X

    w = el.World()
    w.spawn(Test(np.array(5.0)), "e1")
    w.spawn(Test(np.array(7.0)), "e2")
    exec = w.build(double_x)
    exec.run()
    exec.run()
    df = exec.history(["e1.x", "e2.x"])

    expected_df = pl.DataFrame(
        {
            "e1.x": [5.0, 10.0, 20.0],
            "e2.x": [7.0, 14.0, 28.0],
        }
    )
    assert_frame_equal(df.drop("time"), expected_df)


def test_map_seq_decorator_with_cond():
    """Test @el.map_seq decorator with jax.lax.cond."""
    import jax.lax as lax

    @el.map_seq
    def conditional_double(x: X) -> X:
        # If x > 5, multiply by 2, else multiply by 10
        def true_branch(_):
            return x * 2.0

        def false_branch(_):
            return x * 10.0

        return lax.cond(x > 5.0, true_branch, false_branch, operand=None)

    @dataclass
    class Test(el.Archetype):
        x: X

    w = el.World()
    w.spawn(Test(np.array(3.0)), "e1")  # x <= 5, false branch: 3 * 10 = 30
    w.spawn(Test(np.array(10.0)), "e2")  # x > 5, true branch: 10 * 2 = 20
    w.spawn(Test(np.array(1.0)), "e3")  # x <= 5, false branch: 1 * 10 = 10
    exec = w.build(conditional_double)
    exec.run()
    df = exec.history(["e1.x", "e2.x", "e3.x"])

    assert np.isclose(df["e1.x"][-1], 30.0)
    assert np.isclose(df["e2.x"][-1], 20.0)
    assert np.isclose(df["e3.x"][-1], 10.0)


def test_map_seq_decorator_multiple_inputs_outputs():
    """Test @el.map_seq decorator with multiple inputs and outputs."""

    @el.map_seq
    def compute_xy(x: X, y: Y) -> tuple[X, Y]:
        return x + y, x * y

    @dataclass
    class Test(el.Archetype):
        x: X
        y: Y

    w = el.World()
    w.spawn(Test(np.array(2.0), np.array(3.0)), "e1")
    w.spawn(Test(np.array(4.0), np.array(5.0)), "e2")
    exec = w.build(compute_xy)
    exec.run()
    df = exec.history(["e1.x", "e1.y", "e2.x", "e2.y"])

    # e1: x=2+3=5, y=2*3=6
    # e2: x=4+5=9, y=4*5=20
    expected_df = pl.DataFrame(
        {
            "e1.x": [2.0, 5.0],
            "e1.y": [3.0, 6.0],
            "e2.x": [4.0, 9.0],
            "e2.y": [5.0, 20.0],
        }
    )
    assert_frame_equal(df.drop("time"), expected_df)


def _world_to_body(q_xyzw, v):
    """Rotate a world-frame vector into the body frame via el.Quaternion."""
    return el.Quaternion(q_xyzw).inverse() @ v


def test_spatial_inertia_off_diag_and_matrix():
    inertia_default = el.SpatialInertia(2.5, np.array([1.0, 2.0, 3.0]))
    assert np.allclose(inertia_default.mass(), 2.5)
    assert np.allclose(inertia_default.inertia_diag(), np.array([1.0, 2.0, 3.0]))
    assert np.allclose(inertia_default.inertia_off_diag(), np.zeros(3))
    assert np.allclose(inertia_default.asarray(), np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 2.5]))
    assert np.allclose(inertia_default.inertia_matrix(), np.diag(np.array([1.0, 2.0, 3.0])))

    inertia_full = el.SpatialInertia(
        4.0,
        inertia=np.array([5.0, 6.0, 7.0]),
        inertia_off_diag=np.array([-0.2, 0.3, -0.4]),
    )
    assert np.allclose(inertia_full.inertia_diag(), np.array([5.0, 6.0, 7.0]))
    assert np.allclose(inertia_full.inertia_off_diag(), np.array([-0.2, 0.3, -0.4]))
    assert np.allclose(
        inertia_full.asarray(),
        np.array([5.0, 6.0, 7.0, -0.2, 0.3, -0.4, 4.0]),
    )
    expected_mat = np.array(
        [
            [5.0, -0.2, 0.3],
            [-0.2, 6.0, -0.4],
            [0.3, -0.4, 7.0],
        ]
    )
    assert np.allclose(inertia_full.inertia_matrix(), expected_mat)


def test_six_dof_euler_axisymmetric_precession_and_conservation():
    """Torque-free axisymmetric top precesses at Omega_p = ((It - Ix) / It) * p0."""
    ix = 0.05
    it = 5.0
    p0 = 20.0
    q0 = 1.0
    r0 = 0.0
    dt = 0.001
    steps = 1000

    w = el.World()
    w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=np.zeros(3)),
            world_vel=el.SpatialMotion(angular=np.array([p0, q0, r0])),
            inertia=el.SpatialInertia(10.0, inertia=np.array([ix, it, it])),
        ),
        "top",
    )
    exec = w.build(el.six_dof(dt), simulation_rate=1.0 / dt)
    exec.run(steps)

    df = exec.history(["top.world_pos", "top.world_vel"])
    pos_hist = df["top.world_pos"].to_numpy()
    vel_hist = df["top.world_vel"].to_numpy()

    i_body = np.diag(np.array([ix, it, it]))
    omega_p = ((it - ix) / it) * p0

    l0_world = i_body @ np.array([p0, q0, r0])
    ke0 = 0.5 * float(np.array([p0, q0, r0]) @ l0_world)

    for step_idx in (250, 500, 1000):
        t = step_idx * dt
        q_xyzw = pos_hist[step_idx, :4]
        omega_world = vel_hist[step_idx, :3]
        omega_body = _world_to_body(q_xyzw, omega_world)

        expected_omega_body = np.array(
            [
                p0,
                q0 * float(np.cos(omega_p * t)),
                -q0 * float(np.sin(omega_p * t)),
            ]
        )
        assert np.allclose(omega_body, expected_omega_body, atol=2e-3, rtol=2e-3)

        l_world = el.Quaternion(q_xyzw) @ (i_body @ omega_body)
        ke = 0.5 * float(omega_body @ (i_body @ omega_body))
        assert np.isclose(np.linalg.norm(l_world), np.linalg.norm(l0_world), rtol=1e-5)
        assert np.allclose(l_world, l0_world, atol=6e-3, rtol=3e-3)
        assert np.isclose(ke, ke0, rtol=1e-5)


def test_six_dof_intermediate_axis_instability_and_rotated_inertia_invariance():
    """Dzhanibekov flip matches between diagonal principal axes and dense rotated inertia."""
    i_diag = np.array([1.0, 2.0, 3.0])
    i_prin = np.diag(i_diag)

    # Rotate body 2's coordinate frame relative to body 1 by R0:
    # body 1 has q1(0) = I and diagonal inertia I_prin;
    # body 2 has q2(0) = q_0^{-1} and dense inertia I_rot = R0 @ I_prin @ R0.T.
    # Both represent the exact same physical rigid body in the world frame.
    axis = np.array([1.0, 2.0, -1.0])
    axis = axis / np.linalg.norm(axis)
    angle = 0.6
    q_r0 = el.Quaternion.from_axis_angle(axis, angle)
    # Rotation matrix R0 with columns q_r0 @ e_i, built from quaternion-vector products.
    r0 = np.column_stack([q_r0 @ e for e in np.eye(3)])
    i_rot = r0 @ i_prin @ r0.T
    i_rot_diag = np.array([i_rot[0, 0], i_rot[1, 1], i_rot[2, 2]])
    i_rot_off_diag = np.array([i_rot[0, 1], i_rot[0, 2], i_rot[1, 2]])

    # Spin near intermediate axis (axis 2) with small perturbation to trigger flip
    omega_world_0 = np.array([0.05, 5.0, 0.05])
    dt = 0.002
    steps = 1800  # 3.6 seconds -> covers a full 180-deg flip of the intermediate axis

    w = el.World()
    w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(angular=el.Quaternion.identity(), linear=np.zeros(3)),
            world_vel=el.SpatialMotion(angular=omega_world_0),
            inertia=el.SpatialInertia(1.0, inertia=i_diag),
        ),
        "principal",
    )
    w.spawn(
        el.Body(
            world_pos=el.SpatialTransform(angular=q_r0.inverse(), linear=np.zeros(3)),
            world_vel=el.SpatialMotion(angular=omega_world_0),
            inertia=el.SpatialInertia(
                1.0,
                inertia=i_rot_diag,
                inertia_off_diag=i_rot_off_diag,
            ),
        ),
        "rotated",
    )

    exec = w.build(el.six_dof(dt), simulation_rate=1.0 / dt)
    exec.run(steps)

    df = exec.history(
        [
            "principal.world_pos",
            "principal.world_vel",
            "rotated.world_pos",
            "rotated.world_vel",
        ]
    )
    vel_prin = df["principal.world_vel"].to_numpy()[:, :3]
    vel_rot = df["rotated.world_vel"].to_numpy()[:, :3]
    pos_prin = df["principal.world_pos"].to_numpy()[:, :4]

    # World angular velocity trajectories must be identical for the two frames
    assert np.allclose(vel_prin, vel_rot, atol=1e-6, rtol=1e-6)

    # Confirm the intermediate-axis (body Y) actually flips sign in the principal body frame
    omega_y_start = float(_world_to_body(pos_prin[0], vel_prin[0])[1])
    omega_y_end = float(_world_to_body(pos_prin[-1], vel_prin[-1])[1])
    assert omega_y_start > 4.0
    assert omega_y_end < -4.0


def test_spatial_inertia_coerces_real_number_inputs_to_float64():
    import numpy

    expected = np.array([2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 2.0])
    masses = (
        2,
        2.0,
        numpy.int64(2),
        numpy.float32(2.0),
        np.array(2, dtype=np.int32),
        np.array(2.0, dtype=np.float32),
    )
    inertias = (
        [2, 3, 4],
        (2.0, 3.0, 4.0),
        numpy.array([2, 3, 4]),
        np.array([2, 3, 4], dtype=np.int64),
        np.array([2.0, 3.0, 4.0], dtype=np.float32),
    )
    for mass in masses:
        for inertia in inertias:
            si = el.SpatialInertia(mass, inertia=inertia, inertia_off_diag=[0, 0, 0])
            assert si.asarray().dtype == np.float64
            assert np.allclose(si.asarray(), expected)

    # Default diagonal from an int mass
    assert np.allclose(el.SpatialInertia(3).inertia_diag(), np.array([3.0, 3.0, 3.0]))
    assert el.SpatialInertia(3).asarray().dtype == np.float64

    # from_array accepts sequences and non-float64 real dtypes
    for arr in ([2, 3, 4, 0, 0, 0, 2], np.array(expected, dtype=np.float32)):
        si = el.SpatialInertia.from_array(arr)
        assert si.asarray().dtype == np.float64
        assert np.allclose(si.asarray(), expected)

    # Coerced inputs flow through the ECS and six_dof
    w = el.World()
    w.spawn(
        el.Body(
            world_vel=el.SpatialMotion(angular=np.array([0.1, 2.0, 0.1])),
            inertia=el.SpatialInertia(2, inertia=[2, 3, 4]),
        ),
        "b",
    )
    exec = w.build(el.six_dof(0.01))
    exec.run(5)
    df = exec.history(["b.inertia", "b.world_vel"])
    assert np.allclose(df["b.inertia"][-1].to_numpy(), expected)
    assert np.all(np.isfinite(df["b.world_vel"].to_numpy()))


def test_spatial_inertia_rejects_bad_types_and_shapes():
    # Bools, strings, None, and complex values are not real numbers
    for bad_mass in (True, False, np.array(True), "1.0", None, 1j):
        with pytest.raises(TypeError, match="mass must be a real number"):
            el.SpatialInertia(bad_mass)

    # Non-0D shapes for mass
    for bad_mass in ([1.0], (1.0,), np.ones(1), np.ones(3), np.ones((1, 1))):
        with pytest.raises(ValueError, match="mass must have shape \\[\\]"):
            el.SpatialInertia(bad_mass)

    # Non-real or ragged inputs for inertia and inertia_off_diag
    for bad_seq in ("123", [True, False, True], [[1.0, 2.0], [3.0]], 1j * np.ones(3)):
        with pytest.raises(TypeError, match="inertia must be a real number"):
            el.SpatialInertia(1.0, inertia=bad_seq)
        with pytest.raises(TypeError, match="inertia_off_diag must be a real number"):
            el.SpatialInertia(1.0, inertia_off_diag=bad_seq)

    # Wrong shapes (0-D, wrong-length 1-D, 2-D matrix) for inertia and inertia_off_diag
    for bad_arr in (
        1.0,
        np.array(1.0),
        np.ones(2),
        [1.0, 2.0, 3.0, 4.0],
        np.eye(3),
        np.ones((3, 1)),
    ):
        with pytest.raises(ValueError, match="inertia must have shape \\[3\\]"):
            el.SpatialInertia(1.0, inertia=bad_arr)
        with pytest.raises(ValueError, match="inertia_off_diag must have shape \\[3\\]"):
            el.SpatialInertia(1.0, inertia_off_diag=bad_arr)

    # from_array type and shape checks
    with pytest.raises(TypeError, match="from_array must be a real number"):
        el.SpatialInertia.from_array(np.ones(7, dtype=np.bool_))
    for bad_shape in ((), (3,), (6,), (8,), (7, 1)):
        with pytest.raises(ValueError, match="from_array must have shape \\[7\\]"):
            el.SpatialInertia.from_array(np.ones(bad_shape))

    # Traced values inside a system must already be float64
    @el.map
    def float32_update(inertia: el.Inertia) -> el.Inertia:
        return el.SpatialInertia(inertia.mass().astype(np.float32))

    w = el.World()
    w.spawn(el.Body(), "e1")
    with pytest.raises(Exception, match="dtype float64 inside a system"):
        w.build(float32_update)


def test_spatial_inertia_rejects_unphysical_mass_and_inertia():
    # Non-positive or non-finite mass
    for bad_mass in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="mass must be finite and > 0"):
            el.SpatialInertia(bad_mass)
        with pytest.raises(ValueError, match="mass must be finite and > 0"):
            el.SpatialInertia(np.array(bad_mass, dtype=np.float64))
        with pytest.raises(ValueError, match="mass must be finite and > 0"):
            el.SpatialInertia.from_array(
                np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, bad_mass], dtype=np.float64)
            )

    # Non-finite inertia entries
    for non_finite in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite"):
            el.SpatialInertia(1.0, inertia=np.array([1.0, non_finite, 1.0]))
        with pytest.raises(ValueError, match="finite"):
            el.SpatialInertia(1.0, inertia_off_diag=np.array([non_finite, 0.0, 0.0]))

    # Non-positive-definite inertia tensors:
    # 1. Zero or negative diagonal moment
    with pytest.raises(ValueError, match="positive-definite"):
        el.SpatialInertia(1.0, inertia=np.array([0.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="positive-definite"):
        el.SpatialInertia(1.0, inertia=np.array([1.0, -0.5, 1.0]))

    # 2. Semidefinite (singular) tensor via off-diagonal (Ixx*Iyy - Ixy^2 == 0)
    with pytest.raises(ValueError, match="positive-definite"):
        el.SpatialInertia(
            1.0,
            inertia=np.array([2.0, 2.0, 2.0]),
            inertia_off_diag=np.array([2.0, 0.0, 0.0]),
        )

    # 3. Indefinite tensor with positive diagonal and positive 2x2 minors but det(I) < 0
    with pytest.raises(ValueError, match="positive-definite"):
        el.SpatialInertia(
            1.0,
            inertia=np.array([1.0, 1.0, 1.0]),
            inertia_off_diag=np.array([0.8, 0.8, -0.8]),
        )

    # Triangle inequality violations:
    # 1. Diagonal principal moments violate l1 + l2 >= l3
    for bad_diag in (
        np.array([1.0, 1.0, 2.5]),
        np.array([3.5, 1.0, 2.0]),
        np.array([1.5, 4.0, 2.0]),
    ):
        with pytest.raises(ValueError, match="triangle inequality"):
            el.SpatialInertia(1.0, inertia=bad_diag)

    # 2. Positive-definite tensor whose diagonal satisfies 2 + 2 >= 3, but off-diagonal
    # coupling shifts eigenvalues to [0.4, 3.0, 3.6] which violates 0.4 + 3.0 >= 3.6
    with pytest.raises(ValueError, match="triangle inequality"):
        el.SpatialInertia(
            1.0,
            inertia=np.array([2.0, 2.0, 3.0]),
            inertia_off_diag=np.array([1.6, 0.0, 0.0]),
        )
    with pytest.raises(ValueError, match="triangle inequality"):
        el.SpatialInertia.from_array(np.array([2.0, 2.0, 3.0, 1.6, 0.0, 0.0, 1.0]))


def test_spatial_inertia_tracer_validation_in_map():
    @el.map
    def valid_update(x: X, inertia: el.Inertia) -> el.Inertia:
        mass = inertia.mass() + x
        diag = inertia.inertia_diag() + np.array([0.1, 0.1, 0.1])
        return el.SpatialInertia(mass, inertia=diag)

    w = el.World()
    w.spawn([el.Body(inertia=el.SpatialInertia(2.0)), el.C(X, np.array(0.5))], "e1")
    exec = w.build(valid_update)
    exec.run()
    df = exec.history("e1.inertia")
    assert np.allclose(
        df["e1.inertia"][-1].to_numpy(), np.array([2.1, 2.1, 2.1, 0.0, 0.0, 0.0, 2.5])
    )

    # Passing a (3, 3) matrix tracer inside @el.map is rejected at build/trace time
    @el.map
    def bad_matrix_update(inertia: el.Inertia) -> el.Inertia:
        return el.SpatialInertia(inertia.mass(), inertia=inertia.inertia_matrix())

    w_bad = el.World()
    w_bad.spawn(el.Body(inertia=el.SpatialInertia(2.0)), "e1")
    with pytest.raises(ValueError, match="inertia must have shape \\[3\\]"):
        w_bad.build(bad_matrix_update)


def test_spatial_inertia_traced_mass_with_concrete_jax_inertia_in_map():
    # A concrete jnp array closed over by a system mixes with a traced mass (e.g. a fuel-burn update)
    diag = np.array([2.0, 3.0, 4.0])
    off_diag = np.array([0.1, -0.2, 0.3])

    @el.map
    def fuel_update(x: X, _inertia: el.Inertia) -> el.Inertia:
        return el.SpatialInertia(2.0 + x, inertia=diag, inertia_off_diag=off_diag)

    w = el.World()
    w.spawn([el.Body(), el.C(X, np.array(0.5))], "e1")
    exec = w.build(fuel_update)
    exec.run()
    df = exec.history("e1.inertia")
    assert np.allclose(
        df["e1.inertia"][-1].to_numpy(), np.array([2.0, 3.0, 4.0, 0.1, -0.2, 0.3, 2.5])
    )


def test_six_dof_rejects_invalid_time_step_and_rk4_uses_explicit_dt():
    for bad_dt in (0.0, -0.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="six_dof time_step must be finite and > 0"):
            el.six_dof(bad_dt)

    # Verify that explicit `el.six_dof(dt)` uses `dt` in all RK4 intermediate stages
    # even when `simulation_rate` differs from `1.0 / dt`.
    dt = 0.01
    omega_0 = np.array([20.0, 1.0, 0.0])
    inertia_diag = np.array([0.05, 5.0, 5.0])

    w1 = el.World()
    w1.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=np.zeros(3)),
            world_vel=el.SpatialMotion(angular=omega_0),
            inertia=el.SpatialInertia(10.0, inertia=inertia_diag),
        ),
        "top",
    )
    exec1 = w1.build(el.six_dof(dt), simulation_rate=1.0 / dt)
    exec1.run(10)

    w2 = el.World()
    w2.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=np.zeros(3)),
            world_vel=el.SpatialMotion(angular=omega_0),
            inertia=el.SpatialInertia(10.0, inertia=inertia_diag),
        ),
        "top",
    )
    # Default simulation_rate is 120.0 Hz (1/120 != 0.01)
    exec2 = w2.build(el.six_dof(dt))
    exec2.run(10)

    vel1 = exec1.history("top.world_vel")["top.world_vel"].to_numpy()
    vel2 = exec2.history("top.world_vel")["top.world_vel"].to_numpy()
    assert np.allclose(vel1, vel2, atol=1e-12, rtol=1e-12)


def test_exec_run_in_chunks():
    """Repeated `exec.run(n)` calls continue the sim clock instead of restarting at wall time."""

    def drifting_body():
        w = el.World()
        w.spawn(el.Body(world_vel=el.SpatialMotion(linear=np.array([1.0, 0.0, 0.0]))), "e1")
        return w.build(el.six_dof(1.0 / 120.0), start_timestamp=0)

    chunked = drifting_body()
    for _ in range(4):
        chunked.run(30, show_progress=False)  # used to raise "db time travel" on the second call
    whole = drifting_body()
    whole.run(120, show_progress=False)

    a = chunked.history("e1.world_pos")
    b = whole.history("e1.world_pos")
    assert a.height == b.height == 121
    assert_frame_equal(a, b)

    # Tick n is recorded at n / 120 s, without rounding drift.
    step_ns = round(1e9 / 120.0)
    assert a["time"].dt.epoch("us").to_list() == [n * step_ns // 1000 for n in range(121)]
