"""Run the physics-tick exchange through the same SDK entry point as Apollo."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import elodin as el
import jax
import jax.numpy as jnp
import pytest
from test_runtime_thread import _available_port


def run_probe():
    count = Annotated[jax.Array, el.Component("count", el.ComponentType.F64)]
    command = Annotated[
        jax.Array,
        el.Component("command", el.ComponentType.F64, metadata={"external_control": "true"}),
    ]

    @el.map
    def integrate(value: count, increment: command) -> count:
        return value + increment

    world = el.World()
    entity = world.spawn([el.C(count, jnp.array(0.0)), el.C(command, jnp.array(0.0))], name="probe")
    batch = world.prepare_batch(
        {
            "count": world.prepare_component("count", [entity]),
            "command": world.prepare_component("command", [entity], access="write"),
        }
    )
    result = {"exchange": [], "frames": []}

    def exchange(tick, rows):
        result["exchange"].append((tick, rows.count[0].item()))
        rows.command[0] += 1

    def frame(tick, ctx):
        values = ctx.component_batch_operation(reads=["probe.count", "probe.command"])
        result["frames"].append(
            (tick, values["probe.count"].item(), values["probe.command"].item())
        )

    world.run(
        integrate,
        simulation_rate=120,
        telemetry_rate=float(os.environ["TEST_TELEMETRY_HZ"]),
        tick_exchange=el.TickExchange(5, batch, exchange),
        post_step=frame,
        max_ticks=121,
        interactive=False,
        backend=os.environ["TEST_BACKEND"],
    )
    Path("result.json").write_text(json.dumps(result))


@pytest.mark.parametrize(
    "backend,frame_ticks", [("cranelift", 3), ("cranelift", 12), ("jax-cpu", 3)]
)
def test_tick_exchange_is_independent_of_telemetry(tmp_path, backend, frame_ticks):
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "run",
            f"127.0.0.1:{_available_port()}",
            "--no-s10",
        ],
        cwd=tmp_path,
        env={**os.environ, "TEST_TELEMETRY_HZ": str(120 / frame_ticks), "TEST_BACKEND": backend},
        check=True,
        timeout=120,
    )
    actual = json.loads((tmp_path / "result.json").read_text())
    exchanges, frames = [], []
    value = command = 0
    for tick in range(121):
        value += command
        if tick % 5 == 0:
            exchanges.append([tick, value])
            command += 1
        if (tick + 1) % frame_ticks == 0 or tick == 120:
            frames.append([tick, value, command])
    assert actual == {"exchange": exchanges, "frames": frames}


if __name__ == "__main__":
    run_probe()
