"""Export the same aircraft, numerics and hook fields used in the editor."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rc-jet"))
import bdx_model  # noqa: E402
from class_d_fallbacks import FALLBACKS  # noqa: E402
from scenario import Numerics, load_scenario  # noqa: E402
from sim import build, flight_batch  # noqa: E402


def export(path: Path) -> None:
    model = bdx_model.load()
    scenario = load_scenario(model, FALLBACKS)
    numerics = Numerics()
    world, system, jet = build(model, FALLBACKS, scenario, numerics)
    world.export_model(
        system,
        path,
        simulation_rate=1.0 / numerics.dt,
        workers=1,
        interfaces={"flight": flight_batch(world, jet)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
