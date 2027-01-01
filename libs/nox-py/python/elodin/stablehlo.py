"""Shared JAX → StableHLO lowering used by simulations and UI display kernels."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Any


def lower_to_stablehlo(func: Any, input_arrays: list[Any]) -> str:
    """Lower a JAX function against concrete or shapely inputs to StableHLO text."""
    import jax

    os.environ.setdefault("JAX_ENABLE_X64", "1")
    jax.config.update("jax_enable_x64", True)

    jit_fn = jax.jit(func, keep_unused=True)
    lowered = jit_fn.lower(*input_arrays)
    stablehlo_module = lowered.compiler_ir(dialect="stablehlo")
    stablehlo_mlir = str(stablehlo_module)
    stablehlo_mlir = re.sub(r"module @\S+", "module @module", stablehlo_mlir, count=1)

    debug_dir = os.environ.get("ELODIN_CRANELIFT_DEBUG_DIR")
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        with open(os.path.join(debug_dir, "stablehlo.mlir"), "w") as handle:
            handle.write(stablehlo_mlir)
        input_summaries = [
            {"shape": [int(dim) for dim in arr.shape], "dtype": str(arr.dtype)}
            for arr in input_arrays
        ]
        with open(os.path.join(debug_dir, "compile_context.json"), "w") as handle:
            json.dump({"inputs": input_summaries}, handle, indent=2)
        print(f"[elodin-cranelift] dumped StableHLO to {debug_dir}", file=__import__("sys").stderr)

    return stablehlo_mlir


# The first callable a process lowers owns the cache slot; a later World.run may lower others.
_first_lowered: Any = None


def lower_system_to_stablehlo(func: Any, input_arrays: list[Any]) -> str:
    """`lower_to_stablehlo` for a simulation's systems, reusing the previous launch's text.

    The text is reused while the loaded modules, the files the script opened for reading, the
    environment, the arguments and the input shapes are unchanged. Files read by native code and
    values that differ per launch without passing through those, such as unseeded randomness,
    are not tracked. Defaults off inside Monte Carlo (`ELODIN_MONTE_CARLO_CONTEXT`).
    `ELODIN_LOWER_CACHE=0` turns reuse off; `verify` lowers anyway and fails on a difference.
    `ELODIN_LOWER_CACHE_IGNORE_ENV` takes comma-separated env var names to omit from the key.
    """
    global _first_lowered
    if _first_lowered is None:
        _first_lowered = func
    default = "0" if os.environ.get("ELODIN_MONTE_CARLO_CONTEXT") else "1"
    mode = os.environ.get("ELODIN_LOWER_CACHE") or default
    if mode == "0" or func is not _first_lowered or os.environ.get("ELODIN_CRANELIFT_DEBUG_DIR"):
        return lower_to_stablehlo(func, input_arrays)

    import elodin
    import jax
    from elodin.elodin import (
        _cached_stablehlo_constants_available,
        _externalize_stablehlo_constants,
    )

    # Runtime/output and shell variables that cannot change the lowered StableHLO.
    untracked = {
        "ELODIN_LOWER_CACHE",
        "ELODIN_LOWER_CACHE_IGNORE_ENV",
        "ELODIN_DB_PATH",
        "ELODIN_SIM_SUMMARY_JSON",
        "ELODIN_SIM_WARMUP_TICKS",
        "ELODIN_PLAN",
        "ELODIN_PLAN_CACHE",
        "ELODIN_INTERACTIVE",
        "ELODIN_TERRAIN_OFFLINE",
        "ELODIN_TERRAIN_WORKERS",
        "ELODIN_PACING_LEAD_US",
        "ELODIN_PACING_TRACE",
        "ELODIN_SIM_ENTRY_UNIX_NS",
        "ELODIN_SIM_COMPILE_DONE_UNIX_NS",
        "JAX_ENABLE_X64",
        "TF_CPP_MIN_LOG_LEVEL",
        "INVOCATION_ID",
        "JOURNAL_STREAM",
        "SYSTEMD_EXEC_PID",
        "OLDPWD",
        "SHLVL",
        "_",
    }
    for name in os.environ.get("ELODIN_LOWER_CACHE_IGNORE_ENV", "").split(","):
        if stripped := name.strip():
            untracked.add(stripped)
    modules = {
        file
        for module in list(sys.modules.values())
        if isinstance(file := getattr(module, "__file__", None), str) and os.path.exists(file)
    }
    sources = sorted(
        file
        for file in modules
        if file.endswith(".py") and "/site-packages/" not in file and "/dist-packages/" not in file
    )
    # Cache entries are read during the run itself, and pseudo-files change every launch.
    skipped = tuple(
        os.path.join(directory, "")
        for directory in (
            elodin._get_cache_dir(),
            jax.config.jax_compilation_cache_dir,
            os.environ.get("ELODIN_CACHE_DIR"),
        )
        if directory
    ) + ("/proc/", "/sys/", "/dev/")
    read = {
        file
        for file in list(elodin._world_inputs)
        if not file.endswith((".py", ".pyc")) and not file.startswith(skipped)
    }
    stamps = []
    for file in sorted((modules - set(sources)) | read):
        try:
            stat = os.stat(file)
        except OSError:
            continue
        stamps.append((file, stat.st_size, stat.st_mtime_ns))
    # s10 picks a free liveness port for every launch.
    argv = list(sys.argv)
    if "--liveness-port" in argv:
        del argv[argv.index("--liveness-port") : argv.index("--liveness-port") + 2]
    digest = hashlib.sha256(b"stablehlo-cache-v2\n")
    for part in (
        argv,
        sorted(item for item in os.environ.items() if item[0] not in untracked),
        [(array.shape, str(array.dtype)) for array in input_arrays],
        sources,
        stamps,
    ):
        digest.update(repr(part).encode())
    for source in sources:
        with open(source, "rb") as handle:
            digest.update(handle.read())
    key = digest.hexdigest()

    entry = hashlib.sha256(os.path.abspath(sys.argv[0]).encode()).hexdigest()[:16]
    slot = Path(elodin._get_cache_dir(), "stablehlo", entry)
    cached_key, cached = "", ""
    try:
        # Read only the key line on a miss so multi-GB MLIR files stay off disk and RAM.
        with slot.open("rb") as raw:
            cached_key = raw.readline().rstrip(b"\r\n").decode("ascii", "replace")
            if cached_key == key:
                with io.TextIOWrapper(raw, encoding="utf-8") as text:
                    cached = text.read()
                if not _cached_stablehlo_constants_available(cached):
                    cached_key, cached = "", ""
    except (OSError, UnicodeDecodeError):
        cached_key, cached = "", ""
    if cached_key == key and mode != "verify":
        print("[elodin-cranelift] reusing the previous launch's StableHLO", file=sys.stderr)
        return cached

    stablehlo_mlir = lower_to_stablehlo(func, input_arrays)
    try:
        externalized = _externalize_stablehlo_constants(stablehlo_mlir)
    except Exception:
        if mode == "verify":
            raise
        return stablehlo_mlir
    del stablehlo_mlir
    if cached_key == key and cached != externalized:
        raise RuntimeError(
            "ELODIN_LOWER_CACHE=verify: a fresh lowering differs from the cached one"
        )
    scratch = slot.with_suffix(f".{os.getpid()}")
    try:
        slot.parent.mkdir(parents=True, exist_ok=True)
        with scratch.open("w", encoding="utf-8") as handle:
            handle.write(key)
            handle.write("\n")
            handle.write(externalized)
        os.replace(scratch, slot)
    except OSError:
        with contextlib.suppress(OSError):
            scratch.unlink()
    return externalized


def compile_object(
    stablehlo_mlir: str, prefix: str, workers: int = 1, cpu: str = "native"
) -> bytes:
    """Compile StableHLO text ahead of time into a relocatable object file for this machine.

    The object defines `{prefix}_step`, which steps `main` like the Cranelift backend, and the
    import table a loader binds; `libs/elodin-model` is that loader. With `workers` above 1, it
    runs independent calls as groups on the loader's worker pool, as `World.run(workers=...)`
    does. `cpu="native"` enables this CPU's features; `"generic"` selects the target
    architecture baseline.
    """
    from elodin.elodin import _compile_stablehlo_object

    return _compile_stablehlo_object(stablehlo_mlir, prefix, workers, cpu)


def object_target(cpu: str = "native") -> dict[str, Any]:
    """Target triple and ISA feature values of an ahead-of-time object."""
    from elodin.elodin import _stablehlo_object_target

    return json.loads(_stablehlo_object_target(cpu))


def run_xla_reference(func: Any, real_input_arrays: list[Any], debug_dir: str) -> None:
    """Run the function with XLA and save reference outputs."""
    import sys

    import jax
    import numpy as np

    try:
        os.makedirs(debug_dir, exist_ok=True)
        jit_fn = jax.jit(func, keep_unused=True)
        results = jit_fn(*real_input_arrays)
        if not isinstance(results, (list, tuple)):
            results = (results,)
        for index, result in enumerate(results):
            arr = np.asarray(result)
            path = os.path.join(debug_dir, f"xla_output_{index}.bin")
            arr.tofile(path)
        print(
            f"[elodin-cranelift] checkpoint: saved {len(results)} XLA reference outputs to {debug_dir}",
            file=sys.stderr,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[elodin-cranelift] checkpoint: XLA reference failed: {exc}", file=sys.stderr)


def eval_output_specs(func: Any, input_specs: list[Any]) -> list[dict[str, Any]]:
    """Return output tensor specs from `jax.eval_shape`."""
    import jax

    shaped = jax.eval_shape(func, *input_specs)
    if isinstance(shaped, dict):
        raise TypeError("display kernels must return tensors, not mappings")
    outputs = shaped if isinstance(shaped, tuple) else (shaped,)
    specs: list[dict[str, Any]] = []
    for output in outputs:
        if not hasattr(output, "shape") or not hasattr(output, "dtype"):
            raise TypeError("display kernels must return tensors")
        shape = [int(dim) for dim in output.shape]
        dtype = str(output.dtype)
        specs.append({"shape": shape, "dtype": _canon_dtype(dtype)})
    return specs


def _canon_dtype(dtype: str) -> str:
    text = str(dtype).rsplit(".", maxsplit=1)[-1].lower()
    aliases = {
        "float64": "f64",
        "float32": "f32",
        "float16": "f16",
        "int64": "i64",
        "int32": "i32",
        "int16": "i16",
        "int8": "i8",
        "uint64": "u64",
        "uint32": "u32",
        "uint16": "u16",
        "uint8": "u8",
        "bool": "bool",
        "bool_": "bool",
    }
    return aliases.get(text, text)
