import os

from buildkite import group, pipeline, step
from steps import nix_step

AZ_CONFIG = {"cluster_name": "dev", "rg_name": "dev"}

GITHUB_ACTION_TRIGGER = os.getenv("TRIGGERED_FROM_GHA", "") == "1"
BRANCH_NAME = (
    os.environ["PR_CLOSED_BRANCH"] if GITHUB_ACTION_TRIGGER else os.environ["BUILDKITE_BRANCH"]
)

PIPELINE_ENV = {
    "BUILDKITE_PLUGIN_FS_CACHE_FOLDER": "/run/buildkite/cache",
    # Cargo fingerprint inputs; keep identical across steps so each agent's target/ stays warm.
    "RUSTC_BOOTSTRAP": "1",
    "ELODIN_SHELL_ID": "ci",
    "GIT_HASH": "ci",
    "BUILDKITE_ANALYTICS_TOKEN": "R6hH2MNhtMdbfQWhDd9cvZfo",
    # The default nice 19 starves sensor-camera rendering on a saturated host.
    "ELODIN_RENDER_SERVER_NICE": "0",
}

if os.getenv("CI_RUNNER_CACHE_MAINTENANCE") == "1":
    pipeline(
        steps=[
            step(
                label=":broom: x86 runner cache",
                command=[
                    ".buildkite/maintain-runner-cache.sh --apply",
                    ".buildkite/kill-stray-processes.sh",
                ],
                agents={"queue": "nixos-x86-aws"},
            ),
            step(
                label=":broom: ARM runner cache",
                command=[
                    ".buildkite/maintain-runner-cache.sh --apply",
                    ".buildkite/kill-stray-processes.sh",
                ],
                agents={"queue": "nixos-arm-aws"},
            ),
        ]
    )
    raise SystemExit

if os.getenv("CI_NIGHTLY_PREWARM") == "1":
    pipeline(
        steps=[
            step(
                label=":nix: x86 closures",
                key="nightly-nix-x86",
                command=[
                    ".buildkite/nix-develop-profile.sh -- true",
                    ".buildkite/nix-develop-profile.sh .#run -- true",
                    ".buildkite/nix-develop-profile.sh .#tracy -- true",
                    "nix build --no-link .#elodin-cli .#elodin-db-protos .#elodin-web",
                ],
            ),
            step(
                label=":nix: ARM Aleph closures",
                key="nightly-nix-arm",
                command=[
                    "cd aleph",
                    "nix build --no-link --accept-flake-config .#toplevel .#sdimage",
                ],
                agents={"queue": "nixos-arm-aws"},
            ),
            {
                **step(
                    label=":crab: x86 Cargo targets",
                    key="nightly-cargo-x86",
                    depends_on="nightly-nix-x86",
                    command=[
                        ".buildkite/nix-develop-profile.sh .#run -- true",
                        ".buildkite/nix-develop-profile.sh .#tracy -- true",
                        """.buildkite/nix-develop-profile.sh -- bash <<'EOF'
set -euo pipefail
cargo test --release --workspace --exclude elodin-db --exclude elodin-db-tests --no-run
cargo test --release -p elodin-db --lib --bins --no-run
cargo test --release -p elodin-db-tests --no-run
cargo build --release -p elodin
cargo build --release -p elodin-db --bin elodin-db-bench --features grpc,tracy
cargo build --release -p rc-jet-controller
EOF""",
                    ],
                ),
                "parallelism": 8,
            },
        ],
        env=PIPELINE_ENV,
        agents={"queue": "nixos-x86-aws"},
    )
    raise SystemExit

# Keep firmware, generated models and the native host local to each checkout.
RC_JET_ENV = 'export RC_JET_CACHE="$(pwd)/target/rc-jet-flight" RC_JET_RUNTIME="$(pwd)/target/rc-jet-flight/sitl"'
RC_JET_BOOTSTRAP = (
    f"{RC_JET_ENV} && .buildkite/nix-develop-profile.sh -- bash examples/rc-jet/sitl/build.sh"
)

test_steps = [
    group(
        name=":c: C",
        steps=[
            nix_step(
                emoji=":c:",
                label="db-c-example",
                command="cd libs/db; clang examples/client.c -lm",
            ),
            nix_step(
                emoji=":c:",
                label="db-cpp-batched",
                command="cd libs/db; clang++ -std=c++23 examples/client-batched.cpp",
            ),
            nix_step(
                emoji=":c:",
                label="db-cpp-grpc-batched",
                command="scripts/ci/db_grpc_cpp_smoke.sh",
            ),
            nix_step(
                emoji=":c:",
                label="db-cpp-per-component",
                command="cd libs/db; clang++ -std=c++23 examples/client-per-component.cpp",
            ),
        ],
    ),
    group(
        name=":crab: rust",
        steps=[
            nix_step(
                emoji=":crab:",
                label="clippy",
                command="cargo clippy -- -Dwarnings && cd fsw/sensor-fw && cargo clippy -- -Dwarnings",
            ),
            nix_step(
                emoji=":crab:",
                label="cargo test workspace",
                command="cargo test --release --workspace --exclude elodin-db --exclude elodin-db-tests -- -Z unstable-options --format json --report-time | buildkite-test-collector",
            ),
            nix_step(
                emoji=":crab:",
                label="cargo check wasm editor",
                command="cargo check --locked --target wasm32-unknown-unknown -p elodin-web",
            ),
            nix_step(
                emoji=":crab:",
                label="cargo test elodin-db",
                command="cargo test --release -p elodin-db --lib --bins -- --test-threads=1 -Z unstable-options --format json --report-time | buildkite-test-collector",
            ),
            nix_step(
                emoji=":crab:",
                label="cargo test elodin-db-tests",
                command="cargo test --release -p elodin-db-tests -- --test-threads=1 -Z unstable-options --format json --report-time | buildkite-test-collector",
            ),
            nix_step(
                emoji=":crab:",
                label="cargo fmt",
                command="cargo fmt --check && cargo fmt --check --manifest-path fsw/sensor-fw/Cargo.toml",
            ),
        ],
    ),
    group(
        name=":black_nib: writing",
        steps=[
            nix_step(
                label="windows-safe paths",
                command="python3 scripts/ci/test_windows_paths.py",
            ),
            nix_step(
                label="typos",
                command="typos -c typos.toml",
            ),
            nix_step(
                label="buf lint",
                command="buf lint",
            ),
            nix_step(
                label="buf breaking",
                # Scoped to the db module; skips until the baseline branch has it.
                command="git fetch --force origin main:buf-breaking-baseline && if git cat-file -e buf-breaking-baseline:libs/db/proto 2>/dev/null; then buf breaking --against '.git#branch=buf-breaking-baseline,subdir=libs/db/proto'; else echo 'no protos in baseline; skipping'; fi",
            ),
        ],
    ),
    nix_step(
        emoji=":python:",
        label="nox-py",
        key="nox-py",
        flake=".#run",
        # this step is just to verify that the package can be imported
        command="python -c 'import elodin; print(elodin.__version__)'",
    ),
    group(
        name=":python: python",
        depends_on=["nox-py"],
        steps=[
            nix_step(
                label=":python: pytest",
                flake=".#run",
                command="pytest libs/nox-py -o 'pythonpath=' -m 'not integrator and not parity'",
            ),
            nix_step(
                label=":python: integrator convergence",
                flake=".#run",
                command="pytest libs/nox-py -o 'pythonpath=' -m integrator",
            ),
            nix_step(
                label=":python: cranelift parity",
                flake=".#run",
                command="pytest libs/nox-py -o 'pythonpath=' -m parity",
            ),
            nix_step(
                label=":python: lint",
                command="ruff format --check && ruff check",
            ),
        ],
    ),
    group(
        name=":python: examples",
        depends_on=["nox-py"],
        steps=[
            nix_step(
                label=":python: regress.sh examples",
                flake=".#run",
                command="bash ./scripts/ci/regress.sh --all",
            ),
            nix_step(
                label=":python: rc-jet acceptance",
                flake=".#run",
                command="pytest examples/rc-jet/tests -o 'pythonpath='",
            ),
            nix_step(
                label=":python: rc-jet LWIR visual",
                flake=".#run",
                command='SKIP_BUILD=1 ELODIN_BIN="$(command -v elodin)" examples/rc-jet/run_visual_check.sh',
            ),
            nix_step(
                label=":python: betaflight-sitl tests",
                flake=".#run",
                command="python3 -m pytest examples/betaflight-sitl/tests -q",
            ),
            nix_step(
                label=":python: many-agents",
                flake=".#run",
                command="""
python3 examples/many-agents/controller/build.py
python3 examples/many-agents/hook/build.py
python3 -m pytest examples/many-agents/tests -q
python3 examples/many-agents/benchmark.py --sizes 2 --modes runtime,local,lockstep,lockstep-history --warmup-ticks 10 --measured-ticks 50 --repeats 1 --no-paced --witness raw --replay-witness --output /tmp/many-agents-ci
""",
            ),
            nix_step(
                label=":python: ball-cpp",
                flake=".#run",
                command="bash examples/ball-cpp/run.sh",
            ),
            nix_step(
                label=":python: many-agents-cpp",
                flake=".#run",
                command="bash examples/many-agents-cpp/run.sh",
            ),
            nix_step(
                label=":python: rc-jet native flight parity",
                flake=".#run",
                pre_command=RC_JET_BOOTSTRAP,
                command=f'{RC_JET_ENV} && ELODIN_PYTHON="$(command -v python3)" bash examples/rc-jet-unreal/build.sh verify',
                env={"RC_JET_PREBUILT": "1"},
            ),
            nix_step(
                label=":c: passive model ABI",
                flake=".#run",
                command="bash scripts/ci/elodin_model_abi.sh",
            ),
            nix_step(
                label=":python: frames",
                flake=".#run",
                command="python3 examples/frames/main.py",
            ),
            nix_step(
                label=":python: render server exits with elodin",
                flake=".#run",
                command="scripts/ci/test_render_server_exit.sh",
            ),
            nix_step(
                label=":python: elodin-db gRPC full API",
                flake=".#run",
                pre_command=RC_JET_BOOTSTRAP,
                command=f"{RC_JET_ENV} && scripts/ci/db_grpc_full_api_demo.sh",
            ),
        ],
    ),
    nix_step(
        label=":python: sensor-camera",
        flake=".#tracy",
        command="./scripts/ci/sensor_camera_perf.sh",
        env={"ELODIN_SENSOR_CAMERA_CAPTURE_TRACY": "1"},
    ),
    nix_step(
        emoji=":rocket:",
        label="monte-carlo apollo + quickstart",
        command="just install && ./scripts/test-apollo-monte-carlo.sh && ./scripts/test-quickstart.sh",
    ),
    nix_step(
        emoji=":gear:",
        label="headless s10 lifecycle",
        command="cargo build --release -p elodin && scripts/ci/test-headless-s10-exit.sh",
    ),
    group(
        name=":racehorse: performance",
        steps=[
            {
                **nix_step(
                    emoji=":racehorse:",
                    label="betaflight-sitl headless",
                    flake=".#run",
                    command="python3 scripts/ci/test_betaflight_perf.py && timeout --signal=TERM --kill-after=10s 40m bash scripts/ci/betaflight_perf.sh",
                ),
                # Constant across builds/PRs: fixed firmware ports and every A/B
                # repetition, confirmation, EEPROM init and cleanup share this lock.
                "concurrency_group": "betaflight-sitl-performance",
                "concurrency": 1,
                "timeout_in_minutes": 45,
            },
            nix_step(
                emoji=":racehorse:",
                label="perf-elodin-db",
                command="cargo build --release -p elodin-db --bin elodin-db-bench --features grpc,tracy && bash ./scripts/ci/db_perf.sh",
            ),
        ],
    ),
    nix_step(label="alejandra", command="alejandra -c ."),
    step(
        label=":nix: elodin-cli",
        key="elodin-cli",
        depends_on=["nox-py"],
        command="nix build .#elodin-cli",
    ),
    step(
        label=":nix: elodin-db-protos",
        command="nix build .#elodin-db-protos",
    ),
    # Elodin Cloud pins main and substitutes the editor from the shared cache instead of building it.
    step(
        label=":nix: elodin-web",
        command="nix build --no-link .#elodin-web",
        if_condition='build.branch == "main"',
    ),
    group(
        name=":nix: aleph-os",
        steps=[
            step(
                label=":nix: toplevel",
                key="toplevel",
                command=["cd aleph", "nix build --accept-flake-config .#toplevel"],
                agents={"queue": "nixos-arm-aws"},
            ),
            step(
                label=":nix: sdimage",
                key="sdimage",
                command=[
                    "cd aleph",
                    "nix build --accept-flake-config .#sdimage",
                ],
                agents={"queue": "nixos-arm-aws"},
            ),
            step(
                label=":nix: flash-uefi",
                key="flash-uefi",
                command=[
                    "cd aleph",
                    "nix build --accept-flake-config .#flash-uefi",
                ],
            ),
        ],
    ),
]


pipeline_steps = [
    *test_steps,
]

# Only opt in on a provisioned Linux GPU agent with a local ion token and UE 5.9.
if unreal_queue := os.getenv("RC_JET_UNREAL_QUEUE"):
    pipeline_steps.append(
        step(
            label=":video_game: rc-jet packaged Unreal flight",
            agents={"queue": unreal_queue},
            command=[
                RC_JET_BOOTSTRAP,
                f"{RC_JET_ENV} && .buildkite/nix-develop-profile.sh .#run -- bash -c "
                """'RC_JET_PREBUILT=1 ELODIN_PYTHON="$(command -v python3)" bash examples/rc-jet-unreal/build.sh native'""",
                f"{RC_JET_ENV} && bash examples/rc-jet-unreal/build.sh game",
                f"{RC_JET_ENV} && uv run examples/rc-jet-unreal/review.py --fps 30 --restart",
                f"{RC_JET_ENV} && uv run examples/rc-jet-unreal/review.py --fps 60",
                f"{RC_JET_ENV} && uv run examples/rc-jet-unreal/review.py --aerobatics --fps 60 --restart",
                f"{RC_JET_ENV} && uv run examples/rc-jet-unreal/review.py --fps 15 --http-delay-ms 200",
            ],
        )
    )

# CI_PREWARM="cargo test": run only steps whose label contains it, one copy per x86 agent (needs an idle queue)
if prewarm := os.getenv("CI_PREWARM"):
    pipeline_steps = [
        {**s, "parallelism": 8}
        for g in test_steps
        for s in g.get("steps", [g])
        if prewarm in s["label"]
    ]

pipeline(
    steps=pipeline_steps,
    env=PIPELINE_ENV,
    agents={
        "queue": "nixos-x86-aws",
    },
)
