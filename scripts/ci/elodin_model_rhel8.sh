#!/usr/bin/env bash
# Build the passive model library on RHEL 8 userland (glibc 2.28, GCC 8) from the checked-in rooms
# model, run its C and C++ consumer tests there, and check the library can be delivered.
#
#     bash scripts/ci/elodin_model_rhel8.sh [OUTPUT_DIR]
#
# Needs only Docker. The Rust toolchain, Cargo's downloads and the build stay in OUTPUT_DIR
# (default target/elodin-model-rhel8), so a second run reuses them.
set -euo pipefail
cd "$(dirname "$0")/../.."

output=${1:-target/elodin-model-rhel8}
mkdir -p "$output"
toolchain=$(sed -n 's/^channel = "\(.*\)"$/\1/p' rust-toolchain.toml)
platform=${ELODIN_RHEL8_PLATFORM:-linux/amd64}

if [ -n "${ELODIN_RHEL8_IMAGE:-}" ]; then
  images=("$ELODIN_RHEL8_IMAGE")
else
  # Prefer non-Docker-Hub registries so Docker Hub auth or rate-limit outages do not break CI.
  images=(
    mirror.gcr.io/library/rockylinux:8
    public.ecr.aws/docker/library/rockylinux:8
    quay.io/rockylinux/rockylinux:8
    rockylinux:8
  )
fi

image=
for candidate in "${images[@]}"; do
  if [ "$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$candidate" 2>/dev/null || true)" = "$platform" ]; then
    image=$candidate
    break
  fi
done
if [ -z "$image" ]; then
  for attempt in 1 2; do
    for candidate in "${images[@]}"; do
      if docker pull --platform "$platform" "$candidate"; then
        image=$candidate
        break 2
      fi
      echo "warning: failed to pull $candidate (attempt $attempt)" >&2
    done
    [ "$attempt" -eq 2 ] || sleep 5
  done
fi
if [ -z "$image" ]; then
  echo "error: failed to pull a RHEL 8 image for $platform" >&2
  exit 1
fi

docker run --rm \
  --platform "$platform" \
  -v "$PWD:/src:ro" \
  -v "$(cd "$output" && pwd):/out" \
  -e RUSTUP_TOOLCHAIN="$toolchain" \
  -e RUSTUP_HOME=/out/rustup \
  -e CARGO_HOME=/out/cargo \
  -e CARGO_TARGET_DIR=/out/target \
  -e ELODIN_MODEL_ABI_BUILD=/out/abi \
  -e PYTHON=python3.11 \
  "$image" bash -euo pipefail -c '
    # A mirror is sometimes mid-sync, so retry with fresh metadata.
    for attempt in 1 2 3; do
      if dnf install -y gcc gcc-c++ make cmake binutils python3.11 >/dev/null; then
        break
      fi
      dnf clean all >/dev/null
      [ "$attempt" -eq 3 ] || sleep "$((attempt * 2))"
    done
    rpm -q gcc gcc-c++ make cmake binutils python3.11 >/dev/null
    for attempt in 1 2 3; do
      if curl -sSf --retry 3 --retry-delay 2 --retry-connrefused https://sh.rustup.rs |
        sh -s -- -y --profile minimal --default-toolchain "$RUSTUP_TOOLCHAIN" --no-modify-path; then
        break
      fi
      [ "$attempt" -lt 3 ] || exit 1
      sleep "$((attempt * 2))"
    done
    export PATH=$CARGO_HOME/bin:$PATH
    cd /src
    bash scripts/ci/elodin_model_abi.sh --cpu generic
    python3.11 scripts/ci/check_elodin_model_elf.py /out/abi/ElodinModel/lib/libelodin_model.so
  '
