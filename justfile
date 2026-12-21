#! /usr/bin/env nix
#! nix develop --command just --justfile

export CESIUM_NATIVE_DIR := env_var_or_default("CESIUM_NATIVE_DIR", env_var_or_default("CESIUM_BUILD_ROOT", env_var_or_default("XDG_CACHE_HOME", env_var("HOME") + "/.cache") + "/elodin/cesium-0.65.0") + "/install")

# Use `DRY_RUN=1` to do a dry run of any command.
#
# ```sh
# $ DRY_RUN=1 just tag v0.1.2
# DRY_RUN enabled.
# 🏷️ Tagging HEAD with 'v0.1.2'
#   git tag -a v0.1.2 -m "Elodin v0.1.2"
#   git push origin v0.1.2
# ```

[private]
default:
  @just --list

version:
  @echo "v$(cargo metadata --format-version 1 | jq -r '.packages[] | select(.name == "elodin") | .version')"

tag new_tag commit="":
  #!/usr/bin/env sh
  [ -n "$DRY_RUN" ] && echo "DRY_RUN enabled."
  current_tag=$(git describe --tags --abbrev=0)
  commit="{{commit}}"
  new_tag="{{new_tag}}"
  if [ "$current_tag" = "$new_tag" ]; then
    echo "error: Latest tag is already '$new_tag'" >&2; exit 1;
  fi
  current_branch=$(git branch --show-current);
  if [ -z "$commit" ] && [ "$current_branch" != "main" ]; then
    echo "error: Expected 'main' branch but was '$current_branch'." >&2; exit 2;
  fi
  echo "🏷️ Tagging HEAD with '$new_tag'"
  sh -v ${DRY_RUN:+-n} <<EOF
    git tag -a $new_tag $commit -m "Elodin $new_tag"
    git push origin $new_tag
  EOF

wait-for-release tag:
  #!/usr/bin/env sh
  tag="{{tag}}"
  start=$(date +%s)
  max_wait=45; # minutes
  while ! (gh release list | egrep "^v${tag}[[:space:]]"); do
        sleep $((5 * 60)); # Sleep for 5 minutes.
        now=$(date +%s)
        if $((now - start)) -gt $((max_wait * 60)); then
           echo "error: Timed out waiting for release ${tag}." >&2;
           exit 3;
        fi
  done
  echo "Release ${tag} is available for download.";

promote tag:
  #!/usr/bin/env sh
  [ -n "$DRY_RUN" ] && echo "DRY_RUN enabled."
  if [ -z "$UV_PUBLISH_TOKEN" ]; then
    echo "error: Set UV_PUBLISH_TOKEN to the token." >&2;
    exit 1;
  fi
  sh -v ${DRY_RUN:+-n} <<'EOF'
    dir=$(mktemp -d)
    gh release download {{tag}} --pattern 'elodin-*.whl' --dir $dir
    uv publish "$dir/*.whl" --token "$UV_PUBLISH_TOKEN"
  EOF

public-changelog:
  #!/usr/bin/env sh
  [ -n "$DRY_RUN" ] && echo "DRY_RUN enabled."
  sh -v ${DRY_RUN:+-n} <<EOF
    cd {{justfile_directory()}}
    ./scripts/public-changelog.sh CHANGELOG.md > docs/public/content/releases/changelog.md
  EOF
  bash << 'EOF'
    echo -n "Checking docs/public/config.toml for right version... "
    new_version="$(just version)"
    if ! grep "^version = \"$new_version\"" docs/public/config.toml >/dev/null; then
       echo "NOT FOUND."
       echo "error: version not set to $new_version in docs/public/config.toml" >&2;
       exit 1
    else
       echo "FOUND."
    fi
  EOF

build-windows-gnu:
  #!/usr/bin/env sh
  env \
    CC_x86_64_pc_windows_gnu=x86_64-w64-mingw32-gcc-posix \
    CXX_x86_64_pc_windows_gnu=x86_64-w64-mingw32-g++-posix \
    AR_x86_64_pc_windows_gnu=x86_64-w64-mingw32-gcc-ar-posix \
    CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-gcc-posix \
    cargo build --release -p elodin --target x86_64-pc-windows-gnu

[private]
_install-bin crate dest:
  {{ if crate == "elodin" { "just prepare-cesium" } else { "true" } }}
  cargo build --release -p {{crate}}
  mkdir -p "{{dest}}"
  install -m 755 "${CARGO_TARGET_DIR:-target}/release/{{crate}}" "{{dest}}/"

[private]
_install-py extra_maturin_args="":
  #!/usr/bin/env sh
  set -e
  # Drop 0-byte libelodin.so left by maturin 1.13+'s broken staging dance
  # (PyO3/maturin#3054); cargo's fingerprint accepts empty outputs and would
  # otherwise short-circuit forever. The maturin@1.12.6 pin below stops new
  # ones from appearing while keeping uvx working in non-Nix setups too.
  find target -maxdepth 4 -name 'libelodin.so' -size 0 -delete 2>/dev/null || true
  VIRTUAL_ENV="${VIRTUAL_ENV:-$PWD/.venv}"
  export VIRTUAL_ENV
  mkdir -p "$(dirname "$VIRTUAL_ENV")"
  uv venv --python 3.13 --python-preference only-system --allow-existing "$VIRTUAL_ENV"
  export UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV"
  # UV_PYTHON in the nix shell points at the immutable store interpreter so
  # `uv venv` can create the venv. After that, uv/maturin must target it.
  export UV_PYTHON="$VIRTUAL_ENV/bin/python"
  PATH="$VIRTUAL_ENV/bin:$PATH"
  uvx maturin@1.12.6 develop --uv --release --manifest-path=libs/nox-py/Cargo.toml {{extra_maturin_args}}
  echo "Venv ready at $VIRTUAL_ENV (active in the nix shell; no source needed)."

# Cesium is a standard Editor dependency. Build the pinned native SDK once.
prepare-cesium:
  # The pinned builder checks the SDK revision as well as its installed files.
  bash scripts/build_cesium_native.sh

install target="all":
  #!/usr/bin/env sh
  set -e
  if [ -z "$ELODIN_SHELL_BIN" ]; then
    echo "error: ELODIN_SHELL_BIN is unset; run inside nix develop" >&2
    exit 1
  fi
  mkdir -p "$ELODIN_SHELL_BIN"
  case "{{target}}" in
    py)
      if [ -z "$VIRTUAL_ENV" ]; then
        echo "error: VIRTUAL_ENV is unset; run inside nix develop" >&2
        exit 1
      fi
      just _install-py
      ;;
    editor)
      just _install-bin elodin "$ELODIN_SHELL_BIN"
      ;;
    db)
      just _install-bin elodin-db "$ELODIN_SHELL_BIN"
      ;;
    elodinsink)
      cargo build --release -p gst-elodin-plugin
      case "$(uname -s)" in
        Darwin) ext=dylib ;;
        *) ext=so ;;
      esac
      dest="$(dirname "$ELODIN_SHELL_BIN")/lib/gstreamer-1.0"
      mkdir -p "$dest"
      install -m 755 "${CARGO_TARGET_DIR:-target}/release/libgstelodin.$ext" "$dest/"
      ;;
    tracy)
      if [ "$(uname -s)" = "Darwin" ]; then
        echo "error: Tracy profiling is only supported on Linux." >&2
        echo "Tracy depends on C++20 features (std::jthread) not available in Apple's libc++." >&2
        echo "Use a Linux machine or an OrbStack NixOS VM for profiling." >&2
        exit 1
      fi
      if [ -z "$VIRTUAL_ENV" ]; then
        echo "error: VIRTUAL_ENV is unset; run inside nix develop" >&2
        exit 1
      fi
      just _install-py "-F tracy"
      just prepare-cesium
      cargo build --release -p elodin -p elodin-db --features tracy
      install -m 755 "${CARGO_TARGET_DIR:-target}/release/elodin" "$ELODIN_SHELL_BIN/"
      install -m 755 "${CARGO_TARGET_DIR:-target}/release/elodin-db" "$ELODIN_SHELL_BIN/"
      ;;
    web)
      env -u NO_COLOR TRUNK_COLOR=never trunk build --config apps/elodin-web/Trunk.toml
      ;;
    all)
      just install py
      just install editor
      just install db
      just install elodinsink
      ;;
    *)
      echo "usage: just install [py|editor|db|elodinsink|tracy|web|all]" >&2
      exit 1;;
  esac

# Serve the wasm editor locally (Trunk, wasm-dev). Requires `nix develop`.
# Some agent shells set NO_COLOR=1; Trunk 0.21 treats that as --no-color=1 and exits, so drop it.
# `db_url` is the asset server (`tcp_port + 1`), written into `<meta name="elodin-web-db">`.
# An omitted argument keeps a pre-set `ELODIN_WEB_DB`.
web db_url="":
  if [ -n "{{db_url}}" ]; then export ELODIN_WEB_DB="{{db_url}}"; fi; env -u NO_COLOR TRUNK_COLOR=never trunk serve --config apps/elodin-web/Trunk.toml --cargo-profile wasm-dev

# Same as `web`, serving the screenshot button page.
web-screenshot db_url="":
  if [ -n "{{db_url}}" ]; then export ELODIN_WEB_DB="{{db_url}}"; fi; env -u NO_COLOR TRUNK_COLOR=never trunk serve screenshot.html --config apps/elodin-web/Trunk.toml --cargo-profile wasm-dev

# Build the wasm editor into apps/elodin-web/dist. Same `db_url` as `just web`.
web-release db_url="":
  if [ -n "{{db_url}}" ]; then export ELODIN_WEB_DB="{{db_url}}"; fi; TRUNK_COLOR=never trunk build --config apps/elodin-web/Trunk.toml --cargo-profile wasm-release
