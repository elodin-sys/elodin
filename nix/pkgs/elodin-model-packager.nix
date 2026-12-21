{
  pkgs,
  lib,
  rustToolchain,
  python313,
  elodinRevision ? "unknown",
}: let
  rust = rustToolchain pkgs;
  modelSrc = import ./src.nix {
    inherit lib;
    editorAssets = false;
    modelPackager = true;
  };
  cargoVendorDir = pkgs.rustPlatform.importCargoLock {
    lockFile = ../../Cargo.lock;
    allowBuiltinFetchGit = true;
  };
  runtimePath = lib.makeBinPath [
    rust
    pkgs.stdenv.cc
    pkgs.binutils
    python313
    pkgs.coreutils
  ];
  # Rust links -liconv on Darwin, and outside a Nix build the wrapped cc cannot find it.
  libraryPath = lib.makeLibraryPath [pkgs.libiconv];
in
  pkgs.stdenvNoCC.mkDerivation {
    pname = "elodin-model-packager";
    version = (builtins.fromTOML (builtins.readFile ../../Cargo.toml)).workspace.package.version;

    dontUnpack = true;
    dontConfigure = true;
    dontBuild = true;

    installPhase = ''
      runHook preInstall
      mkdir -p "$out/bin" "$out/share"
      ln -s "${modelSrc}" "$out/share/elodin-model-src"
      sed 's|directory = "cargo-vendor-dir"|directory = "${cargoVendorDir}"|' \
        "${cargoVendorDir}/.cargo/config.toml" > "$out/share/cargo-config.toml"
      cat > "$out/bin/elodin-model-packager" <<'EOF'
      #!/usr/bin/env bash
      set -euo pipefail
      if [[ "''${1:-}" == "--source-dir" ]]; then
        printf '%s\n' "@out@/share/elodin-model-src"
        exit 0
      fi
      export PATH="@runtimePath@''${PATH:+:$PATH}"
      export LIBRARY_PATH="@libraryPath@''${LIBRARY_PATH:+:$LIBRARY_PATH}"
      export ELODIN_REVISION="''${ELODIN_REVISION:-@elodinRevision@}"
      # Store files all have mtime 1, so cargo cannot tell this source from another packager's.
      export CARGO_TARGET_DIR="''${CARGO_TARGET_DIR:-''${TMPDIR:-/tmp}/elodin-model-cargo}/@outName@"
      export CARGO_HOME="''${CARGO_TARGET_DIR}/cargo-home"
      mkdir -p "$CARGO_HOME"
      cp -f "@out@/share/cargo-config.toml" "$CARGO_HOME/config.toml"
      chmod u+w "$CARGO_HOME/config.toml"
      export CARGO_NET_OFFLINE=true
      exec "@python@/bin/python3" "@out@/share/elodin-model-src/libs/elodin-model/package.py" "$@"
      EOF
      substituteInPlace "$out/bin/elodin-model-packager" \
        --replace-fail "@out@" "$out" \
        --replace-fail "@outName@" "$(basename "$out")" \
        --replace-fail "@runtimePath@" "${runtimePath}" \
        --replace-fail "@libraryPath@" "${libraryPath}" \
        --replace-fail "@elodinRevision@" "${elodinRevision}" \
        --replace-fail "@python@" "${python313}"
      chmod +x "$out/bin/elodin-model-packager"
      runHook postInstall
    '';

    meta = {
      description = "Offline packager for exported Elodin AOT/JIT C++ model libraries";
      mainProgram = "elodin-model-packager";
      license = with lib.licenses; [mit asl20];
      platforms = lib.platforms.unix;
    };
  }
