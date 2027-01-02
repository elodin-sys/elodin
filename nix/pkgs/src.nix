{
  lib,
  # LFS-tracked editor assets; a `git+file?rev=` export holds pointers, so packages
  # that never embed them must omit them to build identically from git history.
  editorAssets ? true,
  # Extra files needed by elodin-model-packager and RHEL 8 ELF verification.
  modelPackager ? false,
}: let
  root = toString ../..;
  workspaceDirs = ["/apps" "/libs" "/fsw" "/examples"];
  rootFiles =
    ["/Cargo.toml" "/Cargo.lock" "/rust-toolchain.toml" "/rustfmt.toml"]
    ++ lib.optionals modelPackager ["/LICENSE-APACHE2" "/LICENSE-MIT"];
  # Non-Rust entries are read at compile time: tonic protos, include_str!/embedded_asset!
  # files, and the Python sources and readme packed into the maturin wheel.
  suffixes =
    [
      "Cargo.toml"
      ".rs"
      ".c"
      ".h"
      ".cpp"
      ".hpp"
      ".jinja"
      ".proto"
      ".md"
      ".json"
      "pyproject.toml"
      ".py"
      ".pyi"
      "py.typed"
      ".wgsl"
      ".ttf"
      ".png"
      ".bin"
      "logo.txt"
    ]
    ++ lib.optionals editorAssets [".ktx2" ".glb"]
    ++ lib.optionals modelPackager [".cmake"];
  # /examples contributes only its Rust controller crates, not the Python examples.
  exampleSuffixes = ["Cargo.toml" ".rs"];
in
  lib.cleanSourceWith {
    src = ../..;
    filter = path: type: let
      relPath = lib.removePrefix root path;
      under = dir: relPath == dir || lib.hasPrefix "${dir}/" relPath;
    in
      # Submodule contents differ between a checkout and a `git+file?rev=` export.
      if under "/examples/betaflight-sitl/betaflight"
      then false
      # No crate reads these. Their edits would rebuild everything.
      else if lib.any under ["/fsw/BRINGUP.md" "/fsw/c-blinky" "/fsw/elrs" "/fsw/probe" "/fsw/selftest" "/fsw/usb_c3.py"]
      then false
      # `elodin terrain prepare` embeds this basemap at compile time. Keep only
      # that root asset; unrelated simulation assets must not enter the source.
      else if under "/assets"
      then editorAssets && lib.elem relPath ["/assets" "/assets/earth.glb"]
      else if modelPackager && lib.elem relPath ["/scripts" "/scripts/ci" "/scripts/ci/check_elodin_model_elf.py"]
      then true
      else if !(lib.any under workspaceDirs)
      then lib.elem relPath rootFiles
      else
        type
        == "directory"
        || lib.any (suffix: lib.hasSuffix suffix relPath) (
          if under "/examples"
          then exampleSuffixes
          else suffixes
        );
  }
