{
  nixConfig = {
    extra-substituters = ["https://elodin-nix-cache.s3.us-west-2.amazonaws.com"];
    extra-trusted-public-keys = [
      "elodin-cache-1:vvbmIQvTOjcBjIs8Ri7xlT2I3XAmeJyF5mNlWB+fIwM="
    ];
  };
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
    systems.url = "github:nix-systems/default";
    rust-overlay = {
      url = "github:oxalica/rust-overlay/c84e121aaede7ef8c7bd9fb5154ccc1599e07816";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    flake-utils = {
      url = "github:numtide/flake-utils";
      inputs.systems.follows = "systems";
    };
  };

  outputs = {
    self,
    nixpkgs,
    rust-overlay,
    flake-utils,
    ...
  }: let
    rustToolchain = p: p.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;

    elodinOverlay = final: prev: {
      tracy = (prev.tracy.override {withWayland = false;}).overrideAttrs (oldAttrs: {
        buildInputs =
          (oldAttrs.buildInputs or [])
          ++ (with prev; [libx11 libxrandr libxcursor libxi]);
      });
      elodin = rec {
        elodin-py = final.callPackage ./nix/pkgs/elodin-py.nix {
          inherit rustToolchain;
          python = final.python313;
          pythonPackages = final.python313Packages;
        };
        elodin-cli = final.callPackage ./nix/pkgs/elodin-cli.nix {
          inherit rustToolchain;
          elodinPy = elodin-py.py;
          python = elodin-py.python;
          pythonPackages = elodin-py.pythonPackages;
        };
        elodin-cli-tracy = final.callPackage ./nix/pkgs/elodin-cli.nix {
          inherit rustToolchain;
          elodinPy = elodin-py.py;
          python = elodin-py.python;
          pythonPackages = elodin-py.pythonPackages;
          enableTracy = true;
        };
        elodin-db = final.callPackage ./aleph/pkgs/elodin-db.nix {
          inherit rustToolchain;
        };
        elodin-web = final.callPackage ./nix/pkgs/elodin-web.nix {inherit rustToolchain;};
        elodin-db-protos = final.callPackage ./nix/pkgs/elodin-db-protos.nix {};
        elodin-step-hook-headers = final.callPackage ./nix/pkgs/elodin-step-hook-headers.nix {};
        elodin-model-packager = final.callPackage ./nix/pkgs/elodin-model-packager.nix {
          inherit rustToolchain;
          elodinRevision = self.rev or self.dirtyRev or "unknown";
        };
        elodinsink = final.callPackage ./nix/pkgs/elodinsink.nix {inherit rustToolchain;};
        rtsp-streamer = final.callPackage ./nix/pkgs/rtsp-streamer.nix {inherit rustToolchain;};
      };
    };
  in
    # overlays are system-agnostic ⇒ define them at top level
    {
      overlays.default = elodinOverlay;
    }
    // flake-utils.lib.eachDefaultSystem (
      system: let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
          overlays = [
            rust-overlay.overlays.default
            elodinOverlay
          ];
        };

        config.packages = pkgs.elodin;

        shells = pkgs.callPackage ./nix/shell.nix {inherit config rustToolchain;};
      in {
        packages = with pkgs.elodin; {
          inherit elodin-cli elodin-db elodin-db-protos elodin-step-hook-headers elodin-model-packager elodin-web elodinsink rtsp-streamer;
          elodin-py = elodin-py.py;
          elodin = elodin-cli;
          default = elodin-cli;
        };

        apps = let
          elodinApp = {
            type = "app";
            program = "${pkgs.elodin.elodin-cli}/bin/elodin";
            meta.description = "Elodin CLI and editor";
          };
          elodinDbApp = {
            type = "app";
            program = "${pkgs.elodin.elodin-db}/bin/elodin-db";
            meta.description = "Elodin time-series database";
          };
        in {
          elodin = elodinApp;
          elodin-db = elodinDbApp;
          default = elodinApp;
        };

        devShells =
          (with shells; {
            inherit elodin web;
            default = shells.elodin;
            run = pkgs.callPackage ./nix/run.nix {inherit rustToolchain;};
          })
          // pkgs.lib.optionalAttrs pkgs.stdenv.isLinux {
            tracy = pkgs.callPackage ./nix/tracy.nix {};
          };

        formatter = pkgs.alejandra;
      }
    );
}
