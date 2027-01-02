{
  config,
  lib,
  pkgs,
  ...
}:
with lib; let
  cfg = config.services.c-blinky;

  flash = import ../lib/mk-mcu-flash-service.nix {
    inherit pkgs lib cfg;
    name = "c-blinky";
    timeoutSec = "90s";
  };
in {
  options.services.c-blinky = {
    enable = mkOption {
      type = types.bool;
      default = false;
      description = "Whether to deploy and flash c-blinky onto the Aleph STM32H7.";
    };

    autostart = mkOption {
      type = types.bool;
      default = true;
      description = ''
        Whether to auto-run the c-blinky flash service.
        When false, the unit is configured but must be started manually.
      '';
    };

    package = mkOption {
      type = types.package;
      default = pkgs.c-blinky;
      description = "Firmware package containing the c-blinky ELF and BIN artifacts.";
    };
  };

  config = mkIf cfg.enable {
    environment.systemPackages = [cfg.package];

    systemd.services.c-blinky-flash = flash.serviceAttrs;

    systemd.services.serial-bridge = {
      after = ["c-blinky-flash.service"];
    };
  };
}
