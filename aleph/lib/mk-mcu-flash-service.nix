{
  pkgs,
  lib,
  name,
  cfg,
  timeoutSec ? "90s",
}: let
  flashMcu = pkgs.flash-mcu;

  flashScript = pkgs.writeShellApplication {
    name = "${name}-flash-service";
    runtimeInputs = [
      pkgs.coreutils
      flashMcu
    ];
    text = ''
      marker="$STATE_DIRECTORY/last-flashed-package"
      desired_signature="${cfg.package}|${flashMcu}"
      desired_firmware="${cfg.package}/firmware.bin"

      if [ -f "$marker" ] && [ "$(cat "$marker")" = "$desired_signature" ]; then
        echo "${name} firmware already flashed from $desired_firmware"
        exit 0
      fi

      echo "Flashing ${name} firmware from $desired_firmware"
      flash-mcu --bin "$desired_firmware"
      printf '%s\n' "$desired_signature" > "$marker"
    '';
  };

  serviceAttrs = {
    description = "Flash ${name} onto the Aleph STM32H7";
    wantedBy = lib.mkIf cfg.autostart ["multi-user.target"];
    before = ["serial-bridge.service"];
    restartIfChanged = true;
    restartTriggers = [cfg.package];

    serviceConfig = {
      Type = "oneshot";
      RemainAfterExit = true;
      User = "root";
      Group = "root";
      StateDirectory = "mcu-flash";
      ExecStart = "${flashScript}/bin/${name}-flash-service";
      TimeoutStartSec = timeoutSec;
      StandardOutput = "journal";
      StandardError = "journal";
    };
  };
in {
  inherit flashScript serviceAttrs;
}
