{pkgs, ...}:
pkgs.writeShellApplication {
  name = "flash-mcu";
  runtimeInputs = [
    pkgs.gcc-arm-embedded
    pkgs.kmod
    pkgs.python3
    pkgs.reset-mcu
    pkgs.stm32flash
    pkgs.systemd
  ];
  text = ''exec python3 ${../scripts/flash-mcu.py} "$@"'';
}
