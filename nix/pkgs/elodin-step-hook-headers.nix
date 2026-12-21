{
  stdenvNoCC,
  lib,
}:
stdenvNoCC.mkDerivation {
  pname = "elodin-step-hook-headers";
  version = "0.1.0";

  src = ../../libs/elodin-model/include;

  dontConfigure = true;
  dontBuild = true;

  installPhase = ''
    runHook preInstall
    install -Dm644 elodin_step_hook.h "$out/include/elodin_step_hook.h"
    runHook postInstall
  '';

  meta = {
    description = "C header for Elodin native step hooks";
    license = with lib.licenses; [mit asl20];
    platforms = lib.platforms.unix;
  };
}
