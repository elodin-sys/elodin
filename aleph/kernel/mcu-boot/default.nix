{
  stdenv,
  kernel,
  kernelModuleMakeFlags,
}:
stdenv.mkDerivation {
  pname = "aleph-mcu-boot";
  inherit (kernel) version;
  src = ./.;
  nativeBuildInputs = kernel.moduleBuildDependencies;
  makeFlags =
    kernelModuleMakeFlags
    ++ [
      "-C"
      "${kernel.dev}/lib/modules/${kernel.modDirVersion}/build"
      "M=$(PWD)"
      "INSTALL_MOD_PATH=$(out)"
    ];
  buildFlags = ["modules"];
  installTargets = ["modules_install"];
}
