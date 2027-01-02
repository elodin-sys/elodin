{
  config,
  lib,
  ...
}: {
  # Add double-dtb-buffer-size patch to systemd-boot to provide
  # space for the addition of larger device tree blobs during boot
  # as of 2026-01 this is required for booting over usb
  # ref: https://github.com/anduril/jetpack-nixos/issues/111#issuecomment-2054146506
  nixpkgs.overlays = [
    (final: prev: let
      patch = ./systemd-boot-double-dtb-buffer-size.patch;
      addPatch = pkg:
        pkg.overrideAttrs (old: {
          patches = (old.patches or []) ++ [patch];
        });
    in {
      systemd = addPatch prev.systemd;
      systemd-minimal = addPatch prev.systemd-minimal;
    })
  ];
  imports = [
    ./systemd-boot-dtb.nix
  ];
  boot.loader.systemd-boot-dtb.enable = true;
  # End systemd-boot-dtb patch

  boot.loader.systemd-boot.enable = true;
  boot.loader.systemd-boot.installDeviceTree = true;
  boot.loader.efi.canTouchEfiVariables = false;
  boot.loader.grub.enable = false;

  boot.kernelParams = [
    "console=tty0"
    "fbcon=map:0"
    "video=efifb:off"
    "console=ttyTCU0,115200"
    "nohibernate"
    "loglevel=4"
  ];

  # Kernel modules to include for the initramfs
  boot.initrd.availableKernelModules = lib.mkForce [
    # Tegra-specific modules for NVMe boot
    "phy_tegra194_p2u"
    "pcie_tegra194"
    # Tegra-specific modules required for usb/sdimage boot
    "xhci-tegra"
    # USB mass-storage boot path
    "xhci-hcd"
    "usb_storage"
    "uas"
    "sd_mod"
    "scsi_mod"
    "ext4"
  ];
  boot.initrd.kernelModules = [
    "xhci-tegra"
    "usb_storage"
    "uas"
    "sd_mod"
  ];

  # Loaded by flash-mcu while it enters the STM32 bootloader.
  boot.extraModulePackages = [(config.boot.kernelPackages.callPackage ../kernel/mcu-boot {})];

  # Avoids a bunch of extra modules we don't have in the tegra_defconfig, like "ata_piix",
  disabledModules = ["profiles/all-hardware.nix"];

  hardware.nvidia-jetpack = {
    enable = true;
    majorVersion = "6";
    som = "orin-nx";
    carrierBoard = "devkit";
    kernel.realtime = true;
  };

  # Configure device tree for Orin NX devkit (p3767-0000)
  hardware.deviceTree.name = "tegra234-p3767-0000-aleph.dtb";

  # The kernel's Aleph device tree describes an older carrier, with a PCAL6408 at
  # 0x20. EL0001 v4 has a TCAL9539 at 0x74, and a USB PD controller at 0x20.
  hardware.deviceTree.overlays = [
    {
      name = "el0001-v4-gpio-expander";
      dtsText = ''
        /dts-v1/;
        /plugin/;
        / { compatible = "elodin,job+p3767-0000"; };

        &job_gpio_expander { status = "disabled"; };

        &gen2_i2c {
          el0001_expander: gpio@74 {
            compatible = "nxp,pcal9535";
            reg = <0x74>;
            gpio-controller;
            #gpio-cells = <2>;
            gpio-line-names = "FAN_EN", "FAN_FLG", "CAM0_EN", "CAM0_FLG",
              "CAM1_EN", "CAM1_FLG", "USBC1_EN", "USBC1_FLG",
              "USBC3_PG", "PG_5V", "PG_3V3", "PG_3V3_STBY";

            /* The open-drain fault flags have no pull-ups on the board. */
            fault-flags-hog {
              gpio-hog;
              gpios = <1 0x10>, <3 0x10>, <5 0x10>, <7 0x10>;
              input;
            };
          };
        };

        &job_reg_csia_5v { gpio = <&el0001_expander 2 0>; };
        &job_reg_csib_5v { gpio = <&el0001_expander 4 0>; };
      '';
    }
  ];
}
