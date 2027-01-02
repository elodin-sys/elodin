---
name: aleph-stack-bringup
description: Bring up and verify an Aleph stack (flight controller EL0002 under the Orin carrier EL0001), or a flight controller alone, with one command. Use when the user connects a new or reworked board, asks to bring up, flash, test or verify a stack, works through a batch of stacks, or has a BRINGUP_HEALTH or STACK_CHECK failure.
---

# Aleph stack bring-up

[fsw/BRINGUP.md](../../../fsw/BRINGUP.md) is the reference: connections, steps, coverage, troubleshooting, and the bench procedure for suspect boards.

## Run it

1. Ask the user to confirm once per batch: battery power on J12 first, then the flight controller USB-C and carrier USB-C1. For the radio test, antennas on J16 and on the Nomad. One stack at a time.
2. If the stack has been in use, warn the user: the run deletes every database on the Orin (`/db`), unbinds the receiver and replaces custom software.
3. From the repository root, in the background. It takes 6 minutes. Add up to 20 minutes for the first run after a code change, which compiles on the aarch64 builder, and for an Orin that has only the base AlephOS, which copies everything:

   ```sh
   ./fsw/bringup-stacked.sh
   ```
4. Report the last line, `BRINGUP_HEALTH=...`, and every `[WARN]` of the stack check.

**A pass is not enough.** `imx6=absent`, `radio=not-tested` or `orin=none` on a unit that should have that part is a failure: say so.

## When it fails

`step=` names the stage and `record=` the full log. Read the `[FAIL]` lines, then the troubleshooting table in BRINGUP.md. Then look closer:

| Step | Look at |
| --- | --- |
| `selftest`, `elrs`, `radio-link` | `fsw/selftest/README.md`, one check per line |
| `orin-deploy`, `mcu-flash` | On the Orin: `journalctl -u sensor-fw-flash`, `systemctl --failed` |
| `usb-c3` | "USB-C3: serial console" in `aleph/README.md`. Optional: `console=not-tested` means no cable on USB-C3 |
| `stack-check` | On the Orin: `aleph-status --check`, `journalctl -u serial-bridge`, `dmesg` |

The Orin is `root@fde1:2240:a1ef::1`, password `root`. Every new stack has another host key, so use the `ssh_options` from the script.

Rerun the whole command after a fix. Don't edit limits to make a unit pass. If the same check fails on several units, suspect the design, the firmware or the bench before the boards.

## Batches

Keep a table of probe serial, Orin name, IMX-6, result and remarks from the records in `~/aleph-bringup/`. Between units: disconnect USB, then the battery.
