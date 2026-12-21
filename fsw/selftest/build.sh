#!/bin/sh -e
# Builds full and stack-safe self-test images with a system arm-none-eabi-gcc.
cd "$(dirname "$0")"
mkdir -p build
CFLAGS="-mcpu=cortex-m7 -mthumb -mfloat-abi=soft -Os -g3 -std=c11 -Wall -Wextra -Werror"
CFLAGS="$CFLAGS -ffreestanding -ffunction-sections -fdata-sections -fno-common -Icmsis"
for target in selftest selftest-stacked; do
    extra=""
    [ "$target" = selftest ] || extra="-DSTACKED_SAFE=1"
    echo "=== $target ==="
    # shellcheck disable=SC2086 # Compiler flags are intentional word lists.
    arm-none-eabi-gcc $CFLAGS $extra -nostartfiles -nostdlib -T linker.ld -Wl,--gc-sections \
        -Wl,--print-memory-usage startup.c selftest.c -lgcc -o "build/$target.elf"
    arm-none-eabi-objcopy -O binary "build/$target.elf" "build/$target.bin"
    arm-none-eabi-size "build/$target.elf"
done
