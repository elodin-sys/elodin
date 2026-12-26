#!/bin/bash
# Build script for Betaflight SITL
#
# This script compiles Betaflight firmware for Software-In-The-Loop (SITL)
# simulation, which allows running the flight controller on the host machine
# and communicating with Elodin via UDP.
#
# Usage:
#   ./build.sh          # Build SITL target
#   ./build.sh clean    # Clean build artifacts
#   ./build.sh sdk      # Install ARM SDK (required once, even for SITL on macOS)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BETAFLIGHT_DIR="$SCRIPT_DIR/betaflight"
# Betaflight 2026.6.1 renamed the sync option to an ENABLE_* boolean macro;
# OPTIONS entries become -D flags, so this yields -DENABLE_SIMULATOR_GYROPID_SYNC=1
#
# VIRTUAL_GYRO_SAMPLE_RATE_HZ (new in 2026.6.1) is Betaflight's compile-time
# assumption about the virtual gyro/acc rate; it drives filter Nyquist/notch/
# LPF setup and PID dt. The actual loop rate is set at runtime by the FDM
# packet rate from the Python side (config.py simulation_rate) via lockstep.
# The two MUST match, so keep SITL_RATE_HZ in sync with simulation_rate.
SITL_RATE_HZ="${SITL_RATE_HZ:-8000}"
#
# RUN_LOOP_DELAY_US (new in 2026.6.1) inserts a real-time nanosleep into
# Betaflight's main loop to cap its spin rate. In lockstep mode host scheduler
# wakeup latency is paid directly on every packet->motor round trip, so the 8kHz
# default busy-waits for minimum latency. Set this above 0 to trade loop rate for
# lower CPU usage; 0 consumes approximately one CPU core.
RUN_LOOP_DELAY_US="${RUN_LOOP_DELAY_US:-0}"
BETAFLIGHT_OPTIONS="ENABLE_SIMULATOR_GYROPID_SYNC=1 VIRTUAL_GYRO_SAMPLE_RATE_HZ=$SITL_RATE_HZ RUN_LOOP_DELAY_US=$RUN_LOOP_DELAY_US"

# The dev shell's Nix toolchain flags inject hardening/libintl and push gcc's
# COLLECT_GCC_OPTIONS past Linux's 128 KiB per-string limit; SITL needs none of them.
unset NIX_CFLAGS_COMPILE NIX_CFLAGS_COMPILE_FOR_TARGET NIX_LDFLAGS NIX_LDFLAGS_FOR_TARGET NIX_HARDENING_ENABLE

# Check if betaflight submodule is cloned (directory may exist as empty gitlink before update)
if [ ! -f "$BETAFLIGHT_DIR/Makefile" ]; then
    echo "Error: Betaflight submodule not initialized at $BETAFLIGHT_DIR"
    echo "Run (from repo root): git submodule update --init --recursive --depth 1"
    exit 1
fi

cd "$BETAFLIGHT_DIR"

# Apply patches/ to the submodule (idempotent). sitl-lockstep-event.patch: in
# ENABLE_SIMULATOR_GYROPID_SYNC mode it makes a fully published FDM packet the
# trigger for one gyro/filter/PID/mixer iteration, instead of the virtual-clock
# schedule:
#   - scheduler.c: run the realtime gyro/filter/PID group once per FDM packet by
#     gating it on lockMainPID() (the stock mainLoopLock token the UDP thread
#     releases at the end of updateState()), not on the simulated-clock boundary.
#     Stock SITL paces that boundary by a free-running simRate estimate, so a
#     slow patch (warmup, CPU contention) lowers simRate, which delays the gyro
#     task, which slows the loop further - the rate never recovers.
#   - core.c: drop the now-redundant per-task PID mutex gate (the whole group is
#     gated at the boundary now).
#   - platform.h: RUN_LOOP_DELAY_US becomes overridable so it can be set to 0.
# Asynchronous SITL (lockstep disabled) is unchanged.
# sitl-lockstep-fast-udp.patch receives FDM packets directly on the main thread
# in lockstep mode with SO_RCVTIMEO and connected PWM sockets (no spin-wait/udpThread hop).
# sitl-uart-setup-race.patch sets TCP UARTs up under a lock, so the TCP thread's
# dyad_update() cannot free a stream before it listens (a lost UART or crash at boot).
for PATCH in "$SCRIPT_DIR"/patches/*.patch; do
    if git apply --check "$PATCH" 2>/dev/null; then
        git apply "$PATCH"
        echo "Applied $(basename "$PATCH") to betaflight submodule"
    elif git apply -R --check "$PATCH" 2>/dev/null; then
        echo "$(basename "$PATCH") already applied"
    else
        echo "Error: $PATCH does not apply cleanly."
        echo "The betaflight submodule may have changed - the patch needs updating."
        exit 1
    fi
done

# macOS compatibility: clang doesn't support -fuse-linker-plugin (GCC-specific LTO flag)
# and some warnings need to be disabled due to compiler differences
MACOS_OPTIMISATION_BASE=""
MACOS_CFLAGS_DISABLED=""
if [[ "$(uname)" == "Darwin" ]]; then
    MACOS_OPTIMISATION_BASE="-flto=auto -ffast-math -fmerge-all-constants"
    # Disable -Werror and other flags that cause issues with clang/macOS
    MACOS_CFLAGS_DISABLED="-Werror -Wunsafe-loop-optimizations -fuse-linker-plugin"
fi

# Helper function to run make with lockstep enabled and the proper platform flags
run_make() {
    if [[ -n "$MACOS_OPTIMISATION_BASE" ]]; then
        # Use Apple clang directly so nix develop's gcc wrapper cannot break LTO or inject hardening.
        make "CROSS_CC=/usr/bin/clang" "OPTIONS=$BETAFLIGHT_OPTIONS" \
            "OPTIMISATION_BASE=$MACOS_OPTIMISATION_BASE" "EXTRA_FLAGS=-Wno-error" "$@"
    else
        make "OPTIONS=$BETAFLIGHT_OPTIONS" "$@"
    fi
}

case "${1:-build}" in
    sdk)
        echo "Installing ARM SDK (required for build system, even for SITL)..."
        make arm_sdk_install
        echo "ARM SDK installed successfully."
        ;;
    
    clean)
        echo "Cleaning Betaflight SITL build artifacts..."
        run_make TARGET=SITL clean
        echo "Clean complete."
        ;;
    
    build|"")
        echo "Building Betaflight SITL..."
        echo "  Target: SITL"
        echo "  Gyro/PID rate: ${SITL_RATE_HZ} Hz (must match config.py simulation_rate)"
        echo "  Run-loop delay: ${RUN_LOOP_DELAY_US} us (0 = busy-wait, best lockstep latency)"
        echo "  Output: $BETAFLIGHT_DIR/obj/main/betaflight_SITL.elf"
        echo ""
        
        # Check if ARM SDK is installed (required even for SITL on some systems)
        if [ ! -d "tools/gcc-arm-none-eabi"* ] 2>/dev/null; then
            if ! command -v arm-none-eabi-gcc &> /dev/null; then
                echo "Note: ARM SDK not found. Installing (required for build system)..."
                make arm_sdk_install
            fi
        fi

        if [ ! -d "$BETAFLIGHT_DIR/src/config/configs" ]; then
            echo "Making configs."
            make configs
        fi
        
        # Build SITL target with ENABLE_SIMULATOR_GYROPID_SYNC enabled through OPTIONS.
        # This makes Betaflight pace its gyro/PID loop to incoming FDM packets.
        JOBS=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
        
        # On macOS, we need to create stubs for missing SITL symbols and do a two-pass build
        if [[ "$(uname)" == "Darwin" ]]; then
            STUBS_C="$SCRIPT_DIR/macos_sitl_stubs.c"
            STUBS_O="$BETAFLIGHT_DIR/obj/macos_sitl_stubs.o"
            
            # Create stubs file for macOS (only symbols the SITL Makefile leaves unresolved)
            cat > "$STUBS_C" << 'STUBS_EOF'
/* macOS SITL Stubs - provides missing symbols for Betaflight SITL on macOS */
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

/* Lap-timer PG storage. io/gps.c is compiled for SITL; this config object is not. */
typedef struct { uint8_t gateEnabled; int32_t gateLat, gateLon; uint16_t gateDirection; uint8_t minimumLapTimeSeconds; } gpsLapTimerConfig_t;
gpsLapTimerConfig_t gpsLapTimerConfig_System = {0};

/* Audio stubs */
void audioSetupIO(void) {}
void audioSilence(void) {}
void audioPlayTone(uint16_t frequency) { (void)frequency; }
void audioGenerateWhiteNoise(void) {}

/* Clock/timing stubs */
float clockCyclesToMicrosf(uint32_t cycles) { return (float)cycles / 500.0f; }

/* DMA stubs.
 * 2026.6.1 moved handler-count lookup behind dmaGetHandlerCount(); SITL has no
 * DMA channels (DMA_LAST_HANDLER is DMA_NONE). */
typedef struct { void *dummy; } dmaChannelDescriptor_t;
dmaChannelDescriptor_t dmaDescriptors[16] = {{0}};
int dmaGetHandlerCount(void) { return 0; }

/* serialPinConfig PG storage. SITL sets SERIAL_TRAIT_PIN_CONFIG=0 so
 * serial_pinconfig.c is not compiled, but init still calls serialPinConfig(). */
uint8_t serialPinConfig_System[256] = {0};

/* IO stubs */
typedef void* IO_t;
bool IORead(IO_t io) { (void)io; return false; }

/* Gyro stubs */
bool mpuGyroReadRegister(void *dev, uint8_t reg, uint8_t *data, uint8_t length) {
    (void)dev; (void)reg; (void)length;
    if (data && length > 0) for (uint8_t i = 0; i < length; i++) data[i] = 0;
    return true;
}

/* DShot telemetry stub */
bool useDshotTelemetry = false;
STUBS_EOF
            
            # First build - this will fail at link but compile all objects
            echo "Building objects (first pass)..."
            run_make TARGET=SITL -j"$JOBS" || true
            
            # Compile stubs outside the SITL object tree so they are not mixed into TARGET_OBJS
            echo "Compiling SITL stubs for macOS..."
            mkdir -p "$(dirname "$STUBS_O")"
            /usr/bin/clang -c -O2 -I"$BETAFLIGHT_DIR/src/main" \
                -I"$BETAFLIGHT_DIR/src/platform/SIMULATOR/include" \
                -I"$BETAFLIGHT_DIR/src/platform/SIMULATOR/target/SITL" \
                -o "$STUBS_O" "$STUBS_C"
            
            # Link the Makefile's object list (not every .o under obj/) plus stubs.
            # A raw find also picks up compile-only extras (dma_common, alternate
            # autopilot PGs) that 2026.6.1 leaves in the tree but does not link.
            echo "Linking with stubs..."
            PRINT_MK=$(mktemp)
            printf 'print-sitl-objs:\n\t@echo $(TARGET_OBJS)\n' > "$PRINT_MK"
            OBJS=$(run_make TARGET=SITL -s --no-print-directory -f Makefile -f "$PRINT_MK" print-sitl-objs)
            rm -f "$PRINT_MK"
            if [ -z "$OBJS" ]; then
                echo "Error: failed to read SITL TARGET_OBJS from the Betaflight Makefile"
                rm -f "$STUBS_C"
                exit 1
            fi
            # Use system clang for linking to avoid Nix toolchain compatibility issues
            # -Wl,-no_compact_unwind suppresses "could not create compact unwind" warnings
            # which occur because Betaflight's firmware code doesn't use standard stack frames
            /usr/bin/clang -flto=auto -o "$BETAFLIGHT_DIR/obj/main/betaflight_SITL.elf" \
                $OBJS \
                "$STUBS_O" \
                -lm -lpthread \
                -Wl,-no_compact_unwind \
                -Wl,-map,"$BETAFLIGHT_DIR/obj/main/betaflight_SITL.map"
            
            # Clean up temporary stubs file
            rm -f "$STUBS_C"
        else
            run_make TARGET=SITL -j"$JOBS"
        fi
        
        if [ -f "obj/main/betaflight_SITL.elf" ]; then
            echo ""
            echo "Build successful!"
            echo "Binary: $BETAFLIGHT_DIR/obj/main/betaflight_SITL.elf"
            echo ""
            echo "To run SITL manually:"
            echo "  ./betaflight/obj/main/betaflight_SITL.elf"
            echo ""
            echo "To configure via Betaflight Configurator:"
            echo "  1. Open https://app.betaflight.com"
            echo "  2. Click 'Manual selection' -> 'TCP' -> 'localhost:5761'"
            echo "  3. Click 'Connect'"
        else
            echo "Build failed - binary not found"
            exit 1
        fi
        ;;
    
    debug)
        echo "Building Betaflight SITL with debug symbols..."
        # DEBUG=GDB uses simpler LTO flags that work on macOS
        JOBS=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
        run_make TARGET=SITL DEBUG=GDB -j"$JOBS"
        echo "Debug build complete."
        ;;
    
    *)
        echo "Usage: $0 [build|clean|sdk|debug]"
        echo ""
        echo "Commands:"
        echo "  build   Build SITL target (default)"
        echo "  clean   Clean build artifacts"
        echo "  sdk     Install ARM SDK (required once)"
        echo "  debug   Build with debug symbols"
        exit 1
        ;;
esac
