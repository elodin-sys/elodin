#pragma once
#include <stdint.h>

// C boundary keeps the game (libc++) independent of the host's libstdc++.
// One owner thread per session. The caller copies snapshots to the renderer.
extern "C" {
struct RcJetFlight;
struct RcJetFrame {
    uint64_t tick;
    double dt;
    double world_pos[7]; // xyzw body FLU to ECEF, followed by xyz metres
    double world_vel[6]; // angular, linear
    double site[4]; // latitude, longitude, ellipsoid height, heading
    double airspeed, spool_speed, aero_valid;
    double pilot[4], command[4], control_surfaces[3];
    double status[4]; // armed, FBWA, pilot live, ticks since handover
    double flight_mode[3]; // requested, confirmed and pending (ArduPlane custom_mode IDs)
};

// Optional witness arguments are a pair. Paths are copied during open.
RcJetFlight* rcjet_open(const char* runtime, const char* schema, const char* witness);
bool rcjet_step(RcJetFlight*, RcJetFrame*);
bool rcjet_close(RcJetFlight*);
const char* rcjet_error();
}
