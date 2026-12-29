#include "flight.h"
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

int main(int argc, char** argv)
{
    if (argc != 3 && argc != 5) {
        std::fprintf(stderr, "usage: rc-jet TICKS trace.csv [schema.json trace.witness]\n");
        return 2;
    }
    char* end = nullptr;
    errno = 0;
    const auto n = std::strtoull(argv[1], &end, 10);
    if (!n || errno || *end || argv[1][0] < '0' || argv[1][0] > '9')
        return 2;
    std::unique_ptr<FILE, int (*)(FILE*)> file(std::fopen(argv[2], "w"), fclose);
    if (!file) {
        std::perror(argv[2]);
        return 2;
    }
    auto* flight = rcjet_open(
        std::getenv("RC_JET_RUNTIME"), argc == 5 ? argv[3] : nullptr, argc == 5 ? argv[4] : nullptr);
    if (!flight) {
        std::fprintf(stderr, "%s\n", rcjet_error());
        return 1;
    }
    auto* csv = file.get();
    std::fputs(
        "tick,dt,qx,qy,qz,qw,x,y,z,wx,wy,wz,vx,vy,vz,airspeed,spool,valid,"
        "roll,pitch,throttle,yaw,elevator,aileron,rudder,power,de,da,dr,armed,fbwa,live,elapsed,requested,confirmed,pending,wall_s\n",
        csv);
    RcJetFrame f {};
    auto start = std::chrono::steady_clock::now();
    bool ok = true;
    for (uint64_t i = 0; i < n; ++i) {
        if (!rcjet_step(flight, &f)) {
            ok = false;
            break;
        }
        const double wall
            = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::fprintf(csv, "%llu,%.17g", static_cast<unsigned long long>(f.tick), f.dt);
        auto write = [csv](const auto& values) {
            for (double v : values)
                std::fprintf(csv, ",%.17g", v);
        };
        write(f.world_pos);
        write(f.world_vel);
        std::fprintf(csv, ",%.17g,%.17g,%.17g", f.airspeed, f.spool_speed, f.aero_valid);
        write(f.pilot);
        write(f.command);
        write(f.control_surfaces);
        write(f.status);
        write(f.flight_mode);
        std::fprintf(csv, ",%.9f\n", wall);
    }
    if (!rcjet_close(flight) || !ok) {
        std::fprintf(stderr, "%s\n", rcjet_error());
        return 1;
    }
    if (std::fflush(csv) || std::ferror(csv))
        return 1;
    if (!f.status[2]) {
        std::fprintf(stderr, "Flight ended before FBWA handover\n");
        return 1;
    }
    std::printf("%llu ticks, %.3f s, pilot live for %.2f s\n", n, n * f.dt, f.status[3] * f.dt);
}
