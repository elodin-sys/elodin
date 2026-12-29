// Conversion at the stock SITL JSON interface. Keep it independent of the renderer.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace jet {

using Vec = std::array<double, 3>;
using Controls = std::array<double, 4>;
constexpr double radians = 3.14159265358979323846 / 180.0;
constexpr unsigned rate = 300;

inline double dot(const Vec& a, const Vec& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Project relative to the fixed field origin used by ArduPlane's JSON backend.
// Both hosts use the scenario's ellipsoid height for this simulation datum.
struct Site {
    Vec origin, north, east, down;

    explicit Site(const double* site) {
        const double lat = site[0] * radians, lon = site[1] * radians, h = site[2];
        const double c = std::cos(lat), s = std::sin(lat), x = std::cos(lon), y = std::sin(lon);
        constexpr double e2 = 6.6943799901413165e-3;
        const double n = 6378137.0 / std::sqrt(1.0 - e2 * s * s);
        origin = {(n + h) * c * x, (n + h) * c * y, (n * (1.0 - e2) + h) * s};
        north = {-s * x, -s * y, c};
        east = {-y, x, 0};
        down = {-c * x, -c * y, -s};
    }

    Vec ned(const Vec& v) const { return {dot(v, north), dot(v, east), dot(v, down)}; }

    Vec position(const double* world_pos) const {
        return ned({world_pos[4] - origin[0], world_pos[5] - origin[1], world_pos[6] - origin[2]});
    }

    // Body FLU to ECEF, quaternion xyzw. Project the forward, right and down
    // vectors separately before extracting the aerospace roll, pitch and yaw.
    Vec attitude(const double* q) const {
        const double x = q[0], y = q[1], z = q[2], w = q[3];
        const Vec f = ned({1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)});
        const Vec r = {-2 * (x * y - w * z), 2 * (x * x + z * z) - 1, -2 * (y * z + w * x)};
        const Vec d = {-2 * (x * z + w * y), -2 * (y * z - w * x), 2 * (x * x + y * y) - 1};
        return {std::atan2(dot(r, down), dot(d, down)), std::atan2(-f[2], std::hypot(f[0], f[1])),
                std::atan2(f[1], f[0])};
    }
};

struct Servos {
    uint16_t magic, frame_rate;
    uint32_t frame_count;
    uint16_t pwm[16];
};
static_assert(sizeof(Servos) == 40 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);

// bdx.parm configures output signs. Travel matches ClassDActuators.
inline Controls commands(const Servos& packet) {
    auto surface = [](int pwm, double degrees) {
        return std::clamp((pwm - 1500) / 500.0, -1.0, 1.0) * degrees * radians;
    };
    for (int i = 0; i < 4; ++i)
        if (packet.pwm[i] < 900 || packet.pwm[i] > 2100)
            throw std::runtime_error("invalid ArduPlane servo output");
    return {surface(packet.pwm[1], 25), surface(packet.pwm[0], 25), surface(packet.pwm[3], 30),
            std::clamp((packet.pwm[2] - 1000) / 1000.0, 0.0, 1.0)};
}

} // namespace jet
