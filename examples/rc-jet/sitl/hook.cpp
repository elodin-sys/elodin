// Both the Python world and the packaged C++ host load this exact pre_commit hook.
#include "elodin_step_hook.h"
#include "flight.hpp"
#include "process.hpp"
#include <ardupilotmega/mavlink.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <locale.h>
#include <string>

namespace jet {

using Clock = std::chrono::steady_clock;

// Never infer which rows contain body data from their order in the batch.
double* field(const ElodinStep& step, const char* name, size_t width, bool write = false) {
    for (size_t i = 0; i < step.column_count; ++i) {
        const auto& c = step.columns[i];
        if (c.name && std::strcmp(c.name, name) == 0 && c.row_bytes == width * sizeof(double) &&
            c.data && (!write || c.writable)) {
            auto* data = reinterpret_cast<double*>(c.data);
            if (!write && !std::all_of(data, data + width, [](double v) { return std::isfinite(v); }))
                throw std::runtime_error(std::string("non-finite simulation input ") + name);
            return data;
        }
    }
    throw std::runtime_error(std::string("invalid rc-jet hook field ") + name);
}

struct Columns {
    const double *pos, *vel, *acc, *gyro, *speed, *wind, *site;
    double *command, *pilot, *status, *flight_mode;
    explicit Columns(const ElodinStep& s)
        : pos(field(s, "world_pos", 7)), vel(field(s, "world_vel", 6)),
          acc(field(s, "specific_force", 3)), gyro(field(s, "gyro", 3)), speed(field(s, "airspeed", 1)),
          wind(field(s, "wind", 3)), site(field(s, "site", 4)), command(field(s, "command", 4, true)),
          pilot(field(s, "pilot", 4, true)), status(field(s, "status", 4, true)),
          flight_mode(field(s, "flight_mode", 3, true)) {}
};

// These are ArduPlane custom_mode IDs, independent of the physical switch order.
// RC8 selects slots 1, 4 and 6 in the single aircraft profile.
int switch_pwm(int mode) {
    switch (mode) {
    case PLANE_MODE_MANUAL: return 1000;
    case PLANE_MODE_FLY_BY_WIRE_A: return 1500;
    case PLANE_MODE_ACRO: return 1900;
    default: throw std::runtime_error("unsupported controller mode " + std::to_string(mode));
    }
}

// Each SITL process starts with a fresh, writable working directory. Its
// parameters, logs and storage never touch the installation or another run.
struct RunDirectory {
    fs::path dir;
    const bool keep = std::getenv("ELODIN_RC_JET_LOG_DIR") != nullptr;

    RunDirectory() {
        const auto base =
            keep ? fs::absolute(std::getenv("ELODIN_RC_JET_LOG_DIR")) : fs::temp_directory_path();
        fs::create_directories(base);
        std::string pattern = (base / "rc-jet-XXXXXX").string();
        if (!mkdtemp(pattern.data()))
            throw std::system_error(errno, std::generic_category(), "create session directory");
        dir = pattern;
        std::fprintf(stderr, "[rc-jet] SITL session %s\n", dir.c_str());
    }

    ~RunDirectory() {
        std::error_code ignored;
        if (!keep)
            fs::remove_all(dir, ignored);
    }
};

// Unreal may select a locale with a decimal comma. JSON numbers always use '.'.
struct NumericLocale {
    locale_t english = newlocale(LC_NUMERIC_MASK, "C", nullptr);
    locale_t previous = uselocale(english);
    ~NumericLocale() {
        uselocale(previous);
        if (english)
            freelocale(english);
    }
};

struct Flight {
    RunDirectory work;
    Udp physics, mav;
    Fd controller;
    Child input, plane;
    Site frame;
    Servos servos{};
    bool got_frame = false, armed = false, arm_ack = false, live = false;
    int requested = PLANE_MODE_MANUAL, confirmed = -1;
    uint64_t requested_at = 0;
    uint64_t tick = 0, ticks_live = 0, heartbeat = 0;
    mavlink_message_t parser{};
    mavlink_status_t rx{}, tx{};
    std::string last_message;
    std::array<char, 1200> json{};
    int size = 0;

    explicit Flight(const Columns& c) : frame(c.site) {
        const char* runtime = std::getenv("RC_JET_RUNTIME");
        if (!runtime || !*runtime)
            throw std::runtime_error("set RC_JET_RUNTIME to the staged SITL directory");
        const auto root = fs::absolute(runtime);
        const auto ap = root / "bin/arduplane", stick = root / "bin/rc-jet-controller",
                   parm = root / "bdx.parm";
        checked(access(ap.c_str(), X_OK), "arduplane");
        checked(access(stick.c_str(), X_OK), "rc-jet-controller");
        checked(access(parm.c_str(), R_OK), "bdx.parm");
        int pair[2];
        checked(socketpair(AF_UNIX, SOCK_STREAM, 0, pair), "controller socket");
        controller.fd = pair[0];
        Fd peer(pair[1]);
        set_cloexec(controller.fd);
        set_cloexec(peer.fd);
        disable_sigpipe(controller.fd);
        Fd log(
            checked(open((work.dir / "sitl.log").c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0600), "log"));
        char home[160];
        std::snprintf(home, sizeof(home), "%.9f,%.9f,%.5f,%.5f", c.site[0], c.site[1], c.site[2],
                      c.site[3]);
        // Disable unused listening UARTs. Only the two host-owned UDP sockets
        // above receive data. Pacing belongs to the Elodin or Unreal host.
        plane.launch(work.dir,
                     {ap.string(),
                      "--model",
                      "JSON:127.0.0.1",
                      "--sim-port-out",
                      physics.port,
                      "--home",
                      home,
                      "--speedup",
                      "100",
                      "--serial0",
                      "udpclient:127.0.0.1:" + mav.port,
                      "--serial1",
                      "none",
                      "--serial2",
                      "none",
                      "--serial5",
                      "none",
                      "--serial6",
                      "none",
                      "--serial7",
                      "none",
                      "--serial8",
                      "none",
                      "--rc-in-port",
                      "0",
                      "--irlock-port",
                      "0",
                      "-w",
                      "--defaults",
                      parm.string()},
                     log.fd, log.fd);
        // On macOS (no PR_SET_PDEATHSIG), the controller reaps an orphaned arduplane if the host crashes.
        std::vector<std::string> controller_env;
#ifdef __APPLE__
        controller_env.push_back("ELODIN_RC_JET_PEER_PID=" + std::to_string(plane.pid));
#endif
        input.launch(work.dir, {stick.string()}, peer.fd, log.fd, controller_env);
    }

    void request_mode(int mode) {
        if (mode != requested) {
            requested = mode;
            requested_at = tick;
        }
    }

    Controls sticks() {
        if (send(controller.fd, &ticks_live, sizeof(ticks_live), send_flags) != sizeof(ticks_live))
            throw std::runtime_error("controller disconnected");
        // Four little-endian f64 sticks followed by one discrete mode byte.
        // Do not receive into a padded C++ struct.
        std::array<uint8_t, sizeof(Controls) + 1> reply;
        size_t offset = 0;
        while (offset < reply.size()) {
            if (!readable(controller.fd, 500))
                throw std::runtime_error("controller response timeout");
            const auto n = recv(controller.fd, reply.data() + offset, reply.size() - offset, 0);
            if (n <= 0)
                throw std::runtime_error("controller exited");
            offset += n;
        }
        Controls pilot;
        std::memcpy(pilot.data(), reply.data(), sizeof(pilot));
        for (const double v : pilot)
            if (!std::isfinite(v) || std::abs(v) > 1)
                throw std::runtime_error("invalid controller value");
        if (pilot[2] < 0)
            throw std::runtime_error("invalid throttle");
        request_mode(reply.back());
        return pilot;
    }

    void transmit(const mavlink_message_t& m) {
        uint8_t out[MAVLINK_MAX_PACKET_LEN];
        const size_t length = mavlink_msg_to_send_buffer(out, &m);
        mav.send(out, length);
    }

    void telemetry() {
        uint8_t bytes[8192];
        mavlink_message_t m{};
        mavlink_status_t status{};
        for (;;) {
            const auto n = mav.receive(bytes, sizeof(bytes));
            if (n < 0)
                break;
            if (n > static_cast<ssize_t>(sizeof(bytes)))
                throw std::runtime_error("oversized MAVLink datagram");
            for (ssize_t i = 0; i < n; ++i) {
                if (mavlink_frame_char_buffer(&parser, &rx, bytes[i], &m, &status) !=
                        MAVLINK_FRAMING_OK ||
                    m.sysid != 1 || m.compid != MAV_COMP_ID_AUTOPILOT1)
                    continue;
                if (m.msgid == MAVLINK_MSG_ID_HEARTBEAT) {
                    heartbeat = tick;
                    armed = mavlink_msg_heartbeat_get_base_mode(&m) & MAV_MODE_FLAG_SAFETY_ARMED;
                    const auto mode = mavlink_msg_heartbeat_get_custom_mode(&m);
                    if (live && !armed)
                        throw std::runtime_error("ArduPlane disarmed in flight: " + last_message);
                    if ((live || armed) && mode != PLANE_MODE_FLY_BY_WIRE_A &&
                        mode != PLANE_MODE_ACRO && mode != PLANE_MODE_MANUAL)
                        throw std::runtime_error("unexpected ArduPlane mode " + std::to_string(mode));
                    confirmed = static_cast<int>(mode);
                } else if (m.msgid == MAVLINK_MSG_ID_COMMAND_ACK &&
                           mavlink_msg_command_ack_get_command(&m) == MAV_CMD_COMPONENT_ARM_DISARM) {
                    arm_ack = mavlink_msg_command_ack_get_result(&m) == MAV_RESULT_ACCEPTED;
                } else if (m.msgid == MAVLINK_MSG_ID_STATUSTEXT) {
                    char text[51]{};
                    mavlink_msg_statustext_get_text(&m, text);
                    last_message = text;
                    std::fprintf(stderr, "[rc-jet %llu] %s\n", static_cast<unsigned long long>(tick),
                                 text);
                }
            }
        }
        if (mav.remote.sin_port && tick % rate == 0) {
            mavlink_msg_heartbeat_pack_status(255, MAV_COMP_ID_MISSIONPLANNER, &tx, &m, MAV_TYPE_GCS,
                                              MAV_AUTOPILOT_INVALID, 0, 0, MAV_STATE_ACTIVE);
            transmit(m);
            if (confirmed == PLANE_MODE_FLY_BY_WIRE_A && !armed && !live && tick >= 25 * rate) {
                // Ordinary arm request with all normal ArduPlane checks enabled.
                mavlink_msg_command_long_pack_status(
                    255, MAV_COMP_ID_MISSIONPLANNER, &tx, &m, 1, MAV_COMP_ID_AUTOPILOT1,
                    MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0);
                transmit(m);
            }
        }
        if (live && tick - heartbeat > 3 * rate)
            throw std::runtime_error("lost ArduPlane heartbeat: " + last_message);
        if (!live && tick > 45 * rate)
            throw std::runtime_error("ArduPlane failed to arm in FBWA: " + last_message);
    }

    // SITL repeats its request after 1 s. A paused game may have several
    // copies queued before this tick sends its reply. Ignore those copies.
    // Retry once only if the simulator is still waiting after a fresh timeout.
    void receive_servos() {
        const auto start = Clock::now();
        const auto deadline = start + std::chrono::seconds(got_frame ? 2 : 15);
        bool retried = false;
        while (Clock::now() < deadline) {
            if (!readable(physics.socket.fd, 100)) {
                if (plane.exited())
                    throw std::runtime_error("ArduPlane process exited");
                continue;
            }
            Servos next{};
            if (physics.receive(&next, sizeof(next)) != sizeof(next) || next.magic != 18458)
                throw std::runtime_error("expected stock 16-channel JSON servo packet");
            if (got_frame && next.frame_count == servos.frame_count) {
                if (!retried && Clock::now() - start > std::chrono::milliseconds(500)) {
                    physics.send(json.data(), size);
                    retried = true;
                }
                continue;
            }
            if (got_frame && next.frame_count != servos.frame_count + 1u)
                throw std::runtime_error("SITL frame counter discontinuity");
            got_frame = true;
            servos = next;
            return;
        }
        throw std::runtime_error("ArduPlane JSON timeout: " + last_message);
    }

    void step(const Columns& c) {
        if (input.exited())
            throw std::runtime_error("controller process exited");
        if (!got_frame)
            receive_servos();
        telemetry();
        // Both the ACK and armed heartbeat must arrive before the first request.
        const bool fbwa = confirmed == PLANE_MODE_FLY_BY_WIRE_A;
        live = live || (armed && arm_ack && fbwa);
        // Hold MANUAL against solved trim while the estimator aligns, then
        // select FBWA two seconds before ordinary arming. The pilot owns RC8
        // only after the armed FBWA handover.
        if (!live && tick >= 23 * rate)
            request_mode(PLANE_MODE_FLY_BY_WIRE_A);
        const auto pilot = live ? sticks() : Controls{};
        // RC switch debounce and the 1 Hz heartbeat delay confirmation.
        // A tap can be overtaken by another request before either is reported.
        if (live && requested != confirmed && tick - requested_at > 3 * rate)
            throw std::runtime_error("ArduPlane mode request " + std::to_string(requested) +
                                     " not confirmed, observed " + std::to_string(confirmed) +
                                     ": " + last_message);
        if (live && !ticks_live) {
            std::fprintf(stderr, "[rc-jet] ArduPlane armed in FBWA, controller ready at tick %llu\n",
                         static_cast<unsigned long long>(tick));
        }
        std::copy(pilot.begin(), pilot.end(), c.pilot);
        const auto p = frame.position(c.pos);
        const auto e = frame.attitude(c.pos);
        const auto v = frame.ned({c.vel[3], c.vel[4], c.vel[5]});
        const auto w = frame.ned({c.wind[0], c.wind[1], c.wind[2]});
        // FLU body vectors -> FRD, ECEF -> NED. The first sample has already
        // advanced one physical step.
        size = std::snprintf(json.data(), json.size(),
                             "\n{\"timestamp\":%.9f,\"imu\":{\"gyro\":[%.12g,%.12g,%.12g],"
                             "\"accel_body\":[%.12g,%.12g,%.12g]},\"position\":[%.12g,%.12g,%.12g],"
                             "\"attitude\":[%.12g,%.12g,%.12g],\"velocity\":[%.12g,%.12g,%.12g],"
                             "\"airspeed\":%.12g,\"velocity_wind\":[%.12g,%.12g,%.12g],"
                             "\"rc\":{\"rc_1\":%ld,\"rc_2\":%ld,\"rc_3\":%ld,\"rc_4\":%ld,"
                             "\"rc_5\":1000,\"rc_6\":1000,\"rc_7\":1000,\"rc_8\":%d}}\n",
                             (tick + 1) * 0.003333333, c.gyro[0], -c.gyro[1], -c.gyro[2], c.acc[0],
                             -c.acc[1], -c.acc[2], p[0], p[1], p[2], e[0], e[1], e[2], v[0], v[1], v[2],
                             *c.speed, w[0], w[1], w[2], std::lround(1500 + 500 * pilot[0]),
                             std::lround(1500 - 500 * pilot[1]), std::lround(1000 + 1000 * pilot[2]),
                             std::lround(1500 + 500 * pilot[3]), switch_pwm(requested));
        if (size <= 0 || size >= static_cast<int>(json.size()))
            throw std::runtime_error("JSON encoding failed");
        physics.send(json.data(), size);
        receive_servos();
        // Boot at the model's solved trim. The first armed command belongs to
        // the following physics tick, just like every later command.
        if (live) {
            const auto output = commands(servos);
            std::copy(output.begin(), output.end(), c.command);
        }
        c.status[0] = armed;
        c.status[1] = fbwa;
        c.status[2] = live;
        c.status[3] = static_cast<double>(ticks_live);
        c.flight_mode[0] = requested;
        c.flight_mode[1] = confirmed;
        c.flight_mode[2] = requested != confirmed;
        ++tick;
        if (live)
            ++ticks_live;
    }
};

template <class F> int run(const ElodinStep* s, F fn) {
    if (!s)
        return 1;
    try {
        if (!s->columns || s->abi_version != ELODIN_STEP_HOOK_ABI_VERSION || s->rows != 1 ||
            s->row_start != 0 || s->row_end != 1)
            throw std::runtime_error("rc-jet requires a single flight row");
        NumericLocale locale;
        fn(Columns(*s));
        return 0;
    } catch (const std::exception& error) {
        if (s->error && s->error_capacity)
            std::snprintf(s->error, s->error_capacity, "%s", error.what());
        return 1;
    }
}
} // namespace jet

extern "C" int32_t rc_jet_step_init(const ElodinStep* s, void** state) {
    if (!state)
        return 1;
    return jet::run(s, [state](const jet::Columns& fields) { *state = new jet::Flight(fields); });
}

extern "C" int32_t rc_jet_step(const ElodinStep* s) {
    return jet::run(s, [s](const jet::Columns& fields) {
        if (!s->state)
            throw std::runtime_error("rc-jet hook was not initialized");
        static_cast<jet::Flight*>(s->state)->step(fields);
    });
}

extern "C" void rc_jet_step_destroy(void* state) {
    delete static_cast<jet::Flight*>(state);
}
