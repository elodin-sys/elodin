// Portable POSIX session resources (Linux + macOS). Close only this session's children.
#pragma once

#include <arpa/inet.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef __linux__
#include <elf.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#elif defined(__APPLE__)
#include <crt_externs.h>
#include <spawn.h>
#include <sys/event.h>
#else
#error "Unsupported platform for RC Jet SITL process management"
#endif

#include <cerrno>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace jet {

namespace fs = std::filesystem;

#ifdef MSG_NOSIGNAL
constexpr int send_flags = MSG_NOSIGNAL;
#else
constexpr int send_flags = 0;
#endif

inline int checked(int value, const char* operation) {
    if (value < 0)
        throw std::system_error(errno, std::generic_category(), operation);
    return value;
}

inline void set_cloexec(int fd) {
    const int flags = checked(fcntl(fd, F_GETFD), "F_GETFD");
    checked(fcntl(fd, F_SETFD, flags | FD_CLOEXEC), "F_SETFD");
}

inline void disable_sigpipe(int fd) {
#ifdef SO_NOSIGPIPE
    int one = 1;
    checked(setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)), "SO_NOSIGPIPE");
#else
    (void)fd;
#endif
}

struct Fd {
    int fd;
    explicit Fd(int value = -1) : fd(value) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() {
        if (fd >= 0)
            ::close(fd);
    }
};

inline bool readable(int fd, int timeout_ms) {
    pollfd event{fd, POLLIN, 0};
    int n;
    do {
        n = poll(&event, 1, timeout_ms);
    } while (n < 0 && errno == EINTR);
    return checked(n, "poll") > 0;
}

#ifdef __linux__
// The editor can supply its Nix glibc in LD_LIBRARY_PATH. Mixing it with the
// system loader used by packaged Linux binaries breaks both children. Retain
// the shell path for Nix-built children, identified by their ELF interpreter.
inline bool nix_loader(const char* executable) {
    Fd binary(checked(open(executable, O_RDONLY | O_CLOEXEC), "open SITL executable"));
    Elf64_Ehdr header{};
    if (pread(binary.fd, &header, sizeof(header), 0) != sizeof(header) ||
        header.e_phentsize != sizeof(Elf64_Phdr))
        return false;
    for (unsigned i = 0; i < header.e_phnum; ++i) {
        Elf64_Phdr segment{};
        if (pread(binary.fd, &segment, sizeof(segment), header.e_phoff + i * sizeof(segment)) !=
            sizeof(segment))
            break;
        if (segment.p_type == PT_INTERP) {
            char prefix[11];
            return pread(binary.fd, prefix, sizeof(prefix), segment.p_offset) == sizeof(prefix) &&
                   std::string_view(prefix, sizeof(prefix)) == "/nix/store/";
        }
    }
    return false;
}

struct Child {
    Fd handle;
    pid_t pid = -1;

    void launch(const fs::path& cwd, const std::vector<std::string>& args, int io, int log,
                const std::vector<std::string>& extra_env = {}) {
        std::vector<char*> argv;
        for (const auto& a : args)
            argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        const bool keep_path = nix_loader(argv[0]);
        std::vector<char*> env;
        for (char** var = ::environ; *var; ++var)
            if (keep_path || std::string_view(*var).find("LD_LIBRARY_PATH=") != 0)
                env.push_back(*var);
        for (const auto& entry : extra_env)
            env.push_back(const_cast<char*>(entry.c_str()));
        env.push_back(nullptr);
        // Build all buffers in the parent. The child's execve environment is
        // private and preserves DISPLAY, XAUTHORITY and the selected script.
        const char* directory = cwd.c_str();
        char* const* arguments = argv.data();
        char* const* environment = env.data();
        const pid_t parent = getpid();
        pid = checked(fork(), "fork");
        if (pid == 0) {
            // Only async-signal-safe operations between fork and exec. Parent
            // death also covers abrupt host exits that skip hook destruction.
            if (prctl(PR_SET_PDEATHSIG, SIGKILL) || getppid() != parent || chdir(directory) ||
                dup2(io, STDIN_FILENO) < 0 || dup2(io, STDOUT_FILENO) < 0 ||
                dup2(log, STDERR_FILENO) < 0)
                _exit(126);
            // Engine file handles and other sessions' sockets must not escape.
            if (syscall(SYS_close_range, 3u, ~0u, 0u) < 0)
                _exit(126);
            sigset_t empty;
            sigemptyset(&empty);
            sigprocmask(SIG_SETMASK, &empty, nullptr);
            execve(arguments[0], arguments, environment);
            _exit(127);
        }
        handle.fd = static_cast<int>(syscall(SYS_pidfd_open, pid, 0));
        if (handle.fd < 0) {
            const int error = errno;
            if (waitpid(pid, nullptr, WNOHANG) == 0) {
                kill(pid, SIGKILL);
                waitpid(pid, nullptr, 0);
            }
            throw std::system_error(error, std::generic_category(), "pidfd_open child");
        }
    }

    bool exited() const { return handle.fd >= 0 && readable(handle.fd, 0); }

    ~Child() {
        if (handle.fd < 0)
            return;
        // Unreal may reap SIGCHLD. pidfds still refer to the original processes,
        // even when the kernel has already reused the numeric child PID.
        syscall(SYS_pidfd_send_signal, handle.fd, SIGTERM, nullptr, 0);
        pollfd event{handle.fd, POLLIN, 0};
        if (poll(&event, 1, 250) <= 0)
            syscall(SYS_pidfd_send_signal, handle.fd, SIGKILL, nullptr, 0);
        while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
        }
    }
};
#elif defined(__APPLE__)
struct SpawnActions {
    posix_spawn_file_actions_t raw{};
    SpawnActions() {
        if (int rc = posix_spawn_file_actions_init(&raw))
            throw std::system_error(rc, std::generic_category(), "posix_spawn_file_actions_init");
    }
    ~SpawnActions() { posix_spawn_file_actions_destroy(&raw); }
    SpawnActions(const SpawnActions&) = delete;
    SpawnActions& operator=(const SpawnActions&) = delete;
};

struct SpawnAttr {
    posix_spawnattr_t raw{};
    SpawnAttr() {
        if (int rc = posix_spawnattr_init(&raw))
            throw std::system_error(rc, std::generic_category(), "posix_spawnattr_init");
    }
    ~SpawnAttr() { posix_spawnattr_destroy(&raw); }
    SpawnAttr(const SpawnAttr&) = delete;
    SpawnAttr& operator=(const SpawnAttr&) = delete;
};

struct Child {
    Fd kq;
    pid_t pid = -1;
    mutable bool done = false;

    void launch(const fs::path& cwd, const std::vector<std::string>& args, int io, int log,
                const std::vector<std::string>& extra_env = {}) {
        std::vector<char*> argv;
        for (const auto& a : args)
            argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        std::vector<char*> env;
        for (char** var = *_NSGetEnviron(); var && *var; ++var) {
            std::string_view entry(*var);
            if (entry.rfind("DYLD_LIBRARY_PATH=", 0) != 0 &&
                entry.rfind("DYLD_FALLBACK_LIBRARY_PATH=", 0) != 0 &&
                entry.rfind("ELODIN_RC_JET_PEER_PID=", 0) != 0)
                env.push_back(*var);
        }
        for (const auto& entry : extra_env)
            env.push_back(const_cast<char*>(entry.c_str()));
        env.push_back(nullptr);

        SpawnActions actions;
        auto check_spawn = [](int rc, const char* op) {
            if (rc)
                throw std::system_error(rc, std::generic_category(), op);
        };
        check_spawn(posix_spawn_file_actions_addchdir_np(&actions.raw, cwd.c_str()), "spawn chdir");
        check_spawn(posix_spawn_file_actions_adddup2(&actions.raw, io, STDIN_FILENO), "spawn stdin");
        check_spawn(posix_spawn_file_actions_adddup2(&actions.raw, io, STDOUT_FILENO),
                    "spawn stdout");
        check_spawn(posix_spawn_file_actions_adddup2(&actions.raw, log, STDERR_FILENO),
                    "spawn stderr");

        SpawnAttr attr;
        sigset_t empty, defaults;
        sigemptyset(&empty);
        sigemptyset(&defaults);
        sigaddset(&defaults, SIGCHLD);
        check_spawn(posix_spawnattr_setsigmask(&attr.raw, &empty), "spawn sigmask");
        check_spawn(posix_spawnattr_setsigdefault(&attr.raw, &defaults), "spawn sigdefault");
        check_spawn(
            posix_spawnattr_setflags(&attr.raw, POSIX_SPAWN_CLOEXEC_DEFAULT |
                                                    POSIX_SPAWN_SETSIGMASK |
                                                    POSIX_SPAWN_SETSIGDEF),
            "spawn flags");

        kq.fd = checked(kqueue(), "kqueue");
        set_cloexec(kq.fd);

        check_spawn(posix_spawn(&pid, argv[0], &actions.raw, &attr.raw, argv.data(), env.data()),
                    "posix_spawn");

        struct kevent ev{};
        EV_SET(&ev, static_cast<uintptr_t>(pid), EVFILT_PROC, EV_ADD | EV_ONESHOT, NOTE_EXIT, 0,
               nullptr);
        if (kevent(kq.fd, &ev, 1, nullptr, 0, nullptr) < 0) {
            if (errno == ESRCH) {
                done = true;
            } else {
                const int error = errno;
                kill(pid, SIGKILL);
                while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
                }
                pid = -1;
                throw std::system_error(error, std::generic_category(), "kevent EVFILT_PROC");
            }
        }
    }

    bool exited() const noexcept {
        if (done)
            return true;
        if (kq.fd < 0)
            return false;
        struct kevent ev{};
        timespec zero{0, 0};
        int n;
        do {
            n = kevent(kq.fd, nullptr, 0, &ev, 1, &zero);
        } while (n < 0 && errno == EINTR);
        if (n > 0)
            done = true;
        return done;
    }

    ~Child() noexcept {
        if (pid <= 0)
            return;
        if (!exited()) {
            kill(pid, SIGTERM);
            struct kevent ev{};
            timespec wait_term{0, 250 * 1000 * 1000};
            int n = 0;
            if (kq.fd >= 0) {
                do {
                    n = kevent(kq.fd, nullptr, 0, &ev, 1, &wait_term);
                } while (n < 0 && errno == EINTR);
            }
            if (n <= 0) {
                kill(pid, SIGKILL);
                if (kq.fd >= 0) {
                    timespec wait_kill{2, 0};
                    do {
                        n = kevent(kq.fd, nullptr, 0, &ev, 1, &wait_kill);
                    } while (n < 0 && errno == EINTR);
                }
            }
        }
        while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
        }
    }
};
#endif

struct Udp {
    Fd socket{checked(::socket(AF_INET, SOCK_DGRAM, 0), "UDP socket")};
    sockaddr_in remote{};
    std::string port;

    Udp() {
        set_cloexec(socket.fd);
        disable_sigpipe(socket.fd);
        sockaddr_in local{};
        local.sin_family = AF_INET;
        local.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t n = sizeof(local);
        checked(bind(socket.fd, reinterpret_cast<sockaddr*>(&local), n), "bind loopback");
        checked(getsockname(socket.fd, reinterpret_cast<sockaddr*>(&local), &n), "UDP port");
        port = std::to_string(ntohs(local.sin_port));
    }

    ssize_t receive(void* data, size_t len) {
        sockaddr_in sender{};
        iovec iov{data, len};
        msghdr msg{};
        msg.msg_name = &sender;
        msg.msg_namelen = sizeof(sender);
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        ssize_t count;
        do {
            msg.msg_namelen = sizeof(sender);
            msg.msg_flags = 0;
            count = recvmsg(socket.fd, &msg, MSG_DONTWAIT);
        } while (count < 0 && errno == EINTR);
        if (count < 0 && (errno == EWOULDBLOCK || errno == EAGAIN))
            return -1;
        if (count < 0)
            throw std::system_error(errno, std::generic_category(), "receive UDP");
        if (msg.msg_flags & MSG_TRUNC)
            throw std::runtime_error("oversized SITL datagram");
        if (sender.sin_addr.s_addr != htonl(INADDR_LOOPBACK) ||
            (remote.sin_port && remote.sin_port != sender.sin_port))
            throw std::runtime_error("unexpected SITL peer");
        remote = sender;
        return count;
    }

    void send(const void* data, size_t len) const {
        const auto n = sendto(socket.fd, data, len, send_flags,
                              reinterpret_cast<const sockaddr*>(&remote), sizeof(remote));
        if (n < 0)
            throw std::system_error(errno, std::generic_category(), "send UDP");
        if (static_cast<size_t>(n) != len)
            throw std::runtime_error("short SITL datagram");
    }
};

} // namespace jet
