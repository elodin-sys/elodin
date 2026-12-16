// Linux session resources. The game, editor and tests close only their own children.
#pragma once

#include <arpa/inet.h>
#include <elf.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace jet {

namespace fs = std::filesystem;

inline int checked(int value, const char* operation) {
    if (value < 0)
        throw std::system_error(errno, std::generic_category(), operation);
    return value;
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

    void launch(const fs::path& cwd, const std::vector<std::string>& args, int io, int log) {
        std::vector<char*> argv;
        for (const auto& a : args)
            argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        const bool keep_path = nix_loader(argv[0]);
        std::vector<char*> env;
        for (char** var = ::environ; *var; ++var)
            if (keep_path || std::string_view(*var).find("LD_LIBRARY_PATH=") != 0)
                env.push_back(*var);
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

struct Udp {
    Fd socket{checked(::socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0), "UDP socket")};
    sockaddr_in remote{};
    std::string port;

    Udp() {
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
        socklen_t n = sizeof(sender);
        ssize_t count;
        do {
            count = recvfrom(socket.fd, data, len, MSG_TRUNC | MSG_DONTWAIT,
                             reinterpret_cast<sockaddr*>(&sender), &n);
        } while (count < 0 && errno == EINTR);
        if (count < 0 && (errno == EWOULDBLOCK || errno == EAGAIN))
            return -1;
        checked(count, "receive UDP");
        if (sender.sin_addr.s_addr != htonl(INADDR_LOOPBACK) ||
            (remote.sin_port && remote.sin_port != sender.sin_port))
            throw std::runtime_error("unexpected SITL peer");
        remote = sender;
        return count;
    }

    void send(const void* data, size_t len) const {
        auto n = sendto(socket.fd, data, len, MSG_NOSIGNAL, reinterpret_cast<const sockaddr*>(&remote),
                        sizeof(remote));
        if (checked(n, "send UDP") != static_cast<int>(len))
            throw std::runtime_error("short SITL datagram");
    }
};

} // namespace jet
