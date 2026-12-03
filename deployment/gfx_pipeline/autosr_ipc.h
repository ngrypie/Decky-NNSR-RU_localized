#pragma once
// Linux Auto SR - Native Bazzite Host Zero-Copy DMA-BUF Unix Socket IPC Protocol
// Transfers Radeon 890M VkDeviceMemory DMA-BUF file descriptors ONCE at swapchain creation
// via SCM_RIGHTS to the native host autosr-dmabuf-daemon (ZERO Distrobox, ZERO memcpy!).

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <pwd.h>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

namespace autosr_ipc {

inline std::string resolve_user_home_dir() {
    if (const char* home = std::getenv("HOME"); home && *home) {
        return std::string(home);
    }
    char buf[1024]{};
    struct passwd pwd{};
    struct passwd* res = nullptr;
    if (getpwuid_r(getuid(), &pwd, buf, sizeof(buf), &res) == 0 && res && res->pw_dir && *res->pw_dir) {
        return std::string(res->pw_dir);
    }
    return "/var/home/bazzite";
}

inline std::string resolve_base_dir() {
    if (const char* base = std::getenv("AUTOSR_BASE_DIR"); base && *base) {
        return std::string(base);
    }
    return resolve_user_home_dir() + "/Linux-Auto-SR";
}

inline std::vector<std::string> candidate_base_dirs() {
    std::vector<std::string> out;
    auto push_unique = [&](const std::string& p) {
        if (p.empty()) return;
        for (const auto& e : out) {
            if (e == p) return;
        }
        out.push_back(p);
    };
    if (const char* base = std::getenv("AUTOSR_BASE_DIR"); base && *base) {
        push_unique(base);
        push_unique(std::string("/run/host") + base);
    }
    std::string home = resolve_user_home_dir();
    if (!home.empty()) {
        std::string b = home + "/Linux-Auto-SR";
        push_unique(b);
        push_unique(std::string("/run/host") + b);
    }
    push_unique("/var/home/bazzite/Linux-Auto-SR");
    push_unique("/run/host/var/home/bazzite/Linux-Auto-SR");
    return out;
}

inline std::string resolve_default_sock_path() {
    if (const char* env = std::getenv("LINUX_AUTOSR_SOCK"); env && *env) {
        return std::string(env);
    }
    return resolve_base_dir() + "/run/autosr.sock";
}

inline std::vector<std::string> candidate_sock_paths() {
    std::vector<std::string> out;
    auto push_unique = [&](const std::string& p) {
        if (p.empty()) return;
        for (const auto& e : out) {
            if (e == p) return;
        }
        out.push_back(p);
    };
    if (const char* env = std::getenv("LINUX_AUTOSR_SOCK"); env && *env) {
        push_unique(env);
    }
    for (const auto& b : candidate_base_dirs()) {
        push_unique(b + "/run/autosr.sock");
    }
    if (const char* xdg = std::getenv("XDG_RUNTIME_DIR"); xdg && *xdg) {
        push_unique(std::string(xdg) + "/autosr.sock");
    }
    return out;
}

inline void set_socket_timeouts_ms(int fd, int timeout_ms) {
    if (fd < 0 || timeout_ms <= 0) return;
    struct timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

constexpr uint32_t IPC_MAGIC = 0x41535232u; // "ASR2"
constexpr uint32_t RING_SLOTS = 5;

struct HandshakeReq {
    uint32_t magic;
    uint32_t src_w;          // 960, 1280, or 1600
    uint32_t src_h;          // 540, 720, or 900
    uint32_t slots;          // 5 (non-blocking coherent ring with explicit RETIRING)
    uint64_t in_slot_stride; // aligned bytes per input slot
    uint64_t out_slot_stride;// aligned bytes per output slot
    uint64_t in_total_bytes; // total DMA-BUF size for input ring
    uint64_t out_total_bytes;// total DMA-BUF size for output ring
};

struct HandshakeAck {
    uint32_t ok;             // 1 = ready, 0 = rejected
    uint32_t r_down;
    uint32_t r_up;
    uint32_t luma_only;
    uint32_t lr_w;
    uint32_t lr_h;
    float in_inv_scale;
    float in_zp;
    float out_scale;
    float out_zp;
};

struct JobMsg {
    uint32_t slot;           // 0..(RING_SLOTS-1), or 0xFFFFFFFF to close cleanly
    uint32_t frame_id;
};

inline bool send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (len > 0) {
        ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        p += n;
        len -= size_t(n);
    }
    return true;
}

inline bool recv_all(int fd, void* buf, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    while (len > 0) {
        ssize_t n = recv(fd, p, len, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        p += n;
        len -= size_t(n);
    }
    return true;
}

inline bool send_handshake_with_fds(int sock, const HandshakeReq& req, int fd_in, int fd_out) {
    struct msghdr msg{};
    struct iovec iov{};
    iov.iov_base = const_cast<HandshakeReq*>(&req);
    iov.iov_len = sizeof(req);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;

    char cbuf[CMSG_SPACE(sizeof(int) * 2)]{};
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof(cbuf);

    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int) * 2);
    int fds[2] = {fd_in, fd_out};
    std::memcpy(CMSG_DATA(cmsg), fds, sizeof(fds));

    ssize_t n = -1;
    do {
        n = sendmsg(sock, &msg, MSG_NOSIGNAL);
    } while (n < 0 && errno == EINTR);
    return n == ssize_t(sizeof(req));
}

inline bool recv_handshake_with_fds(int sock, HandshakeReq& req, int& fd_in, int& fd_out) {
    fd_in = -1;
    fd_out = -1;
    struct msghdr msg{};
    struct iovec iov{};
    iov.iov_base = &req;
    iov.iov_len = sizeof(req);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;

    char cbuf[CMSG_SPACE(sizeof(int) * 8)]{};
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof(cbuf);

    ssize_t n = -1;
    do {
        n = recvmsg(sock, &msg, MSG_CMSG_CLOEXEC);
    } while (n < 0 && errno == EINTR);
    if (n < 0) return false;

    int recvd[16]{};
    int recvd_cnt = 0;
    for (struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS &&
            cmsg->cmsg_len >= CMSG_LEN(sizeof(int))) {
            size_t payload = cmsg->cmsg_len - CMSG_LEN(0);
            size_t nfds = payload / sizeof(int);
            const unsigned char* data = CMSG_DATA(cmsg);
            for (size_t i = 0; i < nfds; ++i) {
                int fd = -1;
                std::memcpy(&fd, data + i * sizeof(int), sizeof(int));
                if (fd >= 0) {
                    if (recvd_cnt < 16) recvd[recvd_cnt++] = fd;
                    else close(fd);
                }
            }
        }
    }

    if (n != ssize_t(sizeof(req)) || (msg.msg_flags & MSG_CTRUNC) || recvd_cnt != 2) {
        for (int i = 0; i < recvd_cnt; ++i) close(recvd[i]);
        return false;
    }

    fd_in = recvd[0];
    fd_out = recvd[1];
    return (fd_in >= 0 && fd_out >= 0);
}

} // namespace autosr_ipc
