// npu_load_client.cpp — headless-генератор нагрузки на autosr-dmabuf-daemon.
// Гоняет NPU-инференс в tighter-цикле БЕЗ Vulkan/X11/игры, чтобы проверить,
// замедляет ли сама активность NPU другие процессы (конкуренция за SoC/память).
// buffers: /dev/dma_heap/system (DMA-BUF), fallback memfd.
//
// usage: npu_load_client [seconds]   (0 = бесконечно, стоп по SIGINT)
#include "autosr_ipc.h"

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <linux/dma-heap.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <algorithm>

using autosr_ipc::RING_SLOTS;
using autosr_ipc::IPC_MAGIC;
using autosr_ipc::HandshakeReq;
using autosr_ipc::HandshakeAck;
using autosr_ipc::JobMsg;

static constexpr uint32_t LR_W = 1280, LR_H = 720;
static constexpr uint32_t S2D_W = 640, S2D_H = 360;
static constexpr size_t IN_SLOT_BYTES = 12ULL * S2D_W * S2D_H;   // 2,764,800
static constexpr size_t OUT_SLOT_BYTES = 27ULL * S2D_W * S2D_H;  // 6,220,800

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int) { g_stop = 1; }

static size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

// Пытается выделить DMA-BUF через /dev/dma_heap/system; fallback — memfd.
static int alloc_heap_buf(size_t bytes, bool& is_dmabuf) {
    int heap = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    if (heap >= 0) {
        struct dma_heap_allocation_data alloc{};
        alloc.len = bytes;
        alloc.fd_flags = O_RDONLY | O_CLOEXEC;
        if (ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &alloc) == 0 && alloc.fd >= 0) {
            close(heap);
            is_dmabuf = true;
            return alloc.fd;
        }
        close(heap);
    }
    int fd = memfd_create("npu_load", MFD_CLOEXEC);
    if (fd < 0 || ftruncate(fd, static_cast<off_t>(bytes)) != 0) {
        if (fd >= 0) close(fd);
        return -1;
    }
    is_dmabuf = false;
    return fd;
}

int main(int argc, char** argv) {
    double secs = (argc > 1) ? atof(argv[1]) : 0.0;
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    signal(SIGPIPE, SIG_IGN);

    const size_t in_stride = align_up(IN_SLOT_BYTES, 4096);
    const size_t out_stride = align_up(OUT_SLOT_BYTES, 4096);
    const size_t in_total = in_stride * RING_SLOTS;
    const size_t out_total = out_stride * RING_SLOTS;

    bool in_is_db = false, out_is_db = false;
    int fd_in = alloc_heap_buf(in_total, in_is_db);
    int fd_out = alloc_heap_buf(out_total, out_is_db);
    if (fd_in < 0 || fd_out < 0) {
        std::fprintf(stderr, "[LOAD] alloc failed: %s\n", strerror(errno));
        return 1;
    }
    void* map_in = mmap(nullptr, in_total, PROT_READ | PROT_WRITE, MAP_SHARED, fd_in, 0);
    void* map_out = mmap(nullptr, out_total, PROT_READ | PROT_WRITE, MAP_SHARED, fd_out, 0);
    if (map_in == MAP_FAILED || map_out == MAP_FAILED) {
        std::fprintf(stderr, "[LOAD] mmap failed: %s\n", strerror(errno));
        return 1;
    }
    std::memset(map_in, 128, in_total);
    std::memset(map_out, 0, out_total);
    std::printf("[LOAD] buffers: in=%s out=%s total_in=%zu total_out=%zu\n",
                in_is_db ? "dma_heap" : "memfd", out_is_db ? "dma_heap" : "memfd", in_total, out_total);
    std::fflush(stdout);

    // Подключение к демону
    int sock = -1;
    for (const auto& sp : autosr_ipc::candidate_sock_paths()) {
        sock = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (sock < 0) continue;
        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, sp.c_str(), sizeof(addr.sun_path) - 1);
        if (connect(sock, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0) break;
        close(sock);
        sock = -1;
    }
    if (sock < 0) {
        std::fprintf(stderr, "[LOAD] cannot connect daemon: %s\n", strerror(errno));
        return 1;
    }
    autosr_ipc::set_socket_timeouts_ms(sock, 2000);

    HandshakeReq req{};
    req.magic = IPC_MAGIC;
    req.src_w = LR_W;
    req.src_h = LR_H;
    req.slots = RING_SLOTS;
    req.in_slot_stride = in_stride;
    req.out_slot_stride = out_stride;
    req.in_total_bytes = in_total;
    req.out_total_bytes = out_total;

    HandshakeAck ack{};
    if (!autosr_ipc::send_handshake_with_fds(sock, req, fd_in, fd_out) ||
        !autosr_ipc::recv_all(sock, &ack, sizeof(ack)) || ack.ok != 1) {
        std::fprintf(stderr, "[LOAD] handshake rejected (ok=%u)\n", ack.ok);
        return 1;
    }
    std::printf("[LOAD] handshake OK (r_down=%u r_up=%u lr=%ux%u luma_only=%u)\n",
                ack.r_down, ack.r_up, ack.lr_w, ack.lr_h, ack.luma_only);
    std::fflush(stdout);

    // Tight-цикл: job -> daemon Run (~8ms) -> ответ. NPU занят ~100%.
    std::vector<double> lats;
    lats.reserve(1 << 16);
    uint64_t fid = 0;
    const auto t_start = std::chrono::steady_clock::now();
    auto t_report = t_start;
    uint64_t rep_frames = 0;
    double rep_min = 1e9, rep_max = 0, rep_sum = 0;

    while (!g_stop) {
        if (secs > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() >= secs)
            break;
        for (uint32_t s = 0; s < RING_SLOTS && !g_stop; ++s) {
            JobMsg job{s, uint32_t(++fid)};
            auto t0 = std::chrono::steady_clock::now();
            if (!autosr_ipc::send_all(sock, &job, sizeof(job)) ||
                !autosr_ipc::recv_all(sock, &job, sizeof(job))) {
                std::fprintf(stderr, "[LOAD] IPC lost: %s\n", strerror(errno));
                goto done;
            }
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (lats.size() < lats.capacity()) lats.push_back(ms);
            ++rep_frames;
            rep_sum += ms;
            rep_min = std::min(rep_min, ms);
            rep_max = std::max(rep_max, ms);
        }
        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - t_report).count() >= 3.0) {
            double el = std::chrono::duration<double>(now - t_report).count();
            std::printf("[LOAD] %6.2f fps  lat min/avg/max = %.2f/%.2f/%.2f ms\n",
                        rep_frames / el, rep_min, rep_sum / std::max<uint64_t>(rep_frames, 1), rep_max);
            std::fflush(stdout);
            t_report = now;
            rep_frames = 0; rep_sum = 0; rep_min = 1e9; rep_max = 0;
        }
    }
done:
    {
        JobMsg bye{0xFFFFFFFFu, 0};
        autosr_ipc::send_all(sock, &bye, sizeof(bye));
    }
    close(sock);
    if (!lats.empty()) {
        std::sort(lats.begin(), lats.end());
        auto pct = [&](double q) { return lats[size_t(q * (lats.size() - 1))]; };
        double sum = 0;
        for (double v : lats) sum += v;
        std::printf("[LOAD] TOTAL %zu jobs  avg=%.2f  p50=%.2f  p95=%.2f  p99=%.2f ms\n",
                    lats.size(), sum / lats.size(), pct(0.50), pct(0.95), pct(0.99));
    }
    return 0;
}
