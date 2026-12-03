// Linux Auto SR - Native Bazzite Host Zero-Copy DMA-BUF XDNA 2 NPU Daemon (720p -> 1080p Focused)
// Runs 100% natively on Bazzite host via ~/Linux-Auto-SR/native_sdk/ (ZERO Distrobox!).
// Multiplexed poll() event loop supports up to 8 concurrent clients (zero oldSwapchain/launcher deadlocks),
// strict fstat/overflow-safe mmap validation, atomic temp-bind/rename socket readiness,
// sigaction(no SA_RESTART) clean shutdown, and post-load multi-TID dynamic Zen 5c efficiency-core pinning.

#include "autosr_ipc.h"
#include <onnxruntime_cxx_api.h>

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace autosr_ipc;

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int) { g_stop = 1; }

struct LoadedModel {
    std::string key;
    std::unique_ptr<Ort::Session> sess;
    std::string in_name;
    std::string out_name;
    std::vector<int64_t> in_shape;
    std::vector<int64_t> out_shape;
    size_t in_bytes = 0;
    size_t out_bytes = 0;
    uint32_t r_down = 2, r_up = 3, luma_only = 0;
    uint32_t lr_w = 0, lr_h = 0;
    bool is_nhwc = false;
    float in_inv_scale = 128.0f, in_zp = 128.0f;
    float out_scale = 0.00390625f, out_zp = 128.0f;
    bool vitisai_active = false;
};

struct ClientSession {
    int fd = -1;
    bool handshake_done = false;
    std::chrono::steady_clock::time_point connected_tp;
    HandshakeReq req{};
    int fd_in = -1;
    int fd_out = -1;
    void* map_in = MAP_FAILED;
    void* map_out = MAP_FAILED;
    std::vector<Ort::Value> in_tensors;
    std::vector<Ort::Value> out_tensors;
    std::vector<std::unique_ptr<Ort::IoBinding>> slot_bindings;
    uint64_t frames = 0;
    double total_ms = 0.0;
    std::vector<double> lat_ms;

    void close_all() {
        slot_bindings.clear();
        in_tensors.clear();
        out_tensors.clear();
        lat_ms.clear();
        if (map_in != MAP_FAILED && req.in_total_bytes > 0) {
            munmap(map_in, req.in_total_bytes);
            map_in = MAP_FAILED;
        }
        if (map_out != MAP_FAILED && req.out_total_bytes > 0) {
            munmap(map_out, req.out_total_bytes);
            map_out = MAP_FAILED;
        }
        if (fd_in >= 0) { close(fd_in); fd_in = -1; }
        if (fd_out >= 0) { close(fd_out); fd_out = -1; }
        if (fd >= 0) { close(fd); fd = -1; }
    }
};

static bool file_exists(const std::string& p) {
    std::ifstream f(p);
    return f.good();
}

static std::vector<pid_t> list_process_tids() {
    std::vector<pid_t> tids;
    DIR* dir = opendir("/proc/self/task");
    if (dir) {
        while (struct dirent* ent = readdir(dir)) {
            if (ent->d_name[0] < '0' || ent->d_name[0] > '9') continue;
            pid_t tid = pid_t(std::atoi(ent->d_name));
            if (tid > 0) tids.push_back(tid);
        }
        closedir(dir);
    }
    return tids;
}

static void elevate_threads_via_rtkit(std::unordered_set<pid_t>& elevated_tids, int32_t nice_level = -15) {
    std::vector<pid_t> pending;
    for (pid_t tid : list_process_tids()) {
        if (elevated_tids.find(tid) == elevated_tids.end()) {
            pending.push_back(tid);
        }
    }
    if (pending.empty()) return;

    void* lib = dlopen("libsystemd.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return;

    using FnOpenSystem = int (*)(void**);
    using FnCallMethod = int (*)(void*, const char*, const char*, const char*, const char*, void*, void*, const char*, ...);
    using FnUnref = void* (*)(void*);

    auto fn_open = reinterpret_cast<FnOpenSystem>(dlsym(lib, "sd_bus_open_system"));
    auto fn_call = reinterpret_cast<FnCallMethod>(dlsym(lib, "sd_bus_call_method"));
    auto fn_unref = reinterpret_cast<FnUnref>(dlsym(lib, "sd_bus_unref"));
    if (!fn_open || !fn_call || !fn_unref) {
        dlclose(lib);
        return;
    }

    void* bus = nullptr;
    if (fn_open(&bus) < 0 || !bus) {
        dlclose(lib);
        return;
    }

    int ok_cnt = 0;
    for (pid_t tid : pending) {
        int r = fn_call(
            bus,
            "org.freedesktop.RealtimeKit1",
            "/org/freedesktop/RealtimeKit1",
            "org.freedesktop.RealtimeKit1",
            "MakeThreadHighPriority",
            nullptr,
            nullptr,
            "ti",
            uint64_t(tid),
            nice_level
        );
        if (r >= 0) {
            elevated_tids.insert(tid);
            ok_cnt++;
        }
    }
    fn_unref(bus);
    dlclose(lib);

    if (ok_cnt > 0) {
        std::cout << "[autosr-npu-daemon] RTKit elevated " << ok_cnt
                  << " thread(s) to nice=" << nice_level << "\n" << std::flush;
    }
}

static void pin_all_process_threads_to_zen5c(std::unordered_set<pid_t>& pinned_tids, bool log_if_unchanged = true) {
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu <= 1) return;

    auto read_ll = [](const std::string& p) -> long long {
        std::ifstream f(p);
        long long v = -1;
        if (f >> v) return v;
        return -1;
    };

    auto collect_metric = [&](const char* suffix, std::vector<long long>& vals, long long& mn, long long& mx) {
        vals.assign(size_t(ncpu), -1);
        mn = -1;
        mx = -1;
        for (int c = 0; c < int(ncpu); ++c) {
            long long v = read_ll("/sys/devices/system/cpu/cpu" + std::to_string(c) + suffix);
            vals[size_t(c)] = v;
            if (v > 0) {
                if (mn < 0 || v < mn) mn = v;
                if (mx < 0 || v > mx) mx = v;
            }
        }
    };

    std::vector<long long> scores;
    long long min_v = -1, max_v = -1;
    const char* metric_name = "cpuinfo_max_freq";
    collect_metric("/cpufreq/cpuinfo_max_freq", scores, min_v, max_v);

    // Fallback when HHD disables CPU boost (cpuinfo_max_freq flattens across Zen 5 + Zen 5c!)
    if (!(min_v > 0 && max_v > (min_v * 115) / 100)) {
        std::vector<long long> s2;
        long long mn2 = -1, mx2 = -1;
        collect_metric("/cpufreq/amd_pstate_highest_perf", s2, mn2, mx2);
        if (mn2 > 0 && mx2 > (mn2 * 115) / 100) {
            scores = std::move(s2);
            min_v = mn2;
            max_v = mx2;
            metric_name = "amd_pstate_highest_perf";
        } else {
            collect_metric("/acpi_cppc/highest_perf", s2, mn2, mx2);
            if (mn2 > 0 && mx2 > (mn2 * 115) / 100) {
                scores = std::move(s2);
                min_v = mn2;
                max_v = mx2;
                metric_name = "acpi_cppc/highest_perf";
            }
        }
    }

    if (!(min_v > 0 && max_v > (min_v * 115) / 100)) {
        std::cout << "[autosr-npu-daemon] Homogeneous CPU topology (" << metric_name
                  << " min=" << min_v << ", max=" << max_v << "); skipping efficiency-core pinning\n"
                  << std::flush;
        return;
    }

    long long thresh = (min_v + max_v) / 2;
    cpu_set_t set;
    CPU_ZERO(&set);
    std::string pinned_list;
    int pinned_cnt = 0;
    for (int c = 0; c < int(ncpu); ++c) {
        if (scores[size_t(c)] > 0 && scores[size_t(c)] <= thresh) {
            CPU_SET(c, &set);
            if (!pinned_list.empty()) pinned_list += ",";
            pinned_list += std::to_string(c);
            pinned_cnt++;
        }
    }
    if (pinned_cnt <= 0) return;

    // Apply affinity across ALL live TIDs in /proc/self/task/ (main + ORT + XRT threads!)
    int tids_pinned = 0;
    std::vector<pid_t> tids = list_process_tids();
    for (pid_t tid : tids) {
        if (pinned_tids.find(tid) != pinned_tids.end()) continue;
        if (sched_setaffinity(tid, sizeof(set), &set) == 0) {
            pinned_tids.insert(tid);
            tids_pinned++;
        }
    }
    if (tids.empty() && sched_setaffinity(0, sizeof(set), &set) == 0) {
        tids_pinned = 1;
    }
    if (tids_pinned > 0 || log_if_unchanged) {
        std::cout << "[autosr-npu-daemon] Heterogeneous CPU detected via " << metric_name
                  << " (min=" << min_v << ", max=" << max_v << "); pinned " << tids_pinned
                  << " thread(s) to efficiency cores [" << pinned_list << "]\n"
                  << std::flush;
    }
}

static std::unique_ptr<LoadedModel> load_model(
    Ort::Env& env,
    const std::string& path,
    const std::string& cache_dir,
    const std::string& vaip_cfg,
    bool force_cpu,
    int num_threads,
    uint32_t r_down, uint32_t r_up, uint32_t luma_only
) {
    auto lm = std::make_unique<LoadedModel>();
    std::string fname = path.substr(path.find_last_of('/') + 1);
    lm->key = fname.substr(0, fname.find_last_of('.'));
    lm->r_down = r_down;
    lm->r_up = r_up;
    lm->luma_only = luma_only;

    std::string qpath = path.substr(0, path.find_last_of('.')) + ".io_quant.json";
    std::ifstream qf(qpath);
    if (qf) {
        std::string txt((std::istreambuf_iterator<char>(qf)), std::istreambuf_iterator<char>());
        auto extract_bounded = [&](const std::string& section, const std::string& field, float defv) -> float {
            size_t sp = txt.find(section);
            if (sp == std::string::npos) return defv;
            size_t ob = txt.find('{', sp);
            if (ob == std::string::npos) return defv;
            size_t cb = txt.find('}', ob);
            if (cb == std::string::npos) return defv;
            size_t fp = txt.find(field, ob);
            if (fp == std::string::npos || fp >= cb) return defv;
            size_t col = txt.find(':', fp);
            if (col == std::string::npos || col >= cb) return defv;
            const char* start = txt.c_str() + col + 1;
            char* endp = nullptr;
            float val = std::strtof(start, &endp);
            return (endp != start) ? val : defv;
        };
        lm->in_inv_scale = extract_bounded("\"input_quant\"", "\"inv_scale\"", 128.0f);
        lm->in_zp = extract_bounded("\"input_quant\"", "\"zero_point\"", 128.0f);
        lm->out_scale = extract_bounded("\"output_quant\"", "\"scale\"", 0.00390625f);
        lm->out_zp = extract_bounded("\"output_quant\"", "\"zero_point\"", 128.0f);
    }

    Ort::SessionOptions so;
    const bool use_vitisai = (!force_cpu && file_exists(vaip_cfg));
    int eff_threads = (num_threads > 0) ? num_threads : (use_vitisai ? 1 : 4);
    so.SetIntraOpNumThreads(eff_threads);
    so.SetInterOpNumThreads(1);
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (use_vitisai) {
        so.AddConfigEntry("session.intra_op.allow_spinning", "0");
        so.AddConfigEntry("session.inter_op.allow_spinning", "0");
    }

    if (use_vitisai) {
        std::error_code ec;
        std::filesystem::create_directories(cache_dir, ec);
        try {
            std::unordered_map<std::string, std::string> opts;
            opts["cacheDir"] = cache_dir;
            opts["cacheKey"] = lm->key;
            opts["config_file"] = vaip_cfg;
            so.AppendExecutionProvider_VitisAI(opts);
            lm->vitisai_active = true;
        } catch (const std::exception& e) {
            std::cerr << "[autosr-npu-daemon] VitisAI EP unavailable (" << e.what() << "), falling back to CPU EP\n";
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    lm->sess = std::make_unique<Ort::Session>(env, path.c_str(), so);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    Ort::AllocatorWithDefaultOptions alloc;
    lm->in_name = lm->sess->GetInputNameAllocated(0, alloc).get();
    lm->out_name = lm->sess->GetOutputNameAllocated(0, alloc).get();
    auto in_type_info = lm->sess->GetInputTypeInfo(0);
    auto out_type_info = lm->sess->GetOutputTypeInfo(0);
    auto in_ti = in_type_info.GetTensorTypeAndShapeInfo();
    auto out_ti = out_type_info.GetTensorTypeAndShapeInfo();

    if (in_ti.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ||
        out_ti.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
        throw std::runtime_error("Model I/O tensors must be UINT8 (u8io stripped ONNX required)");
    }
    lm->in_shape = in_ti.GetShape();
    lm->out_shape = out_ti.GetShape();
    if (lm->in_shape.size() != 4 || lm->out_shape.size() != 4) {
        throw std::runtime_error("Model I/O tensors must be 4D");
    }
    lm->in_bytes = 1;
    for (auto d : lm->in_shape) {
        if (d <= 0) throw std::runtime_error("Model input shape has non-positive dynamic dimension");
        lm->in_bytes *= size_t(d);
    }
    lm->out_bytes = 1;
    for (auto d : lm->out_shape) {
        if (d <= 0) throw std::runtime_error("Model output shape has non-positive dynamic dimension");
        lm->out_bytes *= size_t(d);
    }
    if (lm->in_shape[0] != 1 || lm->out_shape[0] != 1) {
        throw std::runtime_error("Model batch size must be 1");
    }
    const int64_t exp_cin = int64_t((lm->luma_only ? 1u : 3u) * lm->r_down * lm->r_down);
    const int64_t exp_cout = int64_t((lm->luma_only ? 1u : 3u) * lm->r_up * lm->r_up);
    if (lm->in_shape[3] == exp_cin && lm->out_shape[3] == exp_cout) {
        lm->is_nhwc = true;
        lm->lr_h = uint32_t(lm->in_shape[1]);
        lm->lr_w = uint32_t(lm->in_shape[2]);
        if (lm->out_shape[1] != lm->in_shape[1] || lm->out_shape[2] != lm->in_shape[2]) {
            throw std::runtime_error("NHWC input/output spatial dimensions mismatch");
        }
    } else if (lm->in_shape[1] == exp_cin && lm->out_shape[1] == exp_cout) {
        lm->is_nhwc = false;
        lm->lr_h = uint32_t(lm->in_shape[2]);
        lm->lr_w = uint32_t(lm->in_shape[3]);
        if (lm->out_shape[2] != lm->in_shape[2] || lm->out_shape[3] != lm->in_shape[3]) {
            throw std::runtime_error("NCHW input/output spatial dimensions mismatch");
        }
    } else {
        throw std::runtime_error("Model I/O shapes do not match expected NHWC or NCHW channel counts");
    }

    std::cout << "[autosr-npu-daemon] Loaded " << fname << " | EP=" << (lm->vitisai_active ? "VitisAI_XDNA2" : "CPU")
              << " | layout=" << (lm->is_nhwc ? "NHWC" : "NCHW") << " lr=" << lm->lr_w << "x" << lm->lr_h
              << " | Load=" << std::fixed << std::setprecision(2) << sec << "s"
              << " | in=" << lm->in_bytes << "B out=" << lm->out_bytes
              << "B | quant=(" << lm->in_inv_scale << "," << lm->in_zp << " -> "
              << std::setprecision(6) << lm->out_scale << ","
              << std::setprecision(2) << lm->out_zp << ")\n"
              << std::flush;
    return lm;
}

static bool validate_handshake_and_fstat(
    const HandshakeReq& req, int fd_in, int fd_out, const LoadedModel& lm)
{
    constexpr uint64_t MAX_SLOT_STRIDE = 16ULL * 1024ULL * 1024ULL;
    constexpr uint64_t MAX_TOTAL_BYTES = 128ULL * 1024ULL * 1024ULL;
    if (req.magic != IPC_MAGIC) return false;
    if (req.src_w != 1280 || req.src_h != 720) return false;
    if (req.slots < 3 || req.slots > 8) return false;
    if (req.in_slot_stride < lm.in_bytes || req.in_slot_stride > MAX_SLOT_STRIDE) return false;
    if (req.out_slot_stride < lm.out_bytes || req.out_slot_stride > MAX_SLOT_STRIDE) return false;
    if (req.in_total_bytes == 0 || req.in_total_bytes > MAX_TOTAL_BYTES) return false;
    if (req.out_total_bytes == 0 || req.out_total_bytes > MAX_TOTAL_BYTES) return false;

    uint64_t need_in = uint64_t(req.slots - 1) * req.in_slot_stride + uint64_t(lm.in_bytes);
    uint64_t need_out = uint64_t(req.slots - 1) * req.out_slot_stride + uint64_t(lm.out_bytes);
    if (need_in > req.in_total_bytes || need_out > req.out_total_bytes) return false;

    struct stat st_in{}, st_out{};
    if (fstat(fd_in, &st_in) != 0 || fstat(fd_out, &st_out) != 0) return false;
    if (st_in.st_size < 0 || uint64_t(st_in.st_size) < req.in_total_bytes) return false;
    if (st_out.st_size < 0 || uint64_t(st_out.st_size) < req.out_total_bytes) return false;
    return true;
}

int main(int argc, char** argv) {
    const std::string default_base = autosr_ipc::resolve_base_dir();
    std::string sock_path = autosr_ipc::resolve_default_sock_path();
    std::string model_dir = default_base + "/repo/deployment/onnx/npu_u8io";
    std::string explicit_model;
    std::string cache_dir = default_base + "/runtime/vaip_cache";
    std::string vaip_cfg = default_base + "/native_sdk/ryzenai/voe-4.0-linux_x86_64/vaip_config.json";
    std::string profile = "quality";
    bool force_cpu = false;
    int num_threads = 0;
    bool pin_zen5c = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--sock") sock_path = next();
        else if (a == "--model-dir") model_dir = next();
        else if (a == "--model") explicit_model = next();
        else if (a == "--cache-dir") cache_dir = next();
        else if (a == "--vaip-config") vaip_cfg = next();
        else if (a == "--profile") profile = next();
        else if (a == "--threads") num_threads = std::atoi(next().c_str());
        else if (a == "--pin-zen5c") pin_zen5c = true;
        else if (a == "--no-pin-zen5c") pin_zen5c = false;
        else if (a == "--cpu-only") force_cpu = true;
    }

    // Use sigaction WITHOUT SA_RESTART so SIGTERM/SIGINT wakes poll() immediately for clean shutdown!
    struct sigaction sa{};
    sa.sa_handler = on_sig;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    std::signal(SIGPIPE, SIG_IGN);

    std::string eff_profile = profile;
    if (eff_profile == "nano") eff_profile = "perf";
    else if (eff_profile == "balanced" || eff_profile == "xax60") eff_profile = "quality";

    std::string m720 = explicit_model;
    if (m720.empty()) {
        const char* perf_cands[3] = {
            "/s2d_c64b1_m4_pureconv_xint8_u8io.onnx",
            "/s2d_nano_rgb_720p_v2_pureconv_xint8_u8io.onnx",
            "/s2d_nano_rgb_720p_pureconv_xint8_u8io.onnx",
        };
        const char* quality_cands[4] = {
            "/s2d_c64b2_m4_pureconv_xint8_u8io.onnx",
            "/s2d_xax60_rgb_720p_pureconv_xint8_u8io.onnx",
            "/s2d_balanced_rgb_720p_v2_pureconv_xint8_u8io.onnx",
            "/s2d_balanced_rgb_720p_pureconv_xint8_u8io.onnx",
        };
        const char** cands = (eff_profile == "perf") ? perf_cands : quality_cands;
        size_t ncands = (eff_profile == "perf") ? 3 : 4;
        m720 = model_dir + cands[0];
        for (size_t i = 0; i < ncands; ++i) {
            std::string cand = model_dir + cands[i];
            if (file_exists(cand)) { m720 = cand; break; }
        }
    }

    // Load & compile ONNX / VAIP at full Zen 5 boost speed BEFORE efficiency-core pinning!
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "autosr_native_daemon");
    auto lm720 = load_model(env, m720, cache_dir, vaip_cfg, force_cpu, num_threads, 2, 3, 0);

    // Pin ALL process TIDs to Zen 5c ONLY AFTER load_model succeeds with VitisAI XDNA 2 active!
    std::unordered_set<pid_t> pinned_tids;
    std::unordered_set<pid_t> elevated_tids;
    if (pin_zen5c && lm720->vitisai_active) {
        pin_all_process_threads_to_zen5c(pinned_tids, true);
    }
    elevate_threads_via_rtkit(elevated_tids, -15);

    // Ensure parent directory exists and bind temp socket -> chmod -> listen -> atomic rename (100% race-free!)
    {
        std::error_code ec;
        std::filesystem::path sp(sock_path);
        if (sp.has_parent_path()) std::filesystem::create_directories(sp.parent_path(), ec);
    }
    std::string tmp_sock = sock_path + ".tmp." + std::to_string(getpid());
    unlink(tmp_sock.c_str());

    int srv = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (srv < 0) { perror("socket"); return 1; }

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (tmp_sock.size() >= sizeof(addr.sun_path)) {
        std::cerr << "[autosr-npu-daemon] Socket path too long: " << tmp_sock << "\n";
        close(srv);
        return 1;
    }
    std::strncpy(addr.sun_path, tmp_sock.c_str(), sizeof(addr.sun_path) - 1);
    if (bind(srv, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        perror("bind");
        close(srv);
        return 1;
    }
    chmod(tmp_sock.c_str(), 0666);
    if (listen(srv, 8) != 0) {
        perror("listen");
        unlink(tmp_sock.c_str());
        close(srv);
        return 1;
    }
    if (std::rename(tmp_sock.c_str(), sock_path.c_str()) != 0) {
        perror("rename");
        unlink(tmp_sock.c_str());
        close(srv);
        return 1;
    }

    std::cout << "[autosr-npu-daemon] READY (720p->1080p, multi-client poll(), profile=" << profile
              << ", EP=" << (lm720->vitisai_active ? "VitisAI_XDNA2" : "CPU")
              << ") listening on " << sock_path << "\n" << std::flush;

    Ort::MemoryInfo cpu_mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::RunOptions run_opts{nullptr};

    constexpr size_t MAX_CLIENTS = 8;
    std::vector<ClientSession> clients;
    clients.reserve(MAX_CLIENTS);

    while (!g_stop) {
        std::vector<struct pollfd> pfds;
        pfds.reserve(1 + clients.size());
        pfds.push_back(pollfd{srv, POLLIN, 0});
        for (const auto& c : clients) {
            pfds.push_back(pollfd{c.fd, POLLIN, 0});
        }

        int nready = poll(pfds.data(), nfds_t(pfds.size()), 250);
        if (nready < 0) {
            if (errno == EINTR) continue;
            break;
        }

        auto now = std::chrono::steady_clock::now();

        // 1. Accept new client connections
        if (nready > 0 && (pfds[0].revents & POLLIN)) {
            int cli = accept4(srv, nullptr, nullptr, SOCK_CLOEXEC);
            if (cli >= 0) {
                if (clients.size() >= MAX_CLIENTS) {
                    close(cli);
                } else {
                    set_socket_timeouts_ms(cli, 500);
                    ClientSession cs;
                    cs.fd = cli;
                    cs.connected_tp = now;
                    clients.push_back(std::move(cs));
                }
            }
        }

        // 2. Service ready client sockets (and reap timed-out handshakes)
        for (size_t i = 0; i < clients.size(); ) {
            short rev = (i + 1 < pfds.size()) ? pfds[i + 1].revents : 0;
            bool drop = false;

            if (!clients[i].handshake_done) {
                if (rev & (POLLHUP | POLLERR | POLLNVAL)) {
                    drop = true;
                } else if (rev & POLLIN) {
                    HandshakeReq req{};
                    int fd_in = -1, fd_out = -1;
                    if (!recv_handshake_with_fds(clients[i].fd, req, fd_in, fd_out) ||
                        !validate_handshake_and_fstat(req, fd_in, fd_out, *lm720)) {
                        HandshakeAck bad{};
                        bad.ok = 0;
                        send_all(clients[i].fd, &bad, sizeof(bad));
                        if (fd_in >= 0) close(fd_in);
                        if (fd_out >= 0) close(fd_out);
                        drop = true;
                    } else {
                        void* map_in = mmap(nullptr, req.in_total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd_in, 0);
                        void* map_out = mmap(nullptr, req.out_total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd_out, 0);
                        if (map_in == MAP_FAILED || map_out == MAP_FAILED) {
                            std::cerr << "[autosr-npu-daemon] mmap(DMA-BUF/memfd) failed!\n";
                            HandshakeAck bad{};
                            bad.ok = 0;
                            send_all(clients[i].fd, &bad, sizeof(bad));
                            if (map_in != MAP_FAILED) munmap(map_in, req.in_total_bytes);
                            if (map_out != MAP_FAILED) munmap(map_out, req.out_total_bytes);
                            close(fd_in);
                            close(fd_out);
                            drop = true;
                        } else {
                            clients[i].req = req;
                            clients[i].fd_in = fd_in;
                            clients[i].fd_out = fd_out;
                            clients[i].map_in = map_in;
                            clients[i].map_out = map_out;
                            clients[i].in_tensors.reserve(req.slots);
                            clients[i].out_tensors.reserve(req.slots);
                            clients[i].slot_bindings.reserve(req.slots);
                            clients[i].lat_ms.reserve(4096);
                            for (uint32_t s = 0; s < req.slots; ++s) {
                                uint8_t* pin = static_cast<uint8_t*>(map_in) + s * req.in_slot_stride;
                                uint8_t* pout = static_cast<uint8_t*>(map_out) + s * req.out_slot_stride;
                                clients[i].in_tensors.push_back(Ort::Value::CreateTensor<uint8_t>(
                                    cpu_mem, pin, lm720->in_bytes, lm720->in_shape.data(), lm720->in_shape.size()));
                                clients[i].out_tensors.push_back(Ort::Value::CreateTensor<uint8_t>(
                                    cpu_mem, pout, lm720->out_bytes, lm720->out_shape.data(), lm720->out_shape.size()));
                                auto binding = std::make_unique<Ort::IoBinding>(*lm720->sess);
                                binding->BindInput(lm720->in_name.c_str(), clients[i].in_tensors.back());
                                binding->BindOutput(lm720->out_name.c_str(), clients[i].out_tensors.back());
                                clients[i].slot_bindings.push_back(std::move(binding));
                            }
                            HandshakeAck ack{};
                            ack.ok = 1;
                            ack.r_down = lm720->r_down;
                            ack.r_up = lm720->r_up;
                            ack.luma_only = lm720->luma_only;
                            ack.lr_w = lm720->lr_w;
                            ack.lr_h = lm720->lr_h;
                            ack.in_inv_scale = lm720->in_inv_scale;
                            ack.in_zp = lm720->in_zp;
                            ack.out_scale = lm720->out_scale;
                            ack.out_zp = lm720->out_zp;
                            if (!send_all(clients[i].fd, &ack, sizeof(ack))) {
                                drop = true;
                            } else {
                                clients[i].handshake_done = true;
                                // Re-check any late XRT/VAIP threads on client attach
                                if (pin_zen5c && lm720->vitisai_active) {
                                    pin_all_process_threads_to_zen5c(pinned_tids, false);
                                }
                                elevate_threads_via_rtkit(elevated_tids, -15);
                                std::cout << "[autosr-npu-daemon] Client attached ZERO-COPY (1280x720 -> 1920x1080, slots="
                                          << req.slots << ", fds=" << fd_in << "," << fd_out
                                          << ", active_clients=" << clients.size() << ")\n" << std::flush;
                            }
                        }
                    }
                } else if (std::chrono::duration<double>(now - clients[i].connected_tp).count() >= 2.0) {
                    drop = true;
                }
            } else {
                if (rev & (POLLERR | POLLNVAL)) {
                    drop = true;
                } else if (rev & (POLLIN | POLLHUP)) {
                    JobMsg job{};
                    if (!recv_all(clients[i].fd, &job, sizeof(job)) || job.slot >= clients[i].req.slots) {
                        drop = true;
                    } else {
                        auto t0 = std::chrono::steady_clock::now();
                        lm720->sess->Run(run_opts, *clients[i].slot_bindings[job.slot]);
                        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        clients[i].frames++;
                        clients[i].total_ms += ms;
                        if (clients[i].lat_ms.size() < 65536) {
                            clients[i].lat_ms.push_back(ms);
                        }
                        if (!send_all(clients[i].fd, &job, sizeof(job))) {
                            drop = true;
                        }
                    }
                }
            }

            if (drop) {
                if (clients[i].handshake_done) {
                    double mean_ms = clients[i].frames ? clients[i].total_ms / double(clients[i].frames) : 0.0;
                    double p50_ms = 0.0, p95_ms = 0.0, p99_ms = 0.0;
                    if (!clients[i].lat_ms.empty()) {
                        auto& v = clients[i].lat_ms;
                        std::sort(v.begin(), v.end());
                        auto pct = [&](double q) -> double {
                            size_t idx = size_t(q * double(v.size() - 1));
                            return v[std::min(idx, v.size() - 1)];
                        };
                        p50_ms = pct(0.50);
                        p95_ms = pct(0.95);
                        p99_ms = pct(0.99);
                    }
                    std::cout << "[autosr-npu-daemon] Client detached after " << clients[i].frames << " frames (avg "
                              << std::fixed << std::setprecision(2) << mean_ms
                              << " ms/frame, p50=" << p50_ms << ", p95=" << p95_ms << ", p99=" << p99_ms << " ms)\n"
                              << std::flush;
                }
                clients[i].close_all();
                clients.erase(clients.begin() + ptrdiff_t(i));
                if (i + 1 < pfds.size()) {
                    pfds.erase(pfds.begin() + ptrdiff_t(i + 1));
                }
            } else {
                ++i;
            }
        }
    }

    for (auto& c : clients) c.close_all();
    clients.clear();
    unlink(sock_path.c_str());
    close(srv);
    return 0;
}
