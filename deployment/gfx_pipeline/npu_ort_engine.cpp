// Direct C++17 AMD Ryzen AI 1.9.0 VitisAIExecutionProvider XDNA 2 NPU Benchmark & Zero-Copy Daemon
// Links directly against /opt/amd/ryzenai/1.9.0/deployment/lib/libonnxruntime.so (ZERO Python overhead!)

#include "autosr_ring.h"

#include <onnxruntime_cxx_api.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace autosr;

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int) { g_stop = 1; }

int main(int argc, char** argv) {
    const std::string base_dir = std::getenv("AUTOSR_BASE_DIR")
        ? std::string(std::getenv("AUTOSR_BASE_DIR"))
        : ((std::getenv("HOME") ? std::string(std::getenv("HOME")) : "/var/home/bazzite") + "/Linux-Auto-SR");
    std::string mode = (argc > 1) ? argv[1] : "bench"; // "bench" or "daemon"
    std::string onnx_path = (argc > 2) ? argv[2] : "";
    std::string cache_dir = (argc > 3) ? argv[3] : (base_dir + "/runtime/vaip_cache");
    std::string out_json  = (argc > 4) ? argv[4] : "";
    int iters = (argc > 5) ? std::atoi(argv[5]) : 100;
    std::string shm_path  = (argc > 6) ? argv[6] : (base_dir + "/run/autosr_shm_ring");

    if (onnx_path.empty()) {
        std::cerr << "Usage: npu_ort_engine <bench|daemon> <model.onnx> [cache_dir] [out.json] [iters] [shm_path]\n";
        return 1;
    }

    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "linux_autosr_xdna2");
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(4);
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (std::getenv("AUTOSR_ORT_PROFILE")) {
        so.EnableProfiling((base_dir + "/results/ort_profile").c_str());
    }

    // Derive clean cacheKey from onnx filename
    std::string fname = onnx_path.substr(onnx_path.find_last_of('/') + 1);
    std::string cache_key = fname.substr(0, fname.find_last_of('.'));

    std::unordered_map<std::string, std::string> vitis_opts;
    vitis_opts["cacheDir"] = cache_dir;
    vitis_opts["cacheKey"] = cache_key;
    std::string vaip_cfg;
    if (const char* env_cfg = std::getenv("AUTOSR_VAIP_CONFIG"); env_cfg && *env_cfg) {
        vaip_cfg = env_cfg;
    } else {
        std::string native_cfg = base_dir + "/native_sdk/ryzenai/voe-4.0-linux_x86_64/vaip_config.json";
        std::ifstream tf(native_cfg);
        vaip_cfg = tf.good() ? native_cfg : "/opt/amd/ryzenai/1.9.0/voe-4.0-linux_x86_64/vaip_config.json";
    }
    vitis_opts["config_file"] = vaip_cfg;

    bool used_vitisai = false;
    try {
        so.AppendExecutionProvider_VitisAI(vitis_opts);
        used_vitisai = true;
    } catch (const std::exception& e) {
        std::cerr << "[WARN] AppendExecutionProvider_VitisAI threw: " << e.what() << "\n";
        // Try empty options (as used in AMD's quicktest.py for Ryzen AI 1.9 STX/KRK!)
        try {
            std::unordered_map<std::string, std::string> empty_opts;
            empty_opts["cacheDir"] = cache_dir;
            empty_opts["cacheKey"] = cache_key;
            so.AppendExecutionProvider_VitisAI(empty_opts);
            used_vitisai = true;
        } catch (const std::exception& e2) {
            std::cerr << "[ERROR] Fallback VitisAI EP also failed: " << e2.what() << "\n";
        }
    }

    auto t_compile0 = std::chrono::steady_clock::now();
    Ort::Session sess(env, onnx_path.c_str(), so);
    double compile_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_compile0).count();

    Ort::AllocatorWithDefaultOptions alloc;
    auto in_name_ptr = sess.GetInputNameAllocated(0, alloc);
    auto out_name_ptr = sess.GetOutputNameAllocated(0, alloc);
    std::string in_name = in_name_ptr.get();
    std::string out_name = out_name_ptr.get();

    auto in_ti = sess.GetInputTypeInfo(0);
    auto out_ti = sess.GetOutputTypeInfo(0);
    auto in_shape = in_ti.GetTensorTypeAndShapeInfo().GetShape();
    auto out_shape = out_ti.GetTensorTypeAndShapeInfo().GetShape();
    auto in_type = in_ti.GetTensorTypeAndShapeInfo().GetElementType();
    auto out_type = out_ti.GetTensorTypeAndShapeInfo().GetElementType();
    size_t in_elems = 1, out_elems = 1;
    for (auto d : in_shape) in_elems *= size_t(d);
    for (auto d : out_shape) out_elems *= size_t(d);

    std::cout << "[XDNA2 ORT C++] Model=" << fname << " | VitisAI_EP=" << (used_vitisai ? "ACTIVE" : "CPU")
              << " | Compile/Load=" << std::fixed << std::setprecision(2) << compile_s << "s | in_type=" << in_type
              << " out_type=" << out_type << " | in=[";
    for (size_t i = 0; i < in_shape.size(); ++i) std::cout << in_shape[i] << (i + 1 < in_shape.size() ? "," : "");
    std::cout << "] -> out=[";
    for (size_t i = 0; i < out_shape.size(); ++i) std::cout << out_shape[i] << (i + 1 < out_shape.size() ? "," : "");
    std::cout << "]\n";

    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const char* in_names[] = {in_name.c_str()};
    const char* out_names[] = {out_name.c_str()};

    if (mode == "bench") {
        std::vector<float> in_f, out_f;
        std::vector<uint8_t> in_u8, out_u8;
        std::vector<int8_t> in_i8, out_i8;

        auto make_val = [&](ONNXTensorElementDataType dt, size_t n, const std::vector<int64_t>& sh, bool is_in) -> Ort::Value {
            if (dt == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
                auto& v = is_in ? in_u8 : out_u8; v.assign(n, 64);
                return Ort::Value::CreateTensor<uint8_t>(mem_info, v.data(), n, sh.data(), sh.size());
            } else if (dt == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) {
                auto& v = is_in ? in_i8 : out_i8; v.assign(n, 16);
                return Ort::Value::CreateTensor<int8_t>(mem_info, v.data(), n, sh.data(), sh.size());
            } else {
                auto& v = is_in ? in_f : out_f; v.assign(n, 0.25f);
                return Ort::Value::CreateTensor<float>(mem_info, v.data(), n, sh.data(), sh.size());
            }
        };
        auto in_val = make_val(in_type, in_elems, in_shape, true);
        auto out_val = make_val(out_type, out_elems, out_shape, false);

        // Warmup
        for (int i = 0; i < 15; ++i) {
            sess.Run(Ort::RunOptions{nullptr}, in_names, &in_val, 1, out_names, &out_val, 1);
        }

        std::vector<double> times_ms;
        times_ms.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            sess.Run(Ort::RunOptions{nullptr}, in_names, &in_val, 1, out_names, &out_val, 1);
            auto t1 = std::chrono::steady_clock::now();
            times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        std::sort(times_ms.begin(), times_ms.end());
        double mean_ms = std::accumulate(times_ms.begin(), times_ms.end(), 0.0) / times_ms.size();
        double p50 = times_ms[times_ms.size() / 2];
        double p95 = times_ms[(times_ms.size() * 95) / 100];
        double p99 = times_ms[(times_ms.size() * 99) / 100];
        double fps = 1000.0 / mean_ms;

        std::cout << std::fixed << std::setprecision(3)
                  << "[XDNA2 BENCH] " << cache_key << ": mean=" << mean_ms << " ms | p50=" << p50
                  << " ms | p95=" << p95 << " ms | p99=" << p99 << " ms | max_FPS=" << std::setprecision(1) << fps << "\n";

        if (!out_json.empty()) {
            std::ofstream jf(out_json);
            jf << "{\n"
               << "  \"model\": \"" << fname << "\",\n"
               << "  \"vitisai_ep_active\": " << (used_vitisai ? "true" : "false") << ",\n"
               << "  \"compile_load_sec\": " << compile_s << ",\n"
               << "  \"iters\": " << iters << ",\n"
               << "  \"mean_ms\": " << mean_ms << ",\n"
               << "  \"p50_ms\": " << p50 << ",\n"
               << "  \"p95_ms\": " << p95 << ",\n"
               << "  \"p99_ms\": " << p99 << ",\n"
               << "  \"sustained_fps\": " << fps << "\n"
               << "}\n";
        }
        return 0;
    }

    // === ZERO-COPY PERSISTENT DAEMON MODE (Binds Ort::Value DIRECTLY over mmap'd ring buffer!) ===
    int fd = open(shm_path.c_str(), O_RDWR | O_CREAT, 0666);
    if (fd < 0) { std::cerr << "Failed to open shm: " << shm_path << "\n"; return 1; }
    if (ftruncate(fd, TOTAL_SHM_BYTES) != 0) { std::cerr << "ftruncate failed\n"; return 1; }
    void* base = mmap(nullptr, TOTAL_SHM_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) { std::cerr << "mmap failed\n"; return 1; }

    auto* hdr = reinterpret_cast<RingHeader*>(base);
    hdr->magic = RING_MAGIC;
    hdr->version = 1;
    int64_t c_out = (out_shape.size() == 4 && out_shape[3] < out_shape[1] && out_shape[3] < out_shape[2])
        ? out_shape[3]
        : (out_shape.size() == 4 ? out_shape[1] : 3);
    hdr->d2s_fused = (c_out > 3) ? 1u : 0u;
    hdr->shutdown.store(0);
    hdr->latest_done_slot.store(-1);
    hdr->latest_done_frame.store(0);
    hdr->npu_frames_completed.store(0);
    for (uint32_t s = 0; s < RING_SLOTS; ++s) {
        hdr->slots[s].state.store(0);
        hdr->slots[s].frame_id.store(0);
    }

    // Pre-wrap ZERO-COPY Ort::Value tensors directly onto each slot's page-aligned mmap region!
    std::vector<Ort::Value> slot_in_vals, slot_out_vals;
    for (uint32_t s = 0; s < RING_SLOTS; ++s) {
        uint8_t* sb = reinterpret_cast<uint8_t*>(base) + HEADER_BYTES + s * SLOT_STRIDE;
        float* in_ptr = reinterpret_cast<float*>(sb);
        float* out_ptr = reinterpret_cast<float*>(sb + MAX_IN_BYTES);
        slot_in_vals.push_back(Ort::Value::CreateTensor<float>(mem_info, in_ptr, in_elems, in_shape.data(), in_shape.size()));
        slot_out_vals.push_back(Ort::Value::CreateTensor<float>(mem_info, out_ptr, out_elems, out_shape.data(), out_shape.size()));
    }

    // Warmup NPU before signaling ready
    for (int i = 0; i < 8; ++i) {
        sess.Run(Ort::RunOptions{nullptr}, in_names, &slot_in_vals[0], 1, out_names, &slot_out_vals[0], 1);
    }
    hdr->daemon_ready.store(1);
    std::cout << "[XDNA2 DAEMON] READY (ZERO-COPY C++ ORT VitisAI, d2s_fused=" << hdr->d2s_fused << ") on " << shm_path << "\n" << std::flush;

    std::vector<double> times_ms;
    while (!g_stop && hdr->shutdown.load() == 0) {
        int best_s = -1;
        uint64_t best_fid = 0;
        for (int s = 0; s < int(RING_SLOTS); ++s) {
            if (hdr->slots[s].state.load() == 1 && hdr->slots[s].frame_id.load() >= best_fid) {
                best_fid = hdr->slots[s].frame_id.load();
                best_s = s;
            }
        }
        if (best_s < 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            continue;
        }
        hdr->slots[best_s].state.store(2);
        auto t0 = std::chrono::steady_clock::now();
        sess.Run(Ort::RunOptions{nullptr}, in_names, &slot_in_vals[best_s], 1, out_names, &slot_out_vals[best_s], 1);
        double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        times_ms.push_back(dt);

        hdr->slots[best_s].npu_infer_ms = dt;
        hdr->slots[best_s].state.store(3);
        hdr->latest_done_slot.store(best_s);
        hdr->latest_done_frame.store(best_fid);
        hdr->npu_frames_completed.fetch_add(1);
        if (iters > 0 && int(times_ms.size()) >= iters) break;
    }

    if (!times_ms.empty() && !out_json.empty()) {
        std::sort(times_ms.begin(), times_ms.end());
        double mean_ms = std::accumulate(times_ms.begin(), times_ms.end(), 0.0) / times_ms.size();
        std::ofstream jf(out_json);
        jf << "{\n"
           << "  \"model\": \"" << fname << "\",\n"
           << "  \"frames_completed\": " << times_ms.size() << ",\n"
           << "  \"npu_mean_ms\": " << mean_ms << ",\n"
           << "  \"npu_p50_ms\": " << times_ms[times_ms.size() / 2] << ",\n"
           << "  \"npu_p95_ms\": " << times_ms[(times_ms.size() * 95) / 100] << "\n"
           << "}\n";
    }

    munmap(base, TOTAL_SHM_BYTES);
    close(fd);
    return 0;
}
