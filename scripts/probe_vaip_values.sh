#!/usr/bin/env bash
set -euo pipefail

# Generate a no-Clip pureconv_xint8_u8io variant AND copy unstripped pureconv_xint8 to Ally X,
# then inspect exact output statistics of all 3 on physical XDNA 2 VitisAI EP vs CPU EP!
${HOME}/.venvs/autosr-npu/bin/python - <<'PYEOF'
import onnx
from pathlib import Path

src = Path("/mnt/d/Bazzite-NPU/deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_pureconv_xint8_u8io.onnx")
m = onnx.load(str(src))
g = m.graph
# Remove trailing DQL -> Clip -> QL if present, rewiring head's QL output directly to graph.output[0]
# Graph tail: [..., Conv -> head_out, QL(head_out -> head_q), DQL(head_q -> head_dq), Clip(head_dq -> clip_out), QL(clip_out -> packed_residual)]
out_name = g.output[0].name
tail_ql = [n for n in g.node if out_name in n.output][0]
clip_node = [n for n in g.node if tail_ql.input[0] in n.output][0]
dql_node = [n for n in g.node if clip_node.input[0] in n.output][0]
head_ql = [n for n in g.node if dql_node.input[0] in n.output][0]
print("Removing tail:", dql_node.op_type, clip_node.op_type, tail_ql.op_type, "| keeping:", head_ql.op_type)
g.node.remove(tail_ql)
g.node.remove(clip_node)
g.node.remove(dql_node)
head_ql.output[0] = out_name
onnx.checker.check_model(m)
dst = Path("/mnt/d/Bazzite-NPU/deployment/onnx/npu_u8io/test_noclip_u8io.onnx")
onnx.save(m, str(dst))
print("Saved", dst)
PYEOF

HOST="user@bazzite-handheld"
REMOTE="${HOME}/Linux-Auto-SR/repo/deployment/onnx"
rsync -az /mnt/d/Bazzite-NPU/deployment/onnx/npu_u8io/test_noclip_u8io.onnx "${HOST}:${REMOTE}/npu_u8io/"
rsync -az /mnt/d/Bazzite-NPU/deployment/onnx/pureconv/s2d_balanced_rgb_720p_pureconv_xint8.onnx "${HOST}:${REMOTE}/pureconv/"

ssh -o BatchMode=yes "${HOST}" bash -s <<'REMOTE_EOF'
set -euo pipefail
distrobox enter autosr-npu -- bash -lc '
set -euo pipefail
source /opt/xilinx/xrt/setup.sh
export XILINX_XRT=/opt/xilinx/xrt
export LD_LIBRARY_PATH=/opt/amd/ryzenai/1.9.0/deployment/lib:/opt/xilinx/xrt/lib:${LD_LIBRARY_PATH:-}
ROOT=${HOME}/Linux-Auto-SR
# Quick C++ probe checking VitisAI EP output on: (1) unstripped FP32 I/O, (2) u8io with Clip, (3) u8io without Clip!
cat << "CPP" > /tmp/probe_vaip.cpp
#include <onnxruntime_cxx_api.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <unordered_map>

void test_model(const std::string& path, const std::string& key, bool use_vaip) {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "probe");
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(4);
    if (use_vaip) {
        std::unordered_map<std::string, std::string> opts;
        opts["cacheDir"] = "${HOME}/Linux-Auto-SR/runtime/vaip_cache_probe";
        opts["cacheKey"] = key;
        opts["config_file"] = "/opt/amd/ryzenai/1.9.0/voe-4.0-linux_x86_64/vaip_config.json";
        so.AppendExecutionProvider_VitisAI(opts);
    }
    Ort::Session sess(env, path.c_str(), so);
    Ort::AllocatorWithDefaultOptions alloc;
    auto in_n = sess.GetInputNameAllocated(0, alloc);
    auto out_n = sess.GetOutputNameAllocated(0, alloc);
    const char* ins[] = {in_n.get()};
    const char* outs[] = {out_n.get()};
    auto in_ti = sess.GetInputTypeInfo(0);
    auto out_ti = sess.GetOutputTypeInfo(0);
    auto in_sh = in_ti.GetTensorTypeAndShapeInfo().GetShape();
    auto in_dt = in_ti.GetTensorTypeAndShapeInfo().GetElementType();
    auto out_dt = out_ti.GetTensorTypeAndShapeInfo().GetElementType();
    size_t in_el = 1; for (auto d : in_sh) in_el *= size_t(d);
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<float> fin;
    std::vector<uint8_t> uin;
    std::vector<Ort::Value> res;
    if (in_dt == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        fin.resize(in_el);
        for (size_t i = 0; i < in_el; ++i) fin[i] = float((i * 37) % 256) / 255.0f;
        auto iv = Ort::Value::CreateTensor<float>(mem, fin.data(), in_el, in_sh.data(), in_sh.size());
        res = sess.Run(Ort::RunOptions{nullptr}, ins, &iv, 1, outs, 1);
    } else {
        uin.resize(in_el);
        for (size_t i = 0; i < in_el; ++i) uin[i] = uint8_t(128 + ((i * 37) % 128));
        auto iv = Ort::Value::CreateTensor<uint8_t>(mem, uin.data(), in_el, in_sh.data(), in_sh.size());
        res = sess.Run(Ort::RunOptions{nullptr}, ins, &iv, 1, outs, 1);
    }
    auto sh = res[0].GetTensorTypeAndShapeInfo().GetShape();
    size_t out_el = 1; for (auto d : sh) out_el *= size_t(d);
    if (out_dt == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        const float* p = res[0].GetTensorData<float>();
        float mn = 1e9f, mx = -1e9f; double sum = 0; size_t nz = 0;
        for (size_t i = 0; i < out_el; ++i) { mn = std::min(mn, p[i]); mx = std::max(mx, p[i]); sum += std::abs(p[i]); if (std::abs(p[i]) > 1e-6f) ++nz; }
        std::cout << "[" << (use_vaip ? "VAIP" : "CPU ") << "] " << key << " FP32 out: min=" << mn << " max=" << mx << " mean_abs=" << (sum/out_el) << " nz=" << nz << "/" << out_el << "\n";
    } else {
        const uint8_t* p = res[0].GetTensorData<uint8_t>();
        uint8_t mn = 255, mx = 0; size_t n128 = 0;
        for (size_t i = 0; i < out_el; ++i) { mn = std::min(mn, p[i]); mx = std::max(mx, p[i]); if (p[i] != 128) ++n128; }
        std::cout << "[" << (use_vaip ? "VAIP" : "CPU ") << "] " << key << " U8 out: min=" << int(mn) << " max=" << int(mx) << " non128=" << n128 << "/" << out_el << "\n";
    }
}

int main() {
    std::string r = "${HOME}/Linux-Auto-SR/repo/deployment/onnx";
    test_model(r + "/pureconv/s2d_balanced_rgb_720p_pureconv_xint8.onnx", "unstripped_fp32io", false);
    test_model(r + "/pureconv/s2d_balanced_rgb_720p_pureconv_xint8.onnx", "unstripped_fp32io", true);
    test_model(r + "/npu_u8io/s2d_balanced_rgb_720p_pureconv_xint8_u8io.onnx", "u8io_with_clip", false);
    test_model(r + "/npu_u8io/s2d_balanced_rgb_720p_pureconv_xint8_u8io.onnx", "u8io_with_clip", true);
    test_model(r + "/npu_u8io/test_noclip_u8io.onnx", "u8io_noclip", false);
    test_model(r + "/npu_u8io/test_noclip_u8io.onnx", "u8io_noclip", true);
}
CPP
g++ -O2 -std=c++17 /tmp/probe_vaip.cpp -I/opt/amd/ryzenai/1.9.0/onnxruntime/include/onnxruntime -L/opt/amd/ryzenai/1.9.0/deployment/lib -lonnxruntime -Wl,-rpath,/opt/amd/ryzenai/1.9.0/deployment/lib:/opt/xilinx/xrt/lib -o /tmp/probe_vaip
/tmp/probe_vaip
' </dev/null
REMOTE_EOF
