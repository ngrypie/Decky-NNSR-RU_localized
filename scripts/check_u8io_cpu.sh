#!/usr/bin/env bash
set -euo pipefail
# Check CPU ORT on workstation first AND check ORT C++ return value on Ally X!
${HOME}/.venvs/autosr-npu/bin/python - <<'PYEOF'
import numpy as np, onnx, onnxruntime as ort
p = "/mnt/d/Bazzite-NPU/deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_pureconv_xint8_u8io.onnx"
m = onnx.load(p)
print("WORKSTATION ONNX nodes head:", [(n.op_type, list(n.input)[:2], list(n.output)) for n in m.graph.node[:4]])
print("WORKSTATION ONNX nodes tail:", [(n.op_type, list(n.input)[:2], list(n.output)) for n in m.graph.node[-4:]])
g = np.load("/mnt/d/Bazzite-NPU/deployment/test_vectors/s2d_balanced_rgb_720p_golden.npz")
s2d_u8 = np.clip(np.rint(g["s2d_2d"] * 128.0 + 128.0), 0, 255).astype(np.uint8)
sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
out = sess.run(None, {sess.get_inputs()[0].name: s2d_u8})[0]
print(f"WORKSTATION CPU ORT u8io out: dtype={out.dtype} min={out.min()} max={out.max()} mean={out.mean():.2f} non128={(out!=128).sum()}/{out.size}")
PYEOF
