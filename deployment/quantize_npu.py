#!/usr/bin/env python3
"""AMD Quark XINT8 (Ryzen AI XDNA 2 NPU) quantization & FP32-vs-XINT8 evaluation script.

Supports RGB & Luma-only models, S2D_AutoSR (both D2S npucore & PureConv), and flat-LR RepGameSR.
Runs inside ${HOME}/.venvs/autosr-npu using amd-quark 0.13 with official XINT8 preset.
"""

import argparse
from collections import deque
import json
import math
from pathlib import Path
from typing import Dict, List
import numpy as np
import onnx
import onnxruntime as ort
try:
    from onnxruntime.quantization.calibrate import CalibrationDataReader
except ImportError:  # pragma: no cover
    CalibrationDataReader = object

from datasets.degradation import GameRenderDegrader
from datasets.gaming_sr_dataset import SCALE_SPECS, load_rgb_u8
from datasets.hud_augment import DualResHUDAugmentor


def topo_sort_onnx(onnx_path: Path) -> None:
    """Kahn topological sort on ONNX graph nodes (fixes Quark HardSigmoid/node ordering)."""
    model = onnx.load(str(onnx_path))
    graph = model.graph
    nodes = list(graph.node)
    if len(nodes) <= 1:
        return

    producer: Dict[str, int] = {}
    for idx, node in enumerate(nodes):
        for out in node.output:
            if out:
                producer[out] = idx

    in_deg = [0] * len(nodes)
    adj: List[List[int]] = [[] for _ in range(len(nodes))]
    for idx, node in enumerate(nodes):
        seen_parents = set()
        for inp in node.input:
            if inp and inp in producer:
                p = producer[inp]
                if p != idx and p not in seen_parents:
                    seen_parents.add(p)
                    adj[p].append(idx)
                    in_deg[idx] += 1

    q = deque(i for i, d in enumerate(in_deg) if d == 0)
    ordered = []
    while q:
        u = q.popleft()
        ordered.append(nodes[u])
        for v in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)

    if len(ordered) != len(nodes):
        raise RuntimeError(f"Cycle detected during ONNX topo_sort for {onnx_path}")

    del graph.node[:]
    graph.node.extend(ordered)
    onnx.save(model, str(onnx_path))


def space_to_depth_np(x: np.ndarray, r: int) -> np.ndarray:
    if r == 1:
        return np.ascontiguousarray(x)
    b, c, h, w = x.shape
    x = x.reshape(b, c, h // r, r, w // r, r)
    x = np.transpose(x, (0, 1, 3, 5, 2, 4))
    return np.ascontiguousarray(x.reshape(b, c * r * r, h // r, w // r))


def depth_to_space_np(x: np.ndarray, r: int) -> np.ndarray:
    if r == 1:
        return x
    b, c, h, w = x.shape
    oc = c // (r * r)
    x = x.reshape(b, oc, r, r, h, w)
    x = np.transpose(x, (0, 1, 4, 2, 5, 3))
    return np.ascontiguousarray(x.reshape(b, oc, h * r, w * r))


def rgb_to_y_np(x_rgb_nchw: np.ndarray) -> np.ndarray:
    """BT.709 luma: (1,3,H,W) -> (1,1,H,W)."""
    return (0.2126 * x_rgb_nchw[:, 0:1] + 0.7152 * x_rgb_nchw[:, 1:2] + 0.0722 * x_rgb_nchw[:, 2:3]).astype(np.float32)


class GamingCalibrationReader(CalibrationDataReader):
    def __init__(self, input_name: str, calib_tensors: List[np.ndarray]):
        self.input_name = input_name
        self.data = calib_tensors
        self._iter = iter(self.data)

    def get_next(self):
        try:
            x = next(self._iter)
            return {self.input_name: x}
        except StopIteration:
            return None

    def rewind(self):
        self._iter = iter(self.data)


def infer_input_spec(in_shape: List[int], scale_key: str) -> tuple[int, bool]:
    """Infer (r_down, luma_only) from ONNX 4D input shape (NCHW or NHWC) and scale."""
    lr_w, lr_h = SCALE_SPECS[scale_key]["lr_wh"]
    if _is_nhwc_shape(in_shape):
        h, w, in_ch = in_shape[1], in_shape[2], in_shape[3]
    else:
        in_ch, h, w = in_shape[1], in_shape[2], in_shape[3]
    r_down = max(1, int(round(lr_w / w)))
    luma_only = (in_ch == r_down * r_down)
    return r_down, luma_only


def _is_nhwc_shape(shape: List[int]) -> bool:
    return len(shape) == 4 and shape[3] in (4, 12, 16, 48, 75, 108) and shape[1] > shape[3]


def build_calibration_tensors(
    manifest_dir: Path, scale_key: str, r_down: int, luma_only: bool, n_samples: int = 32, ratio_3d: float = 0.5
) -> List[np.ndarray]:
    spec = SCALE_SPECS[scale_key]
    srgd = json.loads((manifest_dir / "srgd_manifest.json").read_text())["splits"]["train"]
    rpg = json.loads((manifest_dir / "rpg2d_manifest.json").read_text())["splits"]["train"]
    degrader = GameRenderDegrader(deterministic=True)
    hud_aug = DualResHUDAugmentor()
    rng = np.random.default_rng(777)

    tensors: List[np.ndarray] = []
    n_3d = max(1, min(n_samples - 1, int(round(n_samples * ratio_3d))))
    for i in np.linspace(0, len(srgd) - 1, n_3d, dtype=int):
        e = srgd[int(i)]
        hr = load_rgb_u8(e["hr_1080p"])
        lr = load_rgb_u8(e["lr_540p"]) if scale_key == "540p" else degrader.degrade(hr, spec["lr_wh"])
        if i % 2 == 0:
            lr, _, _ = hud_aug.apply_pair(lr, hr, rng)
        x = np.transpose(lr.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        if luma_only:
            x = rgb_to_y_np(x)
        tensors.append(space_to_depth_np(x, r_down).astype(np.float32))

    for i in np.linspace(0, len(rpg) - 1, n_samples - n_3d, dtype=int):
        e = rpg[int(i)]
        lr = load_rgb_u8(e[f"lr_{scale_key}"])
        x = np.transpose(lr.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        if luma_only:
            x = rgb_to_y_np(x)
        tensors.append(space_to_depth_np(x, r_down).astype(np.float32))

    return tensors


def psnr_np(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def _unpack_res_to_1080p(res: np.ndarray, luma_only: bool) -> np.ndarray:
    import cv2
    _, c, h, w = res.shape
    base_c = 1 if luma_only else 3
    if c > base_c:
        r_up = int(round(math.sqrt(c / base_c)))
        res = depth_to_space_np(res, r_up)
    if res.shape[2:] != (1080, 1920):
        # 900p hybrid (1600x900 -> 1920x1080)
        res_hwc = np.transpose(res[0], (1, 2, 0))
        up = cv2.resize(res_hwc, (1920, 1080), interpolation=cv2.INTER_LINEAR)
        if up.ndim == 2:
            up = up[:, :, None]
        res = np.transpose(up, (2, 0, 1))[None, ...].astype(np.float32)
    return res


def build_calibration_tensors_from_manifest(
    calib_manifest: Path, r_down: int, luma_only: bool
) -> List[np.ndarray]:
    data = json.loads(calib_manifest.read_text())
    items = data.get("items", [])
    tensors: List[np.ndarray] = []
    for it in items:
        lr = load_rgb_u8(it["lr_720p"])
        x = np.transpose(lr.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        if luma_only:
            x = rgb_to_y_np(x)
        tensors.append(space_to_depth_np(x, r_down).astype(np.float32))
    return tensors


def quantize_and_verify(
    fp32_onnx: Path,
    out_onnx: Path,
    scale_key: str,
    manifest_dir: Path,
    golden_npz: Path | None,
    n_calib: int = 32,
    preset: str = "XINT8",
    ratio_3d: float = 0.5,
    calib_manifest: Path | None = None,
    no_cle: bool = False,
) -> dict:
    m = onnx.load(str(fp32_onnx))
    in_vi = m.graph.input[0]
    in_name = in_vi.name
    in_shape = [d.dim_value for d in in_vi.type.tensor_type.shape.dim]
    is_nhwc = _is_nhwc_shape(in_shape)
    r_down, luma_only = infer_input_spec(in_shape, scale_key)

    if calib_manifest is not None and calib_manifest.exists():
        calib_tensors = build_calibration_tensors_from_manifest(calib_manifest, r_down, luma_only)
        print(f"[quantize] {fp32_onnx.name} | preset={preset} | no_cle={no_cle} | in_shape={in_shape} (r_down={r_down}, luma={luma_only}) | calib_manifest={calib_manifest.name} ({len(calib_tensors)} frames)")
    else:
        print(f"[quantize] {fp32_onnx.name} | preset={preset} | no_cle={no_cle} | in_shape={in_shape} (r_down={r_down}, luma={luma_only}) | calib={n_calib} (3D={ratio_3d:.2f})")
        calib_tensors = build_calibration_tensors(manifest_dir, scale_key, r_down, luma_only, n_samples=n_calib, ratio_3d=ratio_3d)
    if is_nhwc:
        calib_tensors = [np.ascontiguousarray(np.transpose(t, (0, 2, 3, 1))) for t in calib_tensors]
    reader = GamingCalibrationReader(in_name, calib_tensors)

    from quark.onnx import ModelQuantizer
    from quark.onnx.quantization.config.config import Config
    from quark.onnx.quantization.config.custom_config import get_default_config

    qcfg = get_default_config(preset)
    qcfg.print_summary = False
    if no_cle:
        qcfg.include_cle = False
    config = Config(global_quant_config=qcfg)
    quantizer = ModelQuantizer(config)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    quantizer.quantize_model(str(fp32_onnx), str(out_onnx), reader)
    topo_sort_onnx(out_onnx)

    sess_fp32 = ort.InferenceSession(str(fp32_onnx), providers=["CPUExecutionProvider"])
    sess_q = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])

    eval_res = {
        "fp32_onnx": str(fp32_onnx),
        "quant_onnx": str(out_onnx),
        "preset": preset,
        "scale": scale_key,
        "r_down": r_down,
        "luma_only": luma_only,
        "fp32_kb": round(fp32_onnx.stat().st_size / 1024.0, 2),
        "quant_kb": round(out_onnx.stat().st_size / 1024.0, 2),
    }

    if golden_npz and golden_npz.exists():
        from PIL import Image
        g = np.load(golden_npz)
        for tag in ("3d", "2d"):
            s2d = g[f"s2d_{tag}"].astype(np.float32)
            hr = g[f"hr_{tag}"].astype(np.float32)
            lr = g[f"lr_{tag}"].astype(np.float32)
            base = np.clip(
                np.transpose(
                    Image.fromarray(
                        np.clip(np.rint(np.transpose(lr[0], (1, 2, 0)) * 255.0), 0, 255).astype(np.uint8)
                    ).resize((1920, 1080), resample=Image.Resampling.BICUBIC),
                    (2, 0, 1),
                )[None, ...].astype(np.float32) / 255.0,
                0.0, 1.0,
            )
            s2d_in = np.ascontiguousarray(np.transpose(s2d, (0, 2, 3, 1))) if is_nhwc else s2d
            raw_fp32 = sess_fp32.run(None, {in_name: s2d_in})[0]
            raw_q = sess_q.run(None, {in_name: s2d_in})[0]
            if is_nhwc:
                raw_fp32 = np.ascontiguousarray(np.transpose(raw_fp32, (0, 3, 1, 2)))
                raw_q = np.ascontiguousarray(np.transpose(raw_q, (0, 3, 1, 2)))
            res_fp32 = _unpack_res_to_1080p(raw_fp32, luma_only)
            res_q = _unpack_res_to_1080p(raw_q, luma_only)
            out_fp32 = np.clip(base + res_fp32, 0.0, 1.0)
            out_q = np.clip(base + res_q, 0.0, 1.0)
            p_fp32 = psnr_np(out_fp32, hr)
            p_q = psnr_np(out_q, hr)
            eval_res[f"golden_{tag}_fp32_psnr"] = round(p_fp32, 4)
            eval_res[f"golden_{tag}_xint8_psnr"] = round(p_q, 4)
            eval_res[f"golden_{tag}_delta_db"] = round(p_q - p_fp32, 4)
            eval_res[f"golden_{tag}_res_mae_255"] = round(float(np.mean(np.abs(res_fp32 - res_q)) * 255.0), 4)
        print(
            f"  [golden] 3D: FP32={eval_res['golden_3d_fp32_psnr']:.2f}dB vs XINT8={eval_res['golden_3d_xint8_psnr']:.2f}dB "
            f"(delta={eval_res['golden_3d_delta_db']:+.3f}dB) | "
            f"2D: FP32={eval_res['golden_2d_fp32_psnr']:.2f}dB vs XINT8={eval_res['golden_2d_xint8_psnr']:.2f}dB "
            f"(delta={eval_res['golden_2d_delta_db']:+.3f}dB)"
        )
    return eval_res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32-onnx", type=Path, required=True)
    parser.add_argument("--out-onnx", type=Path, required=True)
    parser.add_argument("--scale", type=str, required=True, choices=["540p", "720p", "900p"])
    parser.add_argument("--manifest-dir", type=Path, default=Path("/mnt/d/Bazzite-NPU/datasets/manifests"))
    parser.add_argument("--calib-manifest", type=Path, default=None)
    parser.add_argument("--golden-npz", type=Path, default=None)
    parser.add_argument("--n-calib", type=int, default=32)
    parser.add_argument("--ratio-3d", type=float, default=0.5)
    parser.add_argument("--preset", type=str, default="XINT8")
    parser.add_argument("--no-cle", action="store_true", help="Disable Cross-Layer Equalization (recommended for PoT-QAT models)")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    res = quantize_and_verify(
        args.fp32_onnx, args.out_onnx, args.scale, args.manifest_dir, args.golden_npz,
        args.n_calib, args.preset, args.ratio_3d, args.calib_manifest, no_cle=args.no_cle
    )
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
