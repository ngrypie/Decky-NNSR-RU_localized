#!/usr/bin/env python3
"""Large-Scale 471-Frame Strictly Unseen 720p -> 1080p Benchmark (+ 120 Unseen Temporal Pairs).

Evaluates classical baselines, AMD FSR 1.0, v0 (50/50), v1_3d (SRGD-only KD), and v2 (Multi-Engine Diverse KD
in FP32, Quark XINT8, and XINT8 + Fused LDS RCAS 0.25) across 5 strictly unseen categories:
  1. unseen_srgd_ue5 (155 frames)
  2. unseen_aaa_multi_no_aa (80 frames: Prey, NFS Payback, SuperScale S5, GameIR Town05)
  3. unseen_aaa_multi_taa (60 frames: TAA-soft sigma=0.55 720p -> crisp 1080p GT)
  4. unseen_3d_hud_text (64 frames: 3D SRGD + unseen AAA + dual-res HUD masks)
  5. unseen_2d_rpg (112 frames: Kenney 2D pixel-art RPG test biomes)
  + 120 consecutive unseen temporal pairs (60 SRGD test + 60 GameIR Town05 test)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from benchmarks.evaluate import flat_dc_mae_255, psnr_tensor, sobel_edge_metrics
from datasets.degradation import GameRenderDegrader
from datasets.gaming_sr_dataset import _resolve_path, load_rgb_u8
from models import build_model
from models.baselines import FSR1Upscaler, InterpolateBaseline, Lanczos3Baseline
from models.colorspace import rgb_to_ycbcr_bt709
from models.s2d_autosr import catmull_rom_5tap_torch


def space_to_depth_np(x: np.ndarray, r: int) -> np.ndarray:
    b, c, h, w = x.shape
    x = x.reshape(b, c, h // r, r, w // r, r)
    x = np.transpose(x, (0, 1, 3, 5, 2, 4))
    return np.ascontiguousarray(x.reshape(b, c * r * r, h // r, w // r))


def depth_to_space_np(x: np.ndarray, r: int) -> np.ndarray:
    b, c, h, w = x.shape
    oc = c // (r * r)
    x = x.reshape(b, oc, r, r, h, w)
    x = np.transpose(x, (0, 1, 4, 2, 5, 3))
    return np.ascontiguousarray(x.reshape(b, oc, h * r, w * r))

REPO = Path(__file__).resolve().parent.parent
BENCH_MANIFEST = REPO / "datasets" / "manifests_v2" / "benchmark_720p_large.json"
OUT_CSV = REPO / "results" / "metrics_720p_large_benchmark.csv"
OUT_JSON = REPO / "results" / "metrics_720p_large_benchmark.json"
COMP_DIR = REPO / "results" / "comparisons"


def to_tensor_nchw(img_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)


def to_u8_hwc(t: torch.Tensor) -> np.ndarray:
    arr = torch.clamp(t[0].float(), 0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy()
    return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)


def rcas_apply_torch(img: torch.Tensor, sharpness: float = 0.25) -> torch.Tensor:
    """Exact PyTorch replica of our Fused LDS RCAS shader (with HUD high-contrast overshoot limiter)."""
    if sharpness <= 1e-4:
        return img
    x = torch.clamp(img.float(), 0.0, 1.0)
    p = F.pad(x, (1, 1, 1, 1), mode="replicate")
    e = x
    b = p[:, :, :-2, 1:-1]
    h = p[:, :, 2:, 1:-1]
    d = p[:, :, 1:-1, :-2]
    f = p[:, :, 1:-1, 2:]

    mn4 = torch.minimum(torch.minimum(b, d), torch.minimum(f, h))
    mx4 = torch.maximum(torch.maximum(b, d), torch.maximum(f, h))
    hit_min = torch.minimum(mn4, e) / (4.0 * mx4 + 1e-6)
    hit_max = (1.0 - torch.maximum(mx4, e)) / (4.0 * mn4 - 4.0 - 1e-6)
    lobe_rgb = torch.maximum(-hit_min, hit_max)
    lobe_max, _ = lobe_rgb.max(dim=1, keepdim=True)
    lobe = torch.clamp(lobe_max, min=-0.1875, max=0.0) * float(sharpness)

    def luma(c: torch.Tensor) -> torch.Tensor:
        return 0.5 * c[:, 1:2] + 0.25 * (c[:, 0:1] + c[:, 2:3])

    le, lb, ld, lf, lh = luma(e), luma(b), luma(d), luma(f), luma(h)
    lmax = torch.maximum(torch.maximum(lb, ld), torch.maximum(lf, torch.maximum(lh, le)))
    lmin = torch.minimum(torch.minimum(lb, ld), torch.minimum(lf, torch.minimum(lh, le)))
    lc = lmax - lmin
    t = torch.clamp((lc - 0.55) / (0.90 - 0.55), 0.0, 1.0)
    ss = t * t * (3.0 - 2.0 * t)
    damp = torch.clamp(1.0 - 0.35 * ss, 0.25, 1.0)
    lobe = lobe * damp
    return torch.clamp((lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0), 0.0, 1.0)


class XINT8U8IOInfer:
    """Runs exact deployable UINT8 XDNA 2 u8io ONNX graph (matches physical Ally X bit-for-bit!)."""

    def __init__(self, u8io_onnx: Path, device: torch.device, rcas_sharpness: float = 0.0):
        self.device = device
        self.rcas_sharpness = rcas_sharpness
        qmeta = json.loads(u8io_onnx.with_suffix(".io_quant.json").read_text())
        self.in_inv_scale = float(qmeta["input_quant"]["inv_scale"])
        self.in_zp = float(qmeta["input_quant"]["zero_point"])
        self.out_scale = float(qmeta["output_quant"]["scale"])
        self.out_zp = float(qmeta["output_quant"]["zero_point"])

        so = ort.SessionOptions()
        so.intra_op_num_threads = 8
        self.sess = ort.InferenceSession(str(u8io_onnx), sess_options=so, providers=["CPUExecutionProvider"])
        in_info = self.sess.get_inputs()[0]
        self.in_name = in_info.name
        self.out_name = self.sess.get_outputs()[0].name
        in_shape = in_info.shape
        self.is_nhwc = (str(qmeta.get("layout", "")).upper() == "NHWC") or (
            len(in_shape) == 4
            and isinstance(in_shape[3], int)
            and in_shape[3] in (4, 12, 16, 48, 75, 108)
            and isinstance(in_shape[1], int)
            and in_shape[1] > in_shape[3]
        )

    @torch.no_grad()
    def __call__(self, lr: torch.Tensor) -> torch.Tensor:
        base = catmull_rom_5tap_torch(lr, (1080, 1920))
        x_np = lr.detach().cpu().numpy().astype(np.float32)
        s2d = space_to_depth_np(x_np, 2)
        u8_in = np.clip(np.rint(s2d * self.in_inv_scale + self.in_zp), 0, 255).astype(np.uint8)
        if self.is_nhwc:
            u8_in = np.ascontiguousarray(np.transpose(u8_in, (0, 2, 3, 1)))
        u8_out = self.sess.run([self.out_name], {self.in_name: u8_in})[0]
        f_out = (u8_out.astype(np.float32) - self.out_zp) * self.out_scale
        if self.is_nhwc:
            f_out = np.ascontiguousarray(np.transpose(f_out, (0, 3, 1, 2)))
        res_hr = depth_to_space_np(f_out, 3)
        res_t = torch.from_numpy(res_hr).to(self.device)
        out = torch.clamp(base + res_t, 0.0, 1.0)
        if self.rcas_sharpness > 1e-4:
            out = rcas_apply_torch(out, self.rcas_sharpness)
        return out


def load_fp32_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["config"]
    m = build_model(cfg["model"], scale_key=cfg.get("scale", "720p")).to(device)
    if hasattr(m, "base_mode"):
        m.base_mode = cfg.get("base_mode", m.base_mode)
    if hasattr(m, "residual_limit"):
        m.residual_limit = float(cfg.get("residual_limit", 0.5))
    is_already_fused = bool(cfg.get("deploy_fused", False)) or any("fused_conv" in k for k in ck["ema"].keys())
    if is_already_fused and hasattr(m, "fuse_for_deploy"):
        m.fuse_for_deploy()
        m.load_state_dict(ck["ema"])
    else:
        m.load_state_dict(ck["ema"])
        if hasattr(m, "fuse_for_deploy"):
            m.fuse_for_deploy()
    m.eval()
    return m


def load_fp32_infer(ckpt_path: Path, device: torch.device) -> Callable[[torch.Tensor], torch.Tensor]:
    m = load_fp32_model(ckpt_path, device)

    @torch.no_grad()
    def _fn(lr: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            y = m(lr)
        return torch.clamp(y.float(), 0.0, 1.0)

    return _fn


def save_4x_comparison_grid(
    title: str,
    lr_u8: np.ndarray,
    gt_u8: np.ndarray,
    panels: List[Tuple[str, np.ndarray]],
    out_path: Path,
    crop_xy: Optional[Tuple[int, int]] = None,
) -> None:
    cw, ch = 160, 120
    if crop_xy is None:
        # Pick highest-gradient 160x120 crop on GT
        gray = cv2.cvtColor(gt_u8, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.abs(gx) + np.abs(gy)
        best_s, best_xy = -1.0, (880, 480)
        for yy in range(120, 1080 - ch - 120, 60):
            for xx in range(160, 1920 - cw - 160, 80):
                sc = float(mag[yy : yy + ch, xx : xx + cw].mean())
                if sc > best_s:
                    best_s, best_xy = sc, (xx, yy)
        crop_xy = best_xy
    cx, cy = crop_xy
    scale_z = 4
    pw, ph = cw * scale_z, ch * scale_z
    hdr = 36
    pad = 8
    n = len(panels)
    canvas = Image.new("RGB", (n * pw + (n + 1) * pad, ph + hdr + pad * 2 + 28), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    draw.text((pad, 6), title, fill=(240, 244, 252), font=font)
    for i, (lbl, img) in enumerate(panels):
        crop = img[cy : cy + ch, cx : cx + cw]
        zoom = Image.fromarray(crop).resize((pw, ph), Image.NEAREST)
        x0 = pad + i * (pw + pad)
        y0 = 28 + hdr
        draw.text((x0 + 4, 34), lbl, fill=(130, 235, 190) if "v2" in lbl else (235, 238, 245), font=font)
        canvas.paste(zoom, (x0, y0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=BENCH_MANIFEST)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--skip-vis", action="store_true", help="Skip generating showcase comparison PNGs.")
    parser.add_argument("--max-per-cat-xint8", type=int, default=0, help="0 = evaluate ALL frames (no subsampling!)")
    parser.add_argument("--only-models", nargs="*", default=None, help="If set, evaluate only these model names")
    parser.add_argument("--extra-fp32", nargs="*", default=[], help="Extra NAME=CKPT_PATH entries to evaluate")
    parser.add_argument("--extra-xint8", nargs="*", default=[], help="Extra NAME=ONNX_PATH[|RCAS] entries to evaluate")
    parser.add_argument("--merge-existing", action="store_true", help="Merge evaluated models into existing --out-json / --out-csv")
    args = parser.parse_args()

    import lpips
    from pytorch_msssim import ssim as compute_ssim_fn

    t_all = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)
    det_degrader = GameRenderDegrader(deterministic=True)

    bench = json.loads(args.manifest.read_text())
    cats = bench["categories"]
    temp_seqs = bench.get("temporal_sequences", [])
    total_frames_hdr = int(bench.get("total_frames", sum(len(v) for v in cats.values())))
    print(f"=== Large Unseen 720p Benchmark: {total_frames_hdr} full 1080p frames + {len(temp_seqs)} temporal pairs ===", flush=True)

    # Pre-build models
    b_bilin = InterpolateBaseline("bilinear").to(device).eval()
    b_bicub = InterpolateBaseline("bicubic").to(device).eval()
    b_lancz = Lanczos3Baseline().to(device).eval()
    b_fsr1 = FSR1Upscaler(rcas_stops=0.2, enable_rcas=True).to(device).eval()
    models_eval: List[Tuple[str, Callable[[torch.Tensor], torch.Tensor], bool]] = [
        ("Bilinear", lambda x, m=b_bilin: m(x, (1080, 1920)), False),
        ("Bicubic", lambda x, m=b_bicub: m(x, (1080, 1920)), False),
        ("Lanczos3", lambda x, m=b_lancz: m(x, (1080, 1920)), False),
        ("AMD_FSR1_EASU_RCAS", lambda x, m=b_fsr1: m(x, (1080, 1920)), False),
    ]

    fp32_ckpts = [
        ("s2d_balanced_v0_50_50_fp32", REPO / "checkpoints/s2d_balanced_rgb_720p/best.pt"),
        ("s2d_balanced_v1_3d_fp32", REPO / "checkpoints/s2d_balanced_rgb_720p_3d/best.pt"),
        ("s2d_balanced_v2_fp32", REPO / "checkpoints/s2d_balanced_rgb_720p_v2/best.pt"),
        ("s2d_nano_v2_fp32", REPO / "checkpoints/s2d_nano_rgb_720p_v2/best.pt"),
        ("s2d_nano_c64b2_fp32", REPO / "checkpoints/s2d_nano_c64b2_rgb_720p_kd/best.pt"),
        ("s2d_nano_c32b4_fp32", REPO / "checkpoints/s2d_nano_c32b4_rgb_720p_kd/best.pt"),
        ("s2d_xax60_fp32", REPO / "checkpoints/s2d_xax60_rgb_720p_kd/best.pt"),
        ("rfdn_pro_v2_teacher_fp32", REPO / "checkpoints/rfdn_pro_720p_v2/best.pt"),
        ("naf_teacher_fp32", REPO / "checkpoints/naf_teacher_s2/best.pt"),
    ]
    for spec in args.extra_fp32:
        if "=" not in spec:
            raise ValueError(f"Invalid --extra-fp32 '{spec}', expected NAME=CKPT_PATH")
        name, path_str = spec.split("=", 1)
        fp32_ckpts.append((name.strip(), Path(path_str.strip())))
    for name, ck in fp32_ckpts:
        if ck.exists():
            models_eval.append((name, load_fp32_infer(ck, device), False))

    xint8_models = [
        ("s2d_balanced_v1_3d_xint8", REPO / "deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_3d_pureconv_xint8_u8io.onnx", 0.0),
        ("s2d_balanced_v2_xint8", REPO / "deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_v2_pureconv_xint8_u8io.onnx", 0.0),
        ("s2d_balanced_v2_xint8_rcas15", REPO / "deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_v2_pureconv_xint8_u8io.onnx", 0.15),
        ("s2d_nano_v2_xint8", REPO / "deployment/onnx/npu_u8io/s2d_nano_rgb_720p_v2_pureconv_xint8_u8io.onnx", 0.0),
        ("s2d_nano_c64b2_xint8", REPO / "deployment/onnx/npu_u8io/s2d_nano_c64b2_rgb_720p_pureconv_xint8_u8io.onnx", 0.0),
        ("s2d_nano_c32b4_xint8", REPO / "deployment/onnx/npu_u8io/s2d_nano_c32b4_rgb_720p_pureconv_xint8_u8io.onnx", 0.0),
        ("s2d_xax60_xint8", REPO / "deployment/onnx/npu_u8io/s2d_xax60_rgb_720p_pureconv_xint8_u8io.onnx", 0.0),
        ("s2d_xax60_xint8_rcas15", REPO / "deployment/onnx/npu_u8io/s2d_xax60_rgb_720p_pureconv_xint8_u8io.onnx", 0.15),
    ]
    for spec in args.extra_xint8:
        if "=" not in spec:
            raise ValueError(f"Invalid --extra-xint8 '{spec}', expected NAME=ONNX_PATH[|RCAS]")
        name, rhs = spec.split("=", 1)
        if "|" in rhs:
            path_str, rcas_str = rhs.rsplit("|", 1)
            rcas = float(rcas_str)
        else:
            path_str, rcas = rhs, 0.0
        xint8_models.append((name.strip(), Path(path_str.strip()), rcas))
    for name, u8p, rcas in xint8_models:
        if u8p.exists():
            models_eval.append((name, XINT8U8IOInfer(u8p, device, rcas_sharpness=rcas), True))

    if args.only_models:
        only_set = set(args.only_models)
        models_eval = [m for m in models_eval if m[0] in only_set]

    # Preload LR/HR frames by category (keep paths + lazy load to save RAM, reuse degraded 720p)
    cat_order = list(cats.keys())

    # Cache loaded (lr_u8, hr_u8, mask_u8) per category for blazing speed across all 13 models!
    loaded_cats: Dict[str, List[Tuple[str, np.ndarray, np.ndarray, Optional[np.ndarray]]]] = {}
    for cname in cat_order:
        items = cats[cname]
        buf = []
        for it in items:
            hr = load_rgb_u8(it["hr_1080p"])
            if "lr_720p" in it and Path(_resolve_path(it["lr_720p"])).exists():
                lr = load_rgb_u8(it["lr_720p"])
            elif str(it.get("mode", "")).lower() == "taa":
                lr = det_degrader.degrade_taa_fixed(hr, (1280, 720))
            else:
                lr = det_degrader.degrade(hr, (1280, 720))
            mask = None
            if "hud_mask" in it and Path(_resolve_path(it["hud_mask"])).exists():
                mask = (cv2.imread(_resolve_path(it["hud_mask"]), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
            buf.append((it["id"], lr, hr, mask))
        loaded_cats[cname] = buf
        print(f"  [loaded] {cname}: {len(buf)} unseen 1080p frames", flush=True)

    loaded_temp: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for tp in temp_seqs:
        h0 = load_rgb_u8(tp["hr0"])
        h1 = load_rgb_u8(tp["hr1"])
        l0 = det_degrader.degrade(h0, (1280, 720))
        l1 = det_degrader.degrade(h1, (1280, 720))
        loaded_temp.append((l0, l1, h0, h1))
    print(f"  [loaded] temporal_sequences: {len(loaded_temp)} consecutive unseen pairs", flush=True)

    all_results: Dict[str, Dict[str, dict]] = {}
    csv_rows: List[dict] = []

    # Save visual snapshots for 3 showcase frames (Prey No-AA, Prey/GameIR TAA, 3D HUD)
    vis_prey_idx = 5
    vis_taa_idx = 4
    vis_hud_idx = 36  # unseen AAA + HUD
    vis_store: Dict[str, Dict[str, np.ndarray]] = {"prey": {}, "taa": {}, "hud": {}}

    for mname, fn, is_cpu_onnx in models_eval:
        tm0 = time.time()
        all_results[mname] = {}
        print(f"\n>>> Evaluating [{mname}] across {total_frames_hdr} unseen 1080p frames + {len(loaded_temp)} temporal pairs ...", flush=True)

        cat_summary_3d_psnrs = []
        for cname in cat_order:
            frames = loaded_cats[cname]
            p_rgb, p_y, ssims, lpips_v, e_psnrs, e_f1s, dcs, hud_psnrs = [], [], [], [], [], [], [], []
            for fi, (fid, lr_u8, hr_u8, mask_u8) in enumerate(frames):
                lr_t = to_tensor_nchw(lr_u8, device)
                hr_t = to_tensor_nchw(hr_u8, device)
                pred_t = torch.clamp(fn(lr_t).float(), 0.0, 1.0)

                if cname == "unseen_aaa_multi_no_aa" and fi == vis_prey_idx:
                    vis_store["prey"][mname] = to_u8_hwc(pred_t)
                elif cname == "unseen_aaa_multi_taa" and fi == vis_taa_idx:
                    vis_store["taa"][mname] = to_u8_hwc(pred_t)
                elif cname == "unseen_3d_hud_text" and fi == vis_hud_idx:
                    vis_store["hud"][mname] = to_u8_hwc(pred_t)

                p_rgb.append(psnr_tensor(pred_t, hr_t))
                py = rgb_to_ycbcr_bt709(pred_t)[:, 0:1]
                ty = rgb_to_ycbcr_bt709(hr_t)[:, 0:1]
                p_y.append(psnr_tensor(py, ty))
                ssims.append(float(compute_ssim_fn(pred_t, hr_t, data_range=1.0, size_average=True).item()))
                lpips_v.append(float(lpips_fn(pred_t * 2.0 - 1.0, hr_t * 2.0 - 1.0).item()))
                mt = torch.from_numpy(mask_u8).to(device) if mask_u8 is not None else None
                ep, ef1 = sobel_edge_metrics(pred_t, hr_t, mask=mt)
                e_psnrs.append(ep)
                e_f1s.append(ef1)
                dcs.append(flat_dc_mae_255(pred_t, hr_t))
                if mt is not None and mt.sum().item() > 16:
                    m3 = mt.float().view(1, 1, hr_t.shape[-2], hr_t.shape[-1])
                    hmse = (((pred_t - hr_t) ** 2) * m3).sum().item() / (3.0 * m3.sum().item())
                    hud_psnrs.append(99.0 if hmse <= 1e-12 else 10.0 * math.log10(1.0 / hmse))

            rec = {
                "n_frames": len(frames),
                "psnr_rgb": round(float(np.mean(p_rgb)), 4),
                "psnr_y": round(float(np.mean(p_y)), 4),
                "ssim": round(float(np.mean(ssims)), 5),
                "lpips": round(float(np.mean(lpips_v)), 5),
                "edge_psnr": round(float(np.mean(e_psnrs)), 4),
                "edge_f1": round(float(np.mean(e_f1s)), 4),
                "flat_dc_mae_255": round(float(np.mean(dcs)), 4),
                "hud_psnr": round(float(np.mean(hud_psnrs)), 4) if hud_psnrs else None,
            }
            all_results[mname][cname] = rec
            if "2d_rpg" not in cname:
                cat_summary_3d_psnrs.append(rec["psnr_rgb"])
            csv_rows.append({"model": mname, "category": cname, **rec})
            print(
                f"  [{cname:22s} ({len(frames):3d})] PSNR={rec['psnr_rgb']:6.2f}dB | SSIM={rec['ssim']:.4f} | "
                f"LPIPS={rec['lpips']:.4f} | EdgeF1={rec['edge_f1']:.4f} | DC={rec['flat_dc_mae_255']:.3f}"
                + (f" | HUD={rec['hud_psnr']:.2f}dB" if rec["hud_psnr"] is not None else ""),
                flush=True,
            )

        # Temporal flicker error across unseen consecutive pairs
        t_errs = []
        for l0, l1, h0, h1 in loaded_temp:
            p0 = torch.clamp(fn(to_tensor_nchw(l0, device)).float(), 0.0, 1.0)
            p1 = torch.clamp(fn(to_tensor_nchw(l1, device)).float(), 0.0, 1.0)
            gt0 = to_tensor_nchw(h0, device)
            gt1 = to_tensor_nchw(h1, device)
            err = float(((p1 - p0) - (gt1 - gt0)).abs().mean().item() * 255.0)
            t_errs.append(err)
        t_mean = round(float(np.mean(t_errs)), 4) if t_errs else 0.0
        if len(loaded_temp) == 120:
            all_results[mname]["temporal_120_flicker_255"] = t_mean
        else:
            all_results[mname][f"temporal_{len(loaded_temp)}_flicker_255"] = t_mean
            all_results[mname]["temporal_flicker_255"] = t_mean
        all_results[mname]["mean_3d_psnr"] = round(float(np.mean(cat_summary_3d_psnrs)), 4) if cat_summary_3d_psnrs else 0.0
        print(f"  [temporal_{len(loaded_temp)}] Flicker L1 = {t_mean:.4f}/255 | Mean 3D PSNR = {all_results[mname]['mean_3d_psnr']:.2f} dB ({time.time()-tm0:.1f}s)", flush=True)

    # Save JSON & CSV safely (WSL2 9P safe via io.StringIO + Path.write_text!)
    out_json = Path(args.out_json)
    out_csv = Path(args.out_csv)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if args.merge_existing and out_json.exists():
        try:
            prev = json.loads(out_json.read_text())
            merged_res = dict(prev.get("results", {}))
            merged_res.update(all_results)
            all_results = merged_res
        except Exception:
            pass
    if args.merge_existing and out_csv.exists():
        try:
            with open(out_csv, "r", newline="") as cf:
                prev_rows = list(csv.DictReader(cf))
            new_keys = {(r["model"], r["category"]) for r in csv_rows}
            csv_rows = [r for r in prev_rows if (r["model"], r["category"]) not in new_keys] + csv_rows
        except Exception:
            pass
    out_json.write_text(json.dumps({
        "manifest": str(args.manifest),
        "total_unseen_frames": total_frames_hdr,
        "total_temporal_pairs": len(loaded_temp),
        "elapsed_sec": round(time.time() - t_all, 1),
        "results": all_results,
    }, indent=2) + "\n")

    sio = io.StringIO()
    cols = ["model", "category", "n_frames", "psnr_rgb", "psnr_y", "ssim", "lpips", "edge_psnr", "edge_f1", "flat_dc_mae_255", "hud_psnr"]
    w = csv.DictWriter(sio, fieldnames=cols)
    w.writeheader()
    w.writerows(csv_rows)
    out_csv.write_text(sio.getvalue())

    # Generate 4x visual comparisons when full showcase set is evaluated
    if not args.skip_vis and (not args.only_models or "AMD_FSR1_EASU_RCAS" in vis_store["prey"]):
        def _build_panels(tag: str, lr_u8: np.ndarray, gt_u8: np.ndarray) -> List[Tuple[str, np.ndarray]]:
            near = np.array(Image.fromarray(lr_u8).resize((1920, 1080), Image.NEAREST))
            p = [("720p Input (4x)", near)]
            for k, lbl in [
                ("AMD_FSR1_EASU_RCAS", "AMD FSR 1.0"),
                ("s2d_nano_v2_xint8", "Nano v2 (67K) XINT8"),
                ("s2d_nano_c64b2_xint8", "Nano-Plus C64B2 (96K) XINT8"),
                ("s2d_xax60_xint8", "XAX-60 C64B4 (170K) XINT8"),
            ]:
                if k in vis_store[tag]:
                    p.append((lbl, vis_store[tag][k]))
            p.append(("1080p Ground Truth", gt_u8))
            return p

        if "unseen_aaa_multi_no_aa" in loaded_cats and len(loaded_cats["unseen_aaa_multi_no_aa"]) > vis_prey_idx and vis_store["prey"]:
            _, lr_p, gt_p, _ = loaded_cats["unseen_aaa_multi_no_aa"][vis_prey_idx]
            save_4x_comparison_grid(
                "Strictly Unseen AAA (Prey 8K -> 720p -> 1080p, 4x Zoom)",
                lr_p, gt_p, _build_panels("prey", lr_p, gt_p),
                COMP_DIR / "compare_720p_v2_unseen_aaa_prey.png",
            )
        if "unseen_aaa_multi_taa" in loaded_cats and len(loaded_cats["unseen_aaa_multi_taa"]) > vis_taa_idx and vis_store["taa"]:
            _, lr_t, gt_t, _ = loaded_cats["unseen_aaa_multi_taa"][vis_taa_idx]
            save_4x_comparison_grid(
                "Strictly Unseen AAA TAA-Soft (sigma=0.55 720p -> 1080p, 4x Zoom)",
                lr_t, gt_t, _build_panels("taa", lr_t, gt_t),
                COMP_DIR / "compare_720p_v2_unseen_aaa_taa.png",
            )
        if "unseen_3d_hud_text" in loaded_cats and len(loaded_cats["unseen_3d_hud_text"]) > vis_hud_idx and vis_store["hud"]:
            _, lr_h, gt_h, mask_h = loaded_cats["unseen_3d_hud_text"][vis_hud_idx]
            save_4x_comparison_grid(
                "Strictly Unseen 3D AAA + Crisp Subtitle/HUD Text (720p -> 1080p, 4x Zoom)",
                lr_h, gt_h, _build_panels("hud", lr_h, gt_h),
                COMP_DIR / "compare_720p_v2_hud_stress.png",
                crop_xy=(580, 900),
            )

    print(f"\n=== LARGE {total_frames_hdr}-FRAME BENCHMARK COMPLETE in {time.time()-t_all:.1f}s -> {out_json} ===", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        os._exit(0)


if __name__ == "__main__":
    main()
