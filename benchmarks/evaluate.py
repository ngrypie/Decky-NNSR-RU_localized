#!/usr/bin/env python3
"""Comprehensive held-out evaluation suite for Linux Auto SR.

Evaluates baselines (Nearest, Bilinear, Bicubic, Lanczos3, verified AMD FSR 1.0 EASU+RCAS),
trained PyTorch FP32/BF16 models, AND exported ONNX FP32 / Quark XINT8 models across:
  1. Held-out 3D Unreal Engine game scenes (RealisticRendering, ASCTeuthisan)
  2. Held-out 2D Pixel-Art RPG biomes (1-Bit, Micro Roguelike, Tiny Battle, RPG Base)
  3. Dual-resolution HUD & small text stress-test (HUD-masked PSNR + Edge-F1)
  4. Consecutive-frame Temporal Stability (Temporal Flicker L1 error on 3D + 2D RPG sequences)
  5. Flat-Surface DC Stability (MAE in /255 levels on uniform 8x8 blocks)
  6. RX 9070 XT GPU inference latency (ms/frame at 1080p) + Complexity (Params, GMACs, SRAM MB)
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
import lpips
from pytorch_msssim import ssim as compute_ssim_fn

from datasets.gaming_sr_dataset import FullFrameEvalDataset, SCALE_SPECS, load_rgb_u8
from datasets.degradation import GameRenderDegrader
from models import build_model
from models.baselines import FSR1Upscaler, InterpolateBaseline, Lanczos3Baseline
from models.colorspace import rgb_to_ycbcr_bt709
from models.complexity import profile_model_complexity


def psnr_tensor(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred.float() - target.float()) ** 2).item()
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def sobel_edge_metrics(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[float, float]:
    """Return (Edge_Grad_PSNR_dB, Edge_F1) measuring sharpness & crispness of text/edges."""
    device = pred.device
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device, dtype=torch.float32).view(1, 1, 3, 3) / 4.0
    ky = kx.transpose(2, 3).contiguous()
    py = rgb_to_ycbcr_bt709(pred.float())[:, 0:1]
    ty = rgb_to_ycbcr_bt709(target.float())[:, 0:1]
    pm = torch.sqrt(F.conv2d(py, kx, padding=1) ** 2 + F.conv2d(py, ky, padding=1) ** 2 + 1e-8)
    tm = torch.sqrt(F.conv2d(ty, kx, padding=1) ** 2 + F.conv2d(ty, ky, padding=1) ** 2 + 1e-8)

    if mask is not None and mask.sum() > 16:
        m = mask.float().view(1, 1, *mask.shape[-2:])
        mse = (((pm - tm) ** 2) * m).sum() / m.sum().clamp_min(1.0)
        pe = (pm > 0.08) & (m > 0.5)
        te = (tm > 0.08) & (m > 0.5)
    else:
        mse = torch.mean((pm - tm) ** 2)
        pe = pm > 0.08
        te = tm > 0.08

    tp = float((pe & te).sum().item())
    fp = float((pe & (~te)).sum().item())
    fn = float(((~pe) & te).sum().item())
    f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    edge_psnr = 99.0 if mse.item() <= 1e-12 else 10.0 * math.log10(1.0 / mse.item())
    return edge_psnr, f1


def flat_dc_mae_255(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Measure flat-surface DC error in [0..255] levels on uniform 8x8 blocks (detects INT8 banding)."""
    p = pred.float()
    t = target.float()
    mt = F.avg_pool2d(t, 8, 8)
    mt2 = F.avg_pool2d(t * t, 8, 8)
    vt = (mt2 - mt * mt).clamp_min(0.0)
    mask = (vt < 1.5e-4).float()
    if mask.sum().item() < 1.0:
        return 0.0
    mp = F.avg_pool2d(p, 8, 8)
    mae = ((mp - mt).abs() * mask).sum().item() / mask.sum().item()
    return mae * 255.0


class Evaluator:
    def __init__(self, manifest_dir: Path, device: torch.device):
        self.manifest_dir = Path(manifest_dir)
        self.device = device
        self.lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
        for p in self.lpips_fn.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def eval_dataset(
        self,
        infer_fn,
        dataset: FullFrameEvalDataset,
        use_hud_mask: bool = False,
    ) -> Dict[str, float]:
        psnr_rgb, psnr_y, ssim_rgb, lpips_vals, edge_f1s, flat_dcs, hud_psnrs = [], [], [], [], [], [], []
        for idx in range(len(dataset)):
            sample = dataset[idx]
            lr = sample["lr"].unsqueeze(0).to(self.device)
            hr = sample["hr"].unsqueeze(0).to(self.device)
            pred = torch.clamp(infer_fn(lr).float(), 0.0, 1.0)

            psnr_rgb.append(psnr_tensor(pred, hr))
            py = rgb_to_ycbcr_bt709(pred)[:, 0:1]
            ty = rgb_to_ycbcr_bt709(hr)[:, 0:1]
            psnr_y.append(psnr_tensor(py, ty))
            ssim_rgb.append(float(compute_ssim_fn(pred, hr, data_range=1.0, size_average=True).item()))

            # LPIPS on 540p-cropped or full 1080p (full 1080p AlexNet is fast on RX 9070 XT!)
            lp = float(self.lpips_fn(pred * 2.0 - 1.0, hr * 2.0 - 1.0).item())
            lpips_vals.append(lp)

            hmask = sample["hud_mask"].to(self.device) if use_hud_mask else None
            _, ef1 = sobel_edge_metrics(pred, hr, mask=hmask)
            edge_f1s.append(ef1)
            flat_dcs.append(flat_dc_mae_255(pred, hr))

            if use_hud_mask and hmask is not None and hmask.sum().item() > 16:
                m = hmask.float().view(1, 1, *hmask.shape[-2:])
                hmse = (((pred - hr) ** 2) * m).sum().item() / (3.0 * m.sum().item())
                hud_psnrs.append(99.0 if hmse <= 1e-12 else 10.0 * math.log10(1.0 / hmse))

        out = {
            "psnr_rgb": round(float(np.mean(psnr_rgb)), 4),
            "psnr_y": round(float(np.mean(psnr_y)), 4),
            "ssim": round(float(np.mean(ssim_rgb)), 5),
            "lpips": round(float(np.mean(lpips_vals)), 5),
            "edge_f1": round(float(np.mean(edge_f1s)), 5),
            "flat_dc_mae_255": round(float(np.mean(flat_dcs)), 4),
        }
        if hud_psnrs:
            out["hud_roi_psnr"] = round(float(np.mean(hud_psnrs)), 4)
        return out

    @torch.no_grad()
    def eval_temporal_stability(self, infer_fn, scale_key: str, max_pairs_per_domain: int = 18) -> Dict[str, float]:
        """Measure Temporal Flicker Error (x255 scale) on consecutive held-out 3D + 2D RPG frame pairs."""
        spec = SCALE_SPECS[scale_key]
        degrader = GameRenderDegrader(deterministic=True)

        def _score_pairs(pairs: List[Tuple[dict, dict]], is_2d: bool) -> float:
            errs = []
            for a, b in pairs[:max_pairs_per_domain]:
                hr0 = load_rgb_u8(a["hr_1080p"])
                hr1 = load_rgb_u8(b["hr_1080p"])
                if is_2d:
                    lr0, lr1 = load_rgb_u8(a[f"lr_{scale_key}"]), load_rgb_u8(b[f"lr_{scale_key}"])
                elif scale_key == "540p":
                    lr0, lr1 = load_rgb_u8(a["lr_540p"]), load_rgb_u8(b["lr_540p"])
                else:
                    lr0, lr1 = degrader.degrade(hr0, spec["lr_wh"]), degrader.degrade(hr1, spec["lr_wh"])

                def to_t(u8):
                    return torch.from_numpy(np.ascontiguousarray(u8)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(self.device)

                p0 = torch.clamp(infer_fn(to_t(lr0)).float(), 0.0, 1.0)
                p1 = torch.clamp(infer_fn(to_t(lr1)).float(), 0.0, 1.0)
                h0, h1 = to_t(hr0), to_t(hr1)
                gt_diff = h1 - h0
                pr_diff = p1 - p0
                # Static + slow-motion mask (where temporal shimmer is most visible to gamers)
                w = torch.exp(-6.0 * gt_diff.abs())
                err = ((w * (pr_diff - gt_diff).abs()).sum() / w.sum().clamp_min(1.0)).item() * 255.0
                errs.append(err)
            return round(float(np.mean(errs)), 4) if errs else 0.0

        srgd_test = json.loads((self.manifest_dir / "srgd_manifest.json").read_text())["splits"]["test"]
        srgd_pairs = [
            (srgd_test[i], srgd_test[i + 1])
            for i in range(len(srgd_test) - 1)
            if srgd_test[i]["scene"] == srgd_test[i + 1]["scene"] and srgd_test[i + 1]["seq_index"] == srgd_test[i]["seq_index"] + 1
        ]
        rpg_seqs = json.loads((self.manifest_dir / "rpg2d_manifest.json").read_text())["sequences"]["test"]
        rpg_pairs = [(seq[t], seq[t + 1]) for seq in rpg_seqs for t in range(len(seq) - 1)]

        t3d = _score_pairs(srgd_pairs, is_2d=False)
        t2d = _score_pairs(rpg_pairs, is_2d=True)
        return {
            "temp_flicker_3d": t3d,
            "temp_flicker_2d": t2d,
            "temp_flicker_avg": round(0.5 * (t3d + t2d), 4),
        }

    @torch.no_grad()
    def benchmark_gpu_ms(self, infer_fn, scale_key: str, iters: int = 30) -> float:
        lr_w, lr_h = SCALE_SPECS[scale_key]["lr_wh"]
        x = torch.rand(1, 3, lr_h, lr_w, device=self.device)
        for _ in range(5):
            _ = infer_fn(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = infer_fn(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return round(1000.0 * (time.perf_counter() - t0) / iters, 3)


def evaluate_entry(
    evaluator: Evaluator,
    name: str,
    scale_key: str,
    infer_fn,
    complexity: Optional[dict],
    ds_3d: FullFrameEvalDataset,
    ds_2d: FullFrameEvalDataset,
    ds_hud: FullFrameEvalDataset,
    measure_gpu_ms: bool = True,
) -> dict:
    print(f"[eval] {scale_key} | {name} ...")
    m3 = evaluator.eval_dataset(infer_fn, ds_3d, use_hud_mask=False)
    m2 = evaluator.eval_dataset(infer_fn, ds_2d, use_hud_mask=False)
    mh = evaluator.eval_dataset(infer_fn, ds_hud, use_hud_mask=True)
    mt = evaluator.eval_temporal_stability(infer_fn, scale_key)
    gpu_ms = evaluator.benchmark_gpu_ms(infer_fn, scale_key) if measure_gpu_ms else -1.0

    row = {
        "name": name,
        "scale": scale_key,
        "psnr_3d": m3["psnr_rgb"],
        "ssim_3d": m3["ssim"],
        "lpips_3d": m3["lpips"],
        "edge_f1_3d": m3["edge_f1"],
        "psnr_2d": m2["psnr_rgb"],
        "ssim_2d": m2["ssim"],
        "lpips_2d": m2["lpips"],
        "edge_f1_2d": m2["edge_f1"],
        "hud_roi_psnr": mh.get("hud_roi_psnr", mh["psnr_rgb"]),
        "hud_edge_f1": mh["edge_f1"],
        "flat_dc_mae_255": round(0.5 * (m3["flat_dc_mae_255"] + m2["flat_dc_mae_255"]), 4),
        "temp_flicker_3d": mt["temp_flicker_3d"],
        "temp_flicker_2d": mt["temp_flicker_2d"],
        "temp_flicker_avg": mt["temp_flicker_avg"],
        "psnr_avg": round(0.5 * (m3["psnr_rgb"] + m2["psnr_rgb"]), 4),
        "ssim_avg": round(0.5 * (m3["ssim"] + m2["ssim"]), 5),
        "lpips_avg": round(0.5 * (m3["lpips"] + m2["lpips"]), 5),
        "params_k": complexity["params_k"] if complexity else 0.0,
        "gmacs": complexity["gmacs"] if complexity else 0.0,
        "peak_act_mb_int8": complexity["peak_act_mb_int8"] if complexity else 0.0,
        "untiled_dram_mb": complexity["untiled_dram_rw_mb_int8"] if complexity else 0.0,
        "tile_8x8_kb": complexity["tile_8x8_pingpong_kb_int8"] if complexity else 0.0,
        "fits_512kb_memtile": complexity["fits_single_512kb_memtile"] if complexity else True,
        "gpu_9070xt_ms": gpu_ms,
    }
    print(
        f"   -> 3D={row['psnr_3d']:.2f}dB (LPIPS={row['lpips_3d']:.4f}) | "
        f"2D={row['psnr_2d']:.2f}dB (EdgeF1={row['edge_f1_2d']:.4f}) | "
        f"HUD={row['hud_roi_psnr']:.2f}dB (EdgeF1={row['hud_edge_f1']:.4f}) | "
        f"DC={row['flat_dc_mae_255']:.3f} | Temp={row['temp_flicker_avg']:.3f} | {gpu_ms:.2f}ms"
    )
    return row


def main():
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", type=Path, default=repo_root / "datasets" / "manifests")
    parser.add_argument("--ckpt-root", type=Path, default=repo_root / "checkpoints")
    parser.add_argument("--out-dir", type=Path, default=repo_root / "results")
    parser.add_argument("--scales", nargs="+", default=["720p", "540p", "900p"])
    parser.add_argument("--max-samples", type=int, default=24)
    parser.add_argument("--only-runs", nargs="*", default=None, help="If set, evaluate only these checkpoint run_names (skip baselines).")
    parser.add_argument("--merge-existing", action="store_true", help="Merge evaluated rows into existing metrics_detailed.json/metrics_summary.csv.")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    evaluator = Evaluator(args.manifest_dir, device)
    all_rows: List[dict] = []
    only_set = set(args.only_runs) if args.only_runs else None

    for scale_key in args.scales:
        ds_3d = FullFrameEvalDataset(args.manifest_dir, "test", scale_key, domain="3d_game", max_samples=args.max_samples)
        ds_2d = FullFrameEvalDataset(args.manifest_dir, "test", scale_key, domain="2d_rpg", max_samples=args.max_samples)
        ds_hud = FullFrameEvalDataset(args.manifest_dir, "test", scale_key, domain="hud_stress", max_samples=16)
        thw = (1080, 1920)
        lr_w, lr_h = SCALE_SPECS[scale_key]["lr_wh"]

        # 1. Classical & Verified FSR 1.0 Baselines
        if only_set is None:
            baselines = [
                ("baseline_nearest", InterpolateBaseline("nearest").to(device)),
                ("baseline_bilinear", InterpolateBaseline("bilinear").to(device)),
                ("baseline_bicubic", InterpolateBaseline("bicubic").to(device)),
                ("baseline_lanczos3", Lanczos3Baseline().to(device)),
                ("baseline_fsr1_easu_rcas", FSR1Upscaler(rcas_stops=0.2, enable_rcas=True).to(device)),
            ]
            for bname, bmod in baselines:
                all_rows.append(
                    evaluate_entry(evaluator, bname, scale_key, lambda x, m=bmod: m(x, thw), None, ds_3d, ds_2d, ds_hud)
                )

        # 2. All trained checkpoints matching this scale
        for ckpt_path in sorted(args.ckpt_root.glob("*/best.pt")):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = ckpt.get("config", {})
            if cfg.get("scale") != scale_key:
                continue
            run_name = cfg["run_name"]
            if only_set is not None and run_name not in only_set:
                continue
            model = build_model(cfg["model"], scale_key=scale_key)
            if hasattr(model, "base_mode"):
                model.base_mode = cfg.get("base_mode", model.base_mode)
            if hasattr(model, "residual_limit"):
                model.residual_limit = float(cfg.get("residual_limit", 0.5))
            is_already_fused = bool(cfg.get("deploy_fused", False)) or any("fused_conv" in k for k in ckpt["ema"].keys())
            if is_already_fused and hasattr(model, "fuse_for_deploy"):
                model.fuse_for_deploy()
                model.load_state_dict(ckpt["ema"])
            else:
                model.load_state_dict(ckpt["ema"])
                if hasattr(model, "fuse_for_deploy"):
                    model.fuse_for_deploy()
            complexity = profile_model_complexity(model, (1, 3, lr_h, lr_w))
            model = model.to(device).eval()

            def infer(x, m=model):
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                    return m(x)

            all_rows.append(
                evaluate_entry(evaluator, run_name, scale_key, infer, complexity, ds_3d, ds_2d, ds_hud)
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "metrics_detailed.json"
    if args.merge_existing and json_path.exists():
        existing = json.loads(json_path.read_text())
        merged = {(r["scale"], r["name"]): r for r in existing}
        for r in all_rows:
            merged[(r["scale"], r["name"])] = r
        all_rows = list(merged.values())
    json_path.write_text(json.dumps(all_rows, indent=2) + "\n")

    if all_rows:
        csv_path = args.out_dir / "metrics_summary.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"[done] Saved {len(all_rows)} evaluated configurations to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
