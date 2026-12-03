#!/usr/bin/env python3
"""Evaluate exported FP32 ONNX vs AMD Quark XINT8 ONNX models across the full held-out test suite
(3D unseen games, 2D Pixel-Art RPG unseen biomes, HUD/Text stress suite, Flat-DC MAE, and Temporal Stability).
Supports RGB & Luma-only models, S2D_AutoSR (D2S and PureConv), and 900p Direct/Hybrid!
"""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import List
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

from benchmarks.evaluate import Evaluator, evaluate_entry
from datasets.gaming_sr_dataset import FullFrameEvalDataset, SCALE_SPECS
from models.colorspace import rgb_to_ycbcr_bt709
from models.s2d_autosr import space_to_depth


def make_onnx_infer_fn(onnx_path: Path, scale_key: str, device: torch.device):
    m = onnx.load(str(onnx_path))
    in_vi = m.graph.input[0]
    in_name = in_vi.name
    in_shape = [d.dim_value for d in in_vi.type.tensor_type.shape.dim]
    lr_w, _ = SCALE_SPECS[scale_key]["lr_wh"]
    r_down = max(1, int(round(lr_w / in_shape[3])))
    luma_only = (in_shape[1] == r_down * r_down)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def infer(lr_gpu: torch.Tensor) -> torch.Tensor:
        x = rgb_to_ycbcr_bt709(lr_gpu.float())[:, 0:1] if luma_only else lr_gpu.float()
        s2d = space_to_depth(x, r_down) if r_down > 1 else x
        res_np = sess.run(None, {in_name: s2d.cpu().numpy().astype(np.float32)})[0]
        res = torch.from_numpy(res_np).to(device)
        base_c = 1 if luma_only else 3
        if res.shape[1] > base_c:
            r_up = int(round(math.sqrt(res.shape[1] / base_c)))
            res = F.pixel_shuffle(res, r_up)
        if res.shape[-2:] != (1080, 1920):
            res = F.interpolate(res, size=(1080, 1920), mode="bilinear", align_corners=False)
        base = torch.clamp(F.interpolate(lr_gpu.float(), size=(1080, 1920), mode="bicubic", align_corners=False), 0.0, 1.0)
        return torch.clamp(base + res, 0.0, 1.0)

    return infer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-dir", type=Path, default=Path("/mnt/d/Bazzite-NPU/deployment/onnx"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("/mnt/d/Bazzite-NPU/datasets/manifests"))
    parser.add_argument("--out-dir", type=Path, default=Path("/mnt/d/Bazzite-NPU/results"))
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--filter", type=str, default="", help="Only evaluate ONNX filenames containing this substring.")
    parser.add_argument("--merge-existing", action="store_true", help="Merge rows into existing xint8_vs_fp32_metrics.json/.csv.")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    evaluator = Evaluator(args.manifest_dir, device)
    rows: List[dict] = []

    for scale_key in ("720p", "540p", "900p"):
        matches = sorted(
            p for p in args.onnx_dir.glob(f"*{scale_key}*.onnx")
            if "_u8io" not in p.stem and (not args.filter or args.filter in p.stem)
        )
        if not matches:
            continue
        ds_3d = FullFrameEvalDataset(args.manifest_dir, "test", scale_key, domain="3d_game", max_samples=args.max_samples)
        ds_2d = FullFrameEvalDataset(args.manifest_dir, "test", scale_key, domain="2d_rpg", max_samples=args.max_samples)
        ds_hud = FullFrameEvalDataset(args.manifest_dir, "test", scale_key, domain="hud_stress", max_samples=8)

        for onnx_path in matches:
            infer_fn = make_onnx_infer_fn(onnx_path, scale_key, device)
            row = evaluate_entry(
                evaluator,
                name=onnx_path.stem,
                scale_key=scale_key,
                infer_fn=infer_fn,
                complexity=None,
                ds_3d=ds_3d,
                ds_2d=ds_2d,
                ds_hud=ds_hud,
                measure_gpu_ms=False,
            )
            row["onnx_kb"] = round(onnx_path.stat().st_size / 1024.0, 2)
            row["precision"] = "XINT8" if "xint8" in onnx_path.stem else "FP32"
            rows.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jpath = args.out_dir / "xint8_vs_fp32_metrics.json"
    if args.merge_existing and jpath.exists():
        existing = json.loads(jpath.read_text())
        merged = {(r["scale"], r["name"]): r for r in existing}
        for r in rows:
            merged[(r["scale"], r["name"])] = r
        rows = list(merged.values())
    jpath.write_text(json.dumps(rows, indent=2) + "\n")
    if rows:
        import io
        cpath = args.out_dir / "xint8_vs_fp32_metrics.csv"
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        cpath.write_text(buf.getvalue())
        print(f"[done] Saved FP32 vs XINT8 full held-out comparison to {cpath} and {jpath}")


if __name__ == "__main__":
    main()
