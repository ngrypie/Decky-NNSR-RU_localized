#!/usr/bin/env python3
"""Step A of F9 HIL NAS: Generate non-degenerate Gaussian random-weight Quark-XINT8 NHWC u8io.onnx candidates.

All candidates:
  - Input:  s2d_input       uint8[1, 360, 640, 12]
  - Output: packed_residual uint8[1, 360, 640, 27]
  - Unique filenames to prevent VAIP cacheKey collisions on XAX.
  - Non-zero Gaussian weights + small non-zero biases so VAIP cannot constant-fold layers.
  - Calibrated on datasets/manifests_v2/calib_720p_diverse.json (64 frames, no_cle=True).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import onnx
import torch
import torch.nn as nn

from deployment.export_onnx import S2DPureConvWrapper, _export_and_verify
from deployment.quantize_npu import quantize_and_verify
from deployment.strip_io_qdq import strip_outer_qdq
from models.complexity import profile_model_complexity
from models.s2d_autosr import S2D_AutoSR


class ResAddBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1, bias=True)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + x)


class ResAddProbeNet(nn.Module):
    def __init__(self, channels: int = 32, num_blocks: int = 8):
        super().__init__()
        self.r_down = 2
        self.r_up = 3
        self.residual_limit = 0.5
        self.stem = nn.Sequential(nn.Conv2d(12, channels, 3, padding=1, bias=True), nn.ReLU(inplace=True))
        self.body = nn.ModuleList([ResAddBlock(channels) for _ in range(num_blocks)])
        self.head = nn.Conv2d(channels, 27, 3, padding=1, bias=True)

    def forward(self, x_s2d: torch.Tensor) -> torch.Tensor:
        f = self.stem(x_s2d)
        for blk in self.body:
            f = blk(f)
        return torch.clamp(self.head(f), -self.residual_limit, self.residual_limit)


class Exp1x1Block(nn.Module):
    def __init__(self, channels: int = 32, exp_channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, exp_channels, 1, padding=0, bias=True)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(exp_channels, channels, 3, padding=1, bias=True)
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act2(self.conv2(self.act1(self.conv1(x))))


class Exp1x1ProbeNet(nn.Module):
    def __init__(self, channels: int = 32, num_blocks: int = 6, exp_channels: int = 64):
        super().__init__()
        self.r_down = 2
        self.r_up = 3
        self.residual_limit = 0.5
        self.stem = nn.Sequential(nn.Conv2d(12, channels, 3, padding=1, bias=True), nn.ReLU(inplace=True))
        self.body = nn.ModuleList([Exp1x1Block(channels, exp_channels) for _ in range(num_blocks)])
        self.head = nn.Conv2d(channels, 27, 3, padding=1, bias=True)

    def forward(self, x_s2d: torch.Tensor) -> torch.Tensor:
        f = self.stem(x_s2d)
        for blk in self.body:
            f = blk(f)
        return torch.clamp(self.head(f), -self.residual_limit, self.residual_limit)


@torch.no_grad()
def init_nondegenerate_gaussian(mod: nn.Module, head_mod: nn.Conv2d, seed: int) -> None:
    g = torch.Generator()
    g.manual_seed(seed)
    for m in mod.modules():
        if isinstance(m, nn.Conv2d):
            if m is head_mod:
                m.weight.normal_(mean=0.0, std=0.035, generator=g)
                if m.bias is not None:
                    m.bias.normal_(mean=0.0, std=0.002, generator=g)
            else:
                # Non-zero Gaussian body weights scaled so activations stay well-behaved across 6-14 layers
                std = min(0.05, 1.0 / max(1.0, float(np.sqrt(m.in_channels * m.kernel_size[0] * m.kernel_size[1]))))
                m.weight.normal_(mean=0.0, std=max(0.03, std), generator=g)
                if m.bias is not None:
                    m.bias.normal_(mean=0.002, std=0.003, generator=g)


def count_params_and_gmacs(pure_mod: nn.Module) -> tuple[float, float]:
    params = sum(p.numel() for p in pure_mod.parameters())
    macs = 0.0
    x = torch.zeros(1, 12, 360, 640)
    hooks = []

    def hook_fn(m, inp, out):
        nonlocal macs
        if isinstance(m, nn.Conv2d):
            _, _, oh, ow = out.shape
            k_h, k_w = m.kernel_size
            macs += float(oh * ow * m.out_channels * (m.in_channels // m.groups) * k_h * k_w)

    for m in pure_mod.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(hook_fn))
    with torch.no_grad():
        pure_mod(x)
    for h in hooks:
        h.remove()
    return round(params / 1000.0, 3), round(macs / 1e9, 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/mnt/d/Bazzite-NPU/results/hil_candidates"))
    parser.add_argument(
        "--calib-manifest",
        type=Path,
        default=Path("/mnt/d/Bazzite-NPU/datasets/manifests_v2/calib_720p_diverse.json"),
    )
    parser.add_argument("--max-calib", type=int, default=8, help="Subsample diverse calib frames for fast Step A probe generation")
    args = parser.parse_args()

    fp32_dir = args.out_dir / "fp32"
    xint8_dir = args.out_dir / "xint8"
    u8io_dir = args.out_dir / "u8io"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    xint8_dir.mkdir(parents=True, exist_ok=True)
    u8io_dir.mkdir(parents=True, exist_ok=True)

    calib_manifest_to_use = args.calib_manifest
    if args.max_calib > 0 and args.calib_manifest.exists():
        raw_cal = json.loads(args.calib_manifest.read_text())
        items = raw_cal.get("items", [])
        if len(items) > args.max_calib:
            idxs = np.linspace(0, len(items) - 1, args.max_calib, dtype=int)
            sub_cal = dict(raw_cal)
            sub_cal["items"] = [items[int(i)] for i in idxs]
            calib_manifest_to_use = args.out_dir / f"calib_probe_{args.max_calib}.json"
            calib_manifest_to_use.write_text(json.dumps(sub_cal, indent=2) + "\n")

    specs = [
        # (name, channels, blocks, variant, builder)
        ("hil_c32_b8", 32, 8, "pureconv_asym", lambda: S2D_AutoSR("720p", 32, 8, False, use_asym=True)),
        ("hil_c32_b10", 32, 10, "pureconv_asym", lambda: S2D_AutoSR("720p", 32, 10, False, use_asym=True)),
        ("hil_c32_b12", 32, 12, "pureconv_asym", lambda: S2D_AutoSR("720p", 32, 12, False, use_asym=True)),
        ("hil_c32_b14", 32, 14, "pureconv_asym", lambda: S2D_AutoSR("720p", 32, 14, False, use_asym=True)),
        ("hil_c40_b6", 40, 6, "pureconv_asym", lambda: S2D_AutoSR("720p", 40, 6, False, use_asym=True)),
        ("hil_c40_b8", 40, 8, "pureconv_asym", lambda: S2D_AutoSR("720p", 40, 8, False, use_asym=True)),
        ("hil_c48_b6", 48, 6, "pureconv_asym", lambda: S2D_AutoSR("720p", 48, 6, False, use_asym=True)),
        ("hil_c48_b8", 48, 8, "pureconv_asym", lambda: S2D_AutoSR("720p", 48, 8, False, use_asym=True)),
        ("hil_c64_b4", 64, 4, "pureconv_asym", lambda: S2D_AutoSR("720p", 64, 4, False, use_asym=True)),
        ("hil_c64_b5", 64, 5, "pureconv_asym", lambda: S2D_AutoSR("720p", 64, 5, False, use_asym=True)),
        ("hil_c64_b6", 64, 6, "pureconv_asym", lambda: S2D_AutoSR("720p", 64, 6, False, use_asym=True)),
        ("hil_c32_b10_noasym", 32, 10, "pureconv_noasym", lambda: S2D_AutoSR("720p", 32, 10, False, use_asym=False)),
        ("hil_c32_b8_resadd", 32, 8, "residual_add", lambda: ResAddProbeNet(32, 8)),
        ("hil_c32_b6_exp1x1", 32, 6, "exp_1x1_32_64_32", lambda: Exp1x1ProbeNet(32, 6, 64)),
    ]

    sample_in = torch.randn(1, 12, 360, 640) * 0.25 + 0.5
    manifest = []

    for idx, (name, ch, blks, variant, builder) in enumerate(specs):
        net = builder().eval()
        if isinstance(net, S2D_AutoSR):
            net.fuse_for_deploy()
            pure_mod = S2DPureConvWrapper(net).eval()
            head_mod = net.head
            comp = profile_model_complexity(net, (1, 3, 720, 1280))
            params_k, gmacs = comp["params_k"], comp["gmacs"]
        else:
            pure_mod = net
            head_mod = net.head
            params_k, gmacs = count_params_and_gmacs(pure_mod)

        init_nondegenerate_gaussian(pure_mod, head_mod, seed=1000 + idx)

        fp32_path = fp32_dir / f"{name}_fp32.onnx"
        _export_and_verify(pure_mod, sample_in, fp32_path, "s2d_input", "packed_residual", opset=17)

        xint8_path = xint8_dir / f"{name}_xint8.onnx"
        quantize_and_verify(
            fp32_onnx=fp32_path,
            out_onnx=xint8_path,
            scale_key="720p",
            manifest_dir=Path("/mnt/d/Bazzite-NPU/datasets/manifests"),
            golden_npz=None,
            calib_manifest=calib_manifest_to_use,
            no_cle=True,
        )

        u8io_path = u8io_dir / f"{name}_nhwc_u8io.onnx"
        meta = strip_outer_qdq(xint8_path, u8io_path, nhwc=True)
        size_kb = round(u8io_path.stat().st_size / 1024.0, 2)
        assert size_kb < 1024.0, f"Probe {u8io_path.name} exceeds 1 MB ({size_kb} KB)!"
        assert meta.get("input_quant") and meta["input_quant"]["scale"] > 0.0
        assert meta.get("output_quant") and meta["output_quant"]["scale"] > 0.0

        manifest.append({
            "name": name,
            "channels": ch,
            "blocks": blks,
            "variant": variant,
            "params_k": params_k,
            "gmacs": gmacs,
            "u8io_onnx": str(u8io_path),
            "u8io_filename": u8io_path.name,
            "size_kb": size_kb,
            "input_quant": meta["input_quant"],
            "output_quant": meta["output_quant"],
        })

    out_manifest = args.out_dir / "candidates_manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[Step A DONE] Generated {len(manifest)} non-degenerate NHWC u8io probes -> {out_manifest}")


if __name__ == "__main__":
    main()
