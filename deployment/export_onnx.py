#!/usr/bin/env python3
"""Export deploy-fused PyTorch models to static-shape ONNX:
  1. Standard NPU core (*_npucore_fp32.onnx) including DepthToSpace for standard ORT eval.
  2. Pure-Conv NPU subgraph (pureconv/*_pureconv_fp32.onnx) WITHOUT DepthToSpace — runs 100%
     inside AMD Ryzen AI 1.9 VAIP [AMD_AIE2P_4x8_CMC_Overlay] on XDNA 2 while Radeon 890M's
     composite shader performs zero-cost fused DepthToSpace!
  3. Flat-LR RepGameSR pure-conv control (*_pureconv_fp32.onnx) for apples-to-apples
     XDNA 2 SRAM-fit vs SRAM-spill silicon benchmarking.
"""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch

from datasets.gaming_sr_dataset import FullFrameEvalDataset, SCALE_SPECS
from models import build_model
from models.colorspace import rgb_to_ycbcr_bt709
from models.rep_gamesr import RepGameSR
from models.s2d_autosr import S2D_AutoSR, S2DPureConvWrapper, space_to_depth
from models.unet_autosr import UNet_AutoSR, UNetPureConvWrapper


class S2DNpuCoreWrapper(torch.nn.Module):
    def __init__(self, model: S2D_AutoSR):
        super().__init__()
        self.model = model

    def forward(self, x_s2d: torch.Tensor) -> torch.Tensor:
        return self.model.forward_npu_core(x_s2d)


class UNetNpuCoreWrapper(torch.nn.Module):
    def __init__(self, model: UNet_AutoSR):
        super().__init__()
        self.model = model

    def forward(self, x_s2d: torch.Tensor) -> torch.Tensor:
        return self.model.forward_npu_core(x_s2d)


class RepGameSRPureConvWrapper(torch.nn.Module):
    """Exports flat-LR RepGameSR pure Conv+ReLU+Clip subgraph (before PixelShuffle)."""

    def __init__(self, model: RepGameSR):
        super().__init__()
        self.model = model

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        f = self.model.stem(x_in)
        for blk in self.model.body:
            f = blk(f)
        if self.model.pre_down is not None:
            f = self.model.pre_down(f)
        out = self.model.tail(f)
        return torch.clamp(out, -self.model.residual_scale, self.model.residual_scale)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _export_and_verify(
    wrapper: torch.nn.Module,
    sample_in: torch.Tensor,
    out_path: Path,
    in_name: str,
    out_name: str,
    opset: int = 17,
) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (sample_in,),
        str(out_path),
        opset_version=opset,
        input_names=[in_name],
        output_names=[out_name],
        do_constant_folding=True,
        dynamo=False,
    )
    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        pt_out = wrapper(sample_in).numpy()
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {in_name: sample_in.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    mean_diff = float(np.mean(np.abs(pt_out - ort_out)))
    assert max_diff < 1e-4, f"ONNX numerical mismatch on {out_path.name}: max_diff={max_diff}"
    print(f"[exported] {out_path.name} ({out_path.stat().st_size/1024:.1f} KB) | in={list(sample_in.shape)} -> out={list(pt_out.shape)} | max_diff={max_diff:.2e}")
    return {
        "onnx_path": str(out_path),
        "size_kb": round(out_path.stat().st_size / 1024.0, 2),
        "sha256": sha256_file(out_path),
        "input_shape": list(sample_in.shape),
        "output_shape": list(pt_out.shape),
        "pt_vs_ort_max_abs_diff": max_diff,
        "pt_vs_ort_mean_abs_diff": mean_diff,
        "pt_out": pt_out,
    }


def export_run(
    ckpt_path: Path,
    out_onnx_dir: Path,
    test_vec_dir: Path,
    manifest_dir: Path,
    opset: int = 17,
    explicit_permute: bool = False,
    nhwc: bool = False,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    scale_key = cfg["scale"]
    run_name = cfg["run_name"]

    kwargs = {"explicit_permute": explicit_permute} if ("s2d" in cfg["model"] or "unet" in cfg["model"]) else {}
    model = build_model(cfg["model"], scale_key=scale_key, **kwargs)
    if hasattr(model, "base_mode"):
        model.base_mode = cfg.get("base_mode", model.base_mode)
    if hasattr(model, "residual_limit"):
        model.residual_limit = float(cfg.get("residual_limit", 0.5))
    is_already_fused = bool(cfg.get("deploy_fused", False)) or any(
        "fused_conv" in k for k in ckpt["ema"].keys()
    )
    if is_already_fused and hasattr(model, "fuse_for_deploy"):
        model.fuse_for_deploy()
        model.load_state_dict(ckpt["ema"])
    else:
        model.load_state_dict(ckpt["ema"])
        if hasattr(model, "fuse_for_deploy"):
            model.fuse_for_deploy()
    model.eval()

    out_onnx_dir.mkdir(parents=True, exist_ok=True)
    pure_dir = out_onnx_dir / "pureconv"
    pure_dir.mkdir(parents=True, exist_ok=True)
    test_vec_dir.mkdir(parents=True, exist_ok=True)

    ds_3d = FullFrameEvalDataset(manifest_dir, "test", scale_key, domain="3d_game", max_samples=2)
    ds_2d = FullFrameEvalDataset(manifest_dir, "test", scale_key, domain="2d_rpg", max_samples=2)
    sample_lr_3d = ds_3d[0]["lr"].unsqueeze(0).float()
    sample_hr_3d = ds_3d[0]["hr"].unsqueeze(0).float()
    sample_lr_2d = ds_2d[0]["lr"].unsqueeze(0).float()
    sample_hr_2d = ds_2d[0]["hr"].unsqueeze(0).float()

    results = {"run_name": run_name, "scale": scale_key, "model": cfg["model"], "exports": []}

    if isinstance(model, (S2D_AutoSR, UNet_AutoSR)):
        x3d = rgb_to_ycbcr_bt709(sample_lr_3d)[:, 0:1] if model.luma_only else sample_lr_3d
        x2d = rgb_to_ycbcr_bt709(sample_lr_2d)[:, 0:1] if model.luma_only else sample_lr_2d
        s2d_3d = space_to_depth(x3d, model.r_down, explicit_permute=explicit_permute)
        s2d_2d = space_to_depth(x2d, model.r_down, explicit_permute=explicit_permute)

        # 1. Standard NPU core (includes DepthToSpace)
        core = (S2DNpuCoreWrapper(model) if isinstance(model, S2D_AutoSR) else UNetNpuCoreWrapper(model)).eval()
        suffix = "_perm" if explicit_permute else ""
        core_path = out_onnx_dir / f"{run_name}_npucore{suffix}_fp32.onnx"
        info_core = _export_and_verify(core, s2d_3d, core_path, "s2d_input", "hr_residual", opset=opset)
        pt_out_3d = info_core.pop("pt_out")

        # 2. PureConv NPU subgraph (ZERO DepthToSpace -> 100% XDNA 2 AIE2P VAIP!)
        pure = model.export_core().eval()
        pure_path = pure_dir / f"{run_name}_pureconv_fp32.onnx"
        info_pure = _export_and_verify(pure, s2d_3d, pure_path, "s2d_input", "packed_residual", opset=opset)
        info_pure.pop("pt_out")
        if nhwc:
            from deployment.strip_io_qdq import convert_u8io_to_nhwc
            m_pure = onnx.load(str(pure_path))
            m_pure, _ = convert_u8io_to_nhwc(m_pure)
            onnx.save(m_pure, str(pure_path))
            info_pure["layout"] = "NHWC"
            info_pure["input_shape"] = [d.dim_value for d in m_pure.graph.input[0].type.tensor_type.shape.dim]
            info_pure["output_shape"] = [d.dim_value for d in m_pure.graph.output[0].type.tensor_type.shape.dim]
            info_pure["sha256"] = sha256_file(pure_path)

        with torch.no_grad():
            pt_out_2d = core(s2d_2d).numpy()
            full_out_3d = model(sample_lr_3d).numpy()
            full_out_2d = model(sample_lr_2d).numpy()

        vec_path = test_vec_dir / f"{run_name}_golden.npz"
        np.savez_compressed(
            vec_path,
            lr_3d=sample_lr_3d.numpy().astype(np.float32),
            s2d_3d=s2d_3d.numpy().astype(np.float32),
            fp32_res_3d=pt_out_3d.astype(np.float32),
            fp32_full_3d=full_out_3d.astype(np.float32),
            hr_3d=sample_hr_3d.numpy().astype(np.float32),
            lr_2d=sample_lr_2d.numpy().astype(np.float32),
            s2d_2d=s2d_2d.numpy().astype(np.float32),
            fp32_res_2d=pt_out_2d.astype(np.float32),
            fp32_full_2d=full_out_2d.astype(np.float32),
            hr_2d=sample_hr_2d.numpy().astype(np.float32),
        )
        info_core["kind"] = "npu_core"
        info_core["golden_npz"] = str(vec_path)
        info_pure["kind"] = "npu_pureconv"
        info_pure["golden_npz"] = str(vec_path)
        results["exports"].extend([info_core, info_pure])

    elif isinstance(model, RepGameSR):
        x3d = rgb_to_ycbcr_bt709(sample_lr_3d)[:, 0:1] if model.luma_only else sample_lr_3d
        x2d = rgb_to_ycbcr_bt709(sample_lr_2d)[:, 0:1] if model.luma_only else sample_lr_2d
        pure = RepGameSRPureConvWrapper(model).eval()
        pure_path = pure_dir / f"{run_name}_pureconv_fp32.onnx"
        info_pure = _export_and_verify(pure, x3d, pure_path, "lr_input", "packed_residual", opset=opset)
        info_pure.pop("pt_out")
        info_pure["kind"] = "repgamesr_flat_pureconv"
        results["exports"].append(info_pure)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", nargs="+", type=Path, required=True)
    parser.add_argument("--out-onnx-dir", type=Path, default=Path("/mnt/d/Bazzite-NPU/deployment/onnx"))
    parser.add_argument("--test-vec-dir", type=Path, default=Path("/mnt/d/Bazzite-NPU/deployment/test_vectors"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("/mnt/d/Bazzite-NPU/datasets/manifests"))
    parser.add_argument("--explicit-permute", action="store_true")
    parser.add_argument("--nhwc", action="store_true", help="Wrap exported pureconv ONNX I/O with boundary NHWC Transpose nodes")
    args = parser.parse_args()

    all_res = []
    for cp in args.ckpts:
        all_res.append(export_run(cp, args.out_onnx_dir, args.test_vec_dir, args.manifest_dir, explicit_permute=args.explicit_permute, nhwc=args.nhwc))

    rep = args.out_onnx_dir / "export_manifest.json"
    if rep.exists():
        try:
            existing = json.loads(rep.read_text())
            by_run = {e["run_name"]: e for e in existing if isinstance(e, dict) and "run_name" in e}
            for e in all_res:
                by_run[e["run_name"]] = e
            all_res = list(by_run.values())
        except Exception:
            pass
    rep.write_text(json.dumps(all_res, indent=2) + "\n")
    print(f"[done] Wrote {rep}")


if __name__ == "__main__":
    main()
