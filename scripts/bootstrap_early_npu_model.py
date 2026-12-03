#!/usr/bin/env python3
"""Bootstrap early S2D-AutoSR ONNX models (both D2S-on-NPU and GPU-fused-D2S variants) on CPU
so we can immediately begin live XDNA 2 NPU & Radeon 890M graphics pipeline optimization on Bazzite
while the RX 9070 XT trains the full 12-model suite in parallel.
"""

from pathlib import Path
import torch
import torch.nn as nn
import onnx

from models.s2d_autosr import S2D_AutoSR


class PureConvStackWrapper(nn.Module):
    """Pure Conv3x3+ReLU backbone outputting (1, 3*r_up^2, H_lat, W_lat) with ZERO DepthToSpace
    or Clip ops on NPU — DepthToSpace(r_up) is fused for free inside the Radeon 890M composite shader!
    """

    def __init__(self, model: S2D_AutoSR):
        super().__init__()
        self.stem = model.stem
        self.body = model.body
        self.head = model.head

    def forward(self, x_s2d: torch.Tensor) -> torch.Tensor:
        f = self.stem(x_s2d)
        for blk in self.body:
            f = blk(f)
        return self.head(f)


class FullD2SWrapper(nn.Module):
    def __init__(self, model: S2D_AutoSR):
        super().__init__()
        self.model = model

    def forward(self, x_s2d: torch.Tensor) -> torch.Tensor:
        return self.model.forward_npu_core(x_s2d)


def export_pair(name: str, channels: int, layers: int, scale_key: str, out_dir: Path):
    torch.manual_seed(42)
    m = S2D_AutoSR(scale_key=scale_key, channels=channels, num_layers=layers, luma_only=False)
    m.fuse_for_deploy().eval()

    lat_hw = {"540p": (270, 480), "720p": (360, 640), "900p": (180, 320)}[scale_key]
    in_c = 3 * (m.r_down ** 2)
    dummy = torch.rand(1, in_c, lat_hw[0], lat_hw[1], dtype=torch.float32)

    # Variant A: DepthToSpace on NPU
    p_d2s = out_dir / f"early_{name}_{scale_key}_d2s_fp32.onnx"
    torch.onnx.export(
        FullD2SWrapper(m).eval(),
        (dummy,),
        str(p_d2s),
        opset_version=17,
        input_names=["s2d_input"],
        output_names=["hr_residual"],
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(p_d2s)))

    # Variant B: Pure Conv+ReLU on NPU (D2S fused in Radeon 890M composite shader!)
    p_pure = out_dir / f"early_{name}_{scale_key}_pureconv_fp32.onnx"
    torch.onnx.export(
        PureConvStackWrapper(m).eval(),
        (dummy,),
        str(p_pure),
        opset_version=17,
        input_names=["s2d_input"],
        output_names=["latent_residual"],
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(p_pure)))
    print(f"[bootstrap] Exported {p_d2s.name} ({p_d2s.stat().st_size/1024:.1f} KB) and {p_pure.name} ({p_pure.stat().st_size/1024:.1f} KB)")


def main():
    out_dir = Path("/mnt/d/Bazzite-NPU/deployment/onnx/early_bringup")
    out_dir.mkdir(parents=True, exist_ok=True)
    export_pair("s2d_nano", 32, 6, "720p", out_dir)
    export_pair("s2d_balanced", 48, 8, "720p", out_dir)
    export_pair("s2d_nano", 32, 6, "540p", out_dir)


if __name__ == "__main__":
    main()
