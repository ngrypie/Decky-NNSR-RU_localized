#!/usr/bin/env python3
"""Verify real GPU CNN forward pass, backward pass, AMP, and optimizer step on RX 9070 XT (ROCm)."""

import json
import os
import time
from pathlib import Path
import torch
import torch.nn as nn


class TinySRSmokeNet(nn.Module):
    def __init__(self, channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 3 * 4, 3, padding=1),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return base + self.net(x)


def run_benchmark(dtype_name: str, use_amp: bool, amp_dtype: torch.dtype | None = None):
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    model = TinySRSmokeNet(32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.L1Loss()

    # Fixed synthetic target to verify strict loss convergence
    x = torch.rand(8, 3, 180, 320, device=device)
    y = nn.functional.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
    y = torch.clamp(y * 0.95 + 0.025, 0.0, 1.0)

    losses = []
    # Warmup
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            pred = model(x)
            loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    iters = 25
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            pred = model(x)
            loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None), "Non-finite gradients!"
    assert losses[-1] < losses[0], f"Loss did not decrease in {dtype_name}: {losses[0]:.6f} -> {losses[-1]:.6f}"

    return {
        "mode": dtype_name,
        "initial_loss": round(losses[0], 6),
        "final_loss": round(losses[-1], 6),
        "iters": iters,
        "total_sec": round(dt, 4),
        "ms_per_step": round(1000.0 * dt / iters, 2),
        "samples_per_sec": round((iters * x.shape[0]) / dt, 1),
        "max_mem_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
    }


def main():
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False!"
    dev_name = torch.cuda.get_device_name(0)
    hip_ver = getattr(torch.version, "hip", None)
    props = torch.cuda.get_device_properties(0)
    print(f"PyTorch: {torch.__version__} | HIP: {hip_ver}")
    print(f"Device 0: {dev_name} | VRAM: {props.total_memory / (1024**3):.2f} GB | arch: {getattr(props, 'gcnArchName', 'unknown')}")

    results = {
        "torch_version": torch.__version__,
        "hip_version": hip_ver,
        "device_name": dev_name,
        "gcn_arch": getattr(props, "gcnArchName", "unknown"),
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "benchmarks": [],
    }

    torch.cuda.reset_peak_memory_stats()
    results["benchmarks"].append(run_benchmark("fp32", False, None))
    torch.cuda.reset_peak_memory_stats()
    results["benchmarks"].append(run_benchmark("bf16_amp", True, torch.bfloat16))
    torch.cuda.reset_peak_memory_stats()
    results["benchmarks"].append(run_benchmark("fp16_amp", True, torch.float16))

    out_path = Path("/mnt/d/Bazzite-NPU/results/gpu_verification.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("GPU VERIFICATION PASSED!")


if __name__ == "__main__":
    main()
