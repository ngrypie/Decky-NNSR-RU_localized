#!/usr/bin/env python3
"""Hardware complexity, MACs, activation SRAM footprint, and XDNA 2 tiling analyzer."""

import copy
from typing import Dict, Tuple
import torch
import torch.nn as nn


def profile_model_complexity(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int],
    method: str = "forward",
) -> Dict[str, object]:
    """Measure exact Params, Conv2d GMACs, peak intermediate activation MB (INT8/FP16),
    cumulative un-tiled activation traffic MB, and XDNA 2 8-column tile SRAM residency.
    """
    m = copy.deepcopy(model).cpu().eval()
    if hasattr(m, "fuse_for_deploy"):
        m.fuse_for_deploy()

    total_params = sum(p.numel() for p in m.parameters())
    macs_total = 0
    peak_act_elems = 0
    cum_act_rw_elems = 0
    op_counts: Dict[str, int] = {}
    conv_layers = []

    hooks = []

    def make_hook(name: str, mod: nn.Module):
        def hook(_mod, inp, out):
            nonlocal macs_total, peak_act_elems, cum_act_rw_elems
            tname = type(mod).__name__
            op_counts[tname] = op_counts.get(tname, 0) + 1
            if isinstance(out, torch.Tensor):
                out_elems = out.numel()
                peak_act_elems = max(peak_act_elems, out_elems)
                in_elems = inp[0].numel() if inp and isinstance(inp[0], torch.Tensor) else 0
                if isinstance(mod, nn.Conv2d):
                    b, oc, oh, ow = out.shape
                    ic = mod.in_channels // mod.groups
                    kh, kw = mod.kernel_size
                    layer_macs = int(b * oc * oh * ow * ic * kh * kw)
                    macs_total += layer_macs
                    cum_act_rw_elems += in_elems + out_elems
                    conv_layers.append({
                        "name": name,
                        "in_ch": mod.in_channels,
                        "out_ch": oc,
                        "kernel": list(mod.kernel_size),
                        "stride": list(mod.stride),
                        "out_hw": [oh, ow],
                        "gmacs": round(layer_macs / 1e9, 4),
                        "act_mb_int8": round(out_elems / (1024**2), 3),
                    })
        return hook

    for name, mod in m.named_modules():
        if len(list(mod.children())) == 0:
            hooks.append(mod.register_forward_hook(make_hook(name, mod)))

    x = torch.zeros(input_shape, dtype=torch.float32)
    with torch.no_grad():
        if method == "forward_residual" and hasattr(m, "forward_residual"):
            y = m.forward_residual(x)
        else:
            y = m(x)

    for h in hooks:
        h.remove()

    # Estimate spatial tile SRAM footprint on XDNA 2 (8 columns x 512 KB MemTile L2 = 4096 KB total L2)
    # Using an 8x8 spatial tile grid (8 parallel columns x 8 vertical row-stripes) with 2px halo:
    peak_layer = max(conv_layers, key=lambda d: d["act_mb_int8"]) if conv_layers else None
    tile_l2_kb = 0.0
    fits_memtile_l2 = False
    if peak_layer:
        oh, ow = peak_layer["out_hw"]
        oc = peak_layer["out_ch"]
        # Ping-pong input + output tile (2x) with 1/8 width x 1/8 height + 4px halo
        th = (oh // 8) + 4
        tw = (ow // 8) + 4
        tile_l2_kb = round((2 * th * tw * oc) / 1024.0, 1)
        fits_memtile_l2 = tile_l2_kb <= 512.0  # Single MemTile L2 = 512 KB per column

    # Theoretical XDNA 2 peak compute lower bound (50 TOPS = 25 TMAC/s INT8; realistic 30%–55% utilization)
    gmacs = macs_total / 1e9
    theo_peak_ms = (gmacs / 25000.0) * 1000.0

    return {
        "input_shape": list(input_shape),
        "output_shape": list(y.shape),
        "params": int(total_params),
        "params_k": round(total_params / 1e3, 2),
        "gmacs": round(gmacs, 3),
        "gops": round(2.0 * gmacs, 3),
        "peak_act_mb_int8": round(peak_act_elems / (1024**2), 3),
        "peak_act_mb_fp16": round((2 * peak_act_elems) / (1024**2), 3),
        "untiled_dram_rw_mb_int8": round(cum_act_rw_elems / (1024**2), 2),
        "tile_8x8_pingpong_kb_int8": tile_l2_kb,
        "fits_single_512kb_memtile": fits_memtile_l2,
        "theo_50tops_floor_ms": round(theo_peak_ms, 3),
        "op_counts": op_counts,
        "num_conv_layers": len(conv_layers),
    }
