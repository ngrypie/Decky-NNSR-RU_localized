#!/usr/bin/env python3
"""Profile exact hardware complexity (Params, GMACs, Peak INT8 SRAM, Tile L2 fit) for all candidate architectures."""

import json
from pathlib import Path
from models import build_model
from models.complexity import profile_model_complexity

CONFIGS = [
    ("720p", (1, 3, 720, 1280), [
        "fsrcnn_game_y",
        "repgamesr_small_y",
        "s2d_autosr_nano_y",
        "s2d_autosr_nano_rgb",
        "s2d_autosr_balanced_y",
        "s2d_autosr_balanced_rgb",
        "s2d_autosr_pro_rgb",
        "rfdn_game_rgb",
    ]),
    ("540p", (1, 3, 540, 960), [
        "repgamesr_small_y",
        "s2d_autosr_nano_rgb",
        "s2d_autosr_balanced_rgb",
    ]),
    ("900p", (1, 3, 900, 1600), [
        "s2d_autosr_balanced_rgb",
        "s2d_autosr_balanced_hybrid",
    ]),
]


def main():
    rows = []
    for scale_key, shape, names in CONFIGS:
        for name in names:
            m = build_model(name, scale_key=scale_key)
            c = profile_model_complexity(m, shape)
            c["model"] = name
            c["scale"] = scale_key
            rows.append(c)
            print(
                f"{scale_key:4s} | {name:28s} | params={c['params_k']:7.2f}K | "
                f"GMACs={c['gmacs']:6.2f} | PeakAct={c['peak_act_mb_int8']:5.2f}MB | "
                f"DRAM_RW={c['untiled_dram_rw_mb_int8']:6.1f}MB | "
                f"Tile8x8={c['tile_8x8_pingpong_kb_int8']:6.1f}KB ({'FIT' if c['fits_single_512kb_memtile'] else 'SPILL'})"
            )
    out = Path("/mnt/d/Bazzite-NPU/results/model_complexity.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"[done] Wrote {out}")


if __name__ == "__main__":
    main()
