#!/usr/bin/env python3
"""Dual-resolution procedural game HUD & crisp text augmentation.

Renders identical HUD layouts natively at LR (540p/720p/900p) and natively at HR (1080p)
so models learn true low-resolution rasterized UI -> crisp 1080p UI reconstruction without
overshoot halos or text blurring.
"""

from pathlib import Path
from typing import Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/consolab.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/tahomabd.ttf",
]

QUEST_STRINGS = [
    "QUEST: Defeat the Shadow Knight (2/3)",
    "OBJECTIVE: Reach the Sunken Shrine",
    "SUBTITLE: Watch the ridge ahead — movement!",
    "INVENTORY: Iron Greatsword +7 [EQUIPPED]",
    "SYSTEM: 60.0 FPS | 16.6ms | XDNA2 NPU",
    "STATUS: Poison Resistance +25% (00:42)",
    "DIALOGUE: Press [A] to inspect ancient rune",
    "SKILL: Frost Nova Ready [RB]  MP: 145/200",
]


def _load_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size_px = max(8, int(round(size_px)))
    for fp in FONT_CANDIDATES:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size_px)
            except OSError:
                pass
    return ImageFont.load_default()


def _draw_hud_at_scale(
    img_rgb: np.ndarray,
    spec: dict,
    scale: float,
    return_mask: bool = False,
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Composite a deterministic HUD specification at a given resolution scale (1.0 = 1080p)."""
    h, w = img_rgb.shape[:2]
    base = Image.fromarray(img_rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    def sx(v: float) -> int:
        return int(round(v * scale))

    # 1. Top-left HP / MP / Stamina bars with crisp 1px-2px border + numeric labels
    bx, by = sx(spec["bar_x"]), sx(spec["bar_y"])
    bw, bh = sx(spec["bar_w"]), sx(spec["bar_h"])
    pad = max(1, sx(6))
    draw.rectangle([bx - pad, by - pad, bx + bw + sx(95), by + bh * 3 + pad * 4], fill=(12, 16, 24, 185), outline=(190, 200, 220, 230), width=max(1, sx(2)))

    bars = [
        (spec["hp_frac"], (220, 48, 56, 255), f"HP {spec['hp_val']}/{spec['hp_max']}"),
        (spec["mp_frac"], (46, 140, 245, 255), f"MP {spec['mp_val']}/{spec['mp_max']}"),
        (spec["st_frac"], (64, 210, 110, 255), f"LV.{spec['level']} XP"),
    ]
    font_sm = _load_font(15 * scale)
    for idx, (frac, col, lbl) in enumerate(bars):
        yy = by + idx * (bh + pad)
        draw.rectangle([bx, yy, bx + bw, yy + bh], fill=(35, 38, 45, 230), outline=(120, 125, 135, 240), width=max(1, sx(1)))
        fill_w = max(1, int(round(bw * frac)))
        draw.rectangle([bx + 1, yy + 1, bx + fill_w - 1, yy + bh - 1], fill=col)
        draw.text((bx + bw + sx(8), yy - sx(1)), lbl, fill=(245, 248, 255, 255), font=font_sm)

    # 2. Top-right minimap / FPS counter
    if spec["show_minimap"]:
        mx, my, mr = sx(1790), sx(115), sx(76)
        draw.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=(16, 22, 30, 195), outline=(215, 225, 240, 240), width=max(1, sx(2)))
        # Crosshair grid lines inside minimap
        draw.line([mx - mr, my, mx + mr, my], fill=(80, 100, 120, 160), width=1)
        draw.line([mx, my - mr, mx, my + mr], fill=(80, 100, 120, 160), width=1)
        # Player arrow & markers
        p_r = max(2, sx(4))
        draw.ellipse([mx - p_r, my - p_r, mx + p_r, my + p_r], fill=(255, 225, 60, 255))
        for dx, dy, mcol in spec["markers"]:
            px, py = mx + sx(dx), my + sx(dy)
            draw.rectangle([px - p_r, py - p_r, px + p_r, py + p_r], fill=mcol)
        draw.text((mx - sx(55), my + mr + sx(6)), spec["fps_text"], fill=(120, 255, 140, 255), font=font_sm)

    # 3. Bottom subtitle / quest dialogue box with high-contrast small text
    if spec["show_subtitle"]:
        font_md = _load_font(spec["font_size"] * scale)
        tx, ty = sx(spec["sub_x"]), sx(spec["sub_y"])
        tw, th = sx(740), sx(76)
        draw.rectangle([tx, ty, tx + tw, ty + th], fill=(8, 10, 16, 200), outline=(230, 210, 150, 235), width=max(1, sx(2)))
        # Shadow + crisp text
        off = max(1, sx(1))
        draw.text((tx + sx(16) + off, ty + sx(12) + off), spec["line1"], fill=(0, 0, 0, 255), font=font_md)
        draw.text((tx + sx(16), ty + sx(12)), spec["line1"], fill=spec["text_col"], font=font_md)
        draw.text((tx + sx(16) + off, ty + sx(42) + off), spec["line2"], fill=(0, 0, 0, 255), font=font_sm)
        draw.text((tx + sx(16), ty + sx(42)), spec["line2"], fill=(220, 230, 245, 255), font=font_sm)

    # 4. Center crosshair + floating damage number
    if spec["show_crosshair"]:
        cx, cy = sx(960), sx(540)
        arm = max(2, sx(10))
        gap = max(1, sx(4))
        w_line = max(1, sx(2))
        col_c = (255, 255, 255, 235)
        draw.line([cx - arm - gap, cy, cx - gap, cy], fill=col_c, width=w_line)
        draw.line([cx + gap, cy, cx + arm + gap, cy], fill=col_c, width=w_line)
        draw.line([cx, cy - arm - gap, cx, cy - gap], fill=col_c, width=w_line)
        draw.line([cx, cy + gap, cx, cy + arm + gap], fill=col_c, width=w_line)
        dmg_x, dmg_y = sx(spec["dmg_x"]), sx(spec["dmg_y"])
        font_dmg = _load_font(22 * scale)
        draw.text((dmg_x + 1, dmg_y + 1), spec["dmg_text"], fill=(0, 0, 0, 255), font=font_dmg)
        draw.text((dmg_x, dmg_y), spec["dmg_text"], fill=spec["dmg_col"], font=font_dmg)

    # 5. Thin 1px wireframe corner brackets / tactical reticle lines for fine UI edge fidelity
    if spec.get("show_wireframe", False):
        blen = max(6, sx(spec.get("bracket_len", 24)))
        m = max(8, sx(20))
        w_thin = max(1, int(round(scale)))
        wcol = (210, 235, 255, 220)
        # Outer viewport 1px corner brackets
        for (x0, y0, dx, dy) in [
            (m, m, 1, 1),
            (w - 1 - m, m, -1, 1),
            (m, h - 1 - m, 1, -1),
            (w - 1 - m, h - 1 - m, -1, -1),
        ]:
            draw.line([x0, y0, x0 + dx * blen, y0], fill=wcol, width=w_thin)
            draw.line([x0, y0, x0, y0 + dy * blen], fill=wcol, width=w_thin)
        # Inner tactical 1px box brackets around center
        cx, cy = sx(960), sx(540)
        rx, ry = sx(140), sx(84)
        sbl = max(4, sx(14))
        for (x0, y0, dx, dy) in [
            (cx - rx, cy - ry, 1, 1),
            (cx + rx, cy - ry, -1, 1),
            (cx - rx, cy + ry, 1, -1),
            (cx + rx, cy + ry, -1, -1),
        ]:
            draw.line([x0, y0, x0 + dx * sbl, y0], fill=(160, 230, 255, 190), width=w_thin)
            draw.line([x0, y0, x0, y0 + dy * sbl], fill=(160, 230, 255, 190), width=w_thin)

    composited = Image.alpha_composite(base, overlay).convert("RGB")
    mask = None
    if return_mask:
        alpha = np.array(overlay.getchannel("A"), dtype=np.uint8)
        mask = (alpha > 16).astype(np.uint8)
    return np.array(composited, dtype=np.uint8), mask


class DualResHUDAugmentor:
    """Generates matching dual-resolution game HUD overlays on LR and HR frames."""

    def sample_spec(self, rng: np.random.Generator) -> dict:
        hp_max = int(rng.choice([100, 250, 500, 999]))
        mp_max = int(rng.choice([100, 200, 350]))
        hp_val = int(rng.integers(15, hp_max + 1))
        mp_val = int(rng.integers(10, mp_max + 1))
        l1 = str(rng.choice(QUEST_STRINGS))
        l2 = str(rng.choice(QUEST_STRINGS))
        markers = [
            (int(rng.integers(-50, 50)), int(rng.integers(-50, 50)), (255, 65, 65, 255)),
            (int(rng.integers(-50, 50)), int(rng.integers(-50, 50)), (80, 210, 255, 255)),
            (int(rng.integers(-50, 50)), int(rng.integers(-50, 50)), (255, 210, 60, 255)),
        ]
        return {
            "bar_x": int(rng.integers(36, 90)),
            "bar_y": int(rng.integers(32, 76)),
            "bar_w": int(rng.integers(210, 280)),
            "bar_h": int(rng.integers(16, 22)),
            "hp_val": hp_val,
            "hp_max": hp_max,
            "hp_frac": hp_val / hp_max,
            "mp_val": mp_val,
            "mp_max": mp_max,
            "mp_frac": mp_val / mp_max,
            "st_frac": float(rng.uniform(0.2, 0.98)),
            "level": int(rng.integers(1, 99)),
            "show_minimap": bool(rng.random() < 0.85),
            "markers": markers,
            "fps_text": f"{rng.integers(55, 121)} FPS  {rng.uniform(8.3, 16.7):.1f}ms",
            "show_subtitle": bool(rng.random() < 0.9),
            "sub_x": int(rng.integers(540, 640)),
            "sub_y": int(rng.integers(910, 975)),
            "font_size": int(rng.integers(11, 25)),
            "line1": l1,
            "line2": l2,
            "text_col": tuple(int(c) for c in rng.choice([[255, 255, 255, 255], [255, 232, 130, 255], [130, 235, 255, 255]])),
            "show_crosshair": bool(rng.random() < 0.8),
            "show_wireframe": bool(rng.random() < 0.65),
            "bracket_len": int(rng.integers(18, 36)),
            "dmg_x": int(rng.integers(720, 1180)),
            "dmg_y": int(rng.integers(340, 680)),
            "dmg_text": f"-{rng.integers(18, 9999)}" + (" CRIT!" if rng.random() < 0.35 else ""),
            "dmg_col": tuple(int(c) for c in rng.choice([[255, 220, 60, 255], [255, 85, 85, 255], [100, 240, 255, 255]])),
        }

    def apply_pair_with_spec(
        self,
        lr_rgb_u8: np.ndarray,
        hr_rgb_u8: np.ndarray,
        spec: dict,
        return_hr_mask: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        lr_scale = lr_rgb_u8.shape[0] / 1080.0
        hr_scale = hr_rgb_u8.shape[0] / 1080.0
        lr_out, _ = _draw_hud_at_scale(lr_rgb_u8, spec, lr_scale, return_mask=False)
        hr_out, hr_mask = _draw_hud_at_scale(hr_rgb_u8, spec, hr_scale, return_mask=return_hr_mask)
        return lr_out, hr_out, hr_mask

    def apply_pair(
        self,
        lr_rgb_u8: np.ndarray,
        hr_rgb_u8: np.ndarray,
        rng: np.random.Generator,
        return_hr_mask: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        spec = self.sample_spec(rng)
        return self.apply_pair_with_spec(lr_rgb_u8, hr_rgb_u8, spec, return_hr_mask=return_hr_mask)
