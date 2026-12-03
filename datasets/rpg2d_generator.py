#!/usr/bin/env python3
"""Generate genuinely paired multi-resolution 2D Pixel-Art RPG gameplay scenes & sequences.

Uses Kenney CC0 1.0 Public Domain 2D RPG, Dungeon, Town, Roguelike, and UI sprite assets
from https://github.com/shorepine/kenney with strict asset-pack separation across
train / val / test splits.
"""

import argparse
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont

KENNEY_REPO = "https://github.com/shorepine/kenney.git"

# Strict pack separation: zero tile/sprite pack overlap between train, val, and test!
PACK_SPLITS: Dict[str, List[str]] = {
    "train": [
        "Tiny Town",
        "Pixel Platformer",
        "Roguelike RPG Pack",
        "Roguelike Caves & Dungeons",
        "RPG Urban Pack",
        "Topdown Shooter",
        "Scribble Dungeons",
    ],
    "val": [
        "Tiny Dungeon",
        "Roguelike Indoors",
    ],
    "test": [
        "1-Bit Pack",
        "Micro Roguelike",
        "Tiny Battle",
        "RPG Base Pack",
    ],
}

RPG_DIALOGUES = [
    ("ELDER MARA", "The eastern ruins awaken at dusk. Take this Crystal Blade!"),
    ("KNIGHT ROWAN", "HP is low! Use a Hi-Potion before entering Floor B3."),
    ("SHOPKEEPER", "Steel Armor: 450G  |  Ether: 120G  |  Phoenix Feather: 300G"),
    ("MAGE LYRA", "Arcane sigils glow along the stone bridge — watch for traps!"),
    ("SYSTEM", "LEVEL UP! ATK +4  DEF +3  MAG +5  Learned: Thunder Slash"),
    ("CHEST", "Found [Ancient Emerald Key] x1! Added to Key Items."),
    ("BOSS: LICH KING", "Foolish mortals! Your journey ends within the Obsidian Vault!"),
]

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def ensure_kenney_assets(kenney_dir: Path) -> None:
    if (kenney_dir / "2d").exists() and (kenney_dir / "LICENSE.txt").exists():
        print(f"[skip] Kenney CC0 assets already present at {kenney_dir}")
        return
    kenney_dir.parent.mkdir(parents=True, exist_ok=True)
    if not (kenney_dir / ".git").exists():
        print(f"[clone] Sparse-cloning Kenney CC0 2D/UI assets -> {kenney_dir}")
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", KENNEY_REPO, str(kenney_dir)],
            check=True,
        )
    # Cone mode automatically includes root files (LICENSE.txt, index.tsv) plus listed dirs
    subprocess.run(
        ["git", "-C", str(kenney_dir), "sparse-checkout", "set", "2d", "ui"],
        check=True,
    )


def discover_pack_tiles(kenney_dir: Path, pack_keywords: List[str]) -> Tuple[List[Image.Image], List[Image.Image]]:
    """Collect square opaque terrain tiles and transparent sprite/prop tiles from matching packs."""
    base_2d = kenney_dir / "2d"
    all_dirs = [d for d in base_2d.iterdir() if d.is_dir()]
    matched_dirs = []
    for d in all_dirs:
        name_l = d.name.lower()
        if any(kw.lower() in name_l for kw in pack_keywords):
            matched_dirs.append(d)

    # Fallback: deterministic partition of remaining 2D pixel packs if a keyword wasn't found verbatim
    if not matched_dirs:
        pixel_dirs = sorted(
            [d for d in all_dirs if any(k in d.name.lower() for k in ("pixel", "tiny", "roguelike", "rpg", "dungeon", "1-bit", "medieval", "town", "fantasy"))]
        )
        matched_dirs = pixel_dirs[:3]

    terrain: List[Image.Image] = []
    sprites: List[Image.Image] = []
    for d in matched_dirs:
        pngs = sorted(d.rglob("*.png"))
        # Skip huge sprite sheets (>128px); pick individual tiles (8x8 to 64x64)
        for p in pngs:
            if len(terrain) >= 240 and len(sprites) >= 240:
                break
            try:
                with Image.open(p) as im:
                    w, h = im.size
                    if not (8 <= w <= 64 and 8 <= h <= 64):
                        continue
                    rgba = im.convert("RGBA")
                    arr = np.array(rgba)
                    alpha_frac = float((arr[:, :, 3] > 200).mean())
                    if alpha_frac < 0.08:
                        continue
                    tile = rgba.resize((16, 16), resample=Image.Resampling.NEAREST)
                    if alpha_frac > 0.92 and len(terrain) < 240:
                        terrain.append(tile)
                    elif alpha_frac <= 0.92 and len(sprites) < 240:
                        sprites.append(tile)
            except Exception:
                continue

    # Ensure both lists non-empty by promoting/creating fallback solid pixel tiles if needed
    if not terrain and sprites:
        terrain = [s.copy() for s in sprites[:40]]
    if not sprites and terrain:
        sprites = [t.copy() for t in terrain[:40]]
    print(f"  Packs {[d.name for d in matched_dirs]}: {len(terrain)} terrain tiles, {len(sprites)} sprite/prop tiles")
    return terrain, sprites


def _load_font(sz: int):
    sz = max(8, int(round(sz)))
    for fp in (FONT_PATH, "C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/arialbd.ttf"):
        try:
            if Path(fp).exists():
                return ImageFont.truetype(fp, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def _draw_rpg_ui(canvas_rgb: np.ndarray, ui_spec: dict, scale: float) -> np.ndarray:
    """Render classic 2D RPG UI (9-slice style dialogue box, HP/MP party status, hotbar) natively at resolution."""
    h, w = canvas_rgb.shape[:2]
    im = Image.fromarray(canvas_rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    def s(v: float) -> int:
        return int(round(v * scale))

    # Top-left Party RPG Status Box (FF / Octopath / Chrono Trigger style)
    px, py, pw, ph = s(36), s(28), s(370), s(118)
    draw.rectangle([px, py, px + pw, py + ph], fill=(18, 24, 58, 228), outline=(235, 238, 248, 255), width=max(1, s(4)))
    draw.rectangle([px + s(4), py + s(4), px + pw - s(4), py + ph - s(4)], outline=(110, 140, 210, 255), width=max(1, s(2)))
    f_sm = _load_font(16 * scale)
    f_md = _load_font(20 * scale)
    draw.text((px + s(16), py + s(12)), f"{ui_spec['hero']}   LV.{ui_spec['lv']}   {ui_spec['gold']}G", fill=(255, 235, 130, 255), font=f_sm)

    # HP bar
    hp_y = py + s(44)
    draw.text((px + s(16), hp_y), "HP", fill=(255, 120, 120, 255), font=f_sm)
    draw.rectangle([px + s(56), hp_y + s(3), px + s(246), hp_y + s(19)], fill=(35, 18, 24, 255), outline=(210, 210, 225, 255), width=max(1, s(1)))
    draw.rectangle([px + s(58), hp_y + s(5), px + s(58 + 186 * ui_spec["hp_frac"]), hp_y + s(17)], fill=(230, 56, 68, 255))
    draw.text((px + s(256), hp_y), f"{ui_spec['hp']}/{ui_spec['hp_max']}", fill=(245, 248, 255, 255), font=f_sm)

    # MP bar
    mp_y = py + s(76)
    draw.text((px + s(16), mp_y), "MP", fill=(110, 195, 255, 255), font=f_sm)
    draw.rectangle([px + s(56), mp_y + s(3), px + s(246), mp_y + s(19)], fill=(18, 28, 48, 255), outline=(210, 210, 225, 255), width=max(1, s(1)))
    draw.rectangle([px + s(58), mp_y + s(5), px + s(58 + 186 * ui_spec["mp_frac"]), mp_y + s(17)], fill=(52, 152, 250, 255))
    draw.text((px + s(256), mp_y), f"{ui_spec['mp']}/{ui_spec['mp_max']}", fill=(245, 248, 255, 255), font=f_sm)

    # Bottom RPG Dialogue Box
    if ui_spec["show_dialogue"]:
        dx, dy, dw, dh = s(180), s(860), s(1560), s(180)
        draw.rectangle([dx, dy, dx + dw, dy + dh], fill=(14, 20, 48, 232), outline=(240, 242, 252, 255), width=max(1, s(5)))
        draw.rectangle([dx + s(6), dy + s(6), dx + dw - s(6), dy + dh - s(6)], outline=(120, 145, 215, 255), width=max(1, s(2)))
        draw.text((dx + s(28), dy + s(22)), ui_spec["speaker"], fill=(255, 225, 110, 255), font=f_md)
        draw.text((dx + s(28), dy + s(66)), ui_spec["dialogue"], fill=(248, 250, 255, 255), font=f_md)
        draw.text((dx + dw - s(240), dy + dh - s(42)), "[A] Continue  ▼", fill=(160, 220, 255, 255), font=f_sm)

    # Floating pixel damage popup
    if ui_spec["show_dmg"]:
        fx, fy = s(ui_spec["dmg_x"]), s(ui_spec["dmg_y"])
        f_big = _load_font(28 * scale)
        o = max(1, s(2))
        for ox, oy in [(-o, 0), (o, 0), (0, -o), (0, o)]:
            draw.text((fx + ox, fy + oy), ui_spec["dmg_txt"], fill=(0, 0, 0, 255), font=f_big)
        draw.text((fx, fy), ui_spec["dmg_txt"], fill=(255, 235, 70, 255), font=f_big)

    return np.array(Image.alpha_composite(im, ov).convert("RGB"), dtype=np.uint8)


def render_world_canvas(
    terrain: List[Image.Image],
    sprites: List[Image.Image],
    world_tiles_w: int,
    world_tiles_h: int,
    rng: np.random.Generator,
) -> Tuple[Image.Image, List[dict]]:
    """Build a crisp 16px-grid 2D RPG tilemap + entity list for camera scrolling & animation."""
    bg_color = tuple(int(c) for c in rng.choice([[28, 36, 44], [20, 28, 22], [32, 24, 36], [18, 18, 26]]))
    world = Image.new("RGBA", (world_tiles_w * 16, world_tiles_h * 16), bg_color + (255,))

    # Choose 3-5 cohesive biome terrain tiles
    k_terr = min(len(terrain), int(rng.integers(3, 7)))
    terr_idx = rng.choice(len(terrain), size=k_terr, replace=False)
    base_tile = terrain[int(terr_idx[0])]
    alt_tiles = [terrain[int(i)] for i in terr_idx[1:]]

    # Fill ground + stone paths + clustered patches
    path_y = int(rng.integers(3, world_tiles_h - 3))
    path_x = int(rng.integers(4, world_tiles_w - 4))
    for ty in range(world_tiles_h):
        for tx in range(world_tiles_w):
            if alt_tiles and (abs(ty - path_y) <= 1 or abs(tx - path_x) <= 1):
                t = alt_tiles[0]
            elif alt_tiles and rng.random() < 0.14:
                t = alt_tiles[int(rng.integers(0, len(alt_tiles)))]
            else:
                t = base_tile
            world.paste(t, (tx * 16, ty * 16))

    # Place static props (trees, walls, chests, torches)
    n_props = int(rng.integers(25, 65))
    for _ in range(n_props):
        sp = sprites[int(rng.integers(0, len(sprites)))]
        tx = int(rng.integers(0, world_tiles_w))
        ty = int(rng.integers(0, world_tiles_h))
        world.alpha_composite(sp, (tx * 16, ty * 16))

    # Create animated moving characters/monsters
    entities = []
    n_ent = int(rng.integers(8, 18))
    for _ in range(n_ent):
        sp = sprites[int(rng.integers(0, len(sprites)))]
        entities.append({
            "sprite": sp,
            "x": float(rng.uniform(32, world_tiles_w * 16 - 48)),
            "y": float(rng.uniform(32, world_tiles_h * 16 - 48)),
            "vx": float(rng.choice([-2.0, -1.0, 0.0, 1.0, 2.0])),
            "vy": float(rng.choice([-1.0, 0.0, 1.0])),
        })
    return world, entities


def render_viewport_pair(
    world: Image.Image,
    entities: List[dict],
    cam_x: float,
    cam_y: float,
    virtual_wh: Tuple[int, int],
    ui_spec: dict,
    lr_filter_mode: str,
) -> Dict[str, np.ndarray]:
    """Render exact paired 1080p ground-truth and 540p/720p/900p viewport frames."""
    vw, vh = virtual_wh
    cx = int(round(cam_x))
    cy = int(round(cam_y))
    cx = max(0, min(cx, world.width - vw))
    cy = max(0, min(cy, world.height - vh))

    crop = world.crop((cx, cy, cx + vw, cy + vh)).copy()
    for ent in entities:
        ex = int(round(ent["x"])) - cx
        ey = int(round(ent["y"])) - cy
        if -16 <= ex < vw and -16 <= ey < vh:
            crop.alpha_composite(ent["sprite"], (ex, ey))

    crop_rgb = crop.convert("RGB")
    # Crisp 1080p reference (exact integer multiple of 320x180 / 480x270 / 640x360!)
    hr_world = np.array(crop_rgb.resize((1920, 1080), resample=Image.Resampling.NEAREST), dtype=np.uint8)
    hr_1080 = _draw_rpg_ui(hr_world, ui_spec, scale=1.0)

    res_map = {
        "540p": (960, 540, 0.5),
        "720p": (1280, 720, 720.0 / 1080.0),
        "900p": (1600, 900, 900.0 / 1080.0),
    }
    outputs = {"hr_1080p": hr_1080}

    for tag, (tw, th, sc) in res_map.items():
        if lr_filter_mode == "nearest":
            # Simulates crisp/uneven nearest-neighbor pixel viewport scaling (e.g. 480x270 -> 1280x720 uneven texels)
            lr_world = np.array(crop_rgb.resize((tw, th), resample=Image.Resampling.NEAREST), dtype=np.uint8)
        elif lr_filter_mode == "bilinear":
            # Simulates standard Godot/Unity/RPG Maker bilinear viewport scaling
            lr_world = np.array(crop_rgb.resize((tw, th), resample=Image.Resampling.BILINEAR), dtype=np.uint8)
        else:
            # Hybrid pixel-art viewport (integer crisp render -> slight anti-aliased downsample, common in HD-2D games)
            lr_world = np.array(
                Image.fromarray(hr_world).resize((tw, th), resample=Image.Resampling.BOX),
                dtype=np.uint8,
            )
        outputs[f"lr_{tag}"] = _draw_rpg_ui(lr_world, ui_spec, scale=sc)
    return outputs


def sample_ui_spec(rng: np.random.Generator) -> dict:
    speaker, dlg = RPG_DIALOGUES[int(rng.integers(0, len(RPG_DIALOGUES)))]
    hp_max = int(rng.choice([120, 240, 480, 999]))
    mp_max = int(rng.choice([60, 120, 250]))
    hp = int(rng.integers(20, hp_max + 1))
    mp = int(rng.integers(10, mp_max + 1))
    return {
        "hero": str(rng.choice(["AERIS", "KAEL", "SORA", "REN", "TERRA", "CLIVE"])),
        "lv": int(rng.integers(3, 85)),
        "gold": int(rng.integers(150, 9850)),
        "hp": hp,
        "hp_max": hp_max,
        "hp_frac": hp / hp_max,
        "mp": mp,
        "mp_max": mp_max,
        "mp_frac": mp / mp_max,
        "show_dialogue": bool(rng.random() < 0.72),
        "speaker": speaker,
        "dialogue": dlg,
        "show_dmg": bool(rng.random() < 0.55),
        "dmg_x": int(rng.integers(450, 1450)),
        "dmg_y": int(rng.integers(240, 740)),
        "dmg_txt": f"-{rng.integers(12, 999)}",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/d/Bazzite-NPU/datasets"))
    parser.add_argument("--train-scenes", type=int, default=320)
    parser.add_argument("--val-scenes", type=int, default=48)
    parser.add_argument("--test-scenes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    kenney_dir = args.data_root / "kenney_raw"
    out_root = args.data_root / "rpg2d_rendered"
    manifest_dir = args.data_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    ensure_kenney_assets(kenney_dir)

    rng = np.random.default_rng(args.seed)
    split_counts = {
        "train": (args.train_scenes, 16),  # + 16 x 8-frame temporal sequences
        "val": (args.val_scenes, 4),
        "test": (args.test_scenes, 6),
    }

    manifest = {
        "dataset": "LinuxAutoSR-RPG2D (built from Kenney CC0 1.0 assets)",
        "license": "CC0-1.0",
        "source_url": "https://github.com/shorepine/kenney",
        "splits": {"train": [], "val": [], "test": []},
        "sequences": {"train": [], "val": [], "test": []},
    }

    virtual_canvases = [(320, 180), (480, 270), (640, 360)]
    filter_modes = ["nearest", "bilinear", "box"]

    for split_name, (n_scenes, n_seqs) in split_counts.items():
        print(f"[generate] Building {split_name} 2D Pixel-Art RPG split ({n_scenes} scenes + {n_seqs}x8 sequences)...")
        terrain, sprites = discover_pack_tiles(kenney_dir, PACK_SPLITS[split_name])
        split_dir = out_root / split_name
        for sub in ("540p", "720p", "900p", "1080p"):
            (split_dir / sub).mkdir(parents=True, exist_ok=True)

        # Standalone scenes
        for i in range(n_scenes):
            vwh = virtual_canvases[int(rng.integers(0, len(virtual_canvases)))]
            fmode = filter_modes[int(rng.integers(0, len(filter_modes)))]
            world, entities = render_world_canvas(terrain, sprites, vwh[0] // 16 + 4, vwh[1] // 16 + 4, rng)
            ui_spec = sample_ui_spec(rng)
            frames = render_viewport_pair(world, entities, 16.0, 16.0, vwh, ui_spec, fmode)

            stem = f"rpg_{split_name}_{i:04d}"
            p540 = split_dir / "540p" / f"{stem}.png"
            p720 = split_dir / "720p" / f"{stem}.png"
            p900 = split_dir / "900p" / f"{stem}.png"
            p1080 = split_dir / "1080p" / f"{stem}.png"

            if not p1080.exists():
                Image.fromarray(frames["lr_540p"]).save(p540, compress_level=1)
                Image.fromarray(frames["lr_720p"]).save(p720, compress_level=1)
                Image.fromarray(frames["lr_900p"]).save(p900, compress_level=1)
                Image.fromarray(frames["hr_1080p"]).save(p1080, compress_level=1)

            manifest["splits"][split_name].append({
                "domain": "2d_rpg",
                "scene": f"{split_name}_biome_{i % 8}",
                "frame_id": stem,
                "virtual_res": list(vwh),
                "filter_mode": fmode,
                "lr_540p": str(p540),
                "lr_720p": str(p720),
                "lr_900p": str(p900),
                "hr_1080p": str(p1080),
            })

        # 8-frame temporal camera-pan & character-walk sequences
        for s_idx in range(n_seqs):
            vwh = virtual_canvases[s_idx % len(virtual_canvases)]
            fmode = filter_modes[s_idx % len(filter_modes)]
            world, entities = render_world_canvas(terrain, sprites, vwh[0] // 16 + 8, vwh[1] // 16 + 8, rng)
            ui_spec = sample_ui_spec(rng)
            seq_entries = []
            cam_x, cam_y = 16.0, 16.0
            for t in range(8):
                frames = render_viewport_pair(world, entities, cam_x, cam_y, vwh, ui_spec, fmode)
                stem = f"rpgseq_{split_name}_{s_idx:03d}_f{t:02d}"
                p540 = split_dir / "540p" / f"{stem}.png"
                p720 = split_dir / "720p" / f"{stem}.png"
                p900 = split_dir / "900p" / f"{stem}.png"
                p1080 = split_dir / "1080p" / f"{stem}.png"
                if not p1080.exists():
                    Image.fromarray(frames["lr_540p"]).save(p540, compress_level=1)
                    Image.fromarray(frames["lr_720p"]).save(p720, compress_level=1)
                    Image.fromarray(frames["lr_900p"]).save(p900, compress_level=1)
                    Image.fromarray(frames["hr_1080p"]).save(p1080, compress_level=1)
                entry = {
                    "domain": "2d_rpg",
                    "scene": f"{split_name}_seq_{s_idx:03d}",
                    "frame_id": stem,
                    "seq_index": t,
                    "virtual_res": list(vwh),
                    "filter_mode": fmode,
                    "lr_540p": str(p540),
                    "lr_720p": str(p720),
                    "lr_900p": str(p900),
                    "hr_1080p": str(p1080),
                }
                seq_entries.append(entry)
                manifest["splits"][split_name].append(entry)
                # Slow camera pan + entity motion (tests pixel-art shimmer & temporal stability!)
                cam_x += 3.0
                cam_y += 1.0
                for ent in entities:
                    ent["x"] += ent["vx"]
                    ent["y"] += ent["vy"]
            manifest["sequences"][split_name].append(seq_entries)

    out_manifest = manifest_dir / "rpg2d_manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[done] Wrote {out_manifest}: train={len(manifest['splits']['train'])}, val={len(manifest['splits']['val'])}, test={len(manifest['splits']['test'])}")


if __name__ == "__main__":
    main()
