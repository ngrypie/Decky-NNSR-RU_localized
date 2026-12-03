#!/usr/bin/env python3
"""PyTorch Datasets for multi-domain paired gaming SR (3D SRGD + 2D Pixel-Art RPG + HUD)."""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from datasets.degradation import GameRenderDegrader
from datasets.hud_augment import DualResHUDAugmentor


SCALE_SPECS = {
    "540p": {"lr_wh": (960, 540), "hr_wh": (1920, 1080), "scale": 2.0, "lr_patch": 128, "hr_patch": 256},
    "720p": {"lr_wh": (1280, 720), "hr_wh": (1920, 1080), "scale": 1.5, "lr_patch": 128, "hr_patch": 192},
    "900p": {"lr_wh": (1600, 900), "hr_wh": (1920, 1080), "scale": 1.2, "lr_patch": 160, "hr_patch": 192},
}


def _resolve_path(path: str) -> str:
    if os.name == "nt" and isinstance(path, str) and path.startswith("/mnt/") and len(path) > 6 and path[6] == "/":
        drive = path[5].upper()
        return f"{drive}:{path[6:]}"
    return path


def load_rgb_u8(path: str) -> np.ndarray:
    rpath = _resolve_path(path)
    bgr = cv2.imread(rpath, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {rpath}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _to_chw_float(img_u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1).float().div_(255.0)


class CachedPatchSRDataset(Dataset):
    """High-throughput training dataset reading pre-extracted aligned uint8 patches from fast ext4/RAM."""

    def __init__(self, cache_dir: Path, scale_key: str, augment: bool = True, temporal_prob: float = 0.25, only_3d_temporal: bool = False):
        cpath = Path(cache_dir)
        self.cache_dir = cpath if (cpath / "train_domain.npy").exists() else (cpath / scale_key)
        self.augment = augment
        self.temporal_prob = temporal_prob
        self.only_3d_temporal = only_3d_temporal

        self.domains = np.load(self.cache_dir / "train_domain.npy")
        self._n_patches = int(len(self.domains))
        t_lr0 = self.cache_dir / "temp_lr0.npy"
        self._has_temp = t_lr0.exists()
        self.n_temp = int(np.load(t_lr0, mmap_mode="r").shape[0]) if self._has_temp else 0

        self.lr_patches = None
        self.hr_patches = None
        self.temp_lr0 = None
        self.temp_lr1 = None
        self.temp_hr0 = None
        self.temp_hr1 = None
        self._ensure_open()

    def _ensure_open(self) -> None:
        if self.lr_patches is None:
            self.lr_patches = np.load(self.cache_dir / "train_lr.npy", mmap_mode="r")
            self.hr_patches = np.load(self.cache_dir / "train_hr.npy", mmap_mode="r")
            if self._has_temp:
                self.temp_lr0 = np.load(self.cache_dir / "temp_lr0.npy", mmap_mode="r")
                self.temp_lr1 = np.load(self.cache_dir / "temp_lr1.npy", mmap_mode="r")
                self.temp_hr0 = np.load(self.cache_dir / "temp_hr0.npy", mmap_mode="r")
                self.temp_hr1 = np.load(self.cache_dir / "temp_hr1.npy", mmap_mode="r")

    def __getstate__(self):
        st = self.__dict__.copy()
        for k in ("lr_patches", "hr_patches", "temp_lr0", "temp_lr1", "temp_hr0", "temp_hr1"):
            st[k] = None
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        self._ensure_open()

    def __len__(self) -> int:
        return self._n_patches

    @staticmethod
    def _rand_geom(rng: np.random.Generator, arrays: List[np.ndarray]) -> List[np.ndarray]:
        if rng.random() < 0.5:
            arrays = [a[:, ::-1, :] for a in arrays]
        if rng.random() < 0.5:
            arrays = [a[::-1, :, :] for a in arrays]
        # 90-degree rotation only when square
        if arrays[0].shape[0] == arrays[0].shape[1] and rng.random() < 0.5:
            arrays = [np.swapaxes(a, 0, 1) for a in arrays]
        return arrays

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        self._ensure_open()
        rng = np.random.default_rng()
        lr = np.array(self.lr_patches[idx], copy=True)
        hr = np.array(self.hr_patches[idx], copy=True)
        has_temp = False

        if self.n_temp > 0 and rng.random() < self.temporal_prob:
            hi = max(1, self.n_temp // 2) if self.only_3d_temporal else self.n_temp
            tidx = int(rng.integers(0, hi))
            lr0 = np.array(self.temp_lr0[tidx], copy=True)
            lr1 = np.array(self.temp_lr1[tidx], copy=True)
            hr0 = np.array(self.temp_hr0[tidx], copy=True)
            hr1 = np.array(self.temp_hr1[tidx], copy=True)
            if self.augment:
                lr0, lr1, hr0, hr1 = self._rand_geom(rng, [lr0, lr1, hr0, hr1])
            return {
                "lr": _to_chw_float(lr0),
                "hr": _to_chw_float(hr0),
                "lr_next": _to_chw_float(lr1),
                "hr_next": _to_chw_float(hr1),
                "has_temp": torch.tensor(1, dtype=torch.uint8),
                "domain": torch.tensor(0, dtype=torch.uint8),
            }

        if self.augment:
            lr, hr = self._rand_geom(rng, [lr, hr])
        return {
            "lr": _to_chw_float(lr),
            "hr": _to_chw_float(hr),
            "lr_next": _to_chw_float(lr),
            "hr_next": _to_chw_float(hr),
            "has_temp": torch.tensor(0, dtype=torch.uint8),
            "domain": torch.tensor(int(self.domains[idx]), dtype=torch.uint8),
        }


class FullFrameEvalDataset(Dataset):
    """Canonical full-resolution 1080p evaluation dataset over held-out 3D, 2D RPG, and HUD splits."""

    def __init__(
        self,
        manifest_dir: Optional[Path] = None,
        split: str = "val",
        scale_key: str = "720p",
        domain: str = "all",  # "3d_game", "2d_rpg", "hud_stress", "all"
        max_samples: Optional[int] = None,
        val_manifest: Optional[Path] = None,
    ):
        assert split in ("val", "test")
        assert scale_key in SCALE_SPECS
        self.spec = SCALE_SPECS[scale_key]
        self.scale_key = scale_key
        self.domain = domain
        self.degrader = GameRenderDegrader(deterministic=True)
        self.hud_aug = DualResHUDAugmentor()
        self.items: List[dict] = []

        if val_manifest is not None:
            vm = json.loads(Path(val_manifest).read_text())
            if "splits" in vm:
                entries = vm["splits"].get(split) or vm["splits"].get("val", [])
            else:
                entries = vm.get("items", [])
            for e in entries:
                ed = e.get("domain", "3d_game")
                if domain == "3d_game" and not ed.startswith("3d"):
                    continue
                if domain == "2d_rpg" and ed != "2d_rpg":
                    continue
                if domain == "hud_stress" and not ed.startswith("3d"):
                    continue
                item = dict(e)
                if domain == "hud_stress" or ed == "hud_stress":
                    item["eval_mode"] = "hud_stress"
                elif ed == "2d_rpg":
                    item["eval_mode"] = "2d_rpg"
                else:
                    item["eval_mode"] = "3d_game"
                self.items.append(item)
        else:
            assert manifest_dir is not None, "Either manifest_dir or val_manifest must be provided"
            srgd_path = Path(manifest_dir) / "srgd_manifest.json"
            rpg_path = Path(manifest_dir) / "rpg2d_manifest.json"

            if domain in ("3d_game", "hud_stress", "all") and srgd_path.exists():
                srgd = json.loads(srgd_path.read_text())
                entries = srgd["splits"][split]
                for e in entries:
                    item = dict(e)
                    item["eval_mode"] = "hud_stress" if domain == "hud_stress" else "3d_game"
                    self.items.append(item)

            if domain in ("2d_rpg", "all") and rpg_path.exists():
                rpg = json.loads(rpg_path.read_text())
                entries = rpg["splits"][split]
                for e in entries:
                    item = dict(e)
                    item["eval_mode"] = "2d_rpg"
                    self.items.append(item)

        if max_samples is not None and len(self.items) > max_samples:
            step = max(1, len(self.items) // max_samples)
            self.items = self.items[::step][:max_samples]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item = self.items[idx]
        hr = load_rgb_u8(item["hr_1080p"])
        key = f"lr_{self.scale_key}"
        if key in item and Path(_resolve_path(item[key])).exists():
            lr = load_rgb_u8(item[key])
            is_native_pair = True
        else:
            if item.get("mode") == "taa":
                lr = self.degrader.degrade_taa_fixed(hr, self.spec["lr_wh"])
            else:
                lr = self.degrader.degrade(hr, self.spec["lr_wh"])
            is_native_pair = False

        hud_mask = np.zeros(hr.shape[:2], dtype=np.uint8)
        if "hud_mask" in item and Path(_resolve_path(item["hud_mask"])).exists():
            hud_mask = (cv2.imread(_resolve_path(item["hud_mask"]), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        elif item["eval_mode"] == "hud_stress":
            rng = np.random.default_rng(10000 + idx)
            lr, hr, mask = self.hud_aug.apply_pair(lr, hr, rng, return_hr_mask=True)
            hud_mask = mask

        return {
            "lr": _to_chw_float(lr),
            "hr": _to_chw_float(hr),
            "hud_mask": torch.from_numpy(hud_mask),
            "domain": item["eval_mode"],
            "scene": item.get("scene", item.get("source", "unknown")),
            "frame_id": item.get("frame_id", item.get("id", f"frame_{idx}")),
            "is_native_pair": is_native_pair,
        }


class DiverseValDataset(FullFrameEvalDataset):
    """Standalone diverse validation dataset reading a single val_diverse_v3.json manifest."""

    def __init__(
        self,
        val_manifest: Path,
        scale_key: str = "720p",
        domain: str = "all",
        max_samples: Optional[int] = None,
    ):
        super().__init__(
            manifest_dir=None,
            split="val",
            scale_key=scale_key,
            domain=domain,
            max_samples=max_samples,
            val_manifest=val_manifest,
        )
