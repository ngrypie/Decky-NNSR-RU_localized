#!/usr/bin/env python3
"""GPU training engine for Linux Auto SR on AMD Radeon RX 9070 XT (ROCm).

Features:
- BF16/FP16 AMP, EMA weight tracking, cosine LR with warmup, gradient clipping.
- Checkpointing (last.pt + best.pt) & seamless --resume support.
- Full-resolution 1080p validation on unseen 3D (SunTemple) + unseen 2D RPG biomes.
- Structured JSONL training logs & run metadata saved to checkpoints/<run_name>/.
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import datasets.gaming_sr_dataset as _ds_mod
from datasets.degradation import GameRenderDegrader
from datasets.gaming_sr_dataset import (
    SCALE_SPECS,
    CachedPatchSRDataset,
    FullFrameEvalDataset,
    _resolve_path,
    _to_chw_float,
    load_rgb_u8,
)
from models import build_model
from models.complexity import profile_model_complexity
from training.losses import GamingSRLoss


class _FallbackDiverseValDataset(Dataset):
    """Fallback standalone validation loader when datasets.gaming_sr_dataset lacks DiverseValDataset."""

    def __init__(self, manifest_path: Path, scale_key: str = "720p"):
        assert scale_key in SCALE_SPECS
        self.spec = SCALE_SPECS[scale_key]
        self.scale_key = scale_key
        self.degrader = GameRenderDegrader(deterministic=True)

        raw = json.loads(Path(manifest_path).read_text())
        items: List[dict] = []
        if isinstance(raw, list):
            items = [dict(x) for x in raw]
        elif isinstance(raw, dict):
            if "categories" in raw and isinstance(raw["categories"], dict):
                for cname, entries in raw["categories"].items():
                    for e in entries:
                        it = dict(e)
                        it.setdefault("_cat", cname)
                        items.append(it)
            elif "splits" in raw and isinstance(raw["splits"], dict) and "val" in raw["splits"]:
                items = [dict(x) for x in raw["splits"]["val"]]
            else:
                for key in ("items", "frames", "entries", "val", "samples"):
                    if key in raw and isinstance(raw[key], list):
                        items = [dict(x) for x in raw[key]]
                        break
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item = self.items[idx]
        hr_path = item.get("hr_1080p") or item.get("hr")
        hr = load_rgb_u8(hr_path)
        lr_key = f"lr_{self.scale_key}"
        if lr_key in item and Path(_resolve_path(item[lr_key])).exists():
            lr = load_rgb_u8(item[lr_key])
        elif str(item.get("mode", "")).lower() == "taa":
            lr = self.degrader.degrade_taa_fixed(hr, self.spec["lr_wh"])
        else:
            lr = self.degrader.degrade(hr, self.spec["lr_wh"])

        domain = item.get("domain")
        if not domain:
            hint = f"{item.get('_cat', '')} {item.get('scene', '')} {item.get('source', '')} {item.get('id', '')}".lower()
            domain = "2d_rpg" if ("2d_rpg" in hint or "kenney" in hint or "rpg" in hint) else "3d_game"

        return {
            "lr": _to_chw_float(lr),
            "hr": _to_chw_float(hr),
            "domain": domain,
            "scene": item.get("scene", item.get("source", "val")),
            "frame_id": item.get("frame_id", item.get("id", str(idx))),
        }


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred.float() - target.float()) ** 2).item()
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.998):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def evaluate_validation(model: nn.Module, val_loader: DataLoader, device: torch.device, amp_dtype: torch.dtype) -> Dict[str, float]:
    model.eval()
    psnr_3d, psnr_2d = [], []
    for batch in val_loader:
        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            pred = model(lr)
        pred = torch.clamp(pred.float(), 0.0, 1.0)
        for i in range(pred.shape[0]):
            p = compute_psnr(pred[i], hr[i])
            if batch["domain"][i] == "2d_rpg":
                psnr_2d.append(p)
            else:
                psnr_3d.append(p)
    m3 = float(np.mean(psnr_3d)) if psnr_3d else 0.0
    m2 = float(np.mean(psnr_2d)) if psnr_2d else 0.0
    return {
        "val_psnr_3d": round(m3, 4),
        "val_psnr_2d": round(m2, 4),
        "val_psnr_avg": round(0.5 * (m3 + m2), 4),
    }


def main():
    _repo_root = Path(__file__).resolve().parent.parent
    _default_cache = (
        Path(rf"\\wsl.localhost\Ubuntu-24.04\home\{os.environ.get('USER', 'user')}\.cache\autosr_fastcache_v2")
        if os.name == "nt"
        else Path.home() / ".cache" / "autosr_fastcache_v2"
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--scale", type=str, default="720p", choices=["540p", "720p", "900p"])
    parser.add_argument("--base-mode", type=str, default="catmull_rom_5tap", choices=["bicubic", "catmull_rom_5tap", "bilinear"])
    parser.add_argument("--residual-limit", type=float, default=0.25)
    parser.add_argument("--loss-mode", type=str, default="full", choices=["full", "full_v3", "l1"])
    parser.add_argument("--w-ring", type=float, default=None)
    parser.add_argument("--w-pyr", type=float, default=None)
    parser.add_argument("--w-fft", type=float, default=None)
    parser.add_argument("--w-vgg", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-root", type=Path, default=_default_cache)
    parser.add_argument("--manifest-dir", type=Path, default=_repo_root / "datasets" / "manifests")
    parser.add_argument("--val-manifest", type=Path, default=None, help="Optional standalone diverse val manifest JSON.")
    parser.add_argument("--ckpt-root", type=Path, default=_repo_root / "checkpoints")
    parser.add_argument("--init-ckpt", type=Path, default=None, help="Optional warm-start checkpoint (loads EMA weights).")
    parser.add_argument("--prob-3d", type=float, default=-1.0, help="If >0, WeightedRandomSampler probability for 3D patches.")
    parser.add_argument("--val-3d-weight", type=float, default=0.5, help="Weight on 3D val PSNR for best.pt selection.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    run_dir = args.ckpt_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_log.jsonl"

    model_kwargs = (
        {"base_mode": args.base_mode, "residual_limit": float(args.residual_limit)}
        if any(k in args.model for k in ("s2d", "unet", "naf"))
        else {}
    )
    model = build_model(args.model, scale_key=args.scale, **model_kwargs).to(device)
    if args.init_ckpt is not None and args.init_ckpt.exists():
        init_c = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(init_c["ema"])
        print(f"[warm-start] Loaded EMA weights from {args.init_ckpt}", flush=True)
    lr_hw = {"540p": (540, 960), "720p": (720, 1280), "900p": (900, 1600)}[args.scale]
    complexity = profile_model_complexity(model, (1, 3, lr_hw[0], lr_hw[1]))

    ema = ModelEMA(model, decay=float(args.ema_decay))
    loss_kwargs: Dict[str, object] = {"mode": args.loss_mode, "w_vgg": float(args.w_vgg)}
    if args.w_ring is not None:
        loss_kwargs["w_ring"] = float(args.w_ring)
    if args.w_pyr is not None:
        loss_kwargs["w_pyr"] = float(args.w_pyr)
    if args.w_fft is not None:
        loss_kwargs["w_fft"] = float(args.w_fft)
    loss_fn = GamingSRLoss(**loss_kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)

    warmup_steps = min(400, max(50, args.steps // 20))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = (args.amp != "fp32") and (device.type == "cuda")
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp == "fp16" and device.type == "cuda"))

    start_step = 0
    best_val = -1.0
    last_ckpt = run_dir / "last.pt"
    if args.resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema.ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_step = int(ckpt["step"])
        best_val = float(ckpt.get("best_val", -1.0))
        r_cfg = ckpt.get("config", {})
        if hasattr(model, "base_mode"):
            model.base_mode = r_cfg.get("base_mode", model.base_mode)
        if hasattr(model, "residual_limit"):
            model.residual_limit = float(r_cfg.get("residual_limit", 0.5))
        print(f"[resume] Resumed {args.run_name} from step {start_step}, best_val={best_val:.4f} dB")

    use_temporal = args.loss_mode in ("full", "full_v3")
    train_ds = CachedPatchSRDataset(
        args.cache_root,
        args.scale,
        augment=True,
        temporal_prob=0.25 if use_temporal else 0.0,
        only_3d_temporal=(args.prob_3d >= 0.8),
    )
    if args.prob_3d > 0.0:
        d = train_ds.domains
        n0 = max(1, int((d == 0).sum()))
        n1 = max(1, int((d == 1).sum()))
        w = np.where(d == 0, args.prob_3d / n0, (1.0 - args.prob_3d) / n1)
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.from_numpy(w).double(), num_samples=len(train_ds), replacement=True
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=(args.num_workers > 0),
        )
        print(
            f"[sampler] 3D-Priority WeightedRandomSampler: prob_3d={args.prob_3d:.2f} "
            f"(3D={n0}, 2D={n1}), only_3d_temporal={args.prob_3d >= 0.8}",
            flush=True,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=(args.num_workers > 0),
        )

    _DiverseValCls = getattr(_ds_mod, "DiverseValDataset", None)
    if args.val_manifest is not None:
        if _DiverseValCls is not None:
            try:
                val_ds = _DiverseValCls(args.val_manifest, scale_key=args.scale)
            except TypeError:
                val_ds = _DiverseValCls(args.val_manifest, args.scale)
        else:
            val_ds = _FallbackDiverseValDataset(args.val_manifest, scale_key=args.scale)
    else:
        val_ds_3d = FullFrameEvalDataset(args.manifest_dir, "val", args.scale, domain="3d_game", max_samples=16)
        val_ds_2d = FullFrameEvalDataset(args.manifest_dir, "val", args.scale, domain="2d_rpg", max_samples=16)
        val_ds = torch.utils.data.ConcatDataset([val_ds_3d, val_ds_2d])
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

    grad_accum = max(1, int(args.grad_accum))
    meta = {
        "run_name": args.run_name,
        "model": args.model,
        "scale": args.scale,
        "base_mode": getattr(model, "base_mode", args.base_mode),
        "residual_limit": float(getattr(model, "residual_limit", args.residual_limit)),
        "loss_mode": args.loss_mode,
        "w_fft": loss_fn.w_fft,
        "w_ring": loss_fn.w_ring,
        "w_pyr": loss_fn.w_pyr,
        "w_vgg": loss_fn.w_vgg,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "grad_accum": grad_accum,
        "ema_decay": float(args.ema_decay),
        "prob_3d": float(args.prob_3d),
        "val_3d_weight": float(args.val_3d_weight),
        "val_manifest": str(args.val_manifest) if args.val_manifest is not None else None,
        "lr": args.lr,
        "amp": args.amp,
        "seed": args.seed,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "complexity": complexity,
    }
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[start] {args.run_name} | {args.model} ({args.scale}) | loss={args.loss_mode} | "
        f"params={complexity['params_k']}K | GMACs={complexity['gmacs']} | PeakAct={complexity['peak_act_mb_int8']}MB",
        flush=True,
    )

    step = start_step
    t_start = time.perf_counter()
    t_window = t_start
    running_loss = 0.0
    n_logged = 0
    log_interval = 200
    accum_idx = 0
    micro_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    while step < args.steps:
        model.train()
        for batch in train_loader:
            if step >= args.steps:
                break
            lr_img = batch["lr"].to(device, non_blocking=True)
            hr_img = batch["hr"].to(device, non_blocking=True)
            has_temp = batch["has_temp"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                pred = model(lr_img)
                pred_next = None
                hr_next = None
                if use_temporal and has_temp.any():
                    lr_next = batch["lr_next"].to(device, non_blocking=True)
                    hr_next = batch["hr_next"].to(device, non_blocking=True)
                    # Only run forward on subset that actually has temporal pairs to save compute
                    idx_t = torch.nonzero(has_temp, as_tuple=False).squeeze(1)
                    pred_next_sub = model(lr_next[idx_t])
                    pred_next = pred.detach().clone()
                    pred_next[idx_t] = pred_next_sub
                loss, parts = loss_fn(pred, hr_img, pred_next, hr_next, has_temp)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {parts}")

            loss_scaled = loss / float(grad_accum)
            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            micro_loss += float(loss.detach()) / float(grad_accum)
            accum_idx += 1
            if accum_idx < grad_accum:
                continue

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                prev_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= prev_scale:
                    scheduler.step()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            optimizer.zero_grad(set_to_none=True)
            accum_idx = 0
            ema.update(model)
            step += 1
            running_loss += micro_loss
            micro_loss = 0.0
            n_logged += 1

            if step % log_interval == 0 or step == args.steps:
                now = time.perf_counter()
                sps = n_logged / max(1e-6, now - t_window)
                avg_loss = running_loss / max(1, n_logged)
                running_loss = 0.0
                n_logged = 0
                t_window = now
                rec = {
                    "step": step,
                    "loss": round(avg_loss, 5),
                    "lr": round(scheduler.get_last_lr()[0], 7),
                    "steps_per_sec": round(sps, 1),
                    "elapsed_sec": round(now - t_start, 1),
                    **{k: round(v, 5) for k, v in parts.items()},
                }
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"  step {step:5d}/{args.steps} | loss={avg_loss:.5f} | lr={rec['lr']:.2e} | {sps:.1f} it/s")

            if step % args.val_every == 0 or step == args.steps:
                val_metrics = evaluate_validation(ema.ema, val_loader, device, amp_dtype if use_amp else torch.float32)
                w3 = float(args.val_3d_weight)
                val_score = round(w3 * val_metrics["val_psnr_3d"] + (1.0 - w3) * val_metrics["val_psnr_2d"], 4)
                val_metrics["val_score"] = val_score
                val_metrics["step"] = step
                with open(log_path, "a") as f:
                    f.write(json.dumps(val_metrics) + "\n")
                print(
                    f"  [VAL step {step}] 3D={val_metrics['val_psnr_3d']:.3f} dB | "
                    f"2D_RPG={val_metrics['val_psnr_2d']:.3f} dB | SCORE={val_score:.3f} dB",
                    flush=True,
                )
                state = {
                    "step": step,
                    "model": model.state_dict(),
                    "ema": ema.ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_val": max(best_val, val_score),
                    "val_metrics": val_metrics,
                    "config": meta,
                }
                torch.save(state, last_ckpt)
                if val_score > best_val:
                    best_val = val_score
                    torch.save(
                        {"step": step, "ema": ema.ema.state_dict(), "val_metrics": val_metrics, "config": meta},
                        run_dir / "best.pt",
                    )
                model.train()

    total_sec = time.perf_counter() - t_start
    summary = {"run_name": args.run_name, "best_val_psnr_avg": best_val, "total_train_sec": round(total_sec, 1)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[finished] {args.run_name} in {total_sec:.1f}s | best_val_avg={best_val:.4f} dB")
    if device.type == "cuda":
        torch.cuda.synchronize()
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        os._exit(0)


if __name__ == "__main__":
    main()
