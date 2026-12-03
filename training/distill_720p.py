#!/usr/bin/env python3
"""Multi-Level Feature + Spatial Attention + Output/Edge Knowledge Distillation for 720p -> 1080p.

Transfers high-capacity RFDN teacher knowledge (ESA spatial attention + deep multi-branch details)
into our straight-line XDNA 2 NPU-optimal S2D-AutoSR student (183K Balanced / 67K Nano) with
ZERO increase in deploy parameters, MACs, or Ally X latency!
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.gaming_sr_dataset import CachedPatchSRDataset, DiverseValDataset, FullFrameEvalDataset
from models import build_model
from models.complexity import profile_model_complexity
from training.losses import GamingSRLoss
from training.train import ModelEMA, evaluate_validation


def spatial_attention_transfer_loss(
    s_feat: torch.Tensor,
    t_feat: torch.Tensor,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Normalized channel-energy spatial attention map alignment (Zagoruyko & Komodakis)."""
    tf = t_feat.float()
    if s_feat.shape[-2:] != tf.shape[-2:]:
        tf = F.adaptive_avg_pool2d(tf, s_feat.shape[-2:])
    sa = F.normalize(s_feat.float().pow(2).mean(dim=1).flatten(1), p=2, dim=1, eps=1e-6)
    ta = F.normalize(tf.pow(2).mean(dim=1).flatten(1), p=2, dim=1, eps=1e-6)
    if sample_weights is None:
        return F.l1_loss(sa, ta)
    per_b = (sa - ta).abs().mean(dim=1)
    return (per_b * sample_weights.float()).mean()


def build_multiscale_adapters(
    student: nn.Module, t_channels: int, device: torch.device
) -> nn.ModuleList:
    """Dry-run 1 dummy [1,3,64,64] input to construct per-tap 1x1 Conv2d adapters [c_s_i -> t_channels]."""
    was_training = student.training
    student.eval()
    with torch.no_grad():
        _, dry_taps = student.forward_with_features(torch.zeros(1, 3, 64, 64, device=device))
    if was_training:
        student.train()
    return nn.ModuleList([nn.Conv2d(int(t.shape[1]), t_channels, 1, bias=True) for t in dry_taps]).to(device)


def compute_distill_feature_losses(
    s_feats: List[torch.Tensor],
    t_feats: List[torch.Tensor],
    adapters: nn.ModuleList,
    sample_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute multi-scale spatially-aligned AT and 1x1-adapter SmoothL1 feature distillation losses."""
    dev = s_feats[0].device
    l_at = torch.zeros((), device=dev, dtype=torch.float32)
    l_feat = torch.zeros((), device=dev, dtype=torch.float32)
    n_taps = min(len(s_feats), len(t_feats), len(adapters))
    if n_taps == 0:
        return l_at, l_feat
    for sf, tf, adp in zip(s_feats[:n_taps], t_feats[:n_taps], adapters[:n_taps]):
        tf_f = tf.float()
        if sf.shape[-2:] != tf_f.shape[-2:]:
            tf_aligned = F.adaptive_avg_pool2d(tf_f, sf.shape[-2:])
        else:
            tf_aligned = tf_f
        l_at = l_at + spatial_attention_transfer_loss(sf, tf_aligned, sample_weights=sample_weights)
        pred_f = adp(sf).float()
        if sample_weights is None:
            l_feat = l_feat + F.smooth_l1_loss(pred_f, tf_aligned, beta=0.1)
        else:
            per_b = F.smooth_l1_loss(pred_f, tf_aligned, beta=0.1, reduction="none").mean(dim=(1, 2, 3))
            l_feat = l_feat + (per_b * sample_weights.float()).mean()
    return l_at / float(n_taps), l_feat / float(n_taps)


def collect_deploy_conv_weights(module: nn.Module) -> List[torch.Tensor]:
    """Collect differentiable deploy-equivalent conv weights (using get_fused_weight() on RepBlocks)."""
    weights: List[torch.Tensor] = []

    def _walk(m: nn.Module) -> None:
        if hasattr(m, "get_fused_weight"):
            weights.append(m.get_fused_weight())
            return
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            weights.append(m.weight)
            return
        for child in m.children():
            _walk(child)

    _walk(module)
    return weights


def compute_weight_range_loss(model: nn.Module, w_limit: float = 0.92) -> torch.Tensor:
    ws = collect_deploy_conv_weights(model)
    if not ws:
        return torch.zeros((), dtype=torch.float32)
    total = torch.zeros((), device=ws[0].device, dtype=torch.float32)
    lim = float(w_limit)
    for w in ws:
        total = total + F.relu(w.float().abs() - lim).pow(2).mean()
    return total / float(len(ws))


def compute_act_range_loss(acts: List[torch.Tensor], act_limit: float = 1.85, device: Optional[torch.device] = None) -> torch.Tensor:
    if not acts:
        return torch.zeros((), device=device, dtype=torch.float32)
    lim = float(act_limit)
    total = torch.zeros((), device=acts[0].device, dtype=torch.float32)
    for a in acts:
        total = total + F.relu(a.float() - lim).pow(2).mean()
    return total / float(len(acts))


def main():
    _repo_root = Path(__file__).resolve().parent.parent
    _default_cache = (
        Path(rf"\\wsl.localhost\Ubuntu-24.04\home\{os.environ.get('USER', 'user')}\.cache\autosr_fastcache_v2")
        if os.name == "nt"
        else Path.home() / ".cache" / "autosr_fastcache_v2"
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--student-model", type=str, required=True)
    parser.add_argument("--teacher-ckpt", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=14000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--base-mode", type=str, default="catmull_rom_5tap", choices=["bicubic", "catmull_rom_5tap", "bilinear"])
    parser.add_argument("--residual-limit", type=float, default=0.25)
    parser.add_argument("--loss-mode", type=str, default="full_v3", choices=["full", "full_v3", "l1"])
    parser.add_argument("--w-ring", type=float, default=None)
    parser.add_argument("--w-pyr", type=float, default=None)
    parser.add_argument("--w-fft", type=float, default=None)
    parser.add_argument("--w-vgg", type=float, default=0.0)
    parser.add_argument("--w-gt", type=float, default=0.55)
    parser.add_argument("--w-kd-out", type=float, default=0.45)
    parser.add_argument("--w-at", type=float, default=0.10)
    parser.add_argument("--w-feat", type=float, default=0.05)
    parser.add_argument("--w-kd-2d", type=float, default=0.0, help="KD weight multiplier on domain==1 (2D RPG); 0.0 = GT-only on 2D RPG.")
    parser.add_argument("--w-reg-w", type=float, default=0.0, help="Weight range regularization weight (e.g. 0.01).")
    parser.add_argument("--w-reg-act", type=float, default=0.0, help="Activation range regularization weight (e.g. 0.005).")
    parser.add_argument("--reg-w-limit", type=float, default=0.92)
    parser.add_argument("--reg-act-limit", type=float, default=1.85)
    parser.add_argument("--prob-3d", type=float, default=-1.0, help="If >0, WeightedRandomSampler probability for 3D+HUD patches (e.g. 0.92).")
    parser.add_argument("--only-3d-temporal", action="store_true", help="Restrict temporal pairs to first half (legacy fastcache_v2 compat).")
    parser.add_argument("--val-3d-weight", type=float, default=0.5, help="Weight on 3D val PSNR when selecting best.pt (e.g. 0.85 for 3D-first).")
    parser.add_argument("--init-ckpt", type=Path, default=None, help="Optional warm-start student checkpoint (loads EMA weights).")
    parser.add_argument("--seed", type=int, default=108)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--cache-root", type=Path, default=_default_cache)
    parser.add_argument("--manifest-dir", type=Path, default=_repo_root / "datasets" / "manifests")
    parser.add_argument("--val-manifest", type=Path, default=None, help="Optional standalone diverse val manifest JSON.")
    parser.add_argument("--ckpt-root", type=Path, default=_repo_root / "checkpoints")
    parser.add_argument("--no-amp", action="store_true", help="Disable bfloat16 autocast and run full FP32.")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Global grad norm clip (<=0 disables).")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    # Load frozen EMA teacher
    t_ckpt = torch.load(args.teacher_ckpt, map_location=device, weights_only=False)
    t_cfg = t_ckpt["config"]
    teacher = build_model(t_cfg["model"], scale_key="720p").to(device)
    if hasattr(teacher, "base_mode"):
        teacher.base_mode = t_cfg.get("base_mode", teacher.base_mode)
    if hasattr(teacher, "residual_limit"):
        teacher.residual_limit = float(t_cfg.get("residual_limit", 0.5))
    teacher.load_state_dict(t_ckpt["ema"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    t_channels = teacher.channels

    # Build student + training-only 1x1 feature adapters (discarded at export!)
    student = build_model(
        args.student_model,
        scale_key="720p",
        base_mode=args.base_mode,
        residual_limit=float(args.residual_limit),
    ).to(device)
    if args.init_ckpt is not None and args.init_ckpt.exists():
        init_c = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        student.load_state_dict(init_c["ema"])
        print(
            f"[warm-start] Loaded student EMA weights from {args.init_ckpt} "
            f"(base_mode={student.base_mode}, residual_limit={student.residual_limit})",
            flush=True,
        )
    adapters = build_multiscale_adapters(student, t_channels, device)

    complexity = profile_model_complexity(student, (1, 3, 720, 1280))
    ema = ModelEMA(student, decay=float(args.ema_decay))
    loss_kwargs: Dict[str, object] = {"mode": args.loss_mode, "w_vgg": float(args.w_vgg)}
    if args.w_ring is not None:
        loss_kwargs["w_ring"] = float(args.w_ring)
    if args.w_pyr is not None:
        loss_kwargs["w_pyr"] = float(args.w_pyr)
    if args.w_fft is not None:
        loss_kwargs["w_fft"] = float(args.w_fft)
    gt_loss_fn = GamingSRLoss(**loss_kwargs).to(device)

    all_params = list(student.parameters()) + list(adapters.parameters())
    optimizer = torch.optim.AdamW(all_params, lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    warmup_steps = min(500, max(100, args.steps // 20))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
        return 0.015 + 0.985 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    use_temporal = args.loss_mode in ("full", "full_v3")
    train_ds = CachedPatchSRDataset(
        args.cache_root,
        "720p",
        augment=True,
        temporal_prob=0.25 if use_temporal else 0.0,
        only_3d_temporal=bool(args.only_3d_temporal),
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
            train_ds, batch_size=args.batch_size, sampler=sampler, shuffle=False, num_workers=args.num_workers,
            pin_memory=True, drop_last=True, persistent_workers=(args.num_workers > 0),
        )
        print(f"[sampler] 3D-Priority WeightedRandomSampler: prob_3d={args.prob_3d:.2f} (3D={n0}, 2D={n1}), only_3d_temporal={bool(args.only_3d_temporal)}", flush=True)
    else:
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
            pin_memory=True, drop_last=True, persistent_workers=(args.num_workers > 0),
        )
    if args.val_manifest is not None:
        val_ds = DiverseValDataset(args.val_manifest, scale_key="720p")
    else:
        val_ds = torch.utils.data.ConcatDataset([
            FullFrameEvalDataset(args.manifest_dir, "val", "720p", domain="3d_game", max_samples=16),
            FullFrameEvalDataset(args.manifest_dir, "val", "720p", domain="2d_rpg", max_samples=16),
        ])
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=min(2, args.num_workers))

    run_dir = args.ckpt_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_log.jsonl"

    grad_accum = max(1, int(args.grad_accum))
    meta = {
        "run_name": args.run_name,
        "model": args.student_model,
        "scale": "720p",
        "base_mode": args.base_mode,
        "residual_limit": float(args.residual_limit),
        "loss_mode": args.loss_mode,
        "w_fft": gt_loss_fn.w_fft,
        "w_ring": gt_loss_fn.w_ring,
        "w_pyr": gt_loss_fn.w_pyr,
        "w_vgg": gt_loss_fn.w_vgg,
        "w_kd_2d": float(args.w_kd_2d),
        "w_reg_w": float(args.w_reg_w),
        "w_reg_act": float(args.w_reg_act),
        "reg_w_limit": float(args.reg_w_limit),
        "reg_act_limit": float(args.reg_act_limit),
        "teacher_ckpt": str(args.teacher_ckpt),
        "teacher_model": t_cfg["model"],
        "steps": args.steps,
        "batch_size": args.batch_size,
        "grad_accum": grad_accum,
        "ema_decay": float(args.ema_decay),
        "val_manifest": str(args.val_manifest) if args.val_manifest is not None else None,
        "val_3d_weight": float(args.val_3d_weight),
        "lr": args.lr,
        "amp": "bf16" if use_amp else "fp32",
        "grad_clip": float(args.grad_clip),
        "complexity": complexity,
    }
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(
        f"[KD start] {args.run_name} | student={args.student_model} (deploy {complexity['params_k']}K, {complexity['gmacs']} GMACs) "
        f"| loss={args.loss_mode} | base_mode={args.base_mode} | residual_limit={args.residual_limit} "
        f"| w_kd_2d={args.w_kd_2d} | reg=({args.w_reg_w},{args.w_reg_act}) "
        f"<- teacher={t_cfg['model']} ({args.teacher_ckpt.parent.name}) | steps={args.steps}",
        flush=True,
    )

    # Register ReLU activation hooks if activation range regularization is enabled
    act_penalties: List[torch.Tensor] = []
    act_collect_enabled = False
    act_hooks = []
    if args.w_reg_act > 0.0:
        lim_act = float(args.reg_act_limit)

        def _make_act_hook():
            def _hook(_mod, _inp, out):
                if act_collect_enabled and isinstance(out, torch.Tensor):
                    act_penalties.append(F.relu(out.float() - lim_act).pow(2).mean())
            return _hook

        for mod in student.modules():
            if isinstance(mod, nn.ReLU):
                act_hooks.append(mod.register_forward_hook(_make_act_hook()))

    best_val = -1.0
    t_start = time.time()
    t_log = time.time()
    step = 0
    loss_acc = 0.0
    n_acc = 0
    accum_idx = 0
    micro_loss = 0.0
    consec_nan = 0
    optimizer.zero_grad(set_to_none=True)

    while step < args.steps:
        for batch in train_loader:
            if step >= args.steps:
                break
            student.train()
            adapters.train()

            lr_img = batch["lr"].to(device, non_blocking=True)
            hr_img = batch["hr"].to(device, non_blocking=True)
            has_temp = batch["has_temp"].to(device, non_blocking=True)
            lr_next = batch["lr_next"].to(device, non_blocking=True)
            hr_next = batch["hr_next"].to(device, non_blocking=True)
            domain = batch.get("domain")
            if domain is not None:
                domain = domain.to(device, non_blocking=True)
                kd_w = torch.where(
                    domain == 0,
                    torch.ones(domain.shape[0], device=device, dtype=torch.float32),
                    torch.full((domain.shape[0],), float(args.w_kd_2d), device=device, dtype=torch.float32),
                )
            else:
                kd_w = torch.ones(lr_img.shape[0], device=device, dtype=torch.float32)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                t_pred, t_feats = teacher.forward_with_features(lr_img)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                act_penalties.clear()
                act_collect_enabled = args.w_reg_act > 0.0
                s_pred, s_feats = student.forward_with_features(lr_img)
                act_collect_enabled = False

                s_next = None
                if use_temporal and has_temp.any():
                    idx_t = torch.nonzero(has_temp, as_tuple=False).squeeze(1)
                    s_next_sub = student(lr_next[idx_t])
                    s_next = s_pred.detach().clone()
                    s_next[idx_t] = s_next_sub

                l_gt, _ = gt_loss_fn(s_pred, hr_img, s_next, hr_next, has_temp)

                # Domain-aware teacher output + Sobel edge distillation
                kw4 = kd_w.view(-1, 1, 1, 1)
                diff_out = s_pred.float() - t_pred.float()
                l_kd_pix = (torch.sqrt(diff_out * diff_out + gt_loss_fn.eps * gt_loss_fn.eps) * kw4).mean()
                px = F.conv2d(s_pred.float(), gt_loss_fn.sobel_x, padding=1, groups=3)
                py = F.conv2d(s_pred.float(), gt_loss_fn.sobel_y, padding=1, groups=3)
                tx = F.conv2d(t_pred.float(), gt_loss_fn.sobel_x, padding=1, groups=3)
                ty = F.conv2d(t_pred.float(), gt_loss_fn.sobel_y, padding=1, groups=3)
                edge_mag = torch.sqrt(tx * tx + ty * ty + 1e-6)
                ew = 1.0 + 1.5 * torch.clamp(edge_mag * 2.5, 0.0, 1.0)
                l_kd_edge = (ew * ((px - tx).abs() + (py - ty).abs()) * kw4).mean()
                l_kd_out = l_kd_pix + 0.25 * l_kd_edge

                # Multi-scale spatially-aligned Spatial Attention Transfer + 1x1 Feature Affinity
                l_at, l_feat = compute_distill_feature_losses(s_feats, t_feats, adapters, sample_weights=kd_w)

                loss = args.w_gt * l_gt + args.w_kd_out * l_kd_out + args.w_at * l_at + args.w_feat * l_feat

                if args.w_reg_w > 0.0:
                    l_reg_w = compute_weight_range_loss(student, w_limit=args.reg_w_limit)
                    loss = loss + float(args.w_reg_w) * l_reg_w
                if args.w_reg_act > 0.0:
                    if act_penalties:
                        l_reg_act = torch.stack(act_penalties).mean()
                    else:
                        l_reg_act = compute_act_range_loss(s_feats, act_limit=args.reg_act_limit, device=device)
                    loss = loss + float(args.w_reg_act) * l_reg_act
                act_penalties.clear()

            if not torch.isfinite(loss):
                consec_nan += 1
                bad_p = [n for n, p in student.named_parameters() if not torch.isfinite(p).all()]
                print(
                    f"[WARN step {step + 1}] non-finite loss ({consec_nan}/5): "
                    f"gt={float(l_gt.detach())} kd={float(l_kd_out.detach())} "
                    f"at={float(l_at.detach())} feat={float(l_feat.detach())} "
                    f"lr_ok={torch.isfinite(lr_img).all().item()} s_ok={torch.isfinite(s_pred).all().item()} "
                    f"t_ok={torch.isfinite(t_pred).all().item()} bad_p={bad_p[:5]}",
                    flush=True,
                )
                optimizer.zero_grad(set_to_none=True)
                accum_idx = 0
                micro_loss = 0.0
                if consec_nan >= 5:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    sys.stdout.flush()
                    sys.stderr.flush()
                    if os.name == "nt":
                        os._exit(1)
                    raise RuntimeError(f"Non-finite distillation loss at step {step + 1}: {loss.item()}")
                continue

            (loss / float(grad_accum)).backward()
            micro_loss += float(loss.detach()) / float(grad_accum)
            accum_idx += 1
            if accum_idx < grad_accum:
                continue

            if float(args.grad_clip) > 0.0:
                grad_norm = torch.nn.utils.clip_grad_norm_(all_params, max_norm=float(args.grad_clip))
                if not torch.isfinite(grad_norm):
                    consec_nan += 1
                    print(
                        f"[WARN step {step + 1}] non-finite grad_norm={grad_norm} ({consec_nan}/5); skipping step",
                        flush=True,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    accum_idx = 0
                    micro_loss = 0.0
                    if consec_nan >= 5:
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        sys.stdout.flush()
                        sys.stderr.flush()
                        if os.name == "nt":
                            os._exit(1)
                        raise RuntimeError(f"Repeated non-finite grad_norm at step {step + 1}")
                    continue
            consec_nan = 0
            optimizer.step()
            bad_after = [n for n, p in student.named_parameters() if not torch.isfinite(p).all()]
            if bad_after:
                raise RuntimeError(f"Parameters turned non-finite inside optimizer.step() at step {step + 1}: {bad_after[:5]}")
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update(student)
            accum_idx = 0
            step += 1

            loss_acc += micro_loss
            micro_loss = 0.0
            n_acc += 1

            if step % 200 == 0 or step == args.steps:
                dt = max(1e-6, time.time() - t_log)
                ips = n_acc / dt
                avg_l = loss_acc / max(1, n_acc)
                cur_lr = optimizer.param_groups[0]["lr"]
                print(f"  step {step:5d}/{args.steps} | loss={avg_l:.5f} | lr={cur_lr:.2e} | {ips:.1f} it/s", flush=True)
                with open(log_path, "a") as lf:
                    lf.write(json.dumps({"step": step, "loss": round(avg_l, 6), "lr": cur_lr, "it_s": round(ips, 2)}) + "\n")
                loss_acc, n_acc, t_log = 0.0, 0, time.time()

            if step % args.val_every == 0 or step == args.steps:
                val = evaluate_validation(ema.ema, val_loader, device, amp_dtype)
                val_score = args.val_3d_weight * val["val_psnr_3d"] + (1.0 - args.val_3d_weight) * val["val_psnr_2d"]
                print(
                    f"  [VAL step {step}] 3D={val['val_psnr_3d']:.3f} dB | 2D_RPG={val['val_psnr_2d']:.3f} dB | "
                    f"AVG={val['val_psnr_avg']:.3f} dB | SCORE(w3d={args.val_3d_weight:.2f})={val_score:.3f} dB",
                    flush=True,
                )
                with open(log_path, "a") as lf:
                    lf.write(json.dumps({"step": step, "val_score": round(val_score, 4), **val}) + "\n")
                payload = {
                    "step": step,
                    "best_val": max(best_val, val_score),
                    "model": student.state_dict(),
                    "ema": ema.ema.state_dict(),
                    "config": meta,
                }
                torch.save(payload, run_dir / "last.pt")
                if val_score > best_val:
                    best_val = val_score
                    payload["best_val"] = best_val
                    torch.save(payload, run_dir / "best.pt")

    for h in act_hooks:
        h.remove()

    elapsed = round(time.time() - t_start, 1)
    summary = {"run_name": args.run_name, "best_val_avg": round(best_val, 4), "elapsed_sec": elapsed, **meta}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[KD finished] {args.run_name} in {elapsed}s | best_val_avg={best_val:.4f} dB", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        os._exit(0)


if __name__ == "__main__":
    main()
