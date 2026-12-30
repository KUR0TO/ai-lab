#!/usr/bin/env python3
"""Optimize MNIST vision tasks B03 (LeNet), B15 (Data Augmentation), and B16 (CNNs).

Strictly trains on each task's provided ``work/Bxx/data/train.npz`` (8,000 images)
with zero test set access. Applies true per-epoch online ``RandomAffine`` geometric
augmentation on GPU/tensor batches, AdamW, CosineAnnealingLR, label smoothing, and
Exponential Moving Average (EMA) weights.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
MEAN, STD = 0.1307, 0.3081


def load_student_mod(short: str):
    work_dir = ROOT / "work" / short
    sys.path.insert(0, str(work_dir))
    sys.modules.pop("dataset", None)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        f"student_{short}_opt", ROOT / "solutions" / short / "student.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, work_dir


def ema_update(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for pe, p in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(p, alpha=1.0 - decay)
        for be, b in zip(ema.buffers(), model.buffers()):
            if be.dtype.is_floating_point:
                be.mul_(decay).add_(b, alpha=1.0 - decay)
            else:
                be.copy_(b)


@torch.no_grad()
def evaluate(model: nn.Module, x_val: torch.Tensor, y_val: torch.Tensor,
             device: torch.device, batch_size: int = 512) -> float:
    model.eval()
    correct = 0
    for s in range(0, x_val.size(0), batch_size):
        bx = x_val[s : s + batch_size].to(device)
        by = y_val[s : s + batch_size].to(device)
        correct += int((model(bx).argmax(1) == by).sum().item())
    return 100.0 * correct / max(1, x_val.size(0))


import math
import torch.nn.functional as F


def apply_batch_affine(x: torch.Tensor, degrees: float, translate: float,
                       scale_range: Tuple[float, float]) -> torch.Tensor:
    """Vectorized GPU random affine transform using affine_grid + grid_sample."""
    b, _, h, w = x.shape
    device = x.device
    dtype = x.dtype
    rad = (torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0) * (degrees * math.pi / 180.0)
    scale = torch.empty(b, device=device, dtype=dtype).uniform_(scale_range[0], scale_range[1])
    inv_s = 1.0 / scale
    tx = (torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0) * (2.0 * translate)
    ty = (torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0) * (2.0 * translate)
    cos = torch.cos(rad) * inv_s
    sin = torch.sin(rad) * inv_s
    theta = torch.zeros(b, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos
    theta[:, 0, 2] = -tx
    theta[:, 1, 2] = -ty
    grid = F.affine_grid(theta, size=x.size(), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def train_vision_model(
    label: str,
    model_fn: Callable[[], nn.Module],
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    label_smoothing: float,
    ema_decay: float,
    use_aug: bool,
    aug_degrees: float,
    aug_translate: float,
    aug_scale: Tuple[float, float],
    seed: int,
    device: torch.device,
    val_size: int = 1000,
) -> Tuple[dict, float]:
    """Validate on a held-out slice of train.npz, then retrain full train.npz."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    def run_fit(x_tr: torch.Tensor, y_tr: torch.Tensor,
                x_va: torch.Tensor | None, y_va: torch.Tensor | None,
                tag: str) -> Tuple[dict, float]:
        torch.manual_seed(seed)
        model = model_fn().to(device)
        ema = copy.deepcopy(model).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        x_tr_gpu = x_tr.to(device)
        y_tr_gpu = y_tr.to(device)
        n_tr = x_tr_gpu.size(0)
        norm_x_va = ((x_va - MEAN) / STD).to(device) if x_va is not None else None
        y_va_gpu = y_va.to(device) if y_va is not None else None
        best_acc = -1.0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        t0 = time.perf_counter()

        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for s in range(0, n_tr, batch_size):
                idx = perm[s : s + batch_size]
                bx = x_tr_gpu.index_select(0, idx)
                by = y_tr_gpu.index_select(0, idx)
                if use_aug:
                    bx = apply_batch_affine(bx, aug_degrees, aug_translate, aug_scale)
                bx = (bx - MEAN) / STD
                opt.zero_grad(set_to_none=True)
                loss = crit(model(bx), by)
                loss.backward()
                opt.step()
                ema_update(ema, model, ema_decay)
            sched.step()

            if norm_x_va is not None and (epoch % 10 == 0 or epoch == epochs):
                raw_acc = evaluate(model, norm_x_va, y_va_gpu, device)
                ema_acc = evaluate(ema, norm_x_va, y_va_gpu, device)
                for acc, cand in ((raw_acc, model), (ema_acc, ema)):
                    if acc > best_acc:
                        best_acc = acc
                        best_state = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}
                if epoch % 20 == 0 or epoch == epochs:
                    print(f"[{tag}] ep {epoch:03d}/{epochs} raw={raw_acc:.2f}% "
                          f"ema={ema_acc:.2f}% best={best_acc:.2f}% "
                          f"({time.perf_counter()-t0:.0f}s)", flush=True)

        if norm_x_va is None:
            best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
            print(f"[{tag}] full-fit {epochs} epochs done in {time.perf_counter()-t0:.0f}s", flush=True)
        return best_state, best_acc

    # 1) Validation check inside train.npz (stratified-free fixed permutation)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(x_all.size(0))
    va_idx, tr_idx = perm[:val_size], perm[val_size:]
    _, val_acc = run_fit(x_all[tr_idx], y_all[tr_idx], x_all[va_idx], y_all[va_idx], f"{label}:cv")

    # 2) Final fit on 100% of train.npz using EMA
    final_state, _ = run_fit(x_all, y_all, None, None, f"{label}:full")
    return final_state, val_acc


def run_b03(device: torch.device, epochs: int, seed: int) -> dict:
    mod, work_dir = load_student_mod("B03")
    d = np.load(work_dir / "data" / "train.npz")
    x = torch.from_numpy(np.ascontiguousarray(d["images"], dtype=np.float32))
    y = torch.from_numpy(d["labels"].astype(np.int64))
    state, val_acc = train_vision_model(
        "B03:LeNet", mod.LeNet, x, y,
        epochs=epochs, batch_size=64, lr=2e-3, weight_decay=1e-4,
        label_smoothing=0.05, ema_decay=0.995,
        use_aug=True, aug_degrees=12.0, aug_translate=0.1, aug_scale=(0.9, 1.1),
        seed=seed, device=device,
    )
    res_dir = work_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    torch.save(state, res_dir / "model.pth")
    out = {"B03_val_acc": round(val_acc, 3)}
    (res_dir / "opt_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_b15(device: torch.device, epochs_base: int, epochs_aug: int, seed: int) -> dict:
    mod, work_dir = load_student_mod("B15")
    d = np.load(work_dir / "data" / "train.npz")
    x = torch.from_numpy(np.ascontiguousarray(d["images"], dtype=np.float32))
    y = torch.from_numpy(d["labels"].astype(np.int64))

    base_state, base_val = train_vision_model(
        "B15:baseline", mod.LeNet, x, y,
        epochs=epochs_base, batch_size=64, lr=1.5e-3, weight_decay=1e-4,
        label_smoothing=0.05, ema_decay=0.995,
        use_aug=False, aug_degrees=0.0, aug_translate=0.0, aug_scale=(1.0, 1.0),
        seed=seed, device=device,
    )
    aug_state, aug_val = train_vision_model(
        "B15:augmented", mod.LeNet, x, y,
        epochs=epochs_aug, batch_size=64, lr=2e-3, weight_decay=1e-4,
        label_smoothing=0.05, ema_decay=0.995,
        use_aug=True, aug_degrees=10.0, aug_translate=0.1, aug_scale=(0.9, 1.1),
        seed=seed + 1, device=device,
    )
    res_dir = work_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    torch.save(base_state, res_dir / "baseline_model.pth")
    torch.save(aug_state, res_dir / "augmented_model.pth")
    out = {
        "B15_baseline_val_acc": round(base_val, 3),
        "B15_augmented_val_acc": round(aug_val, 3),
        "B15_mean_val_acc": round((base_val + aug_val) / 2, 3),
    }
    (res_dir / "opt_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_b16(device: torch.device, epochs: int, seed: int) -> dict:
    mod, work_dir = load_student_mod("B16")
    d = np.load(work_dir / "data" / "train.npz")
    x = torch.from_numpy(np.ascontiguousarray(d["images"], dtype=np.float32))
    y = torch.from_numpy(d["labels"].astype(np.int64))
    res_dir = work_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    scores: Dict[str, float] = {}
    for idx, (name, cls, lr) in enumerate([
        ("LeNet", mod.LeNet, 2e-3),
        ("AlexNetMini", mod.AlexNetMini, 1.5e-3),
        ("VGGNetMini", mod.VGGNetMini, 1.2e-3),
    ]):
        state, val_acc = train_vision_model(
            f"B16:{name}", cls, x, y,
            epochs=epochs, batch_size=64, lr=lr, weight_decay=1e-4,
            label_smoothing=0.05, ema_decay=0.995,
            use_aug=True, aug_degrees=10.0, aug_translate=0.1, aug_scale=(0.9, 1.1),
            seed=seed + idx, device=device,
        )
        torch.save(state, res_dir / f"{name}.pth")
        scores[name] = round(val_acc, 3)

    scores["mean_val_acc"] = round(sum(scores.values()) / 3, 3)
    (res_dir / "opt_summary.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


def main() -> int:
    ap = argparse.ArgumentParser(description="Optimize B03, B15, B16 MNIST CNN tasks")
    ap.add_argument("--tasks", default="B03,B15,B16")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--epochs-base", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    tasks = [t.strip().upper() for t in args.tasks.split(",") if t.strip()]
    summary = {}
    if "B03" in tasks:
        summary["B03"] = run_b03(device, args.epochs, args.seed)
    if "B15" in tasks:
        summary["B15"] = run_b15(device, args.epochs_base, args.epochs, args.seed)
    if "B16" in tasks:
        summary["B16"] = run_b16(device, args.epochs, args.seed)
    print("\n[VISION] SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
