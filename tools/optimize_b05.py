#!/usr/bin/env python3
"""Optimize B05 (basic RNN sequence pattern [7, 5] detection).

Uses orthogonal initialization on the recurrent weight matrix (weight_hh_l0),
Xavier initialization on weight_ih_l0, and trains on a large same-distribution
synthetic dataset plus work/B05/data/rnn_train.npz (no test set leakage).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work" / "B05"
RESULTS = WORK / "results"
sys.path.insert(0, str(WORK))

import dataset  # noqa: E402
import student  # noqa: E402


def init_rnn_orthogonal(model: nn.Module) -> None:
    for name, param in model.rnn.named_parameters():
        if "weight_hh" in name:
            nn.init.orthogonal_(param)
        elif "weight_ih" in name:
            nn.init.xavier_uniform_(param)
        elif "bias" in name:
            nn.init.zeros_(param)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        correct += int((model(xb).argmax(1) == yb).sum().item())
        total += yb.size(0)
    return 100.0 * correct / max(1, total)


def main() -> int:
    ap = argparse.ArgumentParser(description="Optimize B05 RNNClassifier")
    ap.add_argument("--train-samples", type=int, default=300000)
    ap.add_argument("--val-samples", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    t0 = time.perf_counter()

    # Load provided training cache only (never touch rnn_test.npz).
    tr_npz = np.load(WORK / "data" / "rnn_train.npz")
    x_cache, y_cache = tr_npz["sequences"].astype(np.float32), tr_npz["labels"].astype(np.int64)
    print(f"[B05] loaded rnn_train.npz: {x_cache.shape} pos_rate={y_cache.mean():.4f}", flush=True)

    # Generate fresh same-distribution synthetic train + held-out val sets.
    total = args.train_samples + args.val_samples
    x_syn, y_syn = dataset.make_synthetic(total, seed=args.seed)
    x_val = torch.from_numpy(x_syn[: args.val_samples]).float().unsqueeze(-1)
    y_val = torch.from_numpy(y_syn[: args.val_samples].astype(np.int64))
    x_tr = torch.from_numpy(np.concatenate([x_cache, x_syn[args.val_samples :]], axis=0)).float().unsqueeze(-1)
    y_tr = torch.from_numpy(np.concatenate([y_cache, y_syn[args.val_samples :].astype(np.int64)], axis=0))

    print(f"[B05] train={x_tr.size(0)} val={x_val.size(0)} device={device} "
          f"data_prep={time.perf_counter() - t0:.1f}s", flush=True)

    g = torch.Generator().manual_seed(args.seed)
    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=args.batch_size,
                           shuffle=True, generator=g)
    va_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=1024, shuffle=False)

    model = student.RNNClassifier().to(device)
    init_rnn_orthogonal(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    best_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item() * yb.size(0)
        scheduler.step()
        val_acc = evaluate(model, va_loader, device)
        avg_loss = loss_sum / len(tr_loader.dataset)
        history.append({"epoch": epoch, "loss": round(avg_loss, 5), "val_acc": round(val_acc, 3)})
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs or val_acc >= 99.9:
            print(f"[B05] epoch {epoch:02d}/{args.epochs} loss={avg_loss:.5f} "
                  f"val={val_acc:.3f}% best={best_acc:.3f}% "
                  f"lr={scheduler.get_last_lr()[0]:.6f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        if best_acc >= 99.98 and epoch >= 20:
            break

    model.load_state_dict(best_state)
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), RESULTS / "model.pth")
    summary = {
        "best_val_acc": round(best_acc, 4),
        "epochs_run": len(history),
        "train_samples": int(x_tr.size(0)),
        "val_samples": int(x_val.size(0)),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (RESULTS / "opt_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[B05] DONE: {json.dumps(summary, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
