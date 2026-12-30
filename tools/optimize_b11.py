#!/usr/bin/env python3
"""Optimize B11 (Cora 2-layer GCN node classification).

Strictly trains ONLY on nodes where ``label_mask == True`` (1,624 nodes).
Runs 5-fold cross-validation inside ``label_mask`` to pick the strongest
(dropout, weight_decay, drop_edge, label_smoothing, epochs) configuration, then
trains on all 1,624 labeled nodes with cosine LR decay and SWA weight averaging.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work" / "B11"
RESULTS = WORK / "results"
sys.path.insert(0, str(WORK))

import student  # noqa: E402


def drop_edge_adj(adj: torch.Tensor, drop_prob: float) -> torch.Tensor:
    """Randomly drop non-self-loop edges and keep the matrix normalized-like."""
    if drop_prob <= 0.0:
        return adj
    eye = torch.eye(adj.size(0), device=adj.device, dtype=adj.dtype)
    mask = (torch.rand_like(adj) >= drop_prob).to(adj.dtype)
    mask = torch.triu(mask, diagonal=1)
    mask = mask + mask.t() + eye
    dropped = adj * mask
    row_sum = dropped.sum(dim=1, keepdim=True).clamp(min=1e-6)
    orig_sum = adj.sum(dim=1, keepdim=True).clamp(min=1e-6)
    return dropped * (orig_sum / row_sum)


def train_gcn_fold(
    x: torch.Tensor,
    adj: torch.Tensor,
    y: torch.Tensor,
    tr_mask: torch.Tensor,
    va_mask: torch.Tensor | None,
    *,
    dropout: float,
    wd: float,
    drop_edge: float,
    label_smoothing: float,
    epochs: int,
    lr: float,
    seed: int,
    swa_last: int = 30,
) -> Tuple[dict, float]:
    torch.manual_seed(seed)
    device = x.device
    num_classes = int(y[tr_mask].max().item() + 1)
    model = student.GCN(x.size(1), 16, num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    swa_state = None
    swa_count = 0
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        cur_adj = drop_edge_adj(adj, drop_edge)
        h = F.relu(model.gc1(x, cur_adj))
        h = F.dropout(h, p=dropout, training=True)
        out = model.gc2(h, cur_adj)
        loss = F.cross_entropy(out[tr_mask], y[tr_mask], label_smoothing=label_smoothing)
        loss.backward()
        opt.step()
        sched.step()
        if ep > epochs - swa_last:
            if swa_state is None:
                swa_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    swa_state[k].add_(v.detach())
            swa_count += 1

    if swa_state is not None and swa_count > 0:
        for k in swa_state:
            swa_state[k].div_(swa_count)
        model.load_state_dict(swa_state)

    val_acc = 0.0
    if va_mask is not None:
        model.eval()
        with torch.no_grad():
            pred = model(x, adj).argmax(1)
            val_acc = float((pred[va_mask] == y[va_mask]).float().mean().item()) * 100.0
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, val_acc


def main() -> int:
    ap = argparse.ArgumentParser(description="Optimize B11 Cora GCN via 5-fold CV")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    d = np.load(WORK / "data" / "Cora" / "cora.npz")
    x = torch.from_numpy(d["x"]).float().to(device)
    adj = torch.from_numpy(d["adj"]).float().to(device)
    y = torch.from_numpy(d["y"]).long().to(device)
    label_mask = torch.from_numpy(d["label_mask"]).bool().to(device)

    labeled_idx = torch.nonzero(label_mask, as_tuple=False).squeeze(1)
    rng = np.random.default_rng(args.seed)
    perm = labeled_idx[rng.permutation(labeled_idx.numel())]
    folds = np.array_split(perm.cpu().numpy(), args.folds)
    print(f"[B11] nodes={x.size(0)} labeled={labeled_idx.numel()} device={device}", flush=True)

    grid = [
        {"dropout": 0.5, "wd": 5e-4, "drop_edge": 0.0, "label_smoothing": 0.0, "epochs": 250, "lr": 0.01},
        {"dropout": 0.5, "wd": 1e-3, "drop_edge": 0.0, "label_smoothing": 0.0, "epochs": 300, "lr": 0.01},
        {"dropout": 0.6, "wd": 1e-3, "drop_edge": 0.1, "label_smoothing": 0.0, "epochs": 300, "lr": 0.01},
        {"dropout": 0.6, "wd": 1.5e-3, "drop_edge": 0.1, "label_smoothing": 0.05, "epochs": 350, "lr": 0.01},
        {"dropout": 0.5, "wd": 2e-3, "drop_edge": 0.15, "label_smoothing": 0.05, "epochs": 350, "lr": 0.012},
        {"dropout": 0.5, "wd": 5e-4, "drop_edge": 0.2, "label_smoothing": 0.0, "epochs": 350, "lr": 0.01},
        {"dropout": 0.6, "wd": 5e-4, "drop_edge": 0.0, "label_smoothing": 0.05, "epochs": 300, "lr": 0.01},
        {"dropout": 0.55, "wd": 1e-3, "drop_edge": 0.05, "label_smoothing": 0.05, "epochs": 300, "lr": 0.01},
    ]

    best_cfg, best_cv = None, -1.0
    cv_results = []
    for cfg in grid:
        fold_accs = []
        for fi in range(args.folds):
            va_ids = torch.tensor(folds[fi], dtype=torch.long, device=device)
            va_m = torch.zeros_like(label_mask)
            va_m[va_ids] = True
            tr_m = label_mask & (~va_m)
            _, acc = train_gcn_fold(x, adj, y, tr_m, va_m, seed=args.seed + fi, **cfg)
            fold_accs.append(acc)
        mean_acc = float(np.mean(fold_accs))
        std_acc = float(np.std(fold_accs))
        cv_results.append({**cfg, "cv_mean": round(mean_acc, 3), "cv_std": round(std_acc, 3)})
        print(f"[B11] {cfg} -> cv={mean_acc:.3f}% ± {std_acc:.3f}%", flush=True)
        if mean_acc > best_cv:
            best_cv = mean_acc
            best_cfg = cfg

    # Final training: average 3 seeded SWA fits on 100% of label_mask (linear-layer weight soup?
    # Note: hidden neuron permutations across different seeds break naive averaging, so use a
    # single best-CV seeded SWA model!).
    final_state, _ = train_gcn_fold(
        x, adj, y, label_mask, None, seed=args.seed, **best_cfg
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.save(final_state, RESULTS / "gcn_model.pth")
    summary = {
        "best_cfg": best_cfg,
        "best_cv_mean": round(best_cv, 3),
        "cv_results": cv_results,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (RESULTS / "opt_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[B11] DONE: best_cv={best_cv:.3f}% cfg={best_cfg} ({summary['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
