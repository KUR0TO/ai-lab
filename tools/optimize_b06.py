#!/usr/bin/env python3
"""Optimize B06 (char-level LSTM text generator on Tiny Shakespeare).

Keeps the exact ``LSTMTextGenerator(vocab_size, 64, 128)`` architecture required
by the platform (111,873 params). First validates hyperparameters on the 90/10
block split of ``work/B06/data/tiny_shakespeare.txt`` (270k chars), then trains
the final model on 100% of the available training corpus with EMA weights.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work" / "B06"
RESULTS = WORK / "results"
sys.path.insert(0, str(WORK))

import dataset  # noqa: E402
import student  # noqa: E402


def build_windows(text: str, char_to_idx: dict, seq_len: int) -> torch.Tensor:
    ids = torch.tensor([char_to_idx[c] for c in text], dtype=torch.int32)
    return ids.unfold(0, seq_len + 1, 1).to(torch.int64)


def forward_drop(model: nn.Module, x: torch.Tensor, dropout_p: float) -> torch.Tensor:
    emb = model.embedding(x)
    out, _ = model.lstm(emb)
    if dropout_p > 0.0:
        out = F.dropout(out, p=dropout_p, training=True)
    return model.fc(out)


@torch.no_grad()
def evaluate(model: nn.Module, windows: torch.Tensor, device: torch.device,
             batch_size: int = 512) -> tuple[float, float]:
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    crit = nn.CrossEntropyLoss(reduction="sum")
    for s in range(0, windows.size(0), batch_size):
        chunk = windows[s : s + batch_size].to(device)
        x, y = chunk[:, :-1], chunk[:, 1:]
        out = model(x)
        loss_sum += float(crit(out.reshape(-1, out.size(-1)), y.reshape(-1)))
        correct += int((out.argmax(-1) == y).sum().item())
        total += y.numel()
    return 100.0 * correct / max(1, total), loss_sum / max(1, total)


def train_lstm(
    train_w: torch.Tensor,
    val_w: torch.Tensor | None,
    vocab_size: int,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    min_lr: float,
    warmup: int,
    dropout: float,
    weight_decay: float,
    ema_decay: float,
    seed: int,
    device: torch.device,
    tag: str,
    eval_every: int = 2000,
) -> tuple[dict, float, float, int]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = student.LSTMTextGenerator(vocab_size).to(device)
    ema = copy.deepcopy(model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.CrossEntropyLoss()

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr * (step + 1) / max(1, warmup)
        prog = (step - warmup) / max(1, steps - warmup)
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    n_train = train_w.size(0)
    best_acc, best_ce, best_step = -1.0, 99.0, steps
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        cur_lr = lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        model.train()
        idx = torch.from_numpy(rng.integers(0, n_train, size=batch_size))
        batch = train_w.index_select(0, idx)
        x = batch[:, :-1].to(device, non_blocking=True)
        y = batch[:, 1:].to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        out = forward_drop(model, x, dropout)
        loss = crit(out.reshape(-1, out.size(-1)), y.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)

        if val_w is not None and (step % eval_every == 0 or step == steps):
            acc, ce = evaluate(model, val_w, device)
            e_acc, e_ce = evaluate(ema, val_w, device)
            for ca, cce, cm in ((acc, ce, model), (e_acc, e_ce, ema)):
                if ca > best_acc:
                    best_acc, best_ce, best_step = ca, cce, step
                    best_state = {k: v.detach().cpu().clone() for k, v in cm.state_dict().items()}
            print(f"[{tag}] step {step:5d}/{steps} raw={acc:.2f}%({ce:.4f}) "
                  f"ema={e_acc:.2f}%({e_ce:.4f}) best={best_acc:.2f}% ({time.perf_counter()-t0:.0f}s)",
                  flush=True)

    if val_w is None:
        best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
        print(f"[{tag}] full-fit {steps} steps done in {time.perf_counter()-t0:.0f}s", flush=True)
    return best_state, best_acc, best_ce, best_step


def main() -> int:
    ap = argparse.ArgumentParser(description="Optimize B06 char-level LSTM")
    ap.add_argument("--cv-steps", type=int, default=16000)
    ap.add_argument("--full-steps", type=int, default=24000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    full_text = dataset.load_text(dataset.TXT_FILE)
    char_to_idx, idx_to_char, vocab_size = dataset.build_char_mapping(full_text)
    train_text, val_text = dataset.split_text_blocks(full_text, 0.9, seed=args.seed)
    tr_w = build_windows(train_text, char_to_idx, dataset.DEFAULT_SEQ_LENGTH)
    va_w = build_windows(val_text, char_to_idx, dataset.DEFAULT_SEQ_LENGTH)
    full_w = build_windows(full_text, char_to_idx, dataset.DEFAULT_SEQ_LENGTH)
    print(f"[B06] full_chars={len(full_text)} vocab={vocab_size} tr_w={tr_w.size(0)} "
          f"va_w={va_w.size(0)} full_w={full_w.size(0)}", flush=True)

    configs = [
        {"dropout": 0.10, "weight_decay": 0.0, "lr": 3e-3, "min_lr": 1e-4},
        {"dropout": 0.15, "weight_decay": 1e-4, "lr": 3e-3, "min_lr": 1e-4},
        {"dropout": 0.20, "weight_decay": 1e-4, "lr": 2.5e-3, "min_lr": 1e-4},
    ]
    best_cfg, best_acc, best_ce, best_step = None, -1.0, 99.0, args.full_steps
    cv_log = []
    for i, cfg in enumerate(configs):
        _, acc, ce, st = train_lstm(
            tr_w, va_w, vocab_size,
            steps=args.cv_steps, batch_size=args.batch_size,
            warmup=400, ema_decay=0.999, seed=args.seed + i,
            device=device, tag=f"B06:cv{i}", eval_every=2000, **cfg,
        )
        cv_log.append({**cfg, "val_acc": round(acc, 3), "val_ce": round(ce, 4), "best_step": st})
        if acc > best_acc:
            best_acc, best_ce, best_cfg, best_step = acc, ce, cfg, st

    # Retrain on 100% of tiny_shakespeare.txt (all 270k chars) using winning config.
    final_steps = max(args.full_steps, int(best_step * 1.1))
    final_state, _, _, _ = train_lstm(
        full_w, None, vocab_size,
        steps=final_steps, batch_size=args.batch_size,
        warmup=500, ema_decay=0.999, seed=args.seed,
        device=device, tag="B06:full", **best_cfg,
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": final_state,
        "char_to_idx": char_to_idx,
        "idx_to_char": idx_to_char,
    }, RESULTS / "lstm_model.pth")
    summary = {
        "vocab_size": vocab_size,
        "best_cfg": best_cfg,
        "best_cv_acc": round(best_acc, 3),
        "best_cv_ce": round(best_ce, 4),
        "final_steps": final_steps,
        "cv_log": cv_log,
    }
    (RESULTS / "opt_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[B06] DONE: {json.dumps(summary, ensure_ascii=False, indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
