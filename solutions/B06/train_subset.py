"""Train B06 on a strided subset of the overlapping character windows.

The supplied TextDataset treats every character position as a training sample,
so one full epoch is ~243k windows.  This script uses every 5th window and
keeps the checkpoint with the best validation next-character accuracy.
"""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

import dataset
import student


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += float(criterion(out.reshape(-1, out.size(-1)), y.reshape(-1)))
            correct += int((out.argmax(-1) == y).sum())
            total += y.numel()
    return 100.0 * correct / total, loss_sum / total


def main() -> int:
    seed = 42
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")

    Path("results").mkdir(parents=True, exist_ok=True)
    bench = dataset.load_benchmark()
    vocab_size = bench["vocab_size"]
    train_ds = dataset.TextDataset(
        bench["train_text"],
        dataset.DEFAULT_SEQ_LENGTH,
        bench["char_to_idx"],
        bench["idx_to_char"],
    )
    val_ds = dataset.TextDataset(
        bench["val_text"],
        dataset.DEFAULT_SEQ_LENGTH,
        bench["char_to_idx"],
        bench["idx_to_char"],
    )
    train_subset = Subset(train_ds, range(0, len(train_ds), 5))
    print(
        f"train windows={len(train_subset)} (stride 5 of {len(train_ds)}), "
        f"val windows={len(val_ds)}, vocab={vocab_size}",
        flush=True,
    )
    train_loader = DataLoader(
        train_subset,
        batch_size=64,
        shuffle=True,
        collate_fn=student.collate_batch,
    )
    val_loader = DataLoader(
        val_ds, batch_size=128, shuffle=False, collate_fn=student.collate_batch
    )

    model = student.LSTMTextGenerator(vocab_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_acc = -1.0
    start = time.time()
    for epoch in range(1, 11):
        model.train()
        total_loss = 0.0
        total_tokens = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out.reshape(-1, out.size(-1)), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss) * y.numel()
            total_tokens += y.numel()
        val_acc, val_ce = evaluate(model, val_loader, device)
        train_ce = total_loss / total_tokens
        print(
            f"epoch {epoch:02d} train_ce={train_ce:.4f} val_ce={val_ce:.4f} "
            f"val_acc={val_acc:.2f}% elapsed={time.time()-start:.1f}s",
            flush=True,
        )
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model_state_dict": copy.deepcopy(model.state_dict()),
                    "char_to_idx": bench["char_to_idx"],
                    "idx_to_char": bench["idx_to_char"],
                },
                "results/lstm_model.pth",
            )
    print(f"best validation accuracy: {best_acc:.2f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
