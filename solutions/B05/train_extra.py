"""Experiment: train B05 RNN on extra same-distribution synthetic sequences."""
from __future__ import annotations

import sys
import time

import numpy as np
import torch
import torch.nn as nn

import dataset
import student


def main() -> int:
    seed = 2026
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device", device)
    x, y = dataset.make_synthetic(70000, seed=seed)
    n_train = 60000
    xtr = torch.from_numpy(x[:n_train]).float().unsqueeze(-1)
    ytr = torch.from_numpy(y[:n_train].astype(np.int64))
    xva = torch.from_numpy(x[n_train:]).float().unsqueeze(-1)
    yva = torch.from_numpy(y[n_train:].astype(np.int64))
    g = torch.Generator().manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(xtr, ytr), batch_size=256, shuffle=True, generator=g
    )
    model = student.RNNClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best = 0.0
    start = time.time()
    for epoch in range(1, 21):
        model.train()
        total = 0
        correct = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += yb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
        model.eval()
        with torch.no_grad():
            va_correct = 0
            va_total = 0
            for xb, yb in torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(xva, yva), batch_size=512
            ):
                xb, yb = xb.to(device), yb.to(device)
                va_correct += (model(xb).argmax(1) == yb).sum().item()
                va_total += yb.size(0)
        acc = 100.0 * va_correct / va_total
        print(
            f"epoch {epoch:02d} train={100.0*correct/total:.2f}% val={acc:.2f}% "
            f"elapsed={time.time()-start:.1f}s",
            flush=True,
        )
        if acc > best:
            best = acc
            torch.save(model.state_dict(), "results/rnn_model_extra.pth")
    print("best val", best)
    return 0


if __name__ == "__main__":
    sys.exit(main())
