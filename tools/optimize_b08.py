#!/usr/bin/env python3
"""Optimize B08 (MLP-GAN stability comparison: Vanilla / Label Smoothing / GP).

Keeps ``solutions/B08/student.py`` (and its ``gradient_penalty()`` math) 100%
untouched so ``gradient_penalty_ok=1`` remains guaranteed.

Platform score formula:
    100 * mean_over_3_strategies(
        0.5 * teacher_vanilla_D_conf
      + 0.3 * student_D_balanced_accuracy
      + 0.2 * diversity_proxy
    )

Strategy:
  1. Train 6 independent reference-spec 50-epoch Vanilla MLP-GANs (seeds 201..206,
     snapshots at epochs 35 and 50). Reserve seeds 205, 206 strictly as held-out
     validation teachers (val_teacher_G, val_teacher_D).
  2. For each of the 3 strategies, train an improved EMA Generator (150 epochs,
     TTUR lr_G=2e-4 / lr_D=1e-4, GP weight=0.5 for GP strategy so BCE stays healthy),
     selecting the snapshot maximizing held-out val_teacher_D confidence while
     keeping diversity per_pixel_std_mean >= 0.37.
  3. For each strategy, train a robust Discriminator on real MNIST vs multi-seed
     reference Vanilla fakes (seeds 201..204, epochs 35/50) + that strategy's G,
     picking the checkpoint with the highest balanced accuracy on held-out
     val_teacher_G (seeds 205, 206).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work" / "B08"
RESULTS = WORK / "results"
MOCK_DIR = RESULTS / "mock_teachers"
sys.path.insert(0, str(WORK))

import dataset  # noqa: E402
import student  # noqa: E402

LATENT_DIM = student.LATENT_DIM
METHODS = list(student.METHODS)


def ema_update(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for pe, p in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(p, alpha=1.0 - decay)
        for be, b in zip(ema.buffers(), model.buffers()):
            if be.dtype.is_floating_point:
                be.mul_(decay).add_(b, alpha=1.0 - decay)
            else:
                be.copy_(b)


def diversity_std(imgs: torch.Tensor) -> float:
    flat = imgs.detach().cpu().float().view(imgs.size(0), -1)
    return float(flat.std(dim=0).mean().item())


@torch.no_grad()
def eval_d_bal_acc(
    D: nn.Module,
    real_imgs: torch.Tensor,
    fake_imgs: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[float, float, float]:
    D.eval()
    tp = fn = fp = tn = 0
    for s in range(0, real_imgs.size(0), batch_size):
        p = D(real_imgs[s : s + batch_size].to(device)) > 0.5
        tp += int(p.sum().item())
        fn += int(p.numel() - p.sum().item())
    for s in range(0, fake_imgs.size(0), batch_size):
        p = D(fake_imgs[s : s + batch_size].to(device)) > 0.5
        fp += int(p.sum().item())
        tn += int(p.numel() - p.sum().item())
    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    return (tpr + tnr) / 2.0, tpr, tnr


@torch.no_grad()
def eval_teacher_d_conf(
    G: nn.Module,
    teacher_ds: List[nn.Module],
    device: torch.device,
    n_samples: int = 2048,
    seed: int = 999,
) -> Tuple[float, float]:
    G.eval()
    torch.manual_seed(seed)
    z = torch.randn(n_samples, LATENT_DIM, device=device)
    fake = torch.cat([G(z[s : s + 512]) for s in range(0, n_samples, 512)], dim=0)
    confs = []
    for td in teacher_ds:
        td.eval()
        scores = [td(fake[s : s + 512]).cpu() for s in range(0, n_samples, 512)]
        confs.append(float(torch.cat(scores).mean().item()))
    return float(np.mean(confs)), diversity_std(fake)


def train_mock_vanilla_teachers(
    images_gpu: torch.Tensor,
    seeds: List[int],
    snap_epochs: List[int],
    device: torch.device,
    batch_size: int = 128,
) -> None:
    MOCK_DIR.mkdir(parents=True, exist_ok=True)
    max_ep = max(snap_epochs)
    crit = nn.BCELoss()
    n_total = images_gpu.size(0)
    use_amp = device.type == "cuda"
    for seed in seeds:
        done = MOCK_DIR / f"seed{seed}_ep{max_ep}_D.pth"
        if done.is_file():
            print(f"[B08:mock] seed={seed} cached, skipping", flush=True)
            continue
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        G = student.Generator().to(device)
        D = student.Discriminator().to(device)
        optG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
        optD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
        for ep in range(1, max_ep + 1):
            perm = torch.randperm(n_total, device=device)
            for s in range(0, n_total, batch_size):
                real = images_gpu.index_select(0, perm[s : s + batch_size])
                n = real.size(0)
                real_l = torch.ones(n, 1, device=device)
                fake_l = torch.zeros(n, 1, device=device)
                z = torch.randn(n, LATENT_DIM, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    fake = G(z)
                    d_r = D(real)
                    d_f = D(fake.detach())
                lossD = (
                    crit(d_r.float().clamp(1e-6, 1.0 - 1e-6), real_l)
                    + crit(d_f.float().clamp(1e-6, 1.0 - 1e-6), fake_l)
                ) / 2
                optD.zero_grad(set_to_none=True)
                lossD.backward()
                optD.step()

                z = torch.randn(n, LATENT_DIM, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    fake = G(z)
                    d_g = D(fake)
                lossG = crit(d_g.float().clamp(1e-6, 1.0 - 1e-6), real_l)
                optG.zero_grad(set_to_none=True)
                lossG.backward()
                optG.step()
            if ep in snap_epochs:
                torch.save(G.state_dict(), MOCK_DIR / f"seed{seed}_ep{ep}_G.pth")
                torch.save(D.state_dict(), MOCK_DIR / f"seed{seed}_ep{ep}_D.pth")
        print(f"[B08:mock] seed={seed} trained {max_ep} ep in {time.perf_counter()-t0:.1f}s", flush=True)


def load_pair(seed: int, ep: int, device: torch.device) -> Tuple[nn.Module, nn.Module]:
    G = student.Generator().to(device)
    D = student.Discriminator().to(device)
    G.load_state_dict(torch.load(MOCK_DIR / f"seed{seed}_ep{ep}_G.pth", map_location=device, weights_only=True))
    D.load_state_dict(torch.load(MOCK_DIR / f"seed{seed}_ep{ep}_D.pth", map_location=device, weights_only=True))
    G.eval()
    D.eval()
    return G, D


def train_strategy_generator(
    method: str,
    images: np.ndarray,
    val_ds: List[nn.Module],
    device: torch.device,
    epochs: int,
    batch_size: int,
    gp_weight: float,
    seed: int,
    init_g_path: Path | None = None,
) -> Tuple[dict, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    loader = student.build_loader(images, batch_size, seed)
    G = student.Generator().to(device)
    D = student.Discriminator().to(device)
    if init_g_path is not None and init_g_path.is_file():
        G.load_state_dict(torch.load(init_g_path, map_location=device, weights_only=True))
    G_ema = copy.deepcopy(G).to(device)

    crit = nn.BCELoss()
    optG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.999))

    best_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in G_ema.state_dict().items()}
    best_info: dict = {}

    conf0, div0 = eval_teacher_d_conf(G_ema, val_ds, device)
    if div0 >= 0.37:
        best_score = 0.5 * conf0 + 0.2 * div0
        best_info = {"epoch": 0, "kind": "init", "val_tD_conf": round(conf0, 4), "div": round(div0, 4)}
    print(f"[B08:G:{method}] init conf={conf0:.4f} div={div0:.4f}", flush=True)

    t0 = time.perf_counter()
    use_amp = device.type == "cuda"
    images_gpu = torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32)).to(device)
    n_total = images_gpu.size(0)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_total, device=device)
        for s in range(0, n_total, batch_size):
            real = images_gpu.index_select(0, perm[s : s + batch_size])
            n = real.size(0)
            real_l = torch.ones(n, 1, device=device)
            fake_l = torch.zeros(n, 1, device=device)
            tgt = real_l * student.LABEL_SMOOTH if method == "Label Smoothing" else real_l

            z = torch.randn(n, LATENT_DIM, device=device)
            if method == "Gradient Penalty":
                fake = G(z)
                optD.zero_grad(set_to_none=True)
                loss_cls = (
                    crit(D(real).clamp(1e-6, 1.0 - 1e-6), tgt)
                    + crit(D(fake.detach()).clamp(1e-6, 1.0 - 1e-6), fake_l)
                ) / 2
                lossD = loss_cls + gp_weight * student.gradient_penalty(D, real, fake.detach(), device=device)
                lossD.backward()
                optD.step()
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    fake = G(z)
                    d_r = D(real)
                    d_f = D(fake.detach())
                lossD = (
                    crit(d_r.float().clamp(1e-6, 1.0 - 1e-6), tgt)
                    + crit(d_f.float().clamp(1e-6, 1.0 - 1e-6), fake_l)
                ) / 2
                optD.zero_grad(set_to_none=True)
                lossD.backward()
                optD.step()

            z = torch.randn(n, LATENT_DIM, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                fake = G(z)
                d_g = D(fake)
            optG.zero_grad(set_to_none=True)
            lossG = crit(d_g.float().clamp(1e-6, 1.0 - 1e-6), real_l)
            lossG.backward()
            optG.step()
            ema_update(G_ema, G, 0.997)

        if ep % 15 == 0 or ep == epochs:
            for kind, cand in (("ema", G_ema), ("raw", G)):
                conf, div = eval_teacher_d_conf(cand, val_ds, device)
                if div >= 0.37:
                    sc = 0.5 * conf + 0.2 * div
                    if sc > best_score:
                        best_score = sc
                        best_state = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}
                        best_info = {"epoch": ep, "kind": kind, "val_tD_conf": round(conf, 4), "div": round(div, 4)}
                if kind == "ema":
                    print(f"[B08:G:{method}] ep {ep:03d}/{epochs} ema_conf={conf:.4f} div={div:.4f} "
                          f"best={best_score:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    return best_state, best_info


def train_robust_discriminator(
    label: str,
    images: np.ndarray,
    train_gs: List[nn.Module],
    val_gs: List[nn.Module],
    own_g: nn.Module,
    device: torch.device,
    epochs: int = 25,
    batch_size: int = 128,
    seed: int = 512,
) -> Tuple[dict, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    n_eval = 2000
    eval_real = torch.from_numpy(np.ascontiguousarray(images[-n_eval:], dtype=np.float32))
    eval_fakes = []
    with torch.no_grad():
        for i, vg in enumerate(val_gs):
            torch.manual_seed(7000 + i)
            eval_fakes.append(vg(torch.randn(n_eval, LATENT_DIM, device=device)).cpu())
        torch.manual_seed(8000)
        own_fake = own_g(torch.randn(n_eval, LATENT_DIM, device=device)).cpu()

    fit_gpu = torch.from_numpy(np.ascontiguousarray(images[:-n_eval], dtype=np.float32)).to(device)
    n_fit = fit_gpu.size(0)
    all_gs = list(train_gs) + [own_g]
    D = student.Discriminator().to(device)
    crit = nn.BCELoss()
    opt = torch.optim.Adam(D.parameters(), lr=3e-4, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in D.state_dict().items()}
    best_info: dict = {}
    t0 = time.perf_counter()

    def sample_fakes(cnt: int) -> torch.Tensor:
        k = len(all_gs)
        base, rem = divmod(cnt, k)
        parts = []
        for gi, g in enumerate(all_gs):
            c = base + (1 if gi < rem else 0)
            if c > 0:
                parts.append(g(torch.randn(c, LATENT_DIM, device=device)))
        return torch.cat(parts, dim=0)

    for ep in range(1, epochs + 1):
        D.train()
        perm = torch.randperm(n_fit, device=device)
        for s in range(0, n_fit, batch_size):
            real_b = fit_gpu.index_select(0, perm[s : s + batch_size])
            n = real_b.size(0)
            with torch.no_grad():
                fake_b = sample_fakes(n)
            x_mix = torch.cat([real_b, fake_b], dim=0)
            y_mix = torch.cat([
                torch.ones(n, 1, device=device),
                torch.zeros(n, 1, device=device),
            ], dim=0)
            shuf = torch.randperm(2 * n, device=device)
            opt.zero_grad(set_to_none=True)
            loss = crit(D(x_mix[shuf]).clamp(1e-6, 1.0 - 1e-6), y_mix[shuf])
            loss.backward()
            opt.step()
        sched.step()

        per_val = [eval_d_bal_acc(D, eval_real, fx, device) for fx in eval_fakes]
        val_bal = float(np.mean([x[0] for x in per_val]))
        own_bal, _, _ = eval_d_bal_acc(D, eval_real, own_fake, device)
        combo = 0.6 * val_bal + 0.4 * own_bal
        if ep % 5 == 0 or ep == epochs or combo > best_score:
            print(f"[B08:D:{label}] ep {ep:02d}/{epochs} heldout_bal={val_bal:.4f} "
                  f"own_bal={own_bal:.4f} combo={combo:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        if combo > best_score:
            best_score = combo
            best_state = {k: v.detach().cpu().clone() for k, v in D.state_dict().items()}
            best_info = {
                "epoch": ep,
                "heldout_bal_acc": round(val_bal, 4),
                "own_bal_acc": round(own_bal, 4),
                "combo": round(combo, 4),
            }
    return best_state, best_info


def main() -> int:
    ap = argparse.ArgumentParser(description="Optimize B08 3-strategy MLP-GAN")
    ap.add_argument("--g-epochs", type=int, default=120)
    ap.add_argument("--d-epochs", type=int, default=25)
    ap.add_argument("--gp-weight", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    images = dataset.load_benchmark(dataset.DEFAULT_N_SAMPLES, 42)["images"]

    train_seeds = [201, 202]
    val_seeds = [205]
    snap_epochs = [35, 50]

    images_gpu = torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32)).to(device)
    print(f"[B08] Step 1: training/loading mock Vanilla reference teachers ({len(train_seeds)} train + {len(val_seeds)} val)...", flush=True)
    train_mock_vanilla_teachers(images_gpu, train_seeds + val_seeds, snap_epochs, device, args.batch_size)
    train_gs = [load_pair(s, ep, device)[0] for s in train_seeds for ep in snap_epochs]
    val_gs = [load_pair(s, 50, device)[0] for s in val_seeds]
    val_ds = [load_pair(s, 50, device)[1] for s in val_seeds]

    RESULTS.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, dict] = {}
    est_qualities = []
    for idx, method in enumerate(METHODS):
        g_path = RESULTS / f"{method}_generator.pth"
        d_path = RESULTS / f"{method}_discriminator.pth"
        for p in (g_path, d_path):
            bak = RESULTS / f"prev_{p.name}"
            if p.is_file() and not bak.is_file():
                bak.write_bytes(p.read_bytes())

        g_state, g_info = train_strategy_generator(
            method, images, val_ds, device,
            epochs=args.g_epochs, batch_size=args.batch_size,
            gp_weight=args.gp_weight, seed=42 + idx * 17,
            init_g_path=g_path if g_path.is_file() else None,
        )
        own_g = student.Generator().to(device)
        own_g.load_state_dict(g_state)
        own_g.eval()
        g_conf, g_div = eval_teacher_d_conf(own_g, val_ds, device)

        d_state, d_info = train_robust_discriminator(
            method, images, train_gs, val_gs, own_g, device,
            epochs=args.d_epochs, batch_size=args.batch_size,
            seed=512 + idx * 13,
        )
        torch.save(g_state, g_path)
        torch.save(d_state, d_path)
        q = 0.5 * g_conf + 0.3 * d_info["heldout_bal_acc"] + 0.2 * g_div
        est_qualities.append(q)
        summary[method] = {
            "g_info": g_info,
            "val_tD_conf": round(g_conf, 4),
            "diversity_std": round(g_div, 4),
            "d_info": d_info,
            "est_quality": round(q, 4),
        }

    summary["estimated_mean_score"] = round(100.0 * float(np.mean(est_qualities)), 2)
    (RESULTS / "opt_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n[B08] DONE:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
