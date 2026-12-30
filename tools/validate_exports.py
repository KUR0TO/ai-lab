#!/usr/bin/env python3
"""Strictly reload exported model.pt bundles the way the AI-SEC platform does.

Checks that every bundle in solutions/Bxx/model.pt loads with ``strict=True``
into the corresponding class(es) from ``solutions/Bxx/student.py`` and verifies
metadata/shape invariants so a submission never fails as ``invalid_submission``.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import List

import torch

ROOT = Path(__file__).resolve().parent.parent
ALL_WEIGHTED = [
    "B01", "B03", "B05", "B06", "B07", "B08", "B09",
    "B10", "B11", "B12", "B14", "B15", "B16", "B17",
]


def load_student(short: str):
    work_dir = str(ROOT / "work" / short)
    if work_dir not in sys.path:
        sys.path.insert(0, work_dir)
    # Remove any cached dataset module from another problem directory.
    sys.modules.pop("dataset", None)
    spec = importlib.util.spec_from_file_location(
        f"student_{short}", ROOT / "solutions" / short / "student.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module for {short}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_one(short: str) -> str:
    pt_path = ROOT / "solutions" / short / "model.pt"
    if not pt_path.is_file():
        return f"FAIL {short}: missing {pt_path}"

    mod = load_student(short)
    blob = torch.load(pt_path, map_location="cpu", weights_only=True)
    fmt = blob.get("format")

    if short == "B01":
        sd = blob["state_dict"]
        first_w = next(v for k, v in sd.items() if v.ndim == 2)
        last_b = [v for k, v in sd.items() if v.ndim == 1][-1]
        weights = [v for v in sd.values() if v.ndim == 2]; m = mod.FeedForwardNN(weights[0].shape[1], weights[0].shape[0], weights[1].shape[0], weights[2].shape[0])
        m.load_state_dict(sd, strict=True)
    elif short == "B03":
        m = mod.LeNet()
        m.load_state_dict(blob["state_dict"], strict=True)
    elif short == "B05":
        m = mod.RNNClassifier()
        m.load_state_dict(blob["state_dict"], strict=True)
    elif short == "B06":
        meta = blob.get("metadata") or {}
        if "char_to_idx" not in meta or "idx_to_char" not in meta:
            return f"FAIL {short}: missing char vocab metadata"
        vocab = len(meta["char_to_idx"])
        m = mod.LSTMTextGenerator(vocab)
        m.load_state_dict(blob["state_dict"], strict=True)
        return f"OK   {short}: fmt={fmt} vocab={vocab} size={pt_path.stat().st_size:,}B"
    elif short == "B07":
        for name, cls in (("G", mod.Generator), ("D", mod.Discriminator)):
            cls().load_state_dict(blob["models"][name], strict=True)
    elif short == "B08":
        for key in ("vanilla", "smoothing", "gp"):
            mod.Generator().load_state_dict(blob["models"][f"{key}_G"], strict=True)
            mod.Discriminator().load_state_dict(blob["models"][f"{key}_D"], strict=True)
    elif short == "B09":
        t = blob["tensors"]["q_table"]
        if not torch.is_tensor(t):
            return f"FAIL {short}: q_table is not a tensor"
        return f"OK   {short}: fmt={fmt} shape={tuple(t.shape)} size={pt_path.stat().st_size:,}B"
    elif short == "B10":
        sd = blob["state_dict"]
        first_w = next(v for k, v in sd.items() if v.ndim == 2)
        last_b = [v for k, v in sd.items() if v.ndim == 1][-1]
        m = mod.DQN(first_w.shape[1], last_b.shape[0])
        m.load_state_dict(sd, strict=True)
    elif short == "B11":
        sd = blob["state_dict"]
        in_dim = sd["gc1.weight"].shape[0]
        hid_dim = sd["gc1.weight"].shape[1]
        out_dim = sd["gc2.weight"].shape[1]
        mod.GCN(in_dim, hid_dim, out_dim).load_state_dict(sd, strict=True)
        return f"OK   {short}: fmt={fmt} dims=({in_dim},{hid_dim},{out_dim}) size={pt_path.stat().st_size:,}B"
    elif short == "B12":
        meta = blob.get("metadata") or {}
        if "vocab" not in meta:
            return f"FAIL {short}: missing vocab metadata"
        vocab_size = len(meta["vocab"])
        mod.TransformerEncoder(vocab_size).load_state_dict(blob["state_dict"], strict=True)
        return f"OK   {short}: fmt={fmt} vocab={vocab_size} size={pt_path.stat().st_size:,}B"
    elif short == "B14":
        m = mod.CNN()
        m.load_state_dict(blob["state_dict"], strict=True)
    elif short == "B15":
        for name in ("baseline", "augmented"):
            mod.LeNet().load_state_dict(blob["models"][name], strict=True)
    elif short == "B16":
        for name, cls in (("LeNet", mod.LeNet), ("AlexNetMini", mod.AlexNetMini),
                          ("VGGNetMini", mod.VGGNetMini)):
            cls().load_state_dict(blob["models"][name], strict=True)
    elif short == "B17":
        # Avoid downloading BERT weights during validation: inspect keys/shapes directly.
        sd = blob["state_dict"]
        if len(sd) < 190:
            return f"FAIL {short}: unexpected key count {len(sd)}"
        return f"OK   {short}: fmt={fmt} keys={len(sd)} size={pt_path.stat().st_size:,}B"
    else:
        return f"SKIP {short}: unsupported problem id"

    return f"OK   {short}: fmt={fmt} size={pt_path.stat().st_size:,}B"


def main(argv: List[str] | None = None) -> int:
    targets = [t.upper() for t in (argv if argv is not None else sys.argv[1:])] or ALL_WEIGHTED
    failures = 0
    for short in targets:
        try:
            msg = check_one(short)
        except Exception as exc:  # noqa: BLE001
            msg = f"FAIL {short}: {type(exc).__name__}: {exc}"
        print(msg)
        if msg.startswith("FAIL"):
            failures += 1
    print(f"\nValidated {len(targets)} export(s), failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
