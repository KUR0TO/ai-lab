#!/usr/bin/env python3
"""Print (and optionally write) a score summary for all submitted questions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_titles() -> dict[str, str]:
    manifest = ROOT / "course" / "manifest.json"
    if not manifest.exists():
        return {}
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return {item["id"].rsplit("-", 1)[-1]: item["title"] for item in data}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", default="", help="write the table to this path")
    args = parser.parse_args()
    titles = load_titles()
    rows = []
    for directory in sorted((ROOT / "results").glob("B*")):
        latest = directory / "latest.json"
        if not latest.exists():
            continue
        result = json.loads(latest.read_text(encoding="utf-8"))
        short = directory.name
        metrics = (result.get("result") or {}).get("metrics") or {}
        rows.append(
            (
                short,
                titles.get(short, ""),
                result.get("score"),
                result.get("status"),
                metrics,
            )
        )
    lines = [
        "| 题号 | 题目 | 状态 | 得分 | 主要指标 |",
        "|---|---|---|---:|---|",
    ]
    for short, title, score, status, metrics in rows:
        shown = {
            key: value
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and len(str(value)) < 24
        }
        metric_text = ", ".join(f"{key}={value}" for key, value in shown.items())
        score_text = f"{score:.2f}" if isinstance(score, (int, float)) else "—"
        lines.append(
            f"| {short} | {title} | {status or '—'} | {score_text} | {metric_text} |"
        )
    table = "\n".join(lines)
    print(table)
    if args.write:
        target = Path(args.write)
        target.write_text(table + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
