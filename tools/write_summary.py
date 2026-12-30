#!/usr/bin/env python3
"""Write results/SUMMARY.md using the platform's authoritative best score (myScore).

tools/summarize_results.py reads results/<Bxx>/latest.json, which only holds the
*most recent* submission - after several improved retries that can be lower than the
best one (the platform keeps the maximum).  This script therefore reads myScore from
the question hall and pairs it with the metrics of the submission that produced it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import submit  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def best_result(short: str, my_score):
    """Pick the local result file whose score matches the platform's myScore."""
    directory = ROOT / "results" / short
    best, best_diff = {}, None
    for path in sorted(directory.glob("*.result.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        score = data.get("score")
        if not isinstance(score, (int, float)) or my_score is None:
            continue
        diff = abs(score - my_score)
        if best_diff is None or diff < best_diff:
            best, best_diff = data, diff
    return best


def main() -> int:
    token = submit.read_token()
    hall = submit.request_json("/api/questions?category=basic&view=hall", token)
    titles = {q["id"].rsplit("-", 1)[-1]: q.get("title", "") for q in hall}

    lines = [
        "# 平台成绩汇总（`myScore` 最高分）",
        "",
        "由 `tools/write_summary.py` 从平台 `/api/questions?category=basic&view=hall` 读取，",
        "并配对 `results/<Bxx>/` 中产生该分数的提交记录。",
        "",
        "| 题号 | 题目 | 最高分 | 主要指标 |",
        "|---|---|---:|---|",
    ]
    total = 0.0
    rows = sorted(hall, key=lambda q: q["id"])
    for q in rows:
        short = q["id"].rsplit("-", 1)[-1]
        score = q.get("myScore")
        result = best_result(short, score)
        metrics = (result.get("result") or {}).get("metrics") or {}
        shown = {k: v for k, v in metrics.items()
                 if isinstance(v, (int, float)) and len(str(v)) < 22}
        text = ", ".join(f"{k}={v}" for k, v in shown.items())
        score_text = f"{score:.2f}" if isinstance(score, (int, float)) else "—"
        if isinstance(score, (int, float)):
            total += score
        lines.append(f"| {short} | {titles.get(short, '')} | {score_text} | {text} |")
    lines += ["", f"**合计：{len(rows)} 题，总分 {total:.2f} / {100 * len(rows)}**", ""]
    out = ROOT / "results" / "SUMMARY.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
