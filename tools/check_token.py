#!/usr/bin/env python3
"""Lightweight token check: list the basic-problem hall and report remaining problems."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import submit  # noqa: E402


def main() -> int:
    token = submit.read_token()
    questions = submit.request_json("/api/questions?category=basic&view=hall", token)
    rows = []
    for q in questions:
        rows.append((q.get("id", ""), q.get("title", ""), q.get("myScore")))
    for qid, title, score in sorted(rows):
        print(f"{qid:<22} score={str(score):<8} {title}")
    done = [r for r in rows if r[2] is not None]
    print(f"--- total={len(rows)} scored={len(done)} ---")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
