#!/usr/bin/env python3
"""Poll already-submitted submissions until they reach a terminal state.

Writes the same record files tools/submit.py writes
(results/<Bxx>/<id>.result.json + latest.json) so tools/summarize_results.py picks
the scores up.

Usage:
    python tools/poll_submissions.py --id B06=b8b367c4-... --id B07=<id>
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import submit  # noqa: E402

TERMINAL = submit.TERMINAL


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", action="append", required=True,
                    help="B06=<submission-id> (repeatable)")
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--cache-dir", default=str(submit.CACHE_DIR))
    args = ap.parse_args()

    token = submit.read_token()
    pending = {}
    for item in args.id:
        short, sid = item.split("=", 1)
        pending[sid] = short.strip()

    deadline = time.time() + args.timeout
    last_note = 0.0
    while pending and time.time() < deadline:
        for sid, short in list(pending.items()):
            try:
                detail = submit.request_json("/api/submissions/" + sid, token)
            except Exception as exc:  # noqa: BLE001
                print(f"[poll] {short} error: {exc}", flush=True)
                continue
            status = detail.get("status")
            if status in TERMINAL:
                clean = submit.public_detail(detail)
                result_dir = submit.RESULTS_DIR / short
                submit.write_json(Path(args.cache_dir) / f"{sid}.result.json", detail)
                submit.write_json(result_dir / f"{sid}.result.json", clean)
                submit.write_json(result_dir / "latest.json", clean)
                result = detail.get("result") or {}
                print(f"[poll] {short} FINAL status={status} score={detail.get('score')} "
                      f"metrics={result.get('metrics')}", flush=True)
                pending.pop(sid)
        if pending and time.time() - last_note > 120:
            last_note = time.time()
            print(f"[poll] still waiting on {sorted(pending.values())} "
                  f"({int(deadline - time.time())}s left)", flush=True)
        if pending:
            time.sleep(args.interval)

    if pending:
        print(f"[poll] timed out, still pending: {sorted(pending.values())}", flush=True)
        return 1
    print("[poll] all submissions settled", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
