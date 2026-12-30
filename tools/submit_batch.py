#!/usr/bin/env python3
"""Batch-submit optimized solutions to www.rgznaq.com and refresh SUMMARY.md.

Usage:
    python tools/submit_batch.py B07 B08 B05 B03 B15 B16 B11 B06
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IDS = ["B07", "B08", "B05", "B03", "B15", "B16", "B11", "B06"]


def main() -> int:
    ids = [x.upper() for x in sys.argv[1:]] or DEFAULT_IDS
    py = sys.executable

    rc = subprocess.call([py, str(ROOT / "tools" / "validate_exports.py"), *ids])
    if rc != 0:
        print("[batch] aborting: export validation failed")
        return rc

    failures = []
    for bid in ids:
        print(f"\n=== Submitting {bid} ===", flush=True)
        code = subprocess.call(
            [py, str(ROOT / "tools" / "submit.py"), "--id", bid, "--new-key"]
        )
        if code != 0:
            failures.append((bid, code))

    print("\n=== Refreshing results/SUMMARY.md ===", flush=True)
    subprocess.call([py, str(ROOT / "tools" / "write_summary.py")])

    if failures:
        print(f"\n[batch] finished with failures: {failures}")
        return 1
    print("\n[batch] all submissions completed successfully!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
