#!/usr/bin/env python3
"""Dump the public question detail (description/definition, no account fields) for a problem."""
from __future__ import annotations

import json
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import submit  # noqa: E402


def main() -> int:
    argv = [a for a in sys.argv[1:] if a != "--quiet"]
    quiet = "--quiet" in sys.argv[1:]
    short = argv[0] if argv else "B07"
    full = short if short.startswith("V3-") else "V3-261012-" + short
    token = submit.read_token()
    detail = submit.request_json("/api/questions/" + urllib.parse.quote(full), token)
    detail.pop("code", None)
    detail.pop("userId", None)
    out = Path(__file__).resolve().parent.parent / "course" / short / "question_detail.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    if not quiet:
        print(json.dumps(detail, ensure_ascii=False, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
