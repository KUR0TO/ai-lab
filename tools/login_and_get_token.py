#!/usr/bin/env python3
"""Open a real browser window, let the user log in, then grab the bearer token.

The token is never printed: only its length and a fingerprint are shown.  It is
written to .secrets/aisec_token and validated against the platform API before the
browser is closed.

Usage:
    python tools/login_and_get_token.py            # uses installed Chrome
    python tools/login_and_get_token.py --edge     # uses installed Edge
    python tools/login_and_get_token.py --timeout 900
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SECRET = ROOT / ".secrets" / "aisec_token"
PROFILE_DIR = ROOT / ".cache" / "browser-profile"
BASE_URL = "https://www.rgznaq.com"

CANDIDATE_KEY = re.compile(r"(token|auth|jwt|bearer|session|credential)", re.I)
BLOB = re.compile(r"^[A-Za-z0-9_\-\.=+/]{40,}$")

JS_LOCAL = """() => {
  const out = {};
  for (let i = 0; i < localStorage.length; i++) {
    const k = localStorage.key(i);
    out[k] = localStorage.getItem(k);
  }
  return out;
}"""


def looks_like_token(value: str) -> bool:
    if not value or len(value) < 40 or len(value) > 4000:
        return False
    v = value.strip()
    if v.lower().startswith("bearer "):
        v = v[7:]
    if not BLOB.match(v):
        return False
    # our platform token is a base64-JSON payload (optionally with a signature part)
    if v.startswith("eyJ"):
        return True
    return len(v) >= 60


def verify(token: str) -> bool:
    req = urllib.request.Request(
        BASE_URL + "/api/questions?category=basic&view=hall",
        headers={"Authorization": "Bearer " + token, "Accept": "application/json",
                 "User-Agent": "aisec-local-solver/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload.get("code") == 0
    except Exception as exc:  # noqa: BLE001
        print(f"  verify failed: {type(exc).__name__}: {exc}", flush=True)
        return False


def collect_candidates(context, page):
    """Return {source: value} of plausible tokens from storage and cookies."""
    found: dict[str, str] = {}
    try:
        local = page.evaluate(JS_LOCAL)
    except Exception:  # noqa: BLE001
        local = {}
    for k, v in (local or {}).items():
        if not isinstance(v, str):
            continue
        if looks_like_token(v) and CANDIDATE_KEY.search(k or ""):
            found[f"localStorage[{k}]"] = v.strip().removeprefix("Bearer ").strip()
        elif looks_like_token(v):
            found[f"localStorage?[{k}]"] = v.strip().removeprefix("Bearer ").strip()
    try:
        sess = page.evaluate("() => JSON.stringify(sessionStorage)")
        for k, v in (json.loads(sess) or {}).items():
            if isinstance(v, str) and looks_like_token(v):
                found[f"sessionStorage[{k}]"] = v.strip().removeprefix("Bearer ").strip()
    except Exception:  # noqa: BLE001
        pass
    try:
        for c in context.cookies(BASE_URL):
            v = c.get("value") or ""
            if looks_like_token(v):
                found[f"cookie[{c.get('name')}]"] = v.strip().removeprefix("Bearer ").strip()
    except Exception:  # noqa: BLE001
        pass
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", action="store_true", help="use Microsoft Edge instead of Chrome")
    ap.add_argument("--timeout", type=int, default=900, help="seconds to wait for login")
    ap.add_argument("--url", default=BASE_URL)
    args = ap.parse_args()

    channel = "msedge" if args.edge else "chrome"
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        context = pw.chromium.launch_persistent_context(
            user_data_dir=str(PROFILE_DIR),
            channel=channel,
            headless=False,
            viewport={"width": 1280, "height": 900},
            args=["--no-first-run", "--no-default-browser-check"],
        )
        page = context.pages[0] if context.pages else context.new_page()
        page.goto(args.url, wait_until="domcontentloaded", timeout=60000)
        print(f"[login] a {channel} window is open at {args.url}", flush=True)
        print("[login] log in there; this script polls for the token every 3 s "
              f"(timeout {args.timeout}s). Do not close the window.", flush=True)

        deadline = time.time() + args.timeout
        last_report = 0.0
        while time.time() < deadline:
            time.sleep(3)
            cands = collect_candidates(context, page)
            for source, value in cands.items():
                if verify(value):
                    SECRET.parent.mkdir(parents=True, exist_ok=True)
                    SECRET.write_text(value, encoding="utf-8")
                    print(f"[login] token captured from {source}")
                    print(f"[login] length={len(value)} sha8={hashlib.sha256(value.encode()).hexdigest()[:8]}")
                    print(f"[login] written to {SECRET} (API check passed)")
                    context.close()
                    return 0
            if cands and time.time() - last_report > 30:
                last_report = time.time()
                print(f"[login] saw {len(cands)} candidate(s), not accepted by API yet: "
                      f"{list(cands)[:4]}", flush=True)
            elif time.time() - last_report > 60:
                last_report = time.time()
                print(f"[login] still waiting... {int(deadline - time.time())}s left", flush=True)

        print("[login] timed out without a valid token", flush=True)
        context.close()
        return 1


if __name__ == "__main__":
    sys.exit(main())
