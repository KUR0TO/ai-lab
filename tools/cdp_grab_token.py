#!/usr/bin/env python3
"""Read the platform bearer token out of a running Chrome via the DevTools protocol.

Assumes Chrome was started with --remote-debugging-port=9222 and that the user has
logged in to https://www.rgznaq.com in that window.  The token is never printed:
only its length and a short fingerprint are shown.  It is validated against the
platform API and then written to .secrets/aisec_token.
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

import websocket

ROOT = Path(__file__).resolve().parent.parent
SECRET = ROOT / ".secrets" / "aisec_token"
BASE_URL = "https://www.rgznaq.com"
CDP = "http://127.0.0.1:9222"
BLOB = re.compile(r"^[A-Za-z0-9_\-\.=+/]{40,4000}$")
KEYISH = re.compile(r"(token|auth|jwt|bearer|session|credential|user)", re.I)

JS_DUMP = r"""
(() => {
  const out = {local: {}, session: {}, cookie: document.cookie, url: location.href};
  for (let i = 0; i < localStorage.length; i++) {
    const k = localStorage.key(i);
    out.local[k] = String(localStorage.getItem(k));
  }
  for (let i = 0; i < sessionStorage.length; i++) {
    const k = sessionStorage.key(i);
    out.session[k] = String(sessionStorage.getItem(k));
  }
  return JSON.stringify(out);
})()
"""


def first_page():
    try:
        with urllib.request.urlopen(CDP + "/json", timeout=10) as resp:
            targets = json.load(resp)
    except Exception as exc:  # noqa: BLE001
        print(f"[grab] cannot list CDP targets: {exc}", flush=True)
        return None
    pages = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
    for t in pages:
        if "rgznaq.com" in t.get("url", ""):
            return t
    return pages[0] if pages else None


def cdp_call(ws, method, params=None, msg_id=1):
    ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
    while True:
        msg = json.loads(ws.recv())
        if msg.get("id") == msg_id:
            return msg


def looks_like_token(value: str) -> bool:
    if not value:
        return False
    v = value.strip()
    if v.lower().startswith("bearer "):
        v = v[7:].strip()
    if len(v) < 40:
        return False
    if not BLOB.match(v):
        return False
    return v.startswith("eyJ") or len(v) >= 60


def verify(token: str) -> bool:
    req = urllib.request.Request(
        BASE_URL + "/api/questions?category=basic&view=hall",
        headers={"Authorization": "Bearer " + token, "Accept": "application/json",
                 "User-Agent": "aisec-local-solver/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8")).get("code") == 0
    except Exception:  # noqa: BLE001
        return False


def harvest(target):
    """Return {label: token} candidates from storage + cookies of the page."""
    ws = websocket.create_connection(target["webSocketDebuggerUrl"], timeout=20,
                                     suppress_origin=True)
    found: dict[str, str] = {}
    try:
        res = cdp_call(ws, "Runtime.evaluate",
                       {"expression": JS_DUMP, "returnByValue": True, "awaitPromise": True})
        raw = ((res.get("result") or {}).get("result") or {}).get("value")
        if raw:
            data = json.loads(raw)
            for bucket in ("local", "session"):
                for k, v in (data.get(bucket) or {}).items():
                    if isinstance(v, str) and looks_like_token(v):
                        tag = "key" if KEYISH.search(k or "") else "raw"
                        found[f"{bucket}[{k}]({tag})"] = v.strip().removeprefix("Bearer ").strip()
            for pair in (data.get("cookie") or "").split(";"):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    if looks_like_token(v):
                        found[f"documentCookie[{k.strip()}]"] = v.strip()
        res = cdp_call(ws, "Network.getAllCookies", {}, msg_id=2)
        for c in ((res.get("result") or {}).get("cookies") or []):
            v = c.get("value") or ""
            if looks_like_token(v):
                found[f"cookie[{c.get('name')}]"] = v.strip()
    finally:
        try:
            ws.close()
        except Exception:  # noqa: BLE001
            pass
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--interval", type=float, default=3.0)
    args = ap.parse_args()

    deadline = time.time() + args.timeout
    last_note = 0.0
    while time.time() < deadline:
        target = first_page()
        if target is None:
            time.sleep(args.interval)
            continue
        try:
            cands = harvest(target)
        except Exception as exc:  # noqa: BLE001
            print(f"[grab] harvest error: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(args.interval)
            continue
        for label, value in cands.items():
            if verify(value):
                SECRET.parent.mkdir(parents=True, exist_ok=True)
                SECRET.write_text(value, encoding="utf-8")
                fp = hashlib.sha256(value.encode()).hexdigest()[:8]
                print(f"[grab] VALID token from {label}")
                print(f"[grab] length={len(value)} sha8={fp} -> {SECRET}")
                return 0
        if time.time() - last_note > 20:
            last_note = time.time()
            state = ("not logged in yet"
                     if not cands else f"{len(cands)} candidate(s) rejected by API: {list(cands)[:3]}")
            print(f"[grab] waiting... url={target.get('url','')[:60]} | {state}", flush=True)
        time.sleep(args.interval)

    print("[grab] timed out without a valid token", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
