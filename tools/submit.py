#!/usr/bin/env python3
"""Submit a solved basic question and wait for its score.

Examples:
    python tools/submit.py --id B02
    python tools/submit.py --id V3-261012-B01 --weights solutions/B01/model.pt
    python tools/submit.py --id B03 --no-wait

The bearer token is read from AISEC_TOKEN or .secrets/aisec_token. Results are
written under results/<Bxx>/; the token is never written to any output file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

BASE_URL = "https://www.rgznaq.com"
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
CACHE_DIR = ROOT / ".cache" / "submissions"
TERMINAL = {
    "passed",
    "completed",
    "failed",
    "error",
    "timeout",
    "cancelled",
    "baseline_failed",
    "invalid_submission",
    "invalid",
    "unqualified",
    "stale",
}
POLL_SECONDS = 2.0


def read_token() -> str:
    token = os.environ.get("AISEC_TOKEN", "").strip()
    if not token:
        secret = ROOT / ".secrets" / "aisec_token"
        if secret.exists():
            token = secret.read_text(encoding="utf-8").strip()
    if not token:
        raise SystemExit("missing token: set AISEC_TOKEN or write .secrets/aisec_token")
    return token


def request_json(path: str, token: str, *, method: str = "GET", body=None):
    headers = {
        "Authorization": "Bearer " + token,
        "Accept": "application/json",
        "User-Agent": "aisec-local-solver/1.0",
    }
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        BASE_URL + path, data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", "replace")[:1000]
        raise RuntimeError(f"{method} {path}: HTTP {exc.code}: {text}") from exc
    if payload.get("code") != 0:
        raise RuntimeError(
            f"{method} {path}: API {payload.get('code')}: {payload.get('message')}"
        )
    return payload.get("data")


def multipart(fields: dict, files: dict) -> tuple[bytes, str]:
    boundary = "----aisec" + uuid.uuid4().hex
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        )
        chunks.append(str(value).encode("utf-8"))
        chunks.append(b"\r\n")
    for name, (filename, content) in files.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            (
                f'Content-Disposition: form-data; name="{name}"; '
                f'filename="{filename}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n"
            ).encode()
        )
        chunks.append(content)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), "multipart/form-data; boundary=" + boundary


def post_submission(token: str, fields: dict, files: dict):
    body, content_type = multipart(fields, files)
    request = urllib.request.Request(
        BASE_URL + "/api/submissions",
        data=body,
        headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/json",
            "Content-Type": content_type,
            "User-Agent": "aisec-local-solver/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", "replace")[:2000]
        raise RuntimeError(f"POST /api/submissions: HTTP {exc.code}: {text}") from exc
    if payload.get("code") != 0:
        raise RuntimeError(
            f"POST /api/submissions: API {payload.get('code')}: {payload.get('message')}"
        )
    data = payload.get("data") or {}
    if not isinstance(data.get("id"), str) or not data["id"]:
        raise RuntimeError("submission response has no id")
    return data


def fetch_question(token: str, full_id: str):
    # The hall list omits the full submission definition (notably weights.*),
    # so fetch the question detail before deciding what must be uploaded.
    questions = request_json("/api/questions?category=basic&view=hall", token)
    for question in questions:
        if question["id"] == full_id:
            detail = request_json(
                "/api/questions/" + urllib.parse.quote(full_id), token
            )
            detail["myScore"] = question.get("myScore")
            return detail
    raise RuntimeError(f"question {full_id} not found in basic hall")


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def public_detail(detail: dict) -> dict:
    """Drop account identifiers and the frozen copy of our own source code."""
    return {k: v for k, v in detail.items() if k not in ("code", "userId")}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", required=True, help="B01 or full V3-261012-B01 id")
    parser.add_argument("--code", default="", help="override student.py path")
    parser.add_argument("--weights", default="", help="override model.pt path")
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--new-key", action="store_true", help="do not reuse idempotency key")
    args = parser.parse_args()

    token = read_token()
    short = args.id
    if re.fullmatch(r"B\d{2}", short):
        full_id = "V3-261012-" + short
    else:
        full_id = short
        short = full_id.rsplit("-", 1)[-1]
    summary = fetch_question(token, full_id)
    revision = summary["revision"]
    code_path = Path(args.code) if args.code else ROOT / "solutions" / short / "student.py"
    if not code_path.is_file():
        raise SystemExit(f"missing code: {code_path}")
    weights_required = bool(summary.get("definition", {}).get("weights", {}).get("required"))
    weights_enabled = bool(summary.get("definition", {}).get("weights", {}).get("enabled"))
    if args.weights:
        weight_path = Path(args.weights)
    else:
        weight_path = ROOT / "solutions" / short / "model.pt"
    files = {}
    if weights_enabled or args.weights:
        if weight_path.is_file():
            files["file"] = ("model.pt", weight_path.read_bytes())
        elif weights_required:
            raise SystemExit(f"missing required weights: {weight_path}")

    code = code_path.read_text(encoding="utf-8")
    digest = hashlib.sha256()
    digest.update(full_id.encode())
    digest.update(str(revision).encode())
    digest.update(code.encode())
    for name, (filename, content) in sorted(files.items()):
        digest.update(filename.encode())
        digest.update(content)
    idempotency_key = str(uuid.uuid5(uuid.NAMESPACE_URL, digest.hexdigest()))
    if args.new_key:
        idempotency_key = str(uuid.uuid4())

    fields = {
        "questionId": full_id,
        "questionVersion": str(revision),
        "code": code,
        "idempotencyKey": idempotency_key,
    }
    weight_bytes = len(files.get("file", (None, b""))[1])
    print(
        f"submitting {short} ({full_id}) rev={revision} "
        f"code={len(code)}B weights={weight_bytes}B"
    )
    submission = post_submission(token, fields, files)
    submission_id = submission["id"]
    print(f"accepted: {submission_id} status={submission.get('status')}")
    result_dir = RESULTS_DIR / short
    write_json(CACHE_DIR / f"{submission_id}.submit.json", submission)
    write_json(result_dir / f"{submission_id}.submit.json", public_detail(submission))
    write_json(
        result_dir / "latest.submit.json",
        {
            "questionId": full_id,
            "idempotencyKey": idempotency_key,
            "submission": public_detail(submission),
        },
    )
    if args.no_wait:
        return 0

    deadline = time.time() + args.timeout
    seen = None
    while True:
        try:
            detail = request_json(
                "/api/submissions/" + urllib.parse.quote(submission_id), token
            )
        except Exception as exc:  # poll transient errors but keep the deadline
            print(f"poll error: {exc}")
            if time.time() > deadline:
                break
            time.sleep(POLL_SECONDS)
            continue
        status = detail.get("status")
        phase = detail.get("phase")
        if (status, phase) != seen:
            print(f"status={status} phase={phase} score={detail.get('score')}")
            seen = (status, phase)
        if status in TERMINAL:
            write_json(CACHE_DIR / f"{submission_id}.result.json", detail)
            clean = public_detail(detail)
            write_json(result_dir / f"{submission_id}.result.json", clean)
            write_json(result_dir / "latest.json", clean)
            result = detail.get("result") or {}
            print(
                "final:",
                json.dumps(
                    {
                        "id": submission_id,
                        "status": status,
                        "score": detail.get("score"),
                        "maxScore": result.get("maxScore"),
                        "metrics": result.get("metrics")
                        or (detail.get("diagnostics") or {}).get("metrics"),
                    },
                    ensure_ascii=False,
                ),
            )
            return 0 if status in {"passed", "completed"} else 1
        if time.time() > deadline:
            break
        time.sleep(POLL_SECONDS)
    print(f"timed out waiting for submission {submission_id}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
