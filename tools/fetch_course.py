#!/usr/bin/env python3
"""Download the AI-SEC basic question materials into ./course.

Usage:
    AISEC_TOKEN=... python tools/fetch_course.py
    python tools/fetch_course.py --ids V3-261012-B01,V3-261012-B02

The bearer token is read from AISEC_TOKEN or the repository-external file
.secrets/aisec_token. Downloading course materials requires authentication.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

BASE_URL = "https://www.rgznaq.com"
ROOT = Path(__file__).resolve().parent.parent
COURSE_DIR = ROOT / "course"


def read_token() -> str:
    token = os.environ.get("AISEC_TOKEN", "").strip()
    if not token:
        secret = ROOT / ".secrets" / "aisec_token"
        if secret.exists():
            token = secret.read_text(encoding="utf-8").strip()
    if not token:
        raise SystemExit(
            "missing token: set AISEC_TOKEN or write .secrets/aisec_token"
        )
    return token


def api_get(path: str, token: str, timeout: int = 60):
    request = urllib.request.Request(
        BASE_URL + path,
        headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/json",
            "User-Agent": "aisec-local-solver/1.0",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"GET {path}: HTTP {exc.code}: {body}") from exc
    if payload.get("code") != 0:
        raise RuntimeError(
            f"GET {path}: API error {payload.get('code')}: {payload.get('message')}"
        )
    return payload.get("data")


def download(url_path: str, destination: Path, token: str) -> None:
    request = urllib.request.Request(
        BASE_URL + url_path,
        headers={
            "Authorization": "Bearer " + token,
            "Accept": "*/*",
            "User-Agent": "aisec-local-solver/1.0",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            data = response.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"GET {url_path}: HTTP {exc.code}: {body}") from exc
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)


def safe_member(name: str) -> PurePosixPath | None:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        return None
    return path


def extract_zip(archive: Path, target: Path) -> int:
    count = 0
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            member = safe_member(info.filename)
            if member is None or info.is_dir():
                continue
            output = target / member
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(bundle.read(info))
            count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", default="", help="comma-separated question IDs")
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()

    token = read_token()
    questions = api_get("/api/questions?category=basic&view=hall", token)
    wanted = {part.strip() for part in args.ids.split(",") if part.strip()}
    if wanted:
        questions = [q for q in questions if q["id"] in wanted]
        if not questions:
            raise SystemExit("no matching questions")
    if not wanted and len(questions) != 17:
        print(f"warning: expected 17 basic questions, found {len(questions)}")

    manifest = []
    for index, summary in enumerate(questions, 1):
        question_id = summary["id"]
        question = api_get(f"/api/questions/{question_id}", token)
        resources = api_get(f"/api/questions/{question_id}/resources", token)
        directory = COURSE_DIR / question_id
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "statement.md").write_text(
            question.get("content", ""), encoding="utf-8"
        )
        (directory / "answer_template.py").write_text(
            question.get("answerTemplate", ""), encoding="utf-8"
        )
        downloaded = []
        for resource in resources:
            filename = resource["filename"]
            target = directory / "raw" / filename
            url = "/api/questions/{}/resources/{}".format(
                urllib.parse.quote(question_id), urllib.parse.quote(filename)
            )
            download(url, target, token)
            downloaded.append({"filename": filename, "size": target.stat().st_size})
            if filename.lower().endswith(".zip") and not args.no_extract:
                bundle_dir = directory / "bundle" / Path(filename).stem
                count = extract_zip(target, bundle_dir)
                print(
                    f"[{index:02d}/17] {question_id} {filename}: "
                    f"{len(resources)} resources, extracted {count} files"
                )
            else:
                print(
                    f"[{index:02d}/17] {question_id} {filename}: "
                    f"{target.stat().st_size} bytes"
                )
        manifest.append(
            {
                "id": question_id,
                "title": question["title"],
                "category": question["category"],
                "type": question["type"],
                "revision": question["revision"],
                "evaluationVersion": question["evaluationVersion"],
                "definition": question["definition"],
                "resources": downloaded,
            }
        )
        time.sleep(0.15)

    (COURSE_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {len(manifest)} questions to {COURSE_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
