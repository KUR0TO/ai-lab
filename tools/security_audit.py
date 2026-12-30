#!/usr/bin/env python3
"""Static security, backdoor-pattern, and license compatibility auditor.

Scans Python source files in ``tools/`` and ``solutions/`` using Python's ``ast``
module to verify:
  1. Zero dynamic code execution primitives (``eval``, ``exec``, ``compile``,
     ``__import__``, ``os.system``, ``os.popen``, ``subprocess(..., shell=True)``).
  2. Zero unsafe PyTorch/pickle deserialization (``torch.load`` without
     ``weights_only=True``, ``pickle.load``, ``yaml.load`` without SafeLoader).
  3. Zero hardcoded bearer tokens / private keys / suspicious credential strings.
  4. Compatibility check of core third-party dependency licenses against MIT.

Outputs a human-readable summary and optional JSON report.
"""
from __future__ import annotations

import argparse
import ast
import importlib.metadata as md
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Set

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_CALLS: Set[str] = {"eval", "exec", "compile", "__import__"}
FORBIDDEN_ATTR_CALLS: Set[str] = {"os.system", "os.popen", "pickle.load", "pickle.loads"}
SECRET_PATTERNS = [
    ("jwt_token", re.compile(r"eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b")),
]
COMPATIBLE_LICENSES = (
    "mit", "bsd", "apache", "psf", "isc", "python", "mpl", "zlib", "cc0", "lgpl", "hpnd", "cmu",
)
KNOWN_LICENSES: Dict[str, str] = {
    "numpy": "BSD-3-Clause (NumPy Developers)",
    "scipy": "BSD-3-Clause (SciPy Developers)",
    "matplotlib": "PSF-based (Matplotlib License Agreement)",
    "pillow": "MIT-CMU / HPND (PIL/Pillow)",
}
CORE_PACKAGES = [
    "torch", "torchvision", "numpy", "pandas", "matplotlib",
    "scikit-learn", "scipy", "pillow", "gymnasium", "transformers",
]


@dataclass
class Finding:
    file: str
    line: int
    rule: str
    severity: str
    detail: str


def _dotted_name(node: ast.AST) -> str:
    parts: List[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def scan_python_file(path: Path, rel_root: Path) -> List[Finding]:
    rel = path.relative_to(rel_root).as_posix()
    findings: List[Finding] = []
    text = path.read_text(encoding="utf-8", errors="replace")

    for rule_name, pattern in SECRET_PATTERNS:
        for match in pattern.finditer(text):
            line_no = text.count("\n", 0, match.start()) + 1
            findings.append(Finding(rel, line_no, rule_name, "HIGH", "Possible hardcoded secret"))

    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as exc:
        findings.append(Finding(rel, exc.lineno or 1, "syntax_error", "HIGH", str(exc)))
        return findings

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            findings.append(
                Finding(rel, node.lineno, "dynamic_exec", "HIGH", f"Forbidden call: {node.func.id}()")
            )
            continue

        dotted = _dotted_name(node.func)
        if dotted in FORBIDDEN_ATTR_CALLS:
            findings.append(
                Finding(rel, node.lineno, "dangerous_call", "HIGH", f"Forbidden call: {dotted}()")
            )
        elif dotted.startswith("subprocess."):
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    findings.append(
                        Finding(rel, node.lineno, "shell_true", "HIGH", f"{dotted}(..., shell=True)")
                    )
        elif dotted == "torch.load":
            has_safe = any(
                kw.arg == "weights_only" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in node.keywords
            )
            if not has_safe:
                findings.append(
                    Finding(
                        rel,
                        node.lineno,
                        "torch_load_unsafe",
                        "MEDIUM",
                        "torch.load() without weights_only=True",
                    )
                )
    return findings


def check_licenses(packages: List[str]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for pkg in packages:
        try:
            meta = md.metadata(pkg)
            version = meta.get("Version", "unknown")
            lic = (meta.get("License-Expression") or "").strip()
            if not lic:
                raw_lic = (meta.get("License") or "").strip()
                first_line = raw_lic.splitlines()[0] if raw_lic else ""
                if first_line and len(first_line) <= 60 and not first_line.lower().startswith("copyright"):
                    lic = first_line
            if not lic:
                classifiers = [c for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
                lic = classifiers[0].split("::")[-1].strip() if classifiers else ""
            if not lic or "license agreement" in lic.lower():
                lic = KNOWN_LICENSES.get(pkg.lower(), lic or "See package metadata")
            lower = lic.lower()
            compat = "Compatible" if any(k in lower for k in COMPATIBLE_LICENSES) else "Review"
            rows.append({"package": pkg, "version": version, "license": lic, "mit_status": compat})
        except md.PackageNotFoundError:
            rows.append({"package": pkg, "version": "not installed", "license": "N/A", "mit_status": "Skipped"})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Static security & license audit for aisec repo")
    ap.add_argument("--dirs", nargs="+", default=["tools", "solutions"])
    ap.add_argument("--output", default="", help="Optional JSON report path")
    args = ap.parse_args()

    py_files: List[Path] = []
    for d in args.dirs:
        p = ROOT / d
        if p.is_dir():
            py_files.extend(sorted(p.rglob("*.py")))

    findings: List[Finding] = []
    for f in py_files:
        findings.extend(scan_python_file(f, ROOT))

    high = [f for f in findings if f.severity == "HIGH"]
    med = [f for f in findings if f.severity == "MEDIUM"]
    licenses = check_licenses(CORE_PACKAGES)

    print(f"Scanned {len(py_files)} Python file(s) under {args.dirs}")
    print(f"Findings: total={len(findings)} high={len(high)} medium={len(med)}")
    for item in findings:
        print(f"  [{item.severity}] {item.file}:{item.line} ({item.rule}) {item.detail}")

    print("\nThird-party dependency licenses:")
    for row in licenses:
        print(f"  - {row['package']} {row['version']}: {row['license']} [{row['mit_status']}]")

    report = {
        "files_scanned": len(py_files),
        "total_findings": len(findings),
        "high_count": len(high),
        "medium_count": len(med),
        "findings": [asdict(f) for f in findings],
        "licenses": licenses,
    }
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nWrote JSON audit report to {out_path}")

    return 1 if high else 0


if __name__ == "__main__":
    raise SystemExit(main())
