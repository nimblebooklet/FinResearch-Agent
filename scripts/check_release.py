"""Pre-publish secret / privacy scan for the files Git will actually publish.

Usage:
    python scripts/check_release.py --staged
    python scripts/check_release.py --tree
    python scripts/check_release.py --staged --private-term "your-name"

Only reports category/path/line, never the matched secret value. Exit code 1
when a blocking finding is present. Requires the `git` executable on PATH.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".ico", ".woff", ".woff2",
    ".ttf", ".pdf", ".npy", ".npz", ".db", ".sqlite", ".sqlite3", ".zip",
}
SECRET_FILE_NAMES = {
    ".env", ".env.local", ".env.production", ".env.development", "id_rsa",
    "id_ed25519", "credentials.json", "secrets.toml", "auth.json",
}
PLACEHOLDER = re.compile(
    r"(?i)^(?:your|fake|test|example|dummy|mock|sample|placeholder|none|null|"
    r"embed-key|rerank-key|\$\{?|%\(|env\.|os\.environ|settings\.|self\.|cfg\.|<)"
)
PATTERNS = {
    "known-token": re.compile(
        r"\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|"
        r"github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|"
        r"AIza[0-9A-Za-z_-]{30,}|xox[baprs]-[A-Za-z0-9-]{10,}|"
        r"hf_[A-Za-z0-9]{20,})\b"
    ),
    "bearer-token": re.compile(r"Bearer\s+[A-Za-z0-9._-]{24,}", re.I),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    "url-credential": re.compile(r"https?://[^\s/@:]+:[^\s/@]+@"),
    "key-assignment": re.compile(
        r"""(?i)\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key|"""
        r"""password|authorization)\b\s*[:=]\s*["']([^"'\s#]{8,})["']"""
    ),
    "env-assignment": re.compile(
        r"""(?m)^[ \t]*[A-Z][A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)\b[ \t]*=[ \t]*(\S+)"""
    ),
    "win-absolute-path": re.compile(r"(?<![A-Za-z])[A-Za-z]:(?:\\{1,2}|/)(?![\\/])"),
    "posix-home-path": re.compile(r"/(?:Users|home)/[A-Za-z0-9_.\-]+/"),
    "private-email": re.compile(
        r"[A-Za-z0-9._%+-]+@(?:qq|163|126|gmail|outlook|hotmail|icloud)\.com", re.I
    ),
}


def _git(*args: str) -> bytes:
    proc = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip())
    return proc.stdout


def _files(mode: str) -> list[str]:
    if mode == "staged":
        raw = _git("diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR")
    else:
        raw = _git("ls-files", "-z")
    return [p for p in raw.decode("utf-8", "replace").split("\0") if p]


def _content(mode: str, path: str) -> bytes:
    if mode == "staged":
        return _git("show", ":" + path)
    return _git("show", "HEAD:" + path)


def scan(mode: str, private_terms: list[str]) -> int:
    files = _files(mode)
    findings: list[tuple[str, str, int]] = []
    total = 0
    for rel in files:
        low = rel.lower()
        name = Path(rel).name.lower()
        if name in SECRET_FILE_NAMES or (
            name.startswith(".env.") and name != ".env.example"
        ) or name.endswith((".pem", ".key", ".p12")):
            findings.append(("secret-file", rel, 0))
        suffix = Path(rel).suffix.lower()
        if suffix in BINARY_SUFFIXES:
            continue
        data = _content(mode, rel)
        total += len(data)
        if len(data) > 5 * 1024 * 1024:
            findings.append(("large-text-file", rel, 0))
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            findings.append(("non-utf8-text", rel, 0))
            continue
        for term in private_terms:
            if term and term in text:
                findings.append(("private-term", rel, 0))
        for category, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                if category in ("key-assignment", "env-assignment") and PLACEHOLDER.search(
                    match.group(1)
                ):
                    continue
                findings.append((category, rel, text.count("\n", 0, match.start()) + 1))
    print(f"mode={mode} files={len(files)} text_bytes={total}")
    for category, rel, line in findings:
        print(f"FINDING {category} {rel}:{line}")
    if not findings:
        print("OK: no blocking secrets, private paths or personal terms found.")
    return 1 if findings else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staged", action="store_true", help="scan the Git index")
    parser.add_argument("--tree", action="store_true", help="scan files at HEAD")
    parser.add_argument("--private-term", action="append", default=[])
    args = parser.parse_args()
    mode = "staged" if args.staged or not args.tree else "tree"
    try:
        return scan(mode, args.private_term)
    except RuntimeError as exc:
        print(f"git error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
