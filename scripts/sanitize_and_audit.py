"""Pre-push sanitization and privacy audit utility for RepRG-Net.

Usage:
    python scripts/sanitize_and_audit.py --fix   # Replace hardcoded local root paths & audit
    python scripts/sanitize_and_audit.py         # Audit only (read-only)
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {".git", "__pycache__", ".idea", ".vscode", "data_raw", "data_cache", "outputs"}
TEXT_EXTS = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".sh", ".bat", ".ps1", ".toml", ".cfg"}

SENSITIVE_PATTERNS = [
    ("Windows absolute path", re.compile(r"(?<![A-Za-z])[A-Za-z]:\\[^\s'\"`]+")),
    ("Private IPv4 address", re.compile(r"\b(?:192\.168|10\.\d+|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b")),
    ("Possible secret/token", re.compile(r"(?:ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|password\s*=\s*['\"][^'\"]+['\"])", re.I)),
    ("Local conda path", re.compile(r"(?:ProgramData|anaconda3|miniconda3|Users\\[^\s]+)", re.I)),
]


def iter_repo_files():
    for p in sorted(ROOT.rglob("*")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.is_file():
            yield p


def fix_paths(path: Path) -> bool:
    if path.suffix.lower() != ".py" or path.name == "sanitize_and_audit.py":
        return False
    txt = path.read_text(encoding="utf-8", errors="ignore")
    orig = txt
    txt = re.sub(
        r'ROOT\s*=\s*Path\(r?["\'][A-Za-z]:\\[^"\']+["\']\)',
        "ROOT = Path(__file__).resolve().parent.parent",
        txt,
    )
    txt = re.sub(
        r'DEFAULT_CACHE_DIR\s*=\s*Path\(r?["\'][A-Za-z]:\\[^"\']+MCC5_THU_Motor["\']\)',
        'DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache" / "MCC5_THU_Motor"',
        txt,
    )
    txt = re.sub(
        r'DEFAULT_KAIST_CACHE\s*=\s*Path\(r?["\'][A-Za-z]:\\[^"\']+KAIST_Load["\']\)',
        'DEFAULT_KAIST_CACHE = Path(__file__).resolve().parent.parent / "data_cache" / "KAIST_Load"',
        txt,
    )
    if txt != orig:
        path.write_text(txt, encoding="utf-8", newline="\n")
        return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fix", action="store_true", help="Automatically rewrite hardcoded local ROOT paths.")
    parser.add_argument("--max_mb", type=float, default=5.0, help="Warn if any tracked file exceeds this size (MB).")
    args = parser.parse_args()

    fixed = []
    findings = []
    large_files = []

    for p in iter_repo_files():
        rel = p.relative_to(ROOT)
        if args.fix and fix_paths(p):
            fixed.append(str(rel))

        size_mb = p.stat().st_size / (1024 * 1024)
        if size_mb > args.max_mb:
            large_files.append((str(rel), size_mb))

        if p.suffix.lower() in TEXT_EXTS and p.name != "sanitize_and_audit.py":
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(txt.splitlines(), 1):
                for label, pat in SENSITIVE_PATTERNS:
                    m = pat.search(line)
                    if m:
                        findings.append((str(rel), lineno, label, m.group(0)))

    if fixed:
        print(f"[FIXED] Rewrote hardcoded paths in {len(fixed)} file(s):")
        for f in fixed:
            print(f"  - {f}")

    if large_files:
        print(f"\n[WARN] {len(large_files)} file(s) exceed {args.max_mb:.1f} MB (avoid committing large binaries):")
        for f, sz in large_files:
            print(f"  - {f} ({sz:.2f} MB)")

    if findings:
        print(f"\n[FAIL] Found {len(findings)} potential sensitive/local pattern(s):")
        for f, ln, label, snippet in findings:
            print(f"  - {f}:{ln} [{label}] -> {snippet}")
        sys.exit(1)

    print("\n[PASS] Repository passed privacy & path sanitization audit. Ready for `git push`!")


if __name__ == "__main__":
    main()
