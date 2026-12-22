"""Audit the public repository for machine-specific absolute paths."""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
TARGETS = [
    ROOT / "src" / "publication_pipeline",
    ROOT / "configs",
    ROOT / "manifests",
]

PATTERNS = [
    re.compile(r"[A-Za-z]:\\"),
    re.compile(r"[A-Za-z]:/"),
    re.compile(r"C:/Users/", re.I),
]

TEXT_SUFFIXES = {
    ".py", ".ps1", ".json", ".yaml", ".yml", ".txt", ".md", ".csv",
    ".toml", ".ini", ".cfg", ".sh"
}

hits = []
for base in TARGETS:
    if not base.exists():
        continue
    for path in base.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for number, line in enumerate(lines, 1):
            if any(p.search(line) for p in PATTERNS):
                hits.append((path.relative_to(ROOT), number, line.strip()))

if hits:
    print("FAIL: machine-specific absolute paths remain:")
    for path, number, line in hits:
        print(f"{path}:{number}")
        print(f"    {line}")
    sys.exit(1)

print("PASS: no Windows absolute paths detected in publication text/code artifacts.")
