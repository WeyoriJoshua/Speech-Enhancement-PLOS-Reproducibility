"""Audit public text/code artifacts for machine-specific Windows absolute paths."""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
TARGETS = [
    ROOT / "src" / "publication_pipeline",
    ROOT / "configs",
    ROOT / "manifests",
    ROOT / "notebooks",
]

# Require a real Windows drive prefix (e.g. D:\\ or C:/Users), so https:// URLs
# are not falsely classified as Windows paths.
WINDOWS_ABS = re.compile(r'(?<![A-Za-z0-9])(?:[A-Za-z]:\\\\|[A-Za-z]:/(?!/))')
WINDOWS_USER = re.compile(r'(?i)(?:[A-Za-z]:\\\\Users\\\\|[A-Za-z]:/Users/)')

TEXT_SUFFIXES = {
    ".py", ".ps1", ".json", ".yaml", ".yml", ".txt", ".md", ".csv",
    ".toml", ".ini", ".cfg", ".sh", ".ipynb"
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
            if WINDOWS_ABS.search(line) or WINDOWS_USER.search(line):
                hits.append((path.relative_to(ROOT), number, line.strip()))

if hits:
    print("FAIL: machine-specific Windows absolute paths remain:")
    for path, number, line in hits:
        print(f"{path}:{number}")
        print(f"    {line}")
    sys.exit(1)

print("PASS: no machine-specific Windows absolute paths detected in public text/code artifacts.")
