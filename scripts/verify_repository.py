from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

required = [
    "README.md",
    "LICENSE",
    "CITATION.cff",
    "environment/requirements.txt",
    "manifests/README.md",
    "checkpoints/README.md",
    "docs/reviewer_evidence/README.md",
]

missing = [p for p in required if not (ROOT / p).exists()]

if missing:
    print("FAIL: missing required repository files:")
    for p in missing:
        print(" -", p)
    sys.exit(1)

print("PASS: base repository structure is present.")
print("NOTE: publication-artifact integrity checks will be added after the repository is populated.")
