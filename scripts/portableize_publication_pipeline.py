"""Remove machine-specific project roots from the publication pipeline.

This one-time maintenance script replaces the original hard-coded Windows project
root with the SPEECH_PROJECT_ROOT environment variable. It intentionally fails
closed: scripts will require the variable to be set rather than silently using an
incorrect local directory.

Run from the repository root:

    python scripts/portableize_publication_pipeline.py

Then verify with:

    python scripts/audit_public_paths.py
"""

from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "src" / "publication_pipeline"

OLD = r'D:\PAPERS\SPEECH\low_snr_speech_enhancement'

PY_PATTERNS = [
    re.compile(r'(?m)^(s*)PROJECT_ROOTs*=s*Path(r["\']D:\\PAPERS\\SPEECH\\low_snr_speech_enhancement["\'])s*$'),
    re.compile(r'(?m)^(s*)ROOTs*=s*Path(r["\']D:\\PAPERS\\SPEECH\\low_snr_speech_enhancement["\'])s*$'),
]

PS_PATTERN = re.compile(
    r'(?m)^(s*)\$(ROOT|PROJECT_ROOT)s*=s*["\']D:\\PAPERS\\SPEECH\\low_snr_speech_enhancement["\']s*$'
)


def ensure_python_os_import(text: str) -> str:
    if re.search(r'(?m)^imports+os(?:s|,|$)', text) or re.search(r'(?m)^froms+oss+import', text):
        return text

    lines = text.splitlines()
    insert_at = 0

    # Preserve shebang/encoding/future imports.
    if lines and lines[0].startswith("#!"):
        insert_at = 1
    while insert_at < len(lines) and (
        lines[insert_at].startswith("# -*-")
        or lines[insert_at].startswith("# coding")
        or lines[insert_at].startswith("from __future__ import")
    ):
        insert_at += 1

    # Insert close to existing imports.
    lines.insert(insert_at, "import os")
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def portableize_python(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    original = text
    changed = False

    for pattern in PY_PATTERNS:
        def repl(m):
            nonlocal changed
            changed = True
            indent = m.group(1)
            name = "PROJECT_ROOT" if "PROJECT_ROOT" in m.group(0) else "ROOT"
            return (
                f'{indent}{name} = Path(os.environ.get("SPEECH_PROJECT_ROOT", "")).expanduser().resolve()\n'
                f'{indent}if not os.environ.get("SPEECH_PROJECT_ROOT"):\n'
                f'{indent}    raise RuntimeError("Set SPEECH_PROJECT_ROOT to the local research-project root before running this script.")'
            )
        text = pattern.sub(repl, text)

    if changed:
        text = ensure_python_os_import(text)
        path.write_text(text, encoding="utf-8", newline="\n")
    return text != original


def portableize_powershell(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    original = text

    def repl(m):
        indent, var = m.group(1), m.group(2)
        return (
            f"{indent}${var} = $env:SPEECH_PROJECT_ROOT\n"
            f'{indent}if (-not ${var}) {{ throw "Set SPEECH_PROJECT_ROOT to the local research-project root before running this script." }}'
        )

    text = PS_PATTERN.sub(repl, text)
    if text != original:
        path.write_text(text, encoding="utf-8", newline="\n")
        return True
    return False


def main() -> None:
    if not PIPELINE.exists():
        raise SystemExit(f"Pipeline not found: {PIPELINE}")

    changed = []
    for path in PIPELINE.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".py" and portableize_python(path):
            changed.append(path)
        elif path.suffix.lower() == ".ps1" and portableize_powershell(path):
            changed.append(path)

    print(f"Updated {len(changed)} files.")
    for path in changed:
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
