"""Portableize the publication pipeline for public release.

Replaces the original hard-coded Windows project root with the environment
variable SPEECH_PROJECT_ROOT, sanitizes config/registry paths, and removes
generated machine-local discovery/preflight reports that should not be versioned.

Run from repository root:
    python scripts/portableize_publication_pipeline.py
"""

from __future__ import annotations

from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "src" / "publication_pipeline"
OLD = r"D:\PAPERS\SPEECH\low_snr_speech_enhancement"

PY_SUFFIXES = {".py"}
PS_SUFFIXES = {".ps1"}
TEXT_SUFFIXES = {".json", ".md", ".txt", ".yaml", ".yml", ".ipynb"}

GENERATED_LOCAL_REPORTS = [
    PIPELINE / "preflight_report.csv",
    PIPELINE / "multiseed" / "multiseed_discovery_report.json",
]


def ensure_import_os(text: str) -> str:
    if re.search(r"(?m)^\s*import\s+os(?:\s|,|$)", text) or re.search(r"(?m)^\s*from\s+os\s+import\b", text):
        return text

    lines = text.splitlines()
    idx = 0
    if lines and lines[0].startswith("#!"):
        idx = 1
    while idx < len(lines) and (
        lines[idx].startswith("# -*-")
        or lines[idx].startswith("# coding")
        or lines[idx].startswith("from __future__ import")
        or lines[idx].strip() == ""
    ):
        idx += 1
    lines.insert(idx, "import os")
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def portableize_python(path: Path) -> bool:
    text = path.read_text(encoding="utf-8", errors="replace")
    original = text

    # Match ROOT / PROJECT_ROOT assignments with arbitrary spaces.
    pattern = re.compile(
        r'(?m)^(?P<indent>\s*)(?P<name>ROOT|PROJECT_ROOT)\s*=\s*Path\(r["\']'
        + re.escape(OLD)
        + r'["\']\)\s*$'
    )

    def repl(m: re.Match[str]) -> str:
        indent = m.group("indent")
        name = m.group("name")
        return (
            f'{indent}{name} = Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()'
        )

    text = pattern.sub(repl, text)

    if text != original:
        text = ensure_import_os(text)
        path.write_text(text, encoding="utf-8", newline="\n")
        return True
    return False


def portableize_powershell(path: Path) -> bool:
    text = path.read_text(encoding="utf-8", errors="replace")
    original = text

    # Replace only the exact project-root assignment, not URLs.
    pattern = re.compile(
        r'(?m)^(?P<indent>\s*)\$(?P<name>ROOT|PROJECT_ROOT)\s*=\s*["\']'
        + re.escape(OLD)
        + r'["\']\s*$'
    )

    def repl(m: re.Match[str]) -> str:
        indent = m.group("indent")
        name = m.group("name")
        return (
            f'{indent}${name} = $env:SPEECH_PROJECT_ROOT\n'
            f'{indent}if (-not ${name}) {{ throw "Set SPEECH_PROJECT_ROOT before running this script." }}'
        ).replace("\\$", "$")

    text = pattern.sub(repl, text)

    if text != original:
        if path.suffix.lower() == ".ipynb" and "os.environ" in text:
            # Add "import os" to the first code cell if not already present.
            try:
                data = json.loads(text)
                has_os = any(
                    cell.get("cell_type") == "code" and
                    any(re.match(r"^\s*import\s+os\b", line) for line in cell.get("source", []))
                    for cell in data.get("cells", [])
                )
                if not has_os:
                    for cell in data.get("cells", []):
                        if cell.get("cell_type") == "code":
                            cell["source"] = ["import os\n"] + cell.get("source", [])
                            break
                    text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
            except Exception:
                pass
        path.write_text(text, encoding="utf-8", newline="\n")
        return True
    return False


def portableize_text(path: Path) -> bool:
    text = path.read_text(encoding="utf-8", errors="replace")
    original = text

    # Public docs/configs/notebooks should contain a portable token, not a machine path.
    token = "${SPEECH_PROJECT_ROOT}".replace("\\$", "$")
    text = text.replace(OLD, token)
    text = text.replace(OLD.replace("\\", "\\\\"), token)

    # Notebook JSON may contain escaped Python source strings.
    text = text.replace(
        'Path(r\"D:\\\\PAPERS\\\\SPEECH\\\\low_snr_speech_enhancement\")',
        'Path(os.environ[\"SPEECH_PROJECT_ROOT\"])'
    )
    text = text.replace(
        'Path(r\\\"D:\\\\\\\\PAPERS\\\\\\\\SPEECH\\\\\\\\low_snr_speech_enhancement\\\")',
        'Path(os.environ[\\\"SPEECH_PROJECT_ROOT\\\"])'
    )

    # Replace abbreviated Windows example used in docs.
    text = text.replace("D:\\\\...\\\\", "<PROJECT_ROOT>\\\\")

    if text != original:
        path.write_text(text, encoding="utf-8", newline="\n")
        return True
    return False


def main() -> None:
    if not PIPELINE.exists():
        raise SystemExit(f"Pipeline not found: {PIPELINE}")

    removed = []
    for path in GENERATED_LOCAL_REPORTS:
        if path.exists():
            path.unlink()
            removed.append(path.relative_to(ROOT))

    changed = []
    for path in PIPELINE.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        changed_now = False
        if suffix in PY_SUFFIXES:
            changed_now = portableize_python(path)
        elif suffix in PS_SUFFIXES:
            changed_now = portableize_powershell(path)
        elif suffix in TEXT_SUFFIXES:
            changed_now = portableize_text(path)

        if changed_now:
            changed.append(path.relative_to(ROOT))

    print(f"Updated {len(changed)} files.")
    for path in changed:
        print("UPDATED", path)

    print(f"Removed {len(removed)} generated local reports.")
    for path in removed:
        print("REMOVED", path)


if __name__ == "__main__":
    main()
