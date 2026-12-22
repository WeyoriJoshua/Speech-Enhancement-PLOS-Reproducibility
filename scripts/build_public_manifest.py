"""Build a publication-safe manifest from the frozen research manifest.

The research manifest may contain absolute local paths. This script preserves the
frozen case identifiers and mixture metadata while converting every path-like
column to a portable dataset-relative identifier.

Usage
-----
python scripts/build_public_manifest.py \
    --input /path/to/librispeech_dns_ood_frozen.csv \
    --output manifests/librispeech_dns_ood_public.csv
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd


EXPECTED_ORIGINAL_SHA256 = "e829256b2dd9369e001221650f8efadc9a1aaa122984fbfd6ebd0e7f79adbd19"
EXPECTED_CASES = 18_340
EXPECTED_UTTERANCES = 2_620
EXPECTED_SNRS = [-20, -15, -10, -5, 0, 5, 10]

# Anchors are ordered from most specific/useful to more general.
PORTABLE_ANCHORS = (
    "LibriSpeech",
    "test-clean",
    "DNS-Challenge",
    "datasets",
    "noise",
    "ood_librispeech_dns",
    "mixtures",
    "clean",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def is_absolute_windows_path(text: str) -> bool:
    return bool(re.match(r"^[A-Za-z]:[\\/]", text.strip()))


def portable_identifier(value: object) -> str:
    """Convert an absolute/local path to a stable portable identifier."""
    if pd.isna(value):
        return ""

    text = str(value).replace("\\", "/").strip()
    if not text:
        return text

    lower = text.lower()

    # Preserve the most informative dataset-relative suffix possible.
    for anchor in PORTABLE_ANCHORS:
        token = f"/{anchor.lower()}/"
        pos = lower.find(token)
        if pos >= 0:
            return text[pos + 1 :]

        # Handle paths beginning exactly with the anchor.
        prefix = f"{anchor.lower()}/"
        if lower.startswith(prefix):
            return text

    # If no known anchor exists, do not publish the full local path.
    if is_absolute_windows_path(text) or text.startswith("/"):
        return Path(text).name

    return text


def looks_path_like_column(name: str) -> bool:
    n = name.lower()
    return any(
        token in n
        for token in (
            "path",
            "file",
            "filename",
            "filepath",
            "source",
            "clean_ref",
            "noise_ref",
            "mixture_ref",
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument(
        "--allow-hash-mismatch",
        action="store_true",
        help="Diagnostic use only; archival publication should not use this flag.",
    )
    args = ap.parse_args()

    actual_sha = sha256_file(args.input)
    if actual_sha != EXPECTED_ORIGINAL_SHA256 and not args.allow_hash_mismatch:
        raise RuntimeError(
            f"Frozen manifest SHA-256 mismatch. Expected {EXPECTED_ORIGINAL_SHA256}, "
            f"got {actual_sha}."
        )

    df = pd.read_csv(args.input)

    required = {"case_id", "utt_id", "target_snr_db"}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"Missing required manifest columns: {sorted(missing)}")

    if len(df) != EXPECTED_CASES:
        raise AssertionError(f"Expected {EXPECTED_CASES} rows, found {len(df)}")
    if df["case_id"].nunique() != EXPECTED_CASES:
        raise AssertionError("case_id is not unique")
    if df["utt_id"].nunique() != EXPECTED_UTTERANCES:
        raise AssertionError("Unexpected number of utterances")

    snrs = sorted(df["target_snr_db"].dropna().astype(float).unique().tolist())
    if snrs != [float(x) for x in EXPECTED_SNRS]:
        raise AssertionError(f"Unexpected target SNR set: {snrs}")

    out = df.copy()

    # Sanitize every path-like field, including fields such as clean_ref_path.
    path_like_columns = [c for c in out.columns if looks_path_like_column(c)]
    for col in path_like_columns:
        out[col] = out[col].map(portable_identifier)

    # Fail closed if any obvious absolute paths remain anywhere.
    offending = {}
    for col in out.columns:
        if out[col].dtype == object:
            s = out[col].astype(str)
            bad = s.str.contains(r"^[A-Za-z]:[\\/]", regex=True, na=False)
            if bad.any():
                offending[col] = int(bad.sum())

    if offending:
        raise AssertionError(
            "Absolute paths remain after sanitization: "
            + ", ".join(f"{k}={v}" for k, v in offending.items())
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    print("PASS")
    print("Original manifest SHA-256:", actual_sha)
    print("Published rows:", len(out))
    print("Unique cases:", out["case_id"].nunique())
    print("Unique utterances:", out["utt_id"].nunique())
    print("Sanitized path-like columns:", ", ".join(path_like_columns))
    print("Published manifest SHA-256:", sha256_file(args.output))


if __name__ == "__main__":
    main()
