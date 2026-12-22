"""Build a publication-safe manifest from the frozen research manifest.

The research manifest may contain absolute local paths. This script preserves the
frozen case identifiers and mixture metadata while converting source paths to
portable dataset-relative identifiers.

Usage
-----
python scripts/build_public_manifest.py \
    --input /path/to/librispeech_dns_ood_frozen.csv \
    --output manifests/librispeech_dns_ood_public.csv
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd


EXPECTED_ORIGINAL_SHA256 = "e829256b2dd9369e001221650f8efadc9a1aaa122984fbfd6ebd0e7f79adbd19"
EXPECTED_CASES = 18_340
EXPECTED_UTTERANCES = 2_620
EXPECTED_SNRS = [-20, -15, -10, -5, 0, 5, 10]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def portable_identifier(value: object, anchor_names: tuple[str, ...]) -> str:
    if pd.isna(value):
        return ""
    text = str(value).replace("\\", "/")
    lower = text.lower()
    for anchor in anchor_names:
        token = f"/{anchor.lower()}/"
        pos = lower.find(token)
        if pos >= 0:
            return text[pos + 1 :]
    return Path(text).name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument(
        "--allow-hash-mismatch",
        action="store_true",
        help="Only for diagnostic use; archival publication should not use this flag.",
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

    path_columns = {
        "clean_source_path": ("LibriSpeech",),
        "noise_source_path": ("DNS-Challenge", "datasets", "noise"),
        "mixture_path": ("ood_librispeech_dns",),
    }

    out = df.copy()
    for col, anchors in path_columns.items():
        if col in out.columns:
            out[col] = out[col].map(lambda x, a=anchors: portable_identifier(x, a))

    # Fail closed if any obvious Windows absolute paths remain.
    for col in [c for c in out.columns if "path" in c.lower()]:
        bad = out[col].astype(str).str.contains(r"^[A-Za-z]:[\\/]", regex=True, na=False)
        if bad.any():
            raise AssertionError(f"Absolute paths remain in column {col}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    print("PASS")
    print("Original manifest SHA-256:", actual_sha)
    print("Published rows:", len(out))
    print("Unique cases:", out["case_id"].nunique())
    print("Unique utterances:", out["utt_id"].nunique())
    print("Published manifest SHA-256:", sha256_file(args.output))


if __name__ == "__main__":
    main()
