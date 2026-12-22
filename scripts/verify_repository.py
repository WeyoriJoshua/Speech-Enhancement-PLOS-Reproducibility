from pathlib import Path
import hashlib
import json
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_ORIGINAL_MANIFEST_SHA256 = "e829256b2dd9369e001221650f8efadc9a1aaa122984fbfd6ebd0e7f79adbd19"
EXPECTED_CASES = 18_340
EXPECTED_UTTERANCES = 2_620
EXPECTED_SNRS = [-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0]

required = [
    "README.md",
    "LICENSE",
    "CITATION.cff",
    "environment/requirements.txt",
    "manifests/README.md",
    "manifests/librispeech_dns_ood_frozen.csv.sha256",
    "checkpoints/README.md",
    "docs/reviewer_evidence/README.md",
    "docs/reviewer_evidence/EVIDENCE_SUMMARY.md",
    "docs/ARCHIVAL_ARTIFACT_INDEX.csv",
    "results/multiseed/OOD_3Seed_Data_Integrity.csv",
    "results/multiseed/OOD_3Seed_Manuscript_Table.csv",
    "results/multiseed/multiseed_training_audit.csv",
    "results/oracle_snr/oracle_snr_summary_by_snr.csv",
    "results/dns_provenance/dns_demand_overlap_counts.csv",
    "results/ood_seed42/checkpoint_and_runtime_audit.csv",
    "results/ood_seed42/metric_finiteness_audit.csv",
    "results/ood_seed42/reproducibility_audit_7snr_chunked.json",
    "results/voicebank/controlled_model_summary.csv",
]

missing = [p for p in required if not (ROOT / p).exists()]
if missing:
    print("FAIL: missing required repository files:")
    for p in missing:
        print(" -", p)
    sys.exit(1)

hash_line = (ROOT / "manifests/librispeech_dns_ood_frozen.csv.sha256").read_text().strip()
recorded_sha = hash_line.split()[0]
if recorded_sha != EXPECTED_ORIGINAL_MANIFEST_SHA256:
    print("FAIL: recorded original-manifest hash is incorrect")
    sys.exit(1)

integrity = pd.read_csv(ROOT / "results/multiseed/OOD_3Seed_Data_Integrity.csv")
if not (integrity["rows"] == EXPECTED_CASES).all():
    print("FAIL: one or more multiseed result sets do not contain 18,340 rows")
    sys.exit(1)
if not (integrity["unique_cases"] == EXPECTED_CASES).all():
    print("FAIL: one or more multiseed result sets do not contain 18,340 unique case IDs")
    sys.exit(1)
if not (integrity["unique_utterances"] == EXPECTED_UTTERANCES).all():
    print("FAIL: one or more multiseed result sets do not contain 2,620 utterances")
    sys.exit(1)
if not integrity["case_set_match"].astype(bool).all():
    print("FAIL: multiseed case-set alignment check failed")
    sys.exit(1)

audit = json.loads((ROOT / "results/ood_seed42/reproducibility_audit_7snr_chunked.json").read_text())
if audit["cases"] != EXPECTED_CASES or audit["unique_utterances"] != EXPECTED_UTTERANCES:
    print("FAIL: seed-42 audit case counts are inconsistent")
    sys.exit(1)
if [float(x) for x in audit["target_snrs_db"]] != EXPECTED_SNRS:
    print("FAIL: seed-42 target-SNR set is inconsistent")
    sys.exit(1)

public_manifest = ROOT / "manifests/librispeech_dns_ood_public.csv"
if public_manifest.exists():
    df = pd.read_csv(public_manifest)
    if len(df) != EXPECTED_CASES:
        print("FAIL: public manifest row count is incorrect")
        sys.exit(1)
    if df["case_id"].nunique() != EXPECTED_CASES:
        print("FAIL: public manifest case IDs are not unique")
        sys.exit(1)
    if df["utt_id"].nunique() != EXPECTED_UTTERANCES:
        print("FAIL: public manifest utterance count is incorrect")
        sys.exit(1)

print("PASS: repository structural and compact-evidence checks succeeded.")
if public_manifest.exists():
    print("PASS: publication-safe manifest is present and structurally valid.")
else:
    print("NOTE: publication-safe manifest has not yet been committed.")
print("NOTE: large binary/checkpoint SHA-256 verification is completed when archival release assets are attached.")
