import os
import argparse
import json
import re
from pathlib import Path
import shutil

PROJECT_ROOT = Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()
DEFAULT_LAMBDA = 0.00447

SOURCE_TOKEN = "a4_fixed_adversarial"
TARGET_TOKEN = "a4m_matched_fixed_adversarial"

def read_text(path):
    return path.read_text(encoding="utf-8")

def candidate_sources(root):
    hits=[]
    for ext in ("*.py","*.ipynb"):
        for p in root.rglob(ext):
            # Never patch generated/final publication package itself.
            if "SPEECH_PUBLICATION_FINAL_PIPELINE" in str(p):
                continue
            try:
                txt=read_text(p)
            except Exception:
                continue
            low=txt.lower()
            if SOURCE_TOKEN in low and ("lambda_adv" in low or "adv" in low):
                hits.append(p)
    return sorted(set(hits))

def infer_lambda_from_a5_logs(root):
    """
    Prefer an observed mean adversarial weight from A5 training/validation logs
    if a numeric column containing both 'lambda' and 'adv' exists.
    This avoids matching A4M to an arbitrary OOD-only mean.
    """
    candidates=[]
    a5root=root/"outputs"/"a5_snr_adaptive_adversarial"
    if a5root.exists():
        for p in a5root.rglob("*.csv"):
            try:
                import pandas as pd
                df=pd.read_csv(p)
            except Exception:
                continue
            for c in df.columns:
                cl=c.lower()
                if "lambda" in cl and "adv" in cl:
                    x=pd.to_numeric(df[c],errors="coerce")
                    if x.notna().sum():
                        candidates.append((str(p),c,float(x.mean()),int(x.notna().sum())))
    return candidates

def patch_text(text, fixed_lambda):
    original=text
    replacements=[]

    # 1. Preserve the exact A4 training pipeline but write to a new folder.
    if SOURCE_TOKEN in text:
        text=text.replace(SOURCE_TOKEN,TARGET_TOKEN)
        replacements.append(f"output token: {SOURCE_TOKEN} -> {TARGET_TOKEN}")

    # 2. Replace assignments containing lambda_adv only. Avoid unrelated numbers.
    patterns=[
        r'(?P<prefix>\blambda_adv\s*=\s*)(?P<num>[0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)',
        r'(?P<prefix>["\']lambda_adv["\']\s*:\s*)(?P<num>[0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)',
        r'(?P<prefix>\bLAMBDA_ADV\s*=\s*)(?P<num>[0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)',
    ]

    count=0
    for pat in patterns:
        def repl(m):
            nonlocal count
            count += 1
            return m.group("prefix") + repr(float(fixed_lambda))
        text=re.sub(pat,repl,text)

    if count:
        replacements.append(f"lambda_adv assignments changed: {count}")

    # 3. Change human-facing A4 label if present.
    text=text.replace("A4 fixed adversarial","A4M matched fixed adversarial")
    text=text.replace("A4 Fixed Adversarial","A4M Matched Fixed Adversarial")

    if text==original:
        raise RuntimeError("No changes were made. Refusing to create an ambiguous control.")

    if TARGET_TOKEN not in text:
        raise RuntimeError(
            f"Patched source does not contain new output token {TARGET_TOKEN}."
        )

    if count==0:
        raise RuntimeError(
            "No explicit lambda_adv assignment was found. "
            "Do not guess: inspect the exact A4 source and pass a source with a visible fixed adversarial coefficient."
        )

    return text,replacements

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",default=None,help="Exact A4 .py or .ipynb source. If omitted, auto-discovery is attempted.")
    ap.add_argument("--lambda-fixed",type=float,default=None)
    ap.add_argument("--list-only",action="store_true")
    args=ap.parse_args()

    hits=candidate_sources(PROJECT_ROOT)

    print("Candidate exact-A4 sources:")
    for i,p in enumerate(hits,1):
        print(f"  {i}. {p}")

    if args.list_only:
        return 0

    if args.source:
        src=Path(args.source)
    else:
        if len(hits)!=1:
            raise RuntimeError(
                f"Auto-discovery found {len(hits)} candidates. "
                "Run with --list-only, inspect them, then pass --source with the exact A4 training source."
            )
        src=hits[0]

    if not src.exists():
        raise FileNotFoundError(src)

    observed=infer_lambda_from_a5_logs(PROJECT_ROOT)
    print("\nA5 observed lambda candidates:")
    for item in observed:
        print(item)

    if args.lambda_fixed is not None:
        fixed=float(args.lambda_fixed)
        lambda_source="explicit_cli"
    elif observed:
        # Choose the largest observation set deterministically.
        observed=sorted(observed,key=lambda x:(x[3],x[0],x[1]),reverse=True)
        fixed=float(observed[0][2])
        lambda_source=f"observed:{observed[0][0]}:{observed[0][1]}"
    else:
        fixed=DEFAULT_LAMBDA
        lambda_source="frozen_fallback_from_A5_VoiceBank_summary"

    if not (0.0 < fixed < 0.02):
        raise RuntimeError(f"Suspicious matched lambda: {fixed}")

    text=read_text(src)
    patched,replacements=patch_text(text,fixed)

    outdir=PROJECT_ROOT/"matched_control_sources"
    outdir.mkdir(parents=True,exist_ok=True)

    dst=outdir/f"{src.stem}_A4M_matched_fixed{src.suffix}"
    dst.write_text(patched,encoding="utf-8")

    manifest={
        "control_name":"A4M",
        "purpose":"fixed-adversarial control matched to A5 average adversarial strength",
        "source_file":str(src),
        "patched_file":str(dst),
        "fixed_lambda_adv":fixed,
        "lambda_source":lambda_source,
        "new_output_token":TARGET_TOKEN,
        "replacements":replacements,
        "instruction":"Run the patched source exactly as the original A4 training source. Do not alter any other hyperparameter."
    }

    mf=outdir/"A4M_matched_fixed_manifest.json"
    mf.write_text(json.dumps(manifest,indent=2),encoding="utf-8")

    print("\nCreated:",dst)
    print("Manifest:",mf)
    print("Fixed lambda_adv:",fixed)
    print("Source:",lambda_source)
    print("\nIMPORTANT: Compare the patched file against the original A4 source before training.")
    return 0

if __name__=="__main__":
    raise SystemExit(main())