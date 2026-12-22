import os
import argparse
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()
ROOT=PROJECT_ROOT/"outputs"/"dnsmos_p835_eval"
SUBSET=pd.read_csv(ROOT/"dnsmos_subset_manifest.csv")
case_meta=SUBSET[["case_id","utt_id","speaker_id","target_snr_db","realized_snr_db"]].copy()

rows=[]
for system in ["Noisy","A0","A2","A3","A5"]:
    p=ROOT/f"dnsmos_{system}.csv"
    if not p.exists():
        print("Skipping missing",p)
        continue
    df=pd.read_csv(p)
    if "filename" not in df.columns:
        raise RuntimeError(f"{p}: no filename column")
    df["case_id"]=df["filename"].map(lambda x:Path(str(x)).stem)
    df=df.merge(case_meta,on="case_id",how="left",validate="one_to_one")
    df["system"]=system
    rows.append(df)

if not rows:
    raise RuntimeError("No DNSMOS score files found.")

all_scores=pd.concat(rows,ignore_index=True)
all_scores.to_csv(ROOT/"dnsmos_all_systems.csv",index=False)

summary=(all_scores
         .groupby(["system","target_snr_db"])[["SIG","BAK","OVRL","P808_MOS"]]
         .agg(["mean","std","count"])
         .reset_index())
summary.to_csv(ROOT/"dnsmos_summary_by_snr.csv",index=False)

print(summary.to_string(index=False))