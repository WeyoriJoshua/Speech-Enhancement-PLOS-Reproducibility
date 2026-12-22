import os
import argparse, os, shutil
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()
MANIFEST=PROJECT_ROOT/"ood_librispeech_dns"/"manifests"/"librispeech_dns_ood_frozen.csv"
STAGE=PROJECT_ROOT/"external_baseline_staging"/"frozen_ood_input"

def link_or_copy(src,dst):
    if dst.exists(): return
    try:
        os.link(src,dst)
    except Exception:
        shutil.copy2(src,dst)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--snrs",type=float,nargs="*",default=None,help="Omit for all seven SNRs.")
    args=ap.parse_args()

    df=pd.read_csv(MANIFEST)
    if args.snrs:
        df=df[df.target_snr_db.isin(args.snrs)].copy()

    STAGE.mkdir(parents=True,exist_ok=True)
    for i,(_,r) in enumerate(df.iterrows(),1):
        src=Path(r.noisy_mix_path)
        dst=STAGE/f"{r.case_id}.wav"
        link_or_copy(src,dst)
        if i%1000==0:print(i,"/",len(df))

    mapfile=STAGE/"case_map.csv"
    df[["case_id","utt_id","speaker_id","target_snr_db","realized_snr_db","clean_ref_path","noisy_mix_path"]].to_csv(mapfile,index=False)
    print("Staged:",len(df),"files at",STAGE)
    print("Mapping:",mapfile)

if __name__=="__main__":
    main()