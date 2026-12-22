import os
import argparse, sys, os, gc, time
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch

PROJECT_ROOT = Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()
PKG=PROJECT_ROOT/"SPEECH_PUBLICATION_FINAL_PIPELINE"
for p in [PROJECT_ROOT,PKG/"diagnostics"]:
    if str(p) not in sys.path: sys.path.insert(0,str(p))

import ood_eval_common_7snr as helper
from publication_common import enhance_chunked_standard

MANIFEST=PROJECT_ROOT/"ood_librispeech_dns"/"manifests"/"librispeech_dns_ood_frozen.csv"
OUT=PROJECT_ROOT/"outputs"/"dnsmos_p835_eval"
OUT.mkdir(parents=True,exist_ok=True)
SUBSET_FILE=OUT/"dnsmos_subset_manifest.csv"
VALID=["Noisy","A0","A2","A3","A5"]

def make_subset(manifest,snrs,per_snr,seed=2026):
    rows=[]
    for snr in snrs:
        g=manifest[manifest.target_snr_db==snr].copy().sort_values("case_id")
        if per_snr is None or per_snr>=len(g):
            pick=g
        else:
            rng=np.random.default_rng(seed+int(snr)*101)
            idx=np.sort(rng.choice(len(g),size=per_snr,replace=False))
            pick=g.iloc[idx]
        rows.append(pick)
    return pd.concat(rows,ignore_index=True).sort_values(["target_snr_db","case_id"]).reset_index(drop=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--system",required=True,choices=VALID)
    ap.add_argument("--max-new",type=int,default=250)
    ap.add_argument("--per-snr",type=int,default=500)
    ap.add_argument("--snrs",type=float,nargs="+",default=[-20,-10,0,10])
    args=ap.parse_args()

    manifest=pd.read_csv(MANIFEST)
    requested=[float(x) for x in args.snrs]

    if SUBSET_FILE.exists():
        subset=pd.read_csv(SUBSET_FILE)
        existing_snrs=sorted(subset.target_snr_db.astype(float).unique().tolist())
        if existing_snrs!=sorted(requested):
            raise RuntimeError(
                f"Existing DNSMOS subset uses SNRs {existing_snrs}, requested {sorted(requested)}. "
                "Do not silently change the frozen perceptual subset."
            )
    else:
        subset=make_subset(manifest,requested,args.per_snr)
        subset.to_csv(SUBSET_FILE,index=False)

    stage=OUT/"audio"/args.system
    stage.mkdir(parents=True,exist_ok=True)

    pending=[]
    for _,r in subset.iterrows():
        dst=stage/f'{r["case_id"]}.wav'
        if not dst.exists():
            pending.append((r,dst))

    print(f"{args.system}: {len(subset)-len(pending)}/{len(subset)} exported",flush=True)
    if not pending: return 0

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=None
    if args.system!="Noisy":
        model,cp,ckpt=helper.build_and_load_model(args.system,PROJECT_ROOT,device)

    processed=0; t0=time.time()
    for r,dst in pending[:args.max_new]:
        noisy=helper.read_audio(r["noisy_mix_path"],helper.SR)
        if args.system=="Noisy":
            audio=noisy
        else:
            audio,_=enhance_chunked_standard(args.system,model,noisy,device,helper)

        if not np.isfinite(audio).all():
            raise RuntimeError(f"Non-finite audio for {r['case_id']}")

        sf.write(dst,audio,helper.SR,subtype="PCM_16")
        processed+=1

        if processed%25==0:
            print(f"{args.system}: exported {processed}/{args.max_new} this process | {(time.time()-t0)/60:.1f} min",flush=True)

        if processed%50==0:
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    print(f"{args.system}: process exported {processed} files",flush=True)
    return 0

if __name__=="__main__":
    raise SystemExit(main())