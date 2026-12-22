import os
import argparse, os
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()
import sys
if str(PROJECT_ROOT) not in sys.path:sys.path.insert(0,str(PROJECT_ROOT))
import ood_eval_common_7snr as helper

MANIFEST=PROJECT_ROOT/"ood_librispeech_dns"/"manifests"/"librispeech_dns_ood_frozen.csv"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--name",required=True)
    ap.add_argument("--provenance",required=True,choices=["OFFICIAL_CKPT","LOCAL_RETRAIN","OFFICIAL_CKPT_EXTERNAL_PLATFORM"])
    ap.add_argument("--enhanced-dir",required=True)
    ap.add_argument("--glob",default="*.wav")
    args=ap.parse_args()

    enhanced_dir=Path(args.enhanced_dir)
    if not enhanced_dir.exists():raise FileNotFoundError(enhanced_dir)

    manifest=pd.read_csv(MANIFEST).set_index("case_id",drop=False)
    outputs={}
    for p in enhanced_dir.rglob(args.glob):
        outputs[p.stem]=p

    common=sorted(set(manifest.index)&set(outputs))
    if not common:raise RuntimeError("No output filenames match frozen case_id values.")

    rows=[]
    for i,cid in enumerate(common,1):
        r=manifest.loc[cid]
        clean=helper.read_audio(r.clean_ref_path,helper.SR)
        enhanced=helper.read_audio(outputs[cid],helper.SR)
        metrics=helper.compute_metrics(clean,enhanced)
        rows.append({
            "case_id":cid,"utt_id":r.utt_id,"speaker_id":r.speaker_id,
            "target_snr_db":r.target_snr_db,"realized_snr_db":r.realized_snr_db,
            **metrics,"baseline":args.name,"provenance":args.provenance,
            "enhanced_path":str(outputs[cid])
        })
        if i%250==0:print(i,"/",len(common))

    out=PROJECT_ROOT/"outputs"/"external_baselines"/args.name.replace(" ","_")
    out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows)
    df.to_csv(out/f"{args.name.replace(' ','_')}.csv",index=False)

    summary=(df.groupby("target_snr_db")[["pesq","stoi","estoi","si_sdr","snr_ref"]]
             .agg(["mean","std","count"]).reset_index())
    summary.to_csv(out/"summary_by_snr.csv",index=False)
    print(summary.to_string(index=False))
    print("\nCoverage:",len(df),"/",len(manifest))
    if len(df)!=len(manifest):
        print("WARNING: This is not full frozen-set coverage. Do not present it as a full-set paired baseline.")

if __name__=="__main__":
    main()