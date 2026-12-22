import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("NUMEXPR_NUM_THREADS","1")

import argparse, gc, sys, time, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()
PKG=PROJECT_ROOT/"SPEECH_PUBLICATION_FINAL_PIPELINE"
for p in [PROJECT_ROOT,PKG/"diagnostics"]:
    if str(p) not in sys.path:
        sys.path.insert(0,str(p))

import ood_eval_common_7snr as helper
from publication_common import atomic_save_csv, enhance_chunked_standard

MANIFEST=PROJECT_ROOT/"ood_librispeech_dns"/"manifests"/"librispeech_dns_ood_frozen.csv"

def extract_generator_state(ckpt):
    if isinstance(ckpt,dict):
        for key in ("generator","model","state_dict","model_state_dict"):
            if key in ckpt and isinstance(ckpt[key],dict):
                return ckpt[key]
        if ckpt and all(torch.is_tensor(v) for v in ckpt.values()):
            return ckpt
    raise KeyError("Cannot identify generator/model state dictionary.")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--name",default="A4M")
    ap.add_argument("--checkpoint",required=True)
    ap.add_argument("--max-new",type=int,default=250)
    ap.add_argument("--save-every",type=int,default=5)
    args=ap.parse_args()

    cp=Path(args.checkpoint)
    if not cp.exists():
        raise FileNotFoundError(cp)

    out=PROJECT_ROOT/"outputs"/"ood_custom_controls"
    out.mkdir(parents=True,exist_ok=True)
    result_file=out/f"{args.name}.csv"
    status_file=out/f"{args.name}_CURRENT_STATUS.json"

    manifest=pd.read_csv(MANIFEST)
    existing=pd.read_csv(result_file) if result_file.exists() else pd.DataFrame()
    if len(existing):
        existing=existing.drop_duplicates("case_id",keep="last").reset_index(drop=True)
    done=set(existing["case_id"].astype(str)) if len(existing) else set()
    pending=manifest[~manifest["case_id"].astype(str).isin(done)].copy()

    print(f"{args.name}: {len(done)}/{len(manifest)} complete",flush=True)
    if len(pending)==0:
        return 0

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=helper.SNRConditionedContextualPhaseAwareUNet().to(device)
    ckpt=torch.load(cp,map_location=device)
    state=extract_generator_state(ckpt)
    if state and all(str(k).startswith("module.") for k in state):
        state={str(k)[7:]:v for k,v in state.items()}
    model.load_state_dict(state,strict=True)
    model.eval()

    buf=[]; processed=0; start=time.time()

    for _,row in pending.head(args.max_new).iterrows():
        cid=str(row["case_id"])
        status_file.write_text(json.dumps({
            "status":"PROCESSING","name":args.name,"case_id":cid,
            "completed_before_case":len(done)+len(buf)
        },indent=2),encoding="utf-8")

        clean=helper.read_audio(row["clean_ref_path"],helper.SR)
        noisy=helper.read_audio(row["noisy_mix_path"],helper.SR)

        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0=time.perf_counter()
        enhanced,diag=enhance_chunked_standard("A4",model,noisy,device,helper)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        infer=time.perf_counter()-t0

        metrics=helper.compute_metrics(clean,enhanced)
        dur=len(clean)/helper.SR
        rec={
            "case_id":cid,"utt_id":row["utt_id"],"speaker_id":row["speaker_id"],
            "target_snr_db":row["target_snr_db"],"realized_snr_db":row["realized_snr_db"],
            **metrics,"inference_time_sec":infer,"duration_sec":dur,
            "rtf":infer/max(dur,1e-8),"inference_protocol":"chunked_2.56s_overlap_0.64s",
            "checkpoint":str(cp)
        }
        rec.update(diag)
        buf.append(rec); processed+=1

        if len(buf)>=args.save_every:
            add=pd.DataFrame(buf)
            existing=pd.concat([existing,add],ignore_index=True).drop_duplicates("case_id",keep="last").reset_index(drop=True)
            atomic_save_csv(existing,result_file)
            done.update(add["case_id"].astype(str)); buf=[]

        if processed%25==0:
            print(f"{args.name}: {len(done)+len(buf)}/{len(manifest)} | {processed}/{args.max_new} this process | {(time.time()-start)/60:.1f} min",flush=True)

        if processed%50==0:
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    if buf:
        add=pd.DataFrame(buf)
        existing=pd.concat([existing,add],ignore_index=True).drop_duplicates("case_id",keep="last").reset_index(drop=True)
        atomic_save_csv(existing,result_file)

    final=len(pd.read_csv(result_file,usecols=["case_id"]))
    status_file.write_text(json.dumps({
        "status":"COMPLETE" if final==len(manifest) else "BATCH_COMPLETE",
        "completed":final,"total":len(manifest)
    },indent=2),encoding="utf-8")

    print(f"{args.name}: {final}/{len(manifest)}",flush=True)
    return 0

if __name__=="__main__":
    raise SystemExit(main())