import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("NUMEXPR_NUM_THREADS","1")

import argparse, gc, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT=Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0,str(PROJECT_ROOT))

from ood_eval_common_7snr import read_audio, compute_metrics, build_and_load_model, enhance_with_model, SR

MANIFEST_FILE=PROJECT_ROOT/"ood_librispeech_dns"/"manifests"/"librispeech_dns_ood_frozen.csv"
OLD_RESULTS_ROOT=PROJECT_ROOT/"outputs"/"ood_librispeech_dns_7snr"
RESULTS_ROOT=PROJECT_ROOT/"outputs"/"ood_librispeech_dns_7snr_chunked256"
RESULTS_ROOT.mkdir(parents=True,exist_ok=True)

CHUNK_SAMPLES=int(round(2.56*SR))
OVERLAP_SAMPLES=int(round(0.64*SR))
HOP_SAMPLES=CHUNK_SAMPLES-OVERLAP_SAMPLES
EXPECTED_SNRS=[-20,-15,-10,-5,0,5,10]

def atomic_save_csv(df,path):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    df.to_csv(tmp,index=False)
    os.replace(tmp,path)

def crossfade_weights(length,overlap,has_left,has_right):
    w=np.ones(length,dtype=np.float32)
    ov=min(overlap,length)
    if ov<=0:
        return w
    ramp=np.arange(ov,dtype=np.float32)/float(ov)
    if has_left:
        w[:ov]*=ramp
    if has_right:
        w[-ov:]*=1.0-ramp
    return w

@torch.inference_mode()
def enhance_chunked(model_name,model,noisy_np,device):
    noisy_np=np.asarray(noisy_np,dtype=np.float32)
    n=len(noisy_np)
    output=np.zeros(n,dtype=np.float64)
    weight_sum=np.zeros(n,dtype=np.float64)
    snr_values=[]
    snr_weights=[]
    for start in range(0,n,HOP_SAMPLES):
        end=min(start+CHUNK_SAMPLES,n)
        actual_len=end-start
        chunk=noisy_np[start:end]
        if actual_len<CHUNK_SAMPLES:
            padded=np.zeros(CHUNK_SAMPLES,dtype=np.float32)
            padded[:actual_len]=chunk
            chunk=padded
        enhanced,diag=enhance_with_model(model_name,model,chunk,device)
        enhanced=np.asarray(enhanced[:actual_len],dtype=np.float32)
        if not np.isfinite(enhanced).all():
            raise RuntimeError(f"Non-finite enhanced waveform for {model_name}")
        w=crossfade_weights(actual_len,OVERLAP_SAMPLES,start>0,end<n)
        output[start:end]+=enhanced.astype(np.float64)*w
        weight_sum[start:end]+=w
        if "snr_hat_db" in diag and np.isfinite(diag["snr_hat_db"]):
            snr_values.append(float(diag["snr_hat_db"]))
            snr_weights.append(float(actual_len))
    if np.any(weight_sum<=1e-12):
        raise RuntimeError("Zero overlap-add weight")
    enhanced=(output/weight_sum).astype(np.float32)
    diagnostics={}
    if snr_values:
        diagnostics["snr_hat_db"]=float(np.average(np.asarray(snr_values),weights=np.asarray(snr_weights)))
    return enhanced,diagnostics

def write_status(model,payload):
    (RESULTS_ROOT/f"{model}_CURRENT_STATUS.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",required=True,choices=["A0","A1","A2","A3","A4","A5"])
    parser.add_argument("--max-new",type=int,default=250)
    parser.add_argument("--save-every",type=int,default=5)
    args=parser.parse_args()

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    manifest=pd.read_csv(MANIFEST_FILE)
    assert manifest["case_id"].is_unique
    snrs=sorted(manifest["target_snr_db"].astype(float).unique().tolist())
    assert snrs==[float(x) for x in EXPECTED_SNRS]

    src_noisy=OLD_RESULTS_ROOT/"Noisy.csv"
    dst_noisy=RESULTS_ROOT/"Noisy.csv"
    if not dst_noisy.exists():
        noisy_df=pd.read_csv(src_noisy)
        assert len(noisy_df)==len(manifest)
        atomic_save_csv(noisy_df,dst_noisy)

    result_file=RESULTS_ROOT/f"{args.model}.csv"
    existing=pd.read_csv(result_file) if result_file.exists() else pd.DataFrame()
    if len(existing):
        existing=existing.drop_duplicates("case_id",keep="last").reset_index(drop=True)
    done=set(existing["case_id"].astype(str)) if len(existing) else set()
    pending=manifest[~manifest["case_id"].astype(str).isin(done)].copy()

    print(f"{args.model}: {len(done)}/{len(manifest)} complete; {len(pending)} pending",flush=True)
    if len(pending)==0:
        write_status(args.model,{"status":"COMPLETE","completed":len(done),"total":len(manifest)})
        return 0

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:",device,flush=True)
    model,cp,ckpt=build_and_load_model(args.model,PROJECT_ROOT,device)

    buffer=[]
    processed=0
    tstart=time.time()

    for _,row in pending.head(args.max_new).iterrows():
        cid=str(row["case_id"])
        write_status(args.model,{
            "status":"PROCESSING",
            "case_id":cid,
            "utt_id":str(row["utt_id"]),
            "target_snr_db":float(row["target_snr_db"]),
            "duration_sec":float(row["duration_sec"]),
            "completed_before_case":len(done)+len(buffer)
        })

        clean=read_audio(row["clean_ref_path"],SR)
        noisy=read_audio(row["noisy_mix_path"],SR)
        if not np.isfinite(clean).all() or not np.isfinite(noisy).all():
            raise RuntimeError(f"Non-finite input for {cid}")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0=time.perf_counter()
        enhanced,diag=enhance_chunked(args.model,model,noisy,device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        infer_sec=time.perf_counter()-t0

        if not np.isfinite(enhanced).all():
            raise RuntimeError(f"Non-finite enhanced waveform before metrics: {cid}")

        metrics=compute_metrics(clean,enhanced)
        dur=len(clean)/SR
        rec={
            "case_id":cid,
            "utt_id":row["utt_id"],
            "speaker_id":row["speaker_id"],
            "target_snr_db":row["target_snr_db"],
            "realized_snr_db":row["realized_snr_db"],
            **metrics,
            "inference_time_sec":infer_sec,
            "duration_sec":dur,
            "rtf":infer_sec/max(dur,1e-8),
            "inference_protocol":"chunked_2.56s_overlap_0.64s"
        }
        rec.update(diag)
        buffer.append(rec)
        processed+=1

        if len(buffer)>=args.save_every:
            add=pd.DataFrame(buffer)
            existing=pd.concat([existing,add],ignore_index=True).drop_duplicates("case_id",keep="last").reset_index(drop=True)
            atomic_save_csv(existing,result_file)
            done.update(add["case_id"].astype(str))
            buffer=[]

        if processed%25==0:
            print(f"{args.model}: {len(done)+len(buffer)}/{len(manifest)} total | {processed}/{args.max_new} this process | {(time.time()-tstart)/60:.1f} min",flush=True)

        if processed%50==0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if buffer:
        add=pd.DataFrame(buffer)
        existing=pd.concat([existing,add],ignore_index=True).drop_duplicates("case_id",keep="last").reset_index(drop=True)
        atomic_save_csv(existing,result_file)
        done.update(add["case_id"].astype(str))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    final_count=len(pd.read_csv(result_file,usecols=["case_id"]))
    status="COMPLETE" if final_count==len(manifest) else "BATCH_COMPLETE"
    write_status(args.model,{"status":status,"completed":final_count,"total":len(manifest),"processed_this_process":processed})
    print(f"{args.model}: process finished cleanly. {final_count}/{len(manifest)} complete.",flush=True)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
