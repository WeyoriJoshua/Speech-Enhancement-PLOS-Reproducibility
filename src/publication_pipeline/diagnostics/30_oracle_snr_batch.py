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

PROJECT_ROOT = Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()
PACKAGE_ROOT=PROJECT_ROOT/"SPEECH_PUBLICATION_FINAL_PIPELINE"

for p in [PROJECT_ROOT, PACKAGE_ROOT/"diagnostics"]:
    if str(p) not in sys.path:
        sys.path.insert(0,str(p))

import ood_eval_common_7snr as helper
from publication_common import atomic_save_csv, crossfade_weights

MANIFEST=PROJECT_ROOT/"ood_librispeech_dns"/"manifests"/"librispeech_dns_ood_frozen.csv"
OUT=PROJECT_ROOT/"outputs"/"ood_librispeech_dns_7snr_oracle_snr"
OUT.mkdir(parents=True,exist_ok=True)

CHUNK_SEC=2.56
OVERLAP_SEC=0.64

@torch.inference_mode()
def enhance_a3_oracle(model,noisy_np,oracle_snr_db,device):
    sr=helper.SR
    chunk_samples=int(round(CHUNK_SEC*sr))
    overlap_samples=int(round(OVERLAP_SEC*sr))
    hop=chunk_samples-overlap_samples

    noisy_np=np.asarray(noisy_np,dtype=np.float32)
    n=len(noisy_np)
    out=np.zeros(n,dtype=np.float64)
    wsum=np.zeros(n,dtype=np.float64)
    estimated=[]
    estimated_weights=[]

    oracle=torch.tensor([float(oracle_snr_db)],dtype=torch.float32,device=device)

    for start in range(0,n,hop):
        end=min(start+chunk_samples,n)
        actual=end-start
        chunk=noisy_np[start:end]
        if actual<chunk_samples:
            padded=np.zeros(chunk_samples,dtype=np.float32)
            padded[:actual]=chunk
            chunk=padded

        x=torch.from_numpy(chunk).unsqueeze(0).to(device)
        noisy_spec=helper.stft_complex(x)

        result=model(
            noisy_spec,
            conditioning_snr_db=oracle
        )

        enhanced=helper.istft_complex(
            result["enhanced_spec"],
            length=len(chunk)
        ).squeeze(0).cpu().numpy().astype(np.float32)[:actual]

        w=crossfade_weights(actual,overlap_samples,start>0,end<n)
        out[start:end]+=enhanced.astype(np.float64)*w
        wsum[start:end]+=w

        if "snr_hat_db" in result:
            sh=float(result["snr_hat_db"].detach().cpu().reshape(-1)[0])
            if np.isfinite(sh):
                estimated.append(sh)
                estimated_weights.append(float(actual))

    if np.any(wsum<=1e-12):
        raise RuntimeError("Zero overlap-add weight")

    y=(out/wsum).astype(np.float32)
    diag={}
    if estimated:
        diag["snr_hat_db"]=float(np.average(estimated,weights=estimated_weights))
    return y,diag

def write_status(payload):
    (OUT/"A3_ORACLE_CURRENT_STATUS.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--max-new",type=int,default=250)
    ap.add_argument("--save-every",type=int,default=5)
    args=ap.parse_args()

    torch.set_num_threads(1)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass

    manifest=pd.read_csv(MANIFEST)
    result_file=OUT/"A3_ORACLE.csv"

    existing=pd.read_csv(result_file) if result_file.exists() else pd.DataFrame()
    if len(existing):
        existing=existing.drop_duplicates("case_id",keep="last").reset_index(drop=True)
    done=set(existing["case_id"].astype(str)) if len(existing) else set()
    pending=manifest[~manifest["case_id"].astype(str).isin(done)].copy()

    print(f"A3_ORACLE: {len(done)}/{len(manifest)} complete",flush=True)
    if len(pending)==0:
        return 0

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model,cp,ckpt=helper.build_and_load_model("A3",PROJECT_ROOT,device)

    buf=[]
    processed=0
    t0=time.time()

    for _,row in pending.head(args.max_new).iterrows():
        cid=str(row["case_id"])
        oracle_snr=float(row["realized_snr_db"])

        write_status({
            "status":"PROCESSING",
            "case_id":cid,
            "oracle_snr_db":oracle_snr,
            "completed_before_case":len(done)+len(buf)
        })

        clean=helper.read_audio(row["clean_ref_path"],helper.SR)
        noisy=helper.read_audio(row["noisy_mix_path"],helper.SR)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ti=time.perf_counter()
        enhanced,diag=enhance_a3_oracle(model,noisy,oracle_snr,device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        infer_sec=time.perf_counter()-ti

        metrics=helper.compute_metrics(clean,enhanced)
        dur=len(clean)/helper.SR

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
            "conditioning_mode":"oracle_realized_snr",
            "conditioning_snr_db":oracle_snr
        }
        rec.update(diag)
        buf.append(rec)
        processed+=1

        if len(buf)>=args.save_every:
            add=pd.DataFrame(buf)
            existing=pd.concat([existing,add],ignore_index=True).drop_duplicates("case_id",keep="last").reset_index(drop=True)
            atomic_save_csv(existing,result_file)
            done.update(add["case_id"].astype(str))
            buf=[]

        if processed%25==0:
            print(f"A3_ORACLE: {len(done)+len(buf)}/{len(manifest)} | {processed}/{args.max_new} this process | {(time.time()-t0)/60:.1f} min",flush=True)

        if processed%50==0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if buf:
        add=pd.DataFrame(buf)
        existing=pd.concat([existing,add],ignore_index=True).drop_duplicates("case_id",keep="last").reset_index(drop=True)
        atomic_save_csv(existing,result_file)

    final=len(pd.read_csv(result_file,usecols=["case_id"]))
    write_status({"status":"COMPLETE" if final==len(manifest) else "BATCH_COMPLETE","completed":final,"total":len(manifest)})
    print(f"A3_ORACLE process complete: {final}/{len(manifest)}",flush=True)
    return 0

if __name__=="__main__":
    raise SystemExit(main())