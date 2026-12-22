import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("NUMEXPR_NUM_THREADS","1")

import argparse, sys, gc, time, json
from pathlib import Path
import pandas as pd
import torch

PROJECT_ROOT = Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()
PKG=PROJECT_ROOT/"SPEECH_PUBLICATION_FINAL_PIPELINE"
for p in [PROJECT_ROOT,PKG/"diagnostics"]:
    if str(p) not in sys.path:sys.path.insert(0,str(p))

import ood_eval_common_7snr as helper
from publication_common import atomic_save_csv, enhance_chunked_standard

MANIFEST=PROJECT_ROOT/"ood_librispeech_dns"/"manifests"/"librispeech_dns_ood_frozen.csv"
OUT=PROJECT_ROOT/"outputs"/"ood_multiseed"
OUT.mkdir(parents=True,exist_ok=True)

TOKENS={
    "A0":"a0_voicebank",
    "A2":"a2_contextual_phaseaware",
    "A3":"a3_snr_conditioned",
    "A5":"a5_snr_adaptive_adversarial",
}

def make_model(system,device):
    if system=="A0":return helper.MagnitudeUNet().to(device)
    if system=="A2":return helper.ContextualPhaseAwareUNet().to(device)
    return helper.SNRConditionedContextualPhaseAwareUNet().to(device)

def state_from_checkpoint(ckpt,system):
    if not isinstance(ckpt,dict):return ckpt
    if system=="A5" and "generator" in ckpt:return ckpt["generator"]
    for k in ("model","generator","state_dict","model_state_dict"):
        if k in ckpt and isinstance(ckpt[k],dict):return ckpt[k]
    if ckpt and all(torch.is_tensor(v) for v in ckpt.values()):return ckpt
    raise KeyError("Cannot find model state.")

def expected_checkpoint(system,seed):
    token=TOKENS[system]
    return PROJECT_ROOT/"outputs"/f"{token}_seed{seed}"/"best.pt"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--system",required=True,choices=list(TOKENS))
    ap.add_argument("--seed",required=True,type=int)
    ap.add_argument("--checkpoint",default=None)
    ap.add_argument("--max-new",type=int,default=250)
    ap.add_argument("--save-every",type=int,default=5)
    args=ap.parse_args()

    cp=Path(args.checkpoint) if args.checkpoint else expected_checkpoint(args.system,args.seed)
    if not cp.exists():raise FileNotFoundError(f"Checkpoint missing: {cp}")

    result_file=OUT/f"{args.system}_seed{args.seed}.csv"
    status_file=OUT/f"{args.system}_seed{args.seed}_STATUS.json"
    manifest=pd.read_csv(MANIFEST)

    existing=pd.read_csv(result_file) if result_file.exists() else pd.DataFrame()
    if len(existing):existing=existing.drop_duplicates("case_id",keep="last").reset_index(drop=True)
    done=set(existing.case_id.astype(str)) if len(existing) else set()
    pending=manifest[~manifest.case_id.astype(str).isin(done)].copy()

    if len(pending)==0:
        print("Already complete");return 0

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=make_model(args.system,device)
    ckpt=torch.load(cp,map_location=device)
    state=state_from_checkpoint(ckpt,args.system)
    if state and all(str(k).startswith("module.") for k in state):
        state={str(k)[7:]:v for k,v in state.items()}
    model.load_state_dict(state,strict=True);model.eval()

    buf=[];processed=0;started=time.time()
    for _,r in pending.head(args.max_new).iterrows():
        cid=str(r.case_id)
        status_file.write_text(json.dumps({
            "status":"PROCESSING","case_id":cid,"system":args.system,"seed":args.seed,
            "completed_before_case":len(done)+len(buf)
        },indent=2),encoding="utf-8")

        clean=helper.read_audio(r.clean_ref_path,helper.SR)
        noisy=helper.read_audio(r.noisy_mix_path,helper.SR)

        if torch.cuda.is_available():torch.cuda.synchronize()
        t0=time.perf_counter()
        enhanced,diag=enhance_chunked_standard(args.system,model,noisy,device,helper)
        if torch.cuda.is_available():torch.cuda.synchronize()
        sec=time.perf_counter()-t0

        metrics=helper.compute_metrics(clean,enhanced)
        dur=len(clean)/helper.SR
        rec={
            "case_id":cid,"utt_id":r.utt_id,"speaker_id":r.speaker_id,
            "target_snr_db":r.target_snr_db,"realized_snr_db":r.realized_snr_db,
            **metrics,"duration_sec":dur,"inference_time_sec":sec,
            "rtf":sec/max(dur,1e-8),"system":args.system,"seed":args.seed,
            "checkpoint":str(cp)
        }
        rec.update(diag);buf.append(rec);processed+=1

        if len(buf)>=args.save_every:
            add=pd.DataFrame(buf)
            existing=pd.concat([existing,add],ignore_index=True).drop_duplicates("case_id",keep="last").reset_index(drop=True)
            atomic_save_csv(existing,result_file);done.update(add.case_id.astype(str));buf=[]

        if processed%25==0:
            print(f"{args.system} seed{args.seed}: {len(done)+len(buf)}/{len(manifest)} | {(time.time()-started)/60:.1f} min",flush=True)

        if processed%50==0:
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()

    if buf:
        existing=pd.concat([existing,pd.DataFrame(buf)],ignore_index=True).drop_duplicates("case_id",keep="last").reset_index(drop=True)
        atomic_save_csv(existing,result_file)

    final=len(pd.read_csv(result_file,usecols=["case_id"]))
    status_file.write_text(json.dumps({
        "status":"COMPLETE" if final==len(manifest) else "BATCH_COMPLETE",
        "completed":final,"total":len(manifest)
    },indent=2),encoding="utf-8")
    return 0

if __name__=="__main__":
    raise SystemExit(main())