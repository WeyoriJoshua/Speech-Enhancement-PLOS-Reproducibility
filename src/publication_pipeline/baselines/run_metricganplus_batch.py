import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("NUMEXPR_NUM_THREADS","1")

import argparse, sys, gc, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0,str(PROJECT_ROOT))

import ood_eval_common_7snr as helper

MANIFEST=PROJECT_ROOT/"ood_librispeech_dns"/"manifests"/"librispeech_dns_ood_frozen.csv"
OUT=PROJECT_ROOT/"outputs"/"external_baselines"/"MetricGANplus"
OUT.mkdir(parents=True,exist_ok=True)
RESULT=OUT/"MetricGANplus.csv"

def atomic(df,path):
    tmp=Path(str(path)+".tmp")
    df.to_csv(tmp,index=False)
    os.replace(tmp,path)

def load_model():
    try:
        from speechbrain.inference.enhancement import SpectralMaskEnhancement
    except Exception:
        from speechbrain.pretrained import SpectralMaskEnhancement

    return SpectralMaskEnhancement.from_hparams(
        source="speechbrain/metricgan-plus-voicebank",
        savedir=str(PROJECT_ROOT/"external_models"/"metricgan_plus_voicebank")
    )

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--max-new",type=int,default=250)
    ap.add_argument("--save-every",type=int,default=5)
    args=ap.parse_args()

    manifest=pd.read_csv(MANIFEST)
    existing=pd.read_csv(RESULT) if RESULT.exists() else pd.DataFrame()
    if len(existing):
        existing=existing.drop_duplicates("case_id",keep="last").reset_index(drop=True)
    done=set(existing.case_id.astype(str)) if len(existing) else set()
    pending=manifest[~manifest.case_id.astype(str).isin(done)].copy()

    print(f"MetricGAN+: {len(done)}/{len(manifest)}",flush=True)
    if len(pending)==0:return 0

    model=load_model()
    buf=[]; processed=0; started=time.time()

    for _,r in pending.head(args.max_new).iterrows():
        cid=str(r.case_id)
        clean=helper.read_audio(r.clean_ref_path,helper.SR)

        # SpeechBrain handles file loading/resampling internally.
        enhanced=model.enhance_file(str(r.noisy_mix_path))
        if torch.is_tensor(enhanced):
            enhanced=enhanced.detach().cpu().numpy()
        enhanced=np.asarray(enhanced,dtype=np.float32).squeeze()

        # Align to reference length.
        if len(enhanced)<len(clean):
            enhanced=np.pad(enhanced,(0,len(clean)-len(enhanced)))
        enhanced=enhanced[:len(clean)]

        metrics=helper.compute_metrics(clean,enhanced)
        buf.append({
            "case_id":cid,"utt_id":r.utt_id,"speaker_id":r.speaker_id,
            "target_snr_db":r.target_snr_db,"realized_snr_db":r.realized_snr_db,
            **metrics,
            "baseline":"MetricGAN+",
            "provenance":"OFFICIAL_CKPT",
            "source":"speechbrain/metricgan-plus-voicebank"
        })
        processed+=1

        if len(buf)>=args.save_every:
            add=pd.DataFrame(buf)
            existing=pd.concat([existing,add],ignore_index=True).drop_duplicates("case_id",keep="last").reset_index(drop=True)
            atomic(existing,RESULT)
            done.update(add.case_id.astype(str));buf=[]

        if processed%25==0:
            print(f"MetricGAN+: {len(done)+len(buf)}/{len(manifest)} | {processed}/{args.max_new} this process | {(time.time()-started)/60:.1f} min",flush=True)

        if processed%50==0:
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()

    if buf:
        existing=pd.concat([existing,pd.DataFrame(buf)],ignore_index=True).drop_duplicates("case_id",keep="last").reset_index(drop=True)
        atomic(existing,RESULT)

    print("MetricGAN+ batch complete:",len(pd.read_csv(RESULT)))
    return 0

if __name__=="__main__":
    raise SystemExit(main())