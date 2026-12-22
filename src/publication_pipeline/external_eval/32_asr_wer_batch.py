import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("NUMEXPR_NUM_THREADS","1")

import argparse, gc, sys, time, re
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
LIBRISPEECH_ROOT=PROJECT_ROOT/"test-clean"/"LibriSpeech"/"test-clean"
OUT=PROJECT_ROOT/"outputs"/"asr_wer_7snr"
OUT.mkdir(parents=True,exist_ok=True)

VALID_SYSTEMS=["Noisy","A0","A2","A3","A5"]

def normalize_text(s):
    s=s.upper()
    s=re.sub(r"[^A-Z' ]+"," ",s)
    s=re.sub(r"\s+"," ",s).strip()
    return s

def load_transcripts():
    refs={}
    for p in LIBRISPEECH_ROOT.rglob("*.trans.txt"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            utt,text=line.split(" ",1)
            refs[utt]=normalize_text(text)
    return refs

def edit_counts(ref_words,hyp_words):
    n,m=len(ref_words),len(hyp_words)
    dp=[[(0,0,0,0) for _ in range(m+1)] for __ in range(n+1)]
    for i in range(1,n+1): dp[i][0]=(i,i,0,0)
    for j in range(1,m+1): dp[0][j]=(j,0,j,0)
    for i in range(1,n+1):
        for j in range(1,m+1):
            if ref_words[i-1]==hyp_words[j-1]:
                dp[i][j]=dp[i-1][j-1]
            else:
                cand=[
                    (dp[i-1][j][0]+1,dp[i-1][j][1]+1,dp[i-1][j][2],dp[i-1][j][3]), # deletion
                    (dp[i][j-1][0]+1,dp[i][j-1][1],dp[i][j-1][2]+1,dp[i][j-1][3]), # insertion
                    (dp[i-1][j-1][0]+1,dp[i-1][j-1][1],dp[i-1][j-1][2],dp[i-1][j-1][3]+1), # substitution
                ]
                dp[i][j]=min(cand,key=lambda x:x[0])
    _,d,i,s=dp[n][m]
    return d,i,s

class GreedyCTC:
    def __init__(self,labels):
        self.labels=labels
        self.blank=0
    def __call__(self,emission):
        ids=torch.argmax(emission,dim=-1)
        ids=torch.unique_consecutive(ids)
        tokens=[self.labels[int(i)] for i in ids if int(i)!=self.blank]
        return normalize_text("".join(tokens).replace("|"," "))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--system",required=True,choices=VALID_SYSTEMS)
    ap.add_argument("--max-new",type=int,default=250)
    ap.add_argument("--save-every",type=int,default=5)
    ap.add_argument("--asr-device",choices=["auto","cpu","cuda"],default="auto")
    args=ap.parse_args()

    try:
        import torchaudio
    except Exception as e:
        raise RuntimeError(
            "torchaudio is required. For the frozen PyTorch 2.5.1+cu121 environment, "
            "install a matching torchaudio build before running this script."
        ) from e

    torch.set_num_threads(1)
    refs=load_transcripts()
    manifest=pd.read_csv(MANIFEST)

    result_file=OUT/f"{args.system}.csv"
    existing=pd.read_csv(result_file) if result_file.exists() else pd.DataFrame()
    if len(existing):
        existing=existing.drop_duplicates("case_id",keep="last").reset_index(drop=True)
    done=set(existing["case_id"].astype(str)) if len(existing) else set()
    pending=manifest[~manifest["case_id"].astype(str).isin(done)].copy()

    if len(pending)==0:
        print(args.system,"ASR WER complete")
        return 0

    if args.asr_device=="auto":
        asr_device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        asr_device=torch.device(args.asr_device)

    enhance_device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle=torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    assert bundle.sample_rate==helper.SR
    asr_model=bundle.get_model().to(asr_device).eval()
    decoder=GreedyCTC(bundle.get_labels())

    enhancer=None
    if args.system!="Noisy":
        enhancer,cp,ckpt=helper.build_and_load_model(args.system,PROJECT_ROOT,enhance_device)

    buf=[]; processed=0; started=time.time()

    for _,row in pending.head(args.max_new).iterrows():
        cid=str(row["case_id"])
        utt=str(row["utt_id"])
        if utt not in refs:
            raise KeyError(f"Transcript missing for {utt}")

        noisy=helper.read_audio(row["noisy_mix_path"],helper.SR)

        if args.system=="Noisy":
            audio=noisy
        else:
            audio,_=enhance_chunked_standard(args.system,enhancer,noisy,enhance_device,helper)

        wav=torch.from_numpy(np.asarray(audio,dtype=np.float32)).unsqueeze(0).to(asr_device)

        with torch.inference_mode():
            emission,_=asr_model(wav)

        hyp=decoder(emission[0].cpu())
        ref=refs[utt]
        rw=ref.split(); hw=hyp.split()
        d,i,s=edit_counts(rw,hw)
        errors=d+i+s
        wer=errors/max(len(rw),1)

        buf.append({
            "case_id":cid,"utt_id":utt,"speaker_id":row["speaker_id"],
            "target_snr_db":row["target_snr_db"],
            "reference":ref,"hypothesis":hyp,
            "ref_words":len(rw),"deletions":d,"insertions":i,"substitutions":s,
            "word_errors":errors,"utterance_wer":wer,
            "asr_model":"torchaudio.WAV2VEC2_ASR_BASE_960H"
        })
        processed+=1

        if len(buf)>=args.save_every:
            add=pd.DataFrame(buf)
            existing=pd.concat([existing,add],ignore_index=True).drop_duplicates("case_id",keep="last").reset_index(drop=True)
            atomic_save_csv(existing,result_file)
            done.update(add.case_id.astype(str)); buf=[]

        if processed%25==0:
            print(f"{args.system}: {len(done)+len(buf)}/{len(manifest)} | {processed}/{args.max_new} this process | {(time.time()-started)/60:.1f} min",flush=True)

        if processed%50==0:
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    if buf:
        existing=pd.concat([existing,pd.DataFrame(buf)],ignore_index=True).drop_duplicates("case_id",keep="last").reset_index(drop=True)
        atomic_save_csv(existing,result_file)

    final=pd.read_csv(result_file)
    summary=[]
    for snr,g in final.groupby("target_snr_db"):
        summary.append({
            "system":args.system,"target_snr_db":float(snr),"n":len(g),
            "corpus_wer":float(g.word_errors.sum()/g.ref_words.sum())
        })
    pd.DataFrame(summary).to_csv(OUT/f"{args.system}_summary_by_snr.csv",index=False)

    print(f"{args.system}: ASR batch complete {len(final)}/{len(manifest)}")
    return 0

if __name__=="__main__":
    raise SystemExit(main())