import os
import argparse, sys, time, tempfile, os, gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()
PKG=PROJECT_ROOT/"SPEECH_PUBLICATION_FINAL_PIPELINE"
for p in [PROJECT_ROOT,PKG/"diagnostics"]:
    if str(p) not in sys.path: sys.path.insert(0,str(p))

import ood_eval_common_7snr as helper
from publication_common import enhance_chunked_standard

MANIFEST=PROJECT_ROOT/"ood_librispeech_dns"/"manifests"/"librispeech_dns_ood_frozen.csv"
OUT=PROJECT_ROOT/"outputs"/"efficiency_final"
OUT.mkdir(parents=True,exist_ok=True)

SYSTEMS=["A0","A1","A2","A3","A4","A5"]

def benchmark_system(name,df,n_cases=100):
    rows=[]
    cp=helper.resolve_checkpoint(PROJECT_ROOT,name)

    # Deterministic same-case subset, spread across SNRs.
    subset=(df.sort_values(["target_snr_db","case_id"])
              .groupby("target_snr_db",group_keys=False)
              .head(max(1,n_cases//7))
              .head(n_cases))

    for dev_name in ["cpu"]+(["cuda"] if torch.cuda.is_available() else []):
        device=torch.device(dev_name)
        model,cp2,ckpt=helper.build_and_load_model(name,PROJECT_ROOT,device)
        params=sum(p.numel() for p in model.parameters())
        param_bytes=sum(p.numel()*p.element_size() for p in model.parameters())

        # Warm-up on first selected case.
        r=subset.iloc[0]
        noisy=helper.read_audio(r.noisy_mix_path,helper.SR)
        for _ in range(2):
            enhance_chunked_standard(name,model,noisy,device,helper)

        rtfs=[]; latencies=[]; peaks=[]
        for _,r in subset.iterrows():
            noisy=helper.read_audio(r.noisy_mix_path,helper.SR)
            if device.type=="cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()

            t0=time.perf_counter()
            y,_=enhance_chunked_standard(name,model,noisy,device,helper)
            if device.type=="cuda": torch.cuda.synchronize()
            sec=time.perf_counter()-t0
            dur=len(noisy)/helper.SR
            latencies.append(sec)
            rtfs.append(sec/max(dur,1e-8))
            if device.type=="cuda":
                peaks.append(torch.cuda.max_memory_allocated()/1024**2)

        rows.append({
            "system":name,"device":dev_name,
            "inference_params":int(params),
            "parameter_memory_mb_fp32":param_bytes/1024**2,
            "checkpoint_file_mb":Path(cp).stat().st_size/1024**2,
            "n_cases":len(subset),
            "latency_sec_median":float(np.median(latencies)),
            "latency_sec_p95":float(np.quantile(latencies,.95)),
            "rtf_median":float(np.median(rtfs)),
            "rtf_p95":float(np.quantile(rtfs,.95)),
            "peak_cuda_allocated_mb_median":float(np.median(peaks)) if peaks else np.nan,
            "peak_cuda_allocated_mb_max":float(np.max(peaks)) if peaks else np.nan
        })

        del model; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    return rows

def profiled_flops(name):
    device=torch.device("cpu")
    model,cp,ckpt=helper.build_and_load_model(name,PROJECT_ROOT,device)
    # Standard 2.56-s chunk so all systems receive the same workload.
    x=np.zeros(int(round(2.56*helper.SR)),dtype=np.float32)

    try:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU],with_flops=True) as prof:
            helper.enhance_with_model(name,model,x,device)
        flops=sum((e.flops or 0) for e in prof.key_averages())
        return float(flops)
    except Exception as e:
        print(name,"FLOP profiler unavailable:",e)
        return np.nan
    finally:
        del model

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--n-cases",type=int,default=98)
    args=ap.parse_args()

    df=pd.read_csv(MANIFEST)
    rows=[]
    for name in SYSTEMS:
        print("Benchmarking",name)
        rows.extend(benchmark_system(name,df,args.n_cases))

    result=pd.DataFrame(rows)
    flop_rows=[]
    for name in SYSTEMS:
        flop_rows.append({"system":name,"profiled_flops_supported_ops_2p56s":profiled_flops(name)})
    flops=pd.DataFrame(flop_rows)

    result=result.merge(flops,on="system",how="left")
    result["profiled_gflops_supported_ops_2p56s"]=result["profiled_flops_supported_ops_2p56s"]/1e9
    result.to_csv(OUT/"efficiency_benchmark.csv",index=False)
    print(result.to_string(index=False))
    print("\nNOTE: profiler FLOPs count only operations for which PyTorch exposes FLOP formulas; report this limitation.")
    return 0

if __name__=="__main__":
    raise SystemExit(main())