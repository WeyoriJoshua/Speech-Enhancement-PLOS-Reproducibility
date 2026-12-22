from pathlib import Path
import os, numpy as np, torch

CHUNK_SEC = 2.56
OVERLAP_SEC = 0.64

def atomic_save_csv(df, path):
    import os
    import time
    from pathlib import Path

    path = Path(path)
    tmp = Path(str(path) + ".tmp")

    df.to_csv(tmp, index=False)

    last_error = None

    for attempt in range(30):
        try:
            os.replace(tmp, path)
            return

        except PermissionError as e:
            last_error = e
            time.sleep(1)

    raise last_error

def crossfade_weights(length, overlap, has_left, has_right):
    w = np.ones(length, dtype=np.float32)
    ov = min(overlap, length)
    if ov <= 0:
        return w
    ramp = np.arange(ov, dtype=np.float32) / float(ov)
    if has_left:
        w[:ov] *= ramp
    if has_right:
        w[-ov:] *= (1.0-ramp)
    return w

@torch.inference_mode()
def enhance_chunked_standard(model_name, model, noisy_np, device, helper):
    SR = helper.SR
    chunk_samples = int(round(CHUNK_SEC*SR))
    overlap_samples = int(round(OVERLAP_SEC*SR))
    hop = chunk_samples-overlap_samples

    noisy_np = np.asarray(noisy_np, dtype=np.float32)
    n = len(noisy_np)
    output = np.zeros(n, dtype=np.float64)
    weights = np.zeros(n, dtype=np.float64)
    snr_vals, snr_w = [], []

    for start in range(0,n,hop):
        end=min(start+chunk_samples,n)
        actual=end-start
        chunk=noisy_np[start:end]
        if actual<chunk_samples:
            x=np.zeros(chunk_samples,dtype=np.float32)
            x[:actual]=chunk
            chunk=x

        enhanced,diag=helper.enhance_with_model(model_name,model,chunk,device)
        enhanced=np.asarray(enhanced[:actual],dtype=np.float32)

        w=crossfade_weights(actual,overlap_samples,start>0,end<n)
        output[start:end]+=enhanced.astype(np.float64)*w
        weights[start:end]+=w

        if "snr_hat_db" in diag and np.isfinite(diag["snr_hat_db"]):
            snr_vals.append(float(diag["snr_hat_db"]))
            snr_w.append(float(actual))

    if np.any(weights<=1e-12):
        raise RuntimeError("Zero overlap-add weight")

    y=(output/weights).astype(np.float32)
    diag={}
    if snr_vals:
        diag["snr_hat_db"]=float(np.average(np.asarray(snr_vals),weights=np.asarray(snr_w)))
    return y,diag