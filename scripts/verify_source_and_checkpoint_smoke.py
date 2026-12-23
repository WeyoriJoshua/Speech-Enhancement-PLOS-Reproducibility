"""Read-only smoke audit using author's existing frozen manifest, checkpoints and results.
No training or file writes unless --report is explicitly supplied.
Only load trusted, author-generated checkpoints.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src/publication_pipeline/diagnostics"))

EXPECTED_MANIFEST = "e829256b2dd9369e001221650f8efadc9a1aaa122984fbfd6ebd0e7f79adbd19"
PATH_FIELDS = {"clean_source_path", "noise_source_path", "clean_ref_path", "noisy_mix_path"}
TOKENS = {
    "A0": "a0_voicebank", "A1": "a1_phaseaware_controlled",
    "A2": "a2_contextual_phaseaware", "A3": "a3_snr_conditioned",
    "A4": "a4_fixed_adversarial", "A5": "a5_snr_adaptive_adversarial",
}
TOL = {"pesq": 0.005, "stoi": 0.001, "estoi": 0.001, "si_sdr": 0.05, "snr_ref": 0.05}

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def compare_manifest(original, public, pd, np):
    assert sha(original) == EXPECTED_MANIFEST, "Frozen original manifest SHA-256 mismatch"
    a = pd.read_csv(original, float_precision="round_trip").sort_values("case_id").reset_index(drop=True)
    b = pd.read_csv(public, float_precision="round_trip").sort_values("case_id").reset_index(drop=True)
    assert len(a) == len(b) == 18340
    assert a.case_id.nunique() == b.case_id.nunique() == 18340
    assert a.utt_id.nunique() == b.utt_id.nunique() == 2620
    assert set(a.columns) == set(b.columns), "Manifest columns changed"
    assert sorted(a.target_snr_db.unique()) == [-20, -15, -10, -5, 0, 5, 10]
    assert (a.groupby("utt_id").target_snr_db.nunique() == 7).all()
    for col in a.columns:
        if col in PATH_FIELDS:
            continue
        if pd.api.types.is_numeric_dtype(a[col]):
            np.testing.assert_allclose(a[col].to_numpy(dtype=float), b[col].to_numpy(dtype=float), rtol=1e-13, atol=1e-13, equal_nan=True, err_msg=col)
        else:
            pd.testing.assert_series_equal(a[col], b[col], check_dtype=False, check_names=False)
    from scripts.build_public_manifest import portable_identifier
    for col in PATH_FIELDS:
        if col not in b: raise KeyError(col)
        expected = a[col].map(portable_identifier).fillna("").astype(str)
        observed = b[col].fillna("").astype(str)
        pd.testing.assert_series_equal(expected, observed, check_names=False)
        # No absolute Windows/Unix paths or UNC paths in the four manifest path fields.
        assert not b[col].astype(str).str.match(r"^(?:[A-Za-z]:[\\/]|[\\/])").any(), col
    return a

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--manifest-only", action="store_true")
    ap.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    args=ap.parse_args()
    project=args.project_root.resolve()
    import numpy as np
    import pandas as pd
    original=project/"ood_librispeech_dns/manifests/librispeech_dns_ood_frozen.csv"
    public=ROOT/"manifests/librispeech_dns_ood_public.csv"
    a=compare_manifest(original,public,pd,np)
    print("PASS: frozen original hash, case IDs and non-path metadata match public manifest")
    if args.manifest_only: return 0

    import torch
    import ood_eval_common_7snr as helper
    from publication_common import enhance_chunked_standard
    import src.audio, src.data.paired_dataset, src.losses.reconstruction, src.metrics.objective, src.models.unet_mag, src.utils.config, src.utils.repro
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else ("cpu" if args.device=="auto" else args.device))
    if device.type=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    # Deterministic frozen case, long enough for WB PESQ and overlap-add.
    row=a[(a.target_snr_db==-10)&(a.duration_sec>=2.56)].iloc[0]
    clean=helper.read_audio(row.clean_ref_path,helper.SR)
    noisy=helper.read_audio(row.noisy_mix_path,helper.SR)
    assert len(clean)==len(noisy) and np.isfinite(clean).all() and np.isfinite(noisy).all()
    specs=[(s,42) for s in TOKENS]+[(s,seed) for s in ("A0","A2","A3","A5") for seed in (2026,3407)]
    report={"status":"INCOMPLETE","scope":"one frozen case per 14 run/model combinations; not full reproduction",
            "case_id":str(row.case_id),"target_snr_db":float(row.target_snr_db),
            "device":str(device),"torch":torch.__version__,"source_manifest_sha256":sha(original),
            "public_manifest_sha256":sha(public),"engineering_tolerances":TOL,"runs":[]}
    for system,seed in specs:
        entry={"system":system,"seed":seed}
        try:
            token=TOKENS[system] + ("" if seed==42 else f"_seed{seed}")
            cp=project/"outputs"/token/"best.pt"
            cls={"A0":helper.MagnitudeUNet,"A1":helper.PhaseAwareUNet,"A2":helper.ContextualPhaseAwareUNet}.get(system,helper.SNRConditionedContextualPhaseAwareUNet)
            model=cls().to(device)
            checkpoint=torch.load(cp,map_location=device)
            state=helper._strip_module_prefix(helper._extract_state(checkpoint,system))
            model.load_state_dict(state,strict=True); model.eval()
            enhanced,_=enhance_chunked_standard(system,model,noisy,device,helper)
            assert enhanced.shape==noisy.shape and np.isfinite(enhanced).all()
            metrics=helper.compute_metrics(clean,enhanced)
            assert all(math.isfinite(metrics[k]) for k in TOL), "Nonfinite metrics"
            result=(project/"outputs/ood_librispeech_dns_7snr_chunked256"/f"{system}.csv"
                    if seed==42 else project/"outputs/ood_multiseed"/f"{system}_seed{seed}.csv")
            old=pd.read_csv(result)
            matched=old.loc[old.case_id.astype(str)==str(row.case_id)]
            assert len(matched)==1, "Frozen case missing or duplicated in recorded results"
            previous={k:float(matched.iloc[0][k]) for k in TOL}
            assert all(math.isfinite(v) for v in previous.values()), "Nonfinite archived metrics"
            deltas={k:float(metrics[k])-previous[k] for k in TOL}
            passed=all(math.isfinite(v) and abs(v)<=TOL[k] for k,v in deltas.items())
            entry.update(checkpoint_sha256=sha(cp),metrics=metrics,previous=previous,deltas=deltas,status="PASS" if passed else "DIFFERENCE")
            del model, checkpoint, state
            if device.type=="cuda":torch.cuda.empty_cache()
        except Exception as e:
            entry.update(status="ERROR",error=f"{type(e).__name__}: {e}")
        report["runs"].append(entry)
        print(f"{system} seed {seed}: {entry['status']}", entry.get("error",entry.get("deltas","")))
    report["status"]="PASS" if all(x["status"]=="PASS" for x in report["runs"]) else "FAIL"
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report["status"], "- one-case checkpoint smoke audit (not full recreation)")
    return 0 if report["status"]=="PASS" else 1

if __name__=="__main__":
    raise SystemExit(main())
