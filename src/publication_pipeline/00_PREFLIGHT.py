import os
from pathlib import Path
import importlib.util, json
import pandas as pd

ROOT = Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()
RESULTS=ROOT/"outputs"/"ood_librispeech_dns_7snr_chunked256"
MANIFEST=ROOT/"ood_librispeech_dns"/"manifests"/"librispeech_dns_ood_frozen.csv"

checks=[]

def add(name,ok,detail):
    checks.append({"check":name,"ok":bool(ok),"detail":str(detail)})

add("project_root",ROOT.exists(),ROOT)
add("helper",(ROOT/"ood_eval_common_7snr.py").exists(),ROOT/"ood_eval_common_7snr.py")
add("manifest",MANIFEST.exists(),MANIFEST)

if MANIFEST.exists():
    m=pd.read_csv(MANIFEST)
    add("manifest_rows",len(m)==18340,len(m))
    add("manifest_unique_case_id",m.case_id.nunique()==18340,m.case_id.nunique())
    add("manifest_snrs",sorted(m.target_snr_db.astype(float).unique().tolist())==[-20.,-15.,-10.,-5.,0.,5.,10.],sorted(m.target_snr_db.unique().tolist()))

for s in ["Noisy","A0","A1","A2","A3","A4","A5"]:
    p=RESULTS/f"{s}.csv"
    ok=False;detail=p
    if p.exists():
        try:
            d=pd.read_csv(p,usecols=["case_id"])
            ok=(len(d)==18340 and d.case_id.nunique()==18340)
            detail=f"{p} | rows={len(d)} unique={d.case_id.nunique()}"
        except Exception as e:
            detail=f"{p} | {e}"
    add(f"result_{s}",ok,detail)

for name,path in {
    "VoiceBank_root":ROOT/"DS_10283_2791",
    "LibriSpeech_test_clean":ROOT/"test-clean"/"LibriSpeech"/"test-clean",
    "DNS_noise":ROOT/"DNS-Challenge"/"datasets"/"noise",
    "DNSMOS_script":ROOT/"DNS-Challenge"/"DNSMOS"/"dnsmos_local.py",
}.items():
    add(name,path.exists(),path)

for mod in ["numpy","pandas","torch","scipy","soundfile","librosa","pesq","pystoi"]:
    add(f"python_{mod}",importlib.util.find_spec(mod) is not None,mod)

for mod in ["torchaudio","speechbrain","onnxruntime"]:
    add(f"optional_{mod}",importlib.util.find_spec(mod) is not None,mod)

df=pd.DataFrame(checks)
print(df.to_string(index=False))

critical=df[df["check"].str.startswith(("project_","helper","manifest","result_","VoiceBank","LibriSpeech","DNS_noise"))]
if critical["ok"].all():
    print("\nCORE PUBLICATION PIPELINE PREFLIGHT: PASS")
else:
    print("\nCORE PREFLIGHT HAS FAILURES. Fix failed critical rows before running new controls.")

out=ROOT/"SPEECH_PUBLICATION_FINAL_PIPELINE"/"preflight_report.csv"
out.parent.mkdir(parents=True,exist_ok=True)
df.to_csv(out,index=False)
print("Saved:",out)