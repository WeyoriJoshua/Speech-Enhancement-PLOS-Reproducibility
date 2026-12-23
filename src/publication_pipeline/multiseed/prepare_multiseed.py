import argparse, json, re, shutil, os
from pathlib import Path

HERE=Path(__file__).resolve().parent
REGISTRY=HERE/"multiseed_source_registry.json"

TRAIN_CUES=[
    "optimizer","epochs","train_loader","dataloader","early","best.pt",
    "backward","validation","val_loader","adamw"
]

def load_registry():
    return json.loads(REGISTRY.read_text(encoding="utf-8"))

def text_of(path):
    return path.read_text(encoding="utf-8",errors="ignore")

def score_candidate(path,token):
    t=text_of(path).lower()
    if token.lower() not in t:
        return -1
    score=10
    score+=sum(2 for cue in TRAIN_CUES if cue in t)
    if "torch.save" in t or "save_checkpoint" in t: score+=3
    if "for epoch" in t: score+=3
    if "test" in path.name.lower() or "eval" in path.name.lower(): score-=2
    return score

def discover(root,token):
    hits=[]
    for ext in ("*.py","*.ipynb"):
        for p in root.rglob(ext):
            s=str(p)
            if "SPEECH_PUBLICATION_FINAL_PIPELINE" in s or "multiseed_generated" in s:
                continue
            try: score=score_candidate(p,token)
            except Exception: continue
            if score>=0: hits.append((score,p))
    return sorted(hits,key=lambda x:(x[0],str(x[1])),reverse=True)

def patch_seed_text(text,old_seed,new_seed,output_token):
    new_token=f"{output_token}_seed{new_seed}"
    replacements=[]

    if output_token in text:
        text=text.replace(output_token,new_token)
        replacements.append(f"output_token->{new_token}")

    pats=[
        rf'(\bSEED\s*=\s*){old_seed}\b',
        rf'(\bRANDOM_SEED\s*=\s*){old_seed}\b',
        rf'(\bGLOBAL_SEED\s*=\s*){old_seed}\b',
        rf'(["\']seed["\']\s*:\s*){old_seed}\b',
        rf'(\bmanual_seed\(\s*){old_seed}(\s*\))',
        rf'(\bnp\.random\.seed\(\s*){old_seed}(\s*\))',
        rf'(\brandom\.seed\(\s*){old_seed}(\s*\))',
    ]

    n=0
    for pat in pats:
        def repl(m):
            nonlocal n
            n+=1
            if m.lastindex and m.lastindex>=2:
                return m.group(1)+str(new_seed)+m.group(2)
            return m.group(1)+str(new_seed)
        text=re.sub(pat,repl,text)

    replacements.append(f"seed_replacements={n}")
    if n==0:
        raise RuntimeError(
            f"No explicit seed constant/call using {old_seed} was replaced. "
            "Refusing to generate a possibly non-independent seed run."
        )

    return text,replacements,new_token

def patch_notebook(src,dst,old_seed,new_seed,token):
    import nbformat as nbf
    nb=nbf.read(src,as_version=4)
    all_repl=[]; changed=False
    for cell in nb.cells:
        if cell.cell_type!="code": continue
        original=cell.source
        try:
            patched,repl,new_token=patch_seed_text(original,old_seed,new_seed,token)
        except RuntimeError:
            # Cell may not contain seed; still replace output token if present.
            patched=original.replace(token,f"{token}_seed{new_seed}")
            repl=[]
        if patched!=original:
            changed=True
            cell.source=patched
            all_repl.extend(repl)
    # Verify globally.
    rendered="\n".join(c.source for c in nb.cells if c.cell_type=="code")
    if f"{token}_seed{new_seed}" not in rendered:
        raise RuntimeError("Output token was not patched in notebook.")
    seed_markers=[
        f"SEED = {new_seed}",f"SEED={new_seed}",
        f"RANDOM_SEED = {new_seed}",f"RANDOM_SEED={new_seed}",
        f"manual_seed({new_seed})",f'"seed": {new_seed}',f"'seed': {new_seed}"
    ]
    if not any(m in rendered for m in seed_markers):
        raise RuntimeError("Could not verify new seed in generated notebook.")
    nbf.write(nb,dst)
    return all_repl

def patch_python(src,dst,old_seed,new_seed,token):
    txt=text_of(src)
    patched,repl,new_token=patch_seed_text(txt,old_seed,new_seed,token)
    dst.write_text(patched,encoding="utf-8")
    return repl

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--discover",action="store_true")
    ap.add_argument("--prepare",action="store_true")
    args=ap.parse_args()

    reg=load_registry()
    root=Path(os.environ["SPEECH_PROJECT_ROOT"]).expanduser().resolve()

    if args.discover or not args.prepare:
        report={}
        for system,cfg in reg["systems"].items():
            hits=discover(root,cfg["output_token"])
            report[system]=[{"score":s,"path":str(p)} for s,p in hits[:10]]
            print(f"\n{system} candidates:")
            for s,p in hits[:10]:
                print(f"  score={s:2d} | {p}")
        out=HERE/"multiseed_discovery_report.json"
        out.write_text(json.dumps(report,indent=2),encoding="utf-8")
        print("\nDiscovery report:",out)
        if not args.prepare:
            return 0

    outdir=root/"multiseed_generated"
    outdir.mkdir(parents=True,exist_ok=True)
    jobs=[]

    for system,cfg in reg["systems"].items():
        src_value=cfg.get("selected_source")
        if not src_value:
            hits=discover(root,cfg["output_token"])
            if len(hits)>=1 and (len(hits)==1 or hits[0][0] >= hits[1][0]+4):
                src=hits[0][1]
                print(f"{system}: auto-selected high-confidence source {src}")
            else:
                raise RuntimeError(
                    f"{system}: source is ambiguous. Edit {REGISTRY} and set selected_source "
                    "to the exact training .py/.ipynb identified by --discover."
                )
        else:
            src=Path(src_value)
            if not src.is_absolute(): src=Path(__file__).resolve().parents[3]/src

        if not src.exists():
            raise FileNotFoundError(src)

        for seed in reg["seeds"]:
            if int(seed)==42:
                jobs.append({
                    "system":system,"seed":42,"status":"existing_reference_seed",
                    "source":str(src),"generated_source":None,
                    "output_token":cfg["output_token"]
                })
                continue

            dst=outdir/f"{system}_seed{seed}_{src.name}"
            if src.suffix.lower()==".ipynb":
                repl=patch_notebook(src,dst,42,int(seed),cfg["output_token"])
            elif src.suffix.lower()==".py":
                repl=patch_python(src,dst,42,int(seed),cfg["output_token"])
            else:
                raise RuntimeError(f"Unsupported source type: {src}")

            jobs.append({
                "system":system,"seed":int(seed),"status":"prepared",
                "source":str(src),"generated_source":str(dst),
                "output_token":f'{cfg["output_token"]}_seed{seed}',
                "replacement_audit":repl
            })
            print("Prepared:",dst)

    mf=outdir/"multiseed_jobs.json"
    mf.write_text(json.dumps(jobs,indent=2),encoding="utf-8")
    print("\nJobs manifest:",mf)
    print("Inspect every generated source before execution.")
    return 0

if __name__=="__main__":
    raise SystemExit(main())