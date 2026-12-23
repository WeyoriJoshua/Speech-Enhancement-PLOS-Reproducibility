from argparse import ArgumentParser
from pathlib import Path
import hashlib, pandas as pd
EXT={'.wav','.flac'}

def amap(root): return {p.stem:p.resolve() for p in Path(root).rglob('*') if p.suffix.lower() in EXT}
def pairs(c,n,split):
    c,n=amap(c),amap(n); ids=sorted(set(c)&set(n));
    if not ids: raise RuntimeError(f'No pairs for {split}')
    return pd.DataFrame([{'utt_id':i,'speaker_id':i.split('_')[0] if '_' in i else '', 'clean_path':str(c[i]),'noisy_path':str(n[i]),'split':split} for i in ids])

def main():
    ap=ArgumentParser();
    for a in ['train-clean','train-noisy','test-clean','test-noisy','out-dir']: ap.add_argument('--'+a,required=True)
    ap.add_argument('--val-fraction',type=float,default=.10); a=ap.parse_args(); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    tr=pairs(a.train_clean,a.train_noisy,'train'); te=pairs(a.test_clean,a.test_noisy,'test'); sp=sorted(s for s in tr.speaker_id.unique() if s)
    nv=max(1,round(len(sp)*a.val_fraction)); ordered=sorted(sp,key=lambda s:hashlib.sha256(s.encode()).hexdigest()); vsp=set(ordered[:nv]); va=tr[tr.speaker_id.isin(vsp)].copy(); tr=tr[~tr.speaker_id.isin(vsp)].copy(); va['split']='val'
    tr.to_csv(out/'train.csv',index=False); va.to_csv(out/'val.csv',index=False); te.to_csv(out/'test.csv',index=False); print(f'train={len(tr)} val={len(va)} test={len(te)}')
if __name__=='__main__': main()
