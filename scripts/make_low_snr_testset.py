from argparse import ArgumentParser
from pathlib import Path
import hashlib, json, librosa, numpy as np, pandas as pd, soundfile as sf
from tqdm import tqdm
EXT={'.wav','.flac'}
def files(root): return sorted(p for p in Path(root).rglob('*') if p.suffix.lower() in EXT)
def read(path,sr):
    x,s=sf.read(path,always_2d=False); x=x.mean(1) if getattr(x,'ndim',1)>1 else x; x=x.astype(np.float32); return librosa.resample(x,orig_sr=s,target_sr=sr).astype(np.float32) if s!=sr else x
def active_rms(x,eps=1e-10):
    x=np.asarray(x,np.float64); frame,hop=320,160
    if len(x)<frame:return float(np.sqrt(np.mean(x*x)+eps))
    r=np.array([np.sqrt(np.mean(x[i:i+frame]**2)+eps) for i in range(0,len(x)-frame+1,hop)]); th=max(r.max()*.01,eps); a=r[r>=th]; return float(a.mean() if len(a) else r.mean())
def mix(clean,noise,snr):
    eps=1e-10; cr=active_rms(clean); nr=np.sqrt(np.mean(noise.astype(np.float64)**2)+eps); noise=noise*(cr/(10**(snr/20))/(nr+eps)); y=clean+noise; peak=max(np.max(np.abs(y)),np.max(np.abs(clean)),np.max(np.abs(noise)),1.)
    if peak>.99: q=.99/peak; clean*=q; noise*=q; y*=q
    realized=10*np.log10((active_rms(clean)**2+eps)/(np.mean(noise.astype(np.float64)**2)+eps)); return clean,noise,y,float(realized)
def main():
    ap=ArgumentParser(); ap.add_argument('--clean-dir',required=True); ap.add_argument('--noise-dir',required=True); ap.add_argument('--out-dir',required=True); ap.add_argument('--snrs',nargs='+',type=float,default=[-10,-5,0,5,10]); ap.add_argument('--sample-rate',type=int,default=16000); ap.add_argument('--seed',type=int,default=2026); a=ap.parse_args(); C,N=files(a.clean_dir),files(a.noise_dir); out=Path(a.out_dir); [ (out/x).mkdir(parents=True,exist_ok=True) for x in ('clean','noise','noisy') ]; rng=np.random.default_rng(a.seed); rows=[]
    for ci,cpath in enumerate(tqdm(C)):
        c0=read(cpath,a.sample_rate)
        for snr in a.snrs:
            npath=N[int(rng.integers(0,len(N)))]; seed=int(hashlib.sha256(f'{a.seed}|{cpath}|{npath}|{snr}'.encode()).hexdigest()[:8],16); lr=np.random.default_rng(seed); n0=read(npath,a.sample_rate)
            if len(n0)>=len(c0): st=int(lr.integers(0,len(n0)-len(c0)+1)); n0=n0[st:st+len(c0)]
            else: n0=np.tile(n0,int(np.ceil(len(c0)/max(len(n0),1))))[:len(c0)]
            c,n,y,real=mix(c0.copy(),n0,snr); uid=f'{cpath.stem}__snr{snr:g}__{ci:05d}'; cp=out/'clean'/f'{uid}.wav'; npth=out/'noise'/f'{uid}.wav'; yp=out/'noisy'/f'{uid}.wav'; sf.write(cp,c,a.sample_rate); sf.write(npth,n,a.sample_rate); sf.write(yp,y,a.sample_rate); rows.append({'utt_id':uid,'clean_path':str(cp.resolve()),'noise_path':str(npth.resolve()),'noisy_path':str(yp.resolve()),'clean_source':str(cpath.resolve()),'noise_source':str(npath.resolve()),'target_snr_db':snr,'realized_snr_db':real,'seed':seed})
    df=pd.DataFrame(rows); df.to_csv(out/'manifest.csv',index=False); (out/'manifest_meta.json').write_text(json.dumps({'snrs':a.snrs,'sample_rate':a.sample_rate,'seed':a.seed,'n':len(df)},indent=2)); print(df.groupby('target_snr_db').size()); print('mean abs SNR error',float(np.mean(np.abs(df.realized_snr_db-df.target_snr_db))))
if __name__=='__main__': main()
