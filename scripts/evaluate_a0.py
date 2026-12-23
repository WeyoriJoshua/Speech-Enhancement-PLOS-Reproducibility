from argparse import ArgumentParser
from pathlib import Path
import json, numpy as np, pandas as pd, torch
from tqdm import tqdm
from src.audio import stft_complex,istft_complex
from src.data.paired_dataset import read_audio
from src.metrics.objective import compute_metrics
from src.models.unet_mag import MagnitudeUNet
from src.utils.config import load_config

def main():
    ap=ArgumentParser(); ap.add_argument('--config',required=True); ap.add_argument('--checkpoint',required=True); ap.add_argument('--manifest',required=True); a=ap.parse_args(); cfg=load_config(a.config); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); sr=int(cfg['data']['sample_rate']); s={k:int(cfg['stft'][k]) for k in ('n_fft','win_length','hop_length')}; m=MagnitudeUNet(**cfg['model']).to(dev); ck=torch.load(a.checkpoint,map_location=dev); m.load_state_dict(ck['model']); m.eval(); df=pd.read_csv(a.manifest); out=Path(cfg['experiment']['output_dir'])/'evaluation'; out.mkdir(parents=True,exist_ok=True); rows=[]
    for _,r in tqdm(df.iterrows(),total=len(df)):
        c=read_audio(r.clean_path,sr); x=read_audio(r.noisy_path,sr); n=min(len(c),len(x)); c,x=c[:n],x[:n]; xt=torch.from_numpy(x).unsqueeze(0).to(dev)
        with torch.no_grad(): X=stft_complex(xt,**s); Ymag,_=m(X.abs()); Y=Ymag*torch.exp(1j*torch.angle(X)); y=istft_complex(Y,n,**s).squeeze().cpu().numpy()
        nm=compute_metrics(c,x,sr); em=compute_metrics(c,y,sr); item={'utt_id':r.utt_id,**{f'noisy_{k}':v for k,v in nm.items()},**{f'enh_{k}':v for k,v in em.items()}}
        for col in ('target_snr_db','realized_snr_db','speaker_id','noise_type'):
            if col in r.index and not pd.isna(r[col]): item[col]=r[col]
        rows.append(item)
    res=pd.DataFrame(rows); res.to_csv(out/'per_utterance.csv',index=False); num=res.select_dtypes(include=[np.number]); summary={c:{'mean':float(num[c].dropna().mean()),'std':float(num[c].dropna().std(ddof=1)),'n':int(num[c].notna().sum())} for c in num if num[c].notna().any()}; (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
