from argparse import ArgumentParser
from pathlib import Path
import json, torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from src.audio import stft_complex
from src.data.paired_dataset import PairedSpeechDataset
from src.losses.reconstruction import log_magnitude_l1
from src.models.unet_mag import MagnitudeUNet
from src.utils.config import load_config
from src.utils.repro import set_seed,seed_worker

def val(model,loader,device,s):
    model.eval(); total=n=0
    with torch.no_grad():
        for b in loader:
            c=b['clean'].to(device); x=b['noisy'].to(device); cm=stft_complex(c,**s).abs(); xm=stft_complex(x,**s).abs(); ym,_=model(xm); loss=log_magnitude_l1(ym,cm); total+=loss.item()*len(c); n+=len(c)
    return total/max(n,1)
def main():
    ap=ArgumentParser(); ap.add_argument('--config',required=True); a=ap.parse_args(); cfg=load_config(a.config); seed=int(cfg['experiment']['seed']); set_seed(seed); out=Path(cfg['experiment']['output_dir']); out.mkdir(parents=True,exist_ok=True); (out/'config_used.json').write_text(json.dumps(cfg,indent=2)); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); sr=int(cfg['data']['sample_rate']); seg=float(cfg['data']['segment_seconds']); tr=PairedSpeechDataset(cfg['data']['train_manifest'],sr,seg,True); va=PairedSpeechDataset(cfg['data']['val_manifest'],sr,seg,False); g=torch.Generator().manual_seed(seed)
    tl=DataLoader(tr,batch_size=int(cfg['training']['batch_size']),shuffle=True,num_workers=int(cfg['data']['num_workers']),worker_init_fn=seed_worker,generator=g); vl=DataLoader(va,batch_size=int(cfg['training']['batch_size']),shuffle=False,num_workers=int(cfg['data']['num_workers'])); m=MagnitudeUNet(**cfg['model']).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=float(cfg['training']['lr']),weight_decay=float(cfg['training']['weight_decay'])); s={k:int(cfg['stft'][k]) for k in ('n_fft','win_length','hop_length')}; best=float('inf'); bad=0; hist=[]
    for ep in range(1,int(cfg['training']['epochs'])+1):
        m.train(); total=n=0
        for b in tqdm(tl,desc=f'epoch {ep}'):
            c=b['clean'].to(dev); x=b['noisy'].to(dev); cm=stft_complex(c,**s).abs(); xm=stft_complex(x,**s).abs(); ym,_=m(xm); loss=log_magnitude_l1(ym,cm); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),float(cfg['training']['gradient_clip_norm'])); opt.step(); total+=loss.item()*len(c); n+=len(c)
        train=total/max(n,1); v=val(m,vl,dev,s); hist.append({'epoch':ep,'train_loss':train,'val_loss':v}); (out/'history.json').write_text(json.dumps(hist,indent=2)); state={'epoch':ep,'model':m.state_dict(),'optimizer':opt.state_dict(),'config':cfg,'val_loss':v,'seed':seed}; torch.save(state,out/'last.pt')
        if v<best: best=v; bad=0; torch.save(state,out/'best.pt')
        else: bad+=1
        print(ep,train,v,best)
        if bad>=int(cfg['training']['early_stopping_patience']): break
if __name__=='__main__': main()
