import random
import librosa, numpy as np, pandas as pd, soundfile as sf, torch
from torch.utils.data import Dataset

def read_audio(path,target_sr):
    wav,sr=sf.read(path,always_2d=False)
    if wav.ndim>1: wav=wav.mean(axis=1)
    wav=wav.astype(np.float32)
    if sr!=target_sr: wav=librosa.resample(wav,orig_sr=sr,target_sr=target_sr).astype(np.float32)
    return wav

def crop_pair(clean,noisy,target_len,training):
    n=min(len(clean),len(noisy)); clean,noisy=clean[:n],noisy[:n]
    if n>=target_len:
        start=random.randint(0,n-target_len) if training else 0
        return clean[start:start+target_len],noisy[start:start+target_len]
    return np.pad(clean,(0,target_len-n)),np.pad(noisy,(0,target_len-n))

class PairedSpeechDataset(Dataset):
    def __init__(self,manifest,sample_rate=16000,segment_seconds=None,training=False):
        self.df=pd.read_csv(manifest); self.sr=sample_rate; self.seg=segment_seconds; self.training=training
        required={'utt_id','clean_path','noisy_path'}
        if missing:=required.difference(self.df.columns): raise ValueError(f'Missing columns: {sorted(missing)}')
    def __len__(self): return len(self.df)
    def __getitem__(self,idx):
        row=self.df.iloc[idx]; clean=read_audio(row.clean_path,self.sr); noisy=read_audio(row.noisy_path,self.sr)
        if self.seg is not None: clean,noisy=crop_pair(clean,noisy,int(round(self.sr*self.seg)),self.training)
        else:
            n=min(len(clean),len(noisy)); clean,noisy=clean[:n],noisy[:n]
        return {'clean':torch.from_numpy(clean),'noisy':torch.from_numpy(noisy),'utt_id':str(row.utt_id)}
