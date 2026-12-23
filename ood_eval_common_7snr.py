
from pathlib import Path
import hashlib
import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F

SR=16000
N_FFT=512
WIN_LENGTH=400
HOP_LENGTH=100

def read_audio(path,target_sr=SR):
    wav,sr=sf.read(path,always_2d=False,dtype="float32")
    if wav.ndim>1: wav=wav.mean(axis=1)
    wav=np.asarray(wav,dtype=np.float32)
    if sr!=target_sr:
        wav=librosa.resample(wav,orig_sr=sr,target_sr=target_sr).astype(np.float32)
    return wav

def stft_complex(waveform):
    window=torch.hann_window(WIN_LENGTH,device=waveform.device,dtype=waveform.dtype)
    return torch.stft(waveform,n_fft=N_FFT,hop_length=HOP_LENGTH,win_length=WIN_LENGTH,
                      window=window,center=True,return_complex=True)

def istft_complex(spec,length):
    window=torch.hann_window(WIN_LENGTH,device=spec.device,dtype=spec.real.dtype)
    return torch.istft(spec,n_fft=N_FFT,hop_length=HOP_LENGTH,win_length=WIN_LENGTH,
                       window=window,center=True,length=length)

def align(clean,estimate):
    n=min(len(clean),len(estimate))
    return np.asarray(clean[:n],dtype=np.float64),np.asarray(estimate[:n],dtype=np.float64)

def si_sdr(clean,estimate,eps=1e-8):
    clean,estimate=align(clean,estimate)
    clean=clean-clean.mean(); estimate=estimate-estimate.mean()
    scale=np.dot(estimate,clean)/(np.dot(clean,clean)+eps)
    target=scale*clean; residual=estimate-target
    return 10*np.log10((np.sum(target**2)+eps)/(np.sum(residual**2)+eps))

def snr_ref(clean,estimate,eps=1e-8):
    clean,estimate=align(clean,estimate)
    err=estimate-clean
    return 10*np.log10((np.sum(clean**2)+eps)/(np.sum(err**2)+eps))

def compute_metrics(clean,estimate):
    from pesq import pesq
    from pystoi import stoi
    clean,estimate=align(clean,estimate)
    out={}
    try: out["pesq"]=float(pesq(SR,clean,estimate,"wb"))
    except Exception: out["pesq"]=np.nan
    try: out["stoi"]=float(stoi(clean,estimate,SR,extended=False))
    except Exception: out["stoi"]=np.nan
    try: out["estoi"]=float(stoi(clean,estimate,SR,extended=True))
    except Exception: out["estoi"]=np.nan
    out["si_sdr"]=float(si_sdr(clean,estimate))
    out["snr_ref"]=float(snr_ref(clean,estimate))
    return out

class ConvBlock(nn.Module):
    def __init__(self,in_ch,out_ch):
        super().__init__()
        self.block=nn.Sequential(
            nn.Conv2d(in_ch,out_ch,3,padding=1,bias=False),
            nn.BatchNorm2d(out_ch),nn.ReLU(inplace=True),
            nn.Conv2d(out_ch,out_ch,3,padding=1,bias=False),
            nn.BatchNorm2d(out_ch),nn.ReLU(inplace=True)
        )
    def forward(self,x): return self.block(x)

class MagnitudeUNet(nn.Module):
    def __init__(self,base_channels=16,depth=4):
        super().__init__()
        ch=[base_channels*(2**i) for i in range(depth)]
        self.encoders=nn.ModuleList(); c=1
        for x in ch:
            self.encoders.append(ConvBlock(c,x)); c=x
        self.pool=nn.MaxPool2d(2)
        self.bottleneck=ConvBlock(ch[-1],ch[-1]*2)
        self.up_convs=nn.ModuleList(); self.decoders=nn.ModuleList(); c=ch[-1]*2
        for x in reversed(ch):
            self.up_convs.append(nn.Conv2d(c,x,1))
            self.decoders.append(ConvBlock(x*2,x)); c=x
        self.out=nn.Conv2d(ch[0],1,1)
    def forward(self,noisy_mag):
        x=torch.log1p(noisy_mag).unsqueeze(1); skips=[]
        for enc in self.encoders:
            x=enc(x); skips.append(x); x=self.pool(x)
        x=self.bottleneck(x)
        for up,dec,skip in zip(self.up_convs,self.decoders,reversed(skips)):
            x=F.interpolate(x,size=skip.shape[-2:],mode="bilinear",align_corners=False)
            x=up(x); x=torch.cat([x,skip],dim=1); x=dec(x)
        mask=torch.sigmoid(self.out(x)).squeeze(1)
        return {"enhanced_mag":mask*noisy_mag}

class PhaseAwareUNet(nn.Module):
    def __init__(self,base_channels=16,depth=4):
        super().__init__()
        ch=[base_channels*(2**i) for i in range(depth)]
        self.encoders=nn.ModuleList(); c=1
        for x in ch:
            self.encoders.append(ConvBlock(c,x)); c=x
        self.pool=nn.MaxPool2d(2)
        self.bottleneck=ConvBlock(ch[-1],ch[-1]*2)
        self.up_convs=nn.ModuleList(); self.decoders=nn.ModuleList(); c=ch[-1]*2
        for x in reversed(ch):
            self.up_convs.append(nn.Conv2d(c,x,1))
            self.decoders.append(ConvBlock(x*2,x)); c=x
        self.mag_head=nn.Conv2d(ch[0],1,1)
        self.phase_head=nn.Conv2d(ch[0],2,1)
    def forward(self,noisy_spec):
        mag=noisy_spec.abs(); phase=torch.angle(noisy_spec)
        x=torch.log1p(mag).unsqueeze(1); skips=[]
        for enc in self.encoders:
            x=enc(x); skips.append(x); x=self.pool(x)
        x=self.bottleneck(x)
        for up,dec,skip in zip(self.up_convs,self.decoders,reversed(skips)):
            x=F.interpolate(x,size=skip.shape[-2:],mode="bilinear",align_corners=False)
            x=up(x); x=torch.cat([x,skip],dim=1); x=dec(x)
        em=torch.sigmoid(self.mag_head(x)).squeeze(1)*mag
        uv=self.phase_head(x); u,v=uv[:,0],uv[:,1]
        norm=torch.sqrt(u*u+v*v+1e-8)
        ep=phase+torch.atan2(v/norm,u/norm)
        return {"enhanced_spec":torch.polar(em,ep)}

class AxisTransformer(nn.Module):
    def __init__(self,d_model=128,num_heads=4,ff_dim=256,dropout=.10):
        super().__init__()
        self.norm1=nn.LayerNorm(d_model)
        self.attn=nn.MultiheadAttention(d_model,num_heads,dropout=dropout,batch_first=True)
        self.norm2=nn.LayerNorm(d_model)
        self.ffn=nn.Sequential(
            nn.Linear(d_model,ff_dim),nn.GELU(),nn.Dropout(dropout),
            nn.Linear(ff_dim,d_model),nn.Dropout(dropout)
        )
    def forward(self,x):
        y=self.norm1(x); y,_=self.attn(y,y,y,need_weights=False)
        x=x+y
        return x+self.ffn(self.norm2(x))

class DualAxisTFBlock(nn.Module):
    def __init__(self,d_model=128,num_heads=4,ff_dim=256,dropout=.10):
        super().__init__()
        self.time_block=AxisTransformer(d_model,num_heads,ff_dim,dropout)
        self.freq_block=AxisTransformer(d_model,num_heads,ff_dim,dropout)
    def forward(self,x):
        B,C,Fq,T=x.shape
        z=x.permute(0,2,3,1).contiguous().view(B*Fq,T,C)
        z=self.time_block(z)
        x=z.view(B,Fq,T,C).permute(0,3,1,2).contiguous()
        z=x.permute(0,3,2,1).contiguous().view(B*T,Fq,C)
        z=self.freq_block(z)
        return z.view(B,T,Fq,C).permute(0,3,2,1).contiguous()

class ContextualBottleneck(nn.Module):
    def __init__(self,in_channels=256,d_model=128,num_heads=4,ff_dim=256,num_blocks=2,dropout=.10):
        super().__init__()
        self.in_proj=nn.Conv2d(in_channels,d_model,1)
        self.blocks=nn.ModuleList([DualAxisTFBlock(d_model,num_heads,ff_dim,dropout) for _ in range(num_blocks)])
        self.out_proj=nn.Conv2d(d_model,in_channels,1)
        self.context_scale=nn.Parameter(torch.tensor(.10))
    def forward(self,x):
        r=x; z=self.in_proj(x)
        for b in self.blocks: z=b(z)
        return r+self.context_scale*self.out_proj(z)

class ContextualPhaseAwareUNet(nn.Module):
    def __init__(self,base_channels=16,depth=4,context_dim=128,context_heads=4,
                 context_ff=256,context_blocks=2,context_dropout=.10):
        super().__init__()
        ch=[base_channels*(2**i) for i in range(depth)]
        self.encoders=nn.ModuleList(); c=1
        for x in ch:
            self.encoders.append(ConvBlock(c,x)); c=x
        self.pool=nn.MaxPool2d(2); bc=ch[-1]*2
        self.bottleneck=ConvBlock(ch[-1],bc)
        self.context=ContextualBottleneck(bc,context_dim,context_heads,context_ff,context_blocks,context_dropout)
        self.up_convs=nn.ModuleList(); self.decoders=nn.ModuleList(); c=bc
        for x in reversed(ch):
            self.up_convs.append(nn.Conv2d(c,x,1))
            self.decoders.append(ConvBlock(x*2,x)); c=x
        self.mag_head=nn.Conv2d(ch[0],1,1)
        self.phase_head=nn.Conv2d(ch[0],2,1)
    def forward(self,noisy_spec):
        mag=noisy_spec.abs(); phase=torch.angle(noisy_spec)
        x=torch.log1p(mag).unsqueeze(1); skips=[]
        for enc in self.encoders:
            x=enc(x); skips.append(x); x=self.pool(x)
        x=self.context(self.bottleneck(x))
        for up,dec,skip in zip(self.up_convs,self.decoders,reversed(skips)):
            x=F.interpolate(x,size=skip.shape[-2:],mode="bilinear",align_corners=False)
            x=up(x); x=torch.cat([x,skip],dim=1); x=dec(x)
        em=torch.sigmoid(self.mag_head(x)).squeeze(1)*mag
        uv=self.phase_head(x); u,v=uv[:,0],uv[:,1]
        norm=torch.sqrt(u*u+v*v+1e-8)
        ep=phase+torch.atan2(v/norm,u/norm)
        return {"enhanced_spec":torch.polar(em,ep)}

class SNREstimator(nn.Module):
    def __init__(self,channels=256,hidden=128,dropout=.10):
        super().__init__()
        self.mlp=nn.Sequential(
            nn.Linear(channels,hidden),nn.SiLU(),nn.Dropout(dropout),nn.Linear(hidden,1)
        )
    def forward(self,x):
        return self.mlp(x.mean(dim=(-2,-1))).squeeze(-1)

class SNRFiLM(nn.Module):
    def __init__(self,channels,hidden=32,snr_center_db=5.,snr_scale_db=10.):
        super().__init__()
        self.snr_center_db=float(snr_center_db)
        self.snr_scale_db=float(snr_scale_db)
        self.fc1=nn.Linear(1,hidden)
        self.fc2=nn.Linear(hidden,2*channels)
    def forward(self,x,snr_db):
        s=torch.clamp((snr_db-self.snr_center_db)/self.snr_scale_db,-2.5,2.5).unsqueeze(-1)
        p=self.fc2(F.silu(self.fc1(s)))
        gd,b=p.chunk(2,-1)
        return (1+gd).unsqueeze(-1).unsqueeze(-1)*x+b.unsqueeze(-1).unsqueeze(-1)

class SNRConditionedContextualPhaseAwareUNet(nn.Module):
    def __init__(self,base_channels=16,depth=4,context_dim=128,context_heads=4,
                 context_ff=256,context_blocks=2,context_dropout=.10,snr_hidden=128,film_hidden=32):
        super().__init__()
        ch=[base_channels*(2**i) for i in range(depth)]
        self.encoders=nn.ModuleList(); c=1
        for x in ch:
            self.encoders.append(ConvBlock(c,x)); c=x
        self.pool=nn.MaxPool2d(2); bc=ch[-1]*2
        self.bottleneck=ConvBlock(ch[-1],bc)
        self.context=ContextualBottleneck(bc,context_dim,context_heads,context_ff,context_blocks,context_dropout)
        self.snr_estimator=SNREstimator(bc,snr_hidden,context_dropout)
        self.up_convs=nn.ModuleList(); self.decoders=nn.ModuleList(); self.film_layers=nn.ModuleList(); c=bc
        for x in reversed(ch):
            self.up_convs.append(nn.Conv2d(c,x,1))
            self.decoders.append(ConvBlock(x*2,x))
            self.film_layers.append(SNRFiLM(x,film_hidden)); c=x
        self.mag_head=nn.Conv2d(ch[0],1,1)
        self.phase_head=nn.Conv2d(ch[0],2,1)
    def forward(self,noisy_spec,conditioning_snr_db=None):
        mag=noisy_spec.abs(); phase=torch.angle(noisy_spec)
        x=torch.log1p(mag).unsqueeze(1); skips=[]
        for enc in self.encoders:
            x=enc(x); skips.append(x); x=self.pool(x)
        x=self.context(self.bottleneck(x))
        sh=self.snr_estimator(x)
        fs=sh if conditioning_snr_db is None else conditioning_snr_db
        for up,dec,film,skip in zip(self.up_convs,self.decoders,self.film_layers,reversed(skips)):
            x=F.interpolate(x,size=skip.shape[-2:],mode="bilinear",align_corners=False)
            x=up(x); x=torch.cat([x,skip],dim=1); x=dec(x); x=film(x,fs)
        em=torch.sigmoid(self.mag_head(x)).squeeze(1)*mag
        uv=self.phase_head(x); u,v=uv[:,0],uv[:,1]
        norm=torch.sqrt(u*u+v*v+1e-8)
        ep=phase+torch.atan2(v/norm,u/norm)
        return {"enhanced_spec":torch.polar(em,ep),"snr_hat_db":sh}

def _extract_state(ckpt,model_name):
    if not isinstance(ckpt,dict): return ckpt
    if model_name in ("A4","A5") and "generator" in ckpt: return ckpt["generator"]
    for key in ("model","model_state_dict","state_dict","generator"):
        if key in ckpt and isinstance(ckpt[key],dict): return ckpt[key]
    if ckpt and all(torch.is_tensor(v) for v in ckpt.values()): return ckpt
    raise KeyError(f"Cannot identify state dict for {model_name}; keys={list(ckpt.keys())[:20]}")

def _strip_module_prefix(state):
    if state and all(str(k).startswith("module.") for k in state.keys()):
        return {str(k)[7:]:v for k,v in state.items()}
    return state

def resolve_checkpoint(project_root,model_name):
    p=Path(project_root)
    expected={
        "A0":p/"outputs"/"a0_voicebank"/"best.pt",
        "A1":p/"outputs"/"a1_phaseaware_controlled"/"best.pt",
        "A2":p/"outputs"/"a2_contextual_phaseaware"/"best.pt",
        "A3":p/"outputs"/"a3_snr_conditioned"/"best.pt",
        "A4":p/"outputs"/"a4_fixed_adversarial"/"best.pt",
        "A5":p/"outputs"/"a5_snr_adaptive_adversarial"/"best.pt",
    }
    cp=expected[model_name]
    if cp.exists(): return cp
    raise FileNotFoundError(f"Checkpoint for {model_name} not found: {cp}")

def build_and_load_model(model_name,project_root,device):
    cp=resolve_checkpoint(project_root,model_name)
    if model_name=="A0": model=MagnitudeUNet()
    elif model_name=="A1": model=PhaseAwareUNet()
    elif model_name=="A2": model=ContextualPhaseAwareUNet()
    else: model=SNRConditionedContextualPhaseAwareUNet()
    model=model.to(device)
    ckpt=torch.load(cp,map_location=device)
    state=_strip_module_prefix(_extract_state(ckpt,model_name))
    model.load_state_dict(state,strict=True)
    model.eval()
    return model,cp,ckpt

@torch.no_grad()
def enhance_with_model(model_name,model,noisy_np,device):
    x=torch.from_numpy(np.asarray(noisy_np,dtype=np.float32)).unsqueeze(0).to(device)
    ns=stft_complex(x); diag={}
    if model_name=="A0":
        out=model(ns.abs())
        es=out["enhanced_mag"]*torch.exp(1j*torch.angle(ns))
    else:
        out=model(ns); es=out["enhanced_spec"]
        if "snr_hat_db" in out:
            diag["snr_hat_db"]=float(out["snr_hat_db"].detach().cpu().reshape(-1)[0])
    y=istft_complex(es,length=len(noisy_np))
    return y.squeeze(0).cpu().numpy().astype(np.float32),diag

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()
