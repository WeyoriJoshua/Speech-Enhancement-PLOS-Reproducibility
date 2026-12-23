import torch

def stft_complex(waveform,n_fft=512,win_length=400,hop_length=100):
    w=torch.hann_window(win_length,device=waveform.device)
    return torch.stft(waveform,n_fft=n_fft,hop_length=hop_length,win_length=win_length,window=w,center=True,return_complex=True)

def istft_complex(spec,length,n_fft=512,win_length=400,hop_length=100):
    w=torch.hann_window(win_length,device=spec.device)
    return torch.istft(spec,n_fft=n_fft,hop_length=hop_length,win_length=win_length,window=w,center=True,length=length)
