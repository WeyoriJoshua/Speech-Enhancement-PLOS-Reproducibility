import torch

from src.audio import stft_complex, istft_complex
from src.losses.reconstruction import log_magnitude_l1
from src.models.unet_mag import MagnitudeUNet
from src.utils.repro import set_seed

def main():
    set_seed(1234)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sr = 16000
    length = int(sr * 2.56)
    clean = (torch.randn(2, length, device=device) * 0.03)
    noisy = clean + (torch.randn_like(clean) * 0.02)

    stft_cfg = {
        "n_fft": 512,
        "win_length": 400,
        "hop_length": 100,
    }

    clean_spec = stft_complex(clean, **stft_cfg)
    noisy_spec = stft_complex(noisy, **stft_cfg)

    model = MagnitudeUNet(base_channels=16, depth=4).to(device)
    enhanced_mag, mask = model(noisy_spec.abs())

    assert enhanced_mag.shape == noisy_spec.abs().shape
    assert mask.shape == noisy_spec.abs().shape
    assert torch.isfinite(enhanced_mag).all()
    assert torch.isfinite(mask).all()

    loss = log_magnitude_l1(enhanced_mag, clean_spec.abs())
    assert torch.isfinite(loss)

    enhanced_spec = enhanced_mag * torch.exp(1j * torch.angle(noisy_spec))
    enhanced = istft_complex(
        enhanced_spec,
        length=length,
        **stft_cfg,
    )

    assert enhanced.shape == clean.shape
    assert torch.isfinite(enhanced).all()

    print("Device:", device)
    print("Input waveform:", tuple(clean.shape))
    print("STFT:", tuple(noisy_spec.shape))
    print("Enhanced magnitude:", tuple(enhanced_mag.shape))
    print("Reconstructed waveform:", tuple(enhanced.shape))
    print("Synthetic loss:", float(loss.detach().cpu()))
    print("A0 synthetic smoke test: PASS")

if __name__ == "__main__":
    main()
