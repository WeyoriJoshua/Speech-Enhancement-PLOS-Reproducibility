# Dependency policy

Do not modify package versions in the frozen `speech_pub_env` unless required for a new analysis component.

Core frozen environment already needs:
- Python 3.11.9
- PyTorch 2.5.1 family / CUDA 12.1 build
- NumPy / pandas / SciPy
- soundfile / librosa
- pesq / pystoi

Additional components:
- ASR WER: `torchaudio` matching the installed PyTorch build.
- MetricGAN+: `speechbrain`.
- DNSMOS local: `onnxruntime` (or the dependency set specified by the local DNS-Challenge repository).

For PyTorch 2.5.1 + cu121, a matching torchaudio install is:
```
pip install torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

Before installing SpeechBrain or another package into `speech_pub_env`, export the environment:
```
pip freeze > environment_before_external_eval.txt
```

External baselines with older/conflicting PyTorch requirements should use separate environments. Never downgrade the frozen main environment to accommodate an external baseline.