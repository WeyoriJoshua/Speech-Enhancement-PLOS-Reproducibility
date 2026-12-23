# Observed reproduction environment
The author captured these versions on 23 December 2026 and reported successful pip check and GPU STFT/PESQ/STOI smoke tests. This is an observed working environment, not an independently verified record of versions used in every historical training run.

- Python 3.11.9, Windows AMD64, RTX 3060 Laptop GPU.
- PyTorch 2.5.1+cu121, torchaudio 2.5.1+cu121, torchvision 0.20.1+cu121, CUDA 12.1.
- ENVIRONMENT_FREEZE.txt is the unmodified full pip freeze.
- requirements.txt is the captured direct dependency subset, not a cross-platform lock.

For a separate Windows Python 3.11 environment with compatible NVIDIA drivers:
    python -m pip install torch==2.5.1+cu121 torchaudio==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
    python -m pip install -r environment/requirements.txt
    python -m pip check

These installation commands have not been tested in a clean environment. PESQ may need a native compiler. Do not reinstall or modify the original working environment. Optional SpeechBrain and ONNX Runtime are not in the captured freeze; use separately validated environments if their analyses are retained. CPU-only environments require their corresponding PyTorch wheels.
