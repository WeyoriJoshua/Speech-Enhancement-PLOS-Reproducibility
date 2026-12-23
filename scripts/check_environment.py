import platform
import sys

def version(mod):
    return getattr(mod, "__version__", "unknown")

def main():
    print("Python:", sys.version.replace("\n", " "))
    print("Platform:", platform.platform())

    if sys.version_info[:2] != (3, 11):
        print("WARNING: Python 3.11 is the supported project baseline.")

    import numpy
    import scipy
    import pandas
    import yaml
    import soundfile
    import librosa
    import torch
    import pystoi

    print("numpy:", version(numpy))
    print("scipy:", version(scipy))
    print("pandas:", version(pandas))
    print("PyYAML:", version(yaml))
    print("soundfile:", version(soundfile))
    print("librosa:", version(librosa))
    print("torch:", version(torch))
    print("pystoi:", version(pystoi))

    try:
        import pesq
        print("pesq: import OK")
    except Exception as exc:
        raise RuntimeError(
            "PESQ is not importable. Fix the PESQ installation before final evaluation."
        ) from exc

    print("CUDA available:", torch.cuda.is_available())
    print("PyTorch CUDA runtime:", torch.version.cuda)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("GPU count:", torch.cuda.device_count())
    else:
        print("Device: CPU")

    print("Environment check: PASS")

if __name__ == "__main__":
    main()
