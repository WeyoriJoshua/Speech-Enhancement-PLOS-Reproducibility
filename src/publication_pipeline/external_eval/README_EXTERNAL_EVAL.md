# External evaluation

## ASR WER
Uses the fixed `torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H` recognizer and LibriSpeech's official transcripts. It reports corpus WER from summed substitutions + deletions + insertions divided by total reference words.

Run:
```
powershell.exe -ExecutionPolicy Bypass -File SPEECH_PUBLICATION_FINAL_PIPELINE\external_eval\run_asr_wer.ps1
```

If torchaudio is absent, install the build matching the frozen PyTorch/CUDA environment. For PyTorch 2.5.1 + cu121:
```
pip install torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

## Efficiency
Run:
```
python SPEECH_PUBLICATION_FINAL_PIPELINE\external_eval\33_efficiency_benchmark.py --n-cases 98
```
The PyTorch profiler FLOP count is explicitly labeled as supported-operations FLOPs, not an exact theoretical count.

## DNSMOS P.835
The user's existing official Microsoft DNS-Challenge repository is used. The default frozen subset contains 500 deterministic cases at each of -20, -10, 0, +10 dB, identical across systems.

Install `onnxruntime` if needed, then:
```
powershell.exe -ExecutionPolicy Bypass -File SPEECH_PUBLICATION_FINAL_PIPELINE\external_eval\run_dnsmos_p835.ps1
```

The official local DNSMOS script outputs SIG, BAK, OVRL, and P808_MOS.

## Failure cases
Run `35_FAILURE_CASE_VISUALS.ipynb`. Examples are selected algorithmically from A2−A0 PESQ extremes at predefined SNRs, not hand-picked after listening.