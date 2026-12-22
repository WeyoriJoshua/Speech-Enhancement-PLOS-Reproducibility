# External baseline protocol

The final paper must distinguish baseline provenance.

## Fully integrated
### MetricGAN+
Run the official SpeechBrain VoiceBank checkpoint through:
```
powershell.exe -ExecutionPolicy Bypass -File SPEECH_PUBLICATION_FINAL_PIPELINE\baselines\run_metricganplus_all.ps1
```
Provenance: `OFFICIAL_CKPT`.

## Official repository/checkpoint adapters
First stage the frozen OOD input files using hard links:
```
python SPEECH_PUBLICATION_FINAL_PIPELINE\baselines\prepare_frozen_baseline_inputs.py
```
This creates files named exactly `<case_id>.wav`. Preserve those filenames through external inference.

### MP-SENet
Official repo: `yxlu-0102/MP-SENet`; its repository provides pretrained `best_ckpt`.
Run its official inference in a separate compatible environment, with the staged directory as input. Then:
```
python SPEECH_PUBLICATION_FINAL_PIPELINE\baselines\evaluate_external_output_dir.py ^
  --name "MP-SENet" --provenance OFFICIAL_CKPT ^
  --enhanced-dir "PATH_TO_MP_SENET_OUTPUT"
```

### FullSubNet+
Official repo: `RookieJunChen/FullSubNet-plus`; its README targets Linux/macOS and links a checkpoint.
Run it in the documented compatible environment and then use `evaluate_external_output_dir.py`.
Provenance: `OFFICIAL_CKPT_EXTERNAL_PLATFORM`.

### CMGAN
The public repository provides training/evaluation code, but this package does not assert a current canonical best checkpoint. If used, retrain locally and label `LOCAL_RETRAIN`.

## Published-only models
A paper-reported result such as DCCRN can be cited as `PUBLISHED_ONLY`, but it must not be inserted into per-case paired tests because there are no same-file predictions.

## Fairness rules
- Same frozen case IDs wherever technically possible.
- Do not tune external models on the OOD test.
- Keep model-native preprocessing unless changing it is necessary; document every deviation.
- Never call published numbers "our reproduced results."
- If coverage is incomplete, state exact `n`.