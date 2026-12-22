# SPEECH Publication Final Pipeline

This package implements the seven agreed publication paths without overwriting the completed experiments.

## Scientific freeze
- Main successful architecture: **A2 contextual phase-aware U-Net**
- A1/A3/A4/A5 are retained as mechanistic/diagnostic ablations.
- OOD protocol stays frozen at **LibriSpeech test-clean + DNS noise**, 2,620 utterances × 7 SNRs = 18,340 cases.
- Final learned-system OOD inference protocol stays frozen at **2.56 s chunks, 0.64 s overlap, linear cross-fade overlap-add**.
- Existing A0–A5 checkpoints/results are never overwritten.

## The seven implemented paths

1. **A2 as principal proposed model**  
   `paper/paper_positioning.md` and `analysis/29_FINAL_Ablation_Claims.ipynb`.

2. **A3–A5 as diagnostic experiments**  
   The final analysis exports a claims ledger separating supported, falsified, and unresolved hypotheses.

3. **Complete adjacent ablation statistics**  
   Formal paired tests are generated for A1−A0, A2−A1, A3−A2, A4−A3, A5−A4 using paired bootstrap CI, Wilcoxon, and Holm correction.

4. **Targeted controls**  
   - Oracle-SNR A3: `diagnostics/30_oracle_snr_batch.py` + `run_oracle_snr_all.ps1`
   - Matched-strength fixed adversarial control: `controls/prepare_A4M_matched_fixed.py`
   - Custom OOD evaluation of A4M: `controls/eval_custom_generator_batch.py`

5. **Three-seed final experiment**  
   `multiseed/prepare_multiseed.py` preserves the exact original training sources and creates seed-specific copies for A0/A2/A3/A5.

6. **External evaluation package**  
   - ASR WER with fixed wav2vec2 ASR: `external_eval/32_asr_wer_batch.py`
   - CPU/GPU efficiency: `external_eval/33_efficiency_benchmark.py`
   - DNSMOS P.835 audio staging: `external_eval/34_export_dnsmos_audio_batch.py`
   - Failure-case/spectrogram analysis: `external_eval/35_FAILURE_CASE_VISUALS.ipynb`

7. **Modern external baselines**  
   `baselines/` contains an explicit provenance registry and adapters/setup instructions. Never mix published-only numbers with locally evaluated case-level statistics.

## Recommended execution order
1. Run `analysis/29_FINAL_Ablation_Claims.ipynb`.
2. Run the Oracle-SNR diagnostic.
3. Prepare/train A4M matched-strength control from the exact A4 source.
4. Run additional seeds for A0/A2/A3/A5.
5. Run ASR WER + efficiency + DNSMOS/visual diagnostics.
6. Add external baselines.
7. Freeze final tables/figures and write the manuscript.

Long evaluations use terminal batch processes rather than a single long-lived Jupyter kernel.