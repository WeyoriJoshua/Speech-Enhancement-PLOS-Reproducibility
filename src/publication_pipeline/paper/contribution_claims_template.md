# Contribution and claim ledger template

The final manuscript should distinguish **demonstrated contribution**, **diagnostic finding**, and **falsified/unsupported hypothesis**.

## Candidate demonstrated contributions
1. A contextual phase-aware U-Net evaluated under a controlled ablation design.
2. A frozen severe-to-extreme OOD protocol spanning -20 to +10 dB on 18,340 LibriSpeech+DNS mixtures.
3. Formal evidence on whether estimated-SNR conditioning remains reliable under SNR-range/domain shift.
4. Formal evidence on whether adversarial strength should monotonically increase as input SNR decreases.
5. Reproducible bounded-memory evaluation enabling the same inference protocol across models of different memory demands.

## Claim gates
- "A2 improves A0" requires paired CI and corrected p-value in the declared regime.
- "Context is the main positive architectural contribution" requires A2−A1 in addition to A2−A0.
- "Estimator miscalibration causes A3 degradation" requires the Oracle-SNR diagnostic to restore performance materially; otherwise phrase it as an association/plausible mechanism.
- "Adaptive adversarial weighting is better/worse than fixed weighting" requires A5 vs both A4 and matched-strength A4M.
- "Stable across random initialization" requires the three-seed results.
- "Improves intelligibility for ASR" requires WER.
- "Improves perceptual quality without a clean reference" requires DNSMOS.
- "Efficient" requires measured latency/RTF/memory, not parameter count alone.

## Negative-results rule
A1/A3/A4/A5 results remain reportable even when negative. Do not rename or hide an ablation because it failed.