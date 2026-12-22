# Frozen methods protocol for the follow-on publication

## Study objective
Evaluate whether phase-aware reconstruction and contextual time-frequency modeling improve low-SNR speech enhancement, and determine when estimated-SNR conditioning and adversarial supervision help or fail under distribution shift.

## Primary method
A2 is the principal proposed architecture:
- complex/phase-aware enhancement inherited from A1;
- lightweight dual-axis time-frequency contextual bottleneck;
- no deployment-time oracle SNR;
- no discriminator at inference.

## Controlled ablation chain
- A0: magnitude-only U-Net with noisy phase.
- A1: phase-aware U-Net.
- A2: A1 + contextual time-frequency modeling.
- A3: A2 + internal SNR estimator and FiLM conditioning.
- A4: A3 + fixed adversarial objective.
- A5: A4 + SNR-adaptive adversarial weighting.

Every adjacent transition receives a formal paired test.

## In-domain benchmark
VoiceBank+DEMAND standard paired test set (824 common utterances in the frozen development pipeline). Existing A0–A5 seed-42 results remain frozen. Final selected systems A0/A2/A3/A5 receive two additional predeclared seeds.

## External OOD stress test
Clean speech: complete LibriSpeech test-clean, 2,620 utterances.  
Noise: local DNS Challenge noise corpus.  
Frozen SNRs: -20, -15, -10, -5, 0, 5, +10 dB.  
Total cases: 18,340.

The -20/-15 dB conditions are described as extreme stress conditions, not typical operating conditions.

## OOD mixture integrity
The mixture manifest is immutable after integrity checks. The same DNS noise source and segment are used for all seven SNR versions of a given utterance. Realized SNR is verified against target SNR before analysis.

## OOD inference
All learned A0–A5 systems use the same bounded-memory protocol:
- 2.56 s chunks;
- 0.64 s overlap (25%);
- linear cross-fade overlap-add.

Do not mix earlier full-utterance A0/A1 results into final OOD comparisons.

## Core intrusive metrics
- PESQ-WB
- STOI
- ESTOI
- SI-SDR
- reference-relative SNR

## Additional evaluation
- fixed pretrained ASR WER;
- DNSMOS P.835 SIG/BAK/OVRL on a frozen deterministic subset (or full set if resources permit);
- parameters, checkpoint/model size, CPU/GPU latency, RTF, peak GPU memory;
- profiled FLOPs with explicit supported-operation limitation;
- deterministic success/failure spectrogram examples.

## Statistical protocol
Per-case paired analysis:
- mean difference;
- 95% paired bootstrap CI, 10,000 resamples, seed 2026;
- Wilcoxon signed-rank test;
- Holm correction within the declared metric family;
- percentage of paired cases improved.

Regimes:
- all seven SNRs;
- extreme: SNR <= -10 dB;
- severe/low: SNR <= 0 dB;
- individual SNR strata.

No "significant" wording without the formal test.

## Oracle-SNR diagnostic
The trained A3 checkpoint is not retrained. At inference, the true realized SNR replaces the estimated SNR only in the FiLM conditioning input. Comparison A3_ORACLE vs A3 isolates the effect of conditioning-signal error.

## Matched-strength adversarial control
A4M copies the exact A4 training source and changes only:
- fixed adversarial coefficient;
- output directory/name.

The fixed coefficient is matched to the observed average effective A5 adversarial weight from training logs where available; otherwise the frozen prior estimate is used and explicitly documented. This control is required before attributing A5/A4 differences to adaptivity itself.

## Seed stability
Final systems: A0, A2, A3, A5.  
Frozen seeds: 42, 2026, 3407.  
Do not alter data split, losses, optimizer, early stopping, batch size, or model definition across seeds.

## External baseline provenance
Every baseline is labeled:
- LOCAL_RETRAIN
- OFFICIAL_CKPT
- OFFICIAL_CKPT_EXTERNAL_PLATFORM
- PUBLISHED_ONLY

Only systems evaluated on the exact frozen cases may enter paired case-level statistics.