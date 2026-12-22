# Contextual Phase-Aware Speech Enhancement — PLOS ONE Reproducibility Repository

This repository contains the code, frozen evaluation manifests, analysis scripts, model checkpoints, and supporting evidence for the PLOS ONE manuscript:

**Contextual phase-aware speech enhancement under severe noise and distribution shift: A controlled ablation of signal-to-noise ratio conditioning and adversarial learning**

## Scope

This archival repository is intended to reproduce and audit the controlled A0–A5 speech-enhancement experiments, including:

- VoiceBank+DEMAND in-domain evaluation
- LibriSpeech test-clean + DNS external stress testing
- seven SNR conditions: −20, −15, −10, −5, 0, +5, +10 dB
- common bounded-memory/chunked inference
- multi-seed robustness analysis
- oracle-SNR intervention
- DNS-noise provenance audit
- paired statistical analysis and publication figures

## Model family

| ID | Description |
|---|---|
| A0 | Magnitude-only compact U-Net baseline |
| A1 | Phase-aware controlled model |
| A2 | Contextual phase-aware model |
| A3 | A2 + estimated-SNR FiLM conditioning |
| A4 | A3 + fixed-weight adversarial training |
| A5 | A3 + estimated-SNR adaptive adversarial weighting |

If the revised manuscript retains the matched-strength adversarial control (A4M), its configuration and results will be archived under the same protocol.

## Repository layout

```text
configs/                 Frozen experiment configurations
src/
  models/                Model definitions
  data/                  Data and mixture utilities
  training/              Training code
  evaluation/            Inference and objective evaluation
  analysis/              Statistical analysis utilities
scripts/                 Reproduction entry points
manifests/               Frozen case manifests
results/
  voicebank/             In-domain results
  ood_seed42/            Main external results
  multiseed/             Multi-seed replication
  oracle_snr/            Oracle-SNR intervention
  dns_provenance/        DNS provenance audit
checkpoints/             Publication checkpoints or checksum index
notebooks/               Analysis notebooks
figures/                 Publication figures
docs/reviewer_evidence/  Reviewer-specific audit evidence
environment/             Reproducible environment specification
tests/                   Integrity and regression tests
```

## Reproducibility principles

1. External evaluation uses a frozen manifest.
2. All systems are compared on identical case IDs.
3. Aggregate inference across SNR conditions is clustered at the utterance level.
4. Statistical comparisons use paired differences.
5. No external stress-test result is used for checkpoint selection.
6. The LibriSpeech+DNS experiment is a controlled distribution-shift stress test, not the official DNS Challenge blind-test protocol.

## Data

Third-party source corpora are not redistributed unless their licences permit it. This repository will instead provide source/download instructions, frozen identifiers, manifests, provenance evidence, and hashes where appropriate.

Datasets used in the study include VoiceBank+DEMAND, LibriSpeech, and Microsoft DNS Challenge resources.

## Licence

Code and author-generated repository materials are released under the MIT License unless a file explicitly states otherwise. Third-party datasets and resources remain subject to their original licences.

## Citation

Citation metadata is provided in `CITATION.cff`. The archival DOI will be added after the Zenodo release is created.

## Status

This repository is being assembled as the reproducibility package for a PLOS ONE major revision. Numerical results should be treated as final only after the release tag, checksums, and clean-environment verification are frozen.
