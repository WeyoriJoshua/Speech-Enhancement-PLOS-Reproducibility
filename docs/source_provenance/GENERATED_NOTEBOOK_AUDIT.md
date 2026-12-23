# Generated experiment notebook source audit

The uploaded original notebook archive is preserved privately and identified by SHA-256 b30fba75b5af228f72521fd78473ff747e62ae66d15e82027b8a9fc5ac9c519e.
All 25 archived items were checked against their inventory hashes; all 17 expected primary notebooks and eight pre-resume backups were present. No separate *_EXECUTED.ipynb copies were included. The primary notebooks contain saved execution outputs, but saved outputs alone are not proof of a fresh uninterrupted execution.

## Observed notebook evidence

| System | Seed | Last epoch in notebook log | Best epoch loaded by evaluation | Training log completion | Historical kernel crash |
|---|---:|---:|---:|---|---|
| A0 | 2026 | 71 | 59 | Recorded | Evaluation notebook |
| A0 | 3407 | 88 | 76 | Recorded | Evaluation notebook |
| A2 | 2026 | 90 | 78 | Recorded | Evaluation notebook |
| A2 | 3407 | 51 | 39 | Recorded | Evaluation notebook |
| A3 | 2026 | 100 | 98 | Recorded | Evaluation notebook |
| A3 | 3407 | 98 | 86 | Recorded | Evaluation notebook |
| A5 | 2026 | 100 | 93 | Recorded | Evaluation notebook |
| A5 | 3407 | 70 | 58 | Recorded | Training notebook later cell; evaluation notebook |

All eight last epochs and all eight loaded best epochs match the published multiseed training audit at the audited commit. All eight evaluation notebooks contain result-saving messages before or within their eventual failing cell. The actual saved per-case CSVs still require archival hash and completeness checks.
A5 seed 3407 records early stopping and training complete before a later notebook cell reports a kernel crash. Each of the eight evaluation notebooks also records a Jupyter kernel crash. These historical errors are recorded in the JSON audit; no claim of error-free full notebook execution is made.
A4M records training complete at epoch 41; its source fixes LAMBDA_ADV to 0.0053979084822836755. This agrees with the historical matched-control manifest. The A4M checkpoint is not among the 14 checkpoint smoke checks and remains to be verified if retained in the manuscript.

## Publication-safe transformations

The 25 copies preserve code cell bodies except replacing the hard-coded project root with SPEECH_PROJECT_ROOT, adding an import of os where necessary, and replacing the one ancillary A5/3407 spectrogram example path with SPEECH_SPECTROGRAM_ROOT. The separate spectrogram example is not the primary A5 evaluation. Markdown paths were redacted, IDE execution metadata cleared, outputs removed, and a provenance header added. All code cells were parsed with the Python AST before and after; no training or evaluation was executed during the audit.

Pre-resume backups are preserved as source-only variants, not independent completed runs. Their inherited saved outputs are not used as evidence of a new seed run. The private original archive is the authoritative byte-preserved source/output record.

See GENERATED_NOTEBOOK_AUDIT.json for per-file original and public hashes, code-cell counts, recorded crash locations (original 0-based cell indices) and observed completion evidence. Retain the canonical 14-model one-case numerical smoke audit and distinguish it from a full clean-clone reproduction.

## Usage

Set SPEECH_PROJECT_ROOT to an isolated research workspace with the appropriate manifests, data and outputs layout. Set SPEECH_SPECTROGRAM_ROOT only if running the separate ancillary spectrogram cell. Do not run training notebooks against the original output directory. Archive/reproduction is not a justification to overwrite existing checkpoints.
