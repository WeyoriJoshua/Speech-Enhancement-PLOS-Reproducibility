# Source-completion audit — 23 December 2026

## Verified evidence
- Uploaded source archive: 90,017 bytes; SHA-256 8c7a2157d8651502ad464855f798c70b2524df0042d67439566f6002cd0e9772.
- 63/63 source files match the included inventory and archive manifest (size and SHA-256). The ZIP contains 67 entries including four audit metadata files. All 41 original Python files parse.
- Public main inspected at a74795f9011f79705ecaa2612638deedb1b0d9a8, 118 tracked files. All 82 retrieved source/config/notebook/document blobs match their Git blob IDs. Public repository had 31 primary notebooks plus 4 pipeline notebooks.
- 27 original non-pipeline Python files missing from the repository are restored, including separate A0 training and checkpoint-compatible evaluation model definitions, exact shared OOD helper, source modules, runner and statistical analysis.
- The original source archive remains unmodified and private. The exact input helper and original path-independent modules are copied byte-for-byte; file replacements only address packaging and path handling. See the bundle change ledger for hashes.
- Original environment capture: Python 3.11.9, torch 2.5.1+cu121, CUDA 12.1, RTX 3060 Laptop GPU. The author's reported environment smoke test passed; no independent GPU verification was performed here.

## Remaining limitations / release blockers
- Four previously published analysis notebooks used literal environment-variable text as a path. The overlay fixes those and the inconsistent diagnostic launcher layout. The Windows launchers now resolve the active Python interpreter. Set SPEECH_PROJECT_ROOT to the experiment/data root; for an independent clone put inputs at the documented relative locations. The legacy root runner has historical dependencies on the original Noisy.csv and frozen manifest.
- The public manifest has a sanitizer that treats numeric noise_source_sr and noise_source_start_frame as path-like fields. The smoke test checks all non-path metadata and the four actual path fields against the original frozen file before checkpoint inference. The archive did not contain the original 18,340-row manifest or audio. Neither exact mixture regeneration nor public-manifest content equivalence has yet been demonstrated here.
- The original source inventory did not include the eight generated/resumed multiseed notebooks or the actual generated A4M notebook. The historical job record shows exact base notebook names and new seeds. These names are now explicit in the registry. Generated and resume-patched sources should be archived from the actual runs, not reconstructed and described as originals.
- Historical A4M control uses explicit fixed lambda 0.0053979084822836755; the pipeline fallback (0.00447) is different. If A4M is retained, archive the actual generated source, checkpoint and results. Do not use the fallback to reproduce that control.
- The existing pipeline PACKAGE_MANIFEST.json and VALIDATION_REPORT.json are historical packaging records, not current post-overlay hash validation. This audit and overlay change ledger do not assert historical runtime success.
- Optional external model dependencies SpeechBrain and ONNX Runtime are absent from the captured freeze. The presence of adapters is not evidence that those experiments were completed.
- The source archive contains no checkpoints or per-case OOD results. Verify existing binary archive hashes, extend the artifact index to all eight additional seed runs, and attach the frozen release with persistent identifier. No raw third-party datasets should be placed in Git.
- The new checkpoint smoke audit compares one existing frozen case across six seed-42 models and eight additional seed/model combinations with saved per-case results. Its numerical tolerances are engineering sanity bounds, not experimental hypotheses. If any case fails, investigate before retraining; a PASS does not establish full independent reproducibility.

## Static validation
The assembled partial GitHub snapshot plus overlay passed Python AST parsing for 46 Python files and all 203 code cells across 35 notebooks. These syntax checks do not execute dependencies or evaluate checkpoints. The cloud audit environment does not have torch, torchaudio, librosa, PESQ or STOI available; the original Windows environment and existing checkpoint/data assets are required for the next test.
