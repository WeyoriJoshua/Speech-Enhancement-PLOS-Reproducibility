# Publication-ready notebooks

This directory contains the curated, source-only notebook set for the PLOS ONE reproducibility repository.

Changes made for public release:
- cached cell outputs removed;
- execution counts cleared;
- machine-specific project-root paths replaced with `SPEECH_PROJECT_ROOT`;
- optional local DEMAND path replaced with `DEMAND_ROOT`;
- superseded pre-final OOD notebooks excluded.

Set the local project root before running notebooks.

PowerShell:
```powershell
$env:SPEECH_PROJECT_ROOT = "D:\path\to\your\local\research-project"
```

Optional DEMAND root, only where required:
```powershell
$env:DEMAND_ROOT = "D:\path\to\DEMAND"
```

The final/chunked OOD notebooks retained here supersede:
- `26_OOD_7SNR_Evaluation_A0_to_A5.ipynb`
- `27_OOD_7SNR_Statistics_and_Plots.ipynb`
- `28_OOD_7SNR_Reproducibility_Audit.ipynb`
