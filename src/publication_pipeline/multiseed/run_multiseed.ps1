$ErrorActionPreference="Stop"
$ROOT = $env:SPEECH_PROJECT_ROOT
if (-not $ROOT) { throw "Set SPEECH_PROJECT_ROOT to the local research-project root before running this script." }
$PY=Join-Path $ROOT "speech_pub_env\Scripts\python.exe"
$MF=Join-Path $ROOT "multiseed_generated\multiseed_jobs.json"

if (!(Test-Path $MF)) {
    throw "Run prepare_multiseed.py --prepare first."
}

$jobs = Get-Content $MF -Raw | ConvertFrom-Json

foreach ($job in $jobs) {
    if ($job.status -ne "prepared") { continue }

    $src=$job.generated_source
    Write-Host ""
    Write-Host "============================================================"
    Write-Host "$($job.system) seed $($job.seed)"
    Write-Host "$src"
    Write-Host "============================================================"

    if ($src.ToLower().EndsWith(".py")) {
        & $PY $src
    }
    elseif ($src.ToLower().EndsWith(".ipynb")) {
        $outName=[System.IO.Path]::GetFileNameWithoutExtension($src) + "_EXECUTED.ipynb"
        & $PY -m jupyter nbconvert --to notebook --execute $src `
            --ExecutePreprocessor.timeout=-1 `
            --output $outName `
            --output-dir (Split-Path $src)
    }
    else {
        throw "Unsupported generated source: $src"
    }

    if ($LASTEXITCODE -ne 0) {
        throw "Training failed: $($job.system) seed $($job.seed)"
    }
}

Write-Host "MULTI-SEED TRAINING JOBS FINISHED"