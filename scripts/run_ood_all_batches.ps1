$ErrorActionPreference = "Stop"

$ROOT = $env:SPEECH_PROJECT_ROOT
if (-not $ROOT) { throw "Set SPEECH_PROJECT_ROOT first." }
$PY = (Get-Command python -ErrorAction Stop).Source
$RUNNER = Join-Path $ROOT "run_ood_chunked_batch.py"
$RESULTS = Join-Path $ROOT "outputs\ood_librispeech_dns_7snr_chunked256"

$TOTAL = 18340
$MAX_NEW = 250

$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"

foreach ($MODEL in @("A0","A1","A2","A3","A4","A5")) {
    Write-Host ""
    Write-Host "============================================================"
    Write-Host "MODEL: $MODEL"
    Write-Host "============================================================"

    while ($true) {
        $CSV = Join-Path $RESULTS "$MODEL.csv"

        if (Test-Path $CSV) {
            $LINES = (Get-Content $CSV | Measure-Object -Line).Lines
            $DONE = $LINES - 1
        } else {
            $DONE = 0
        }

        Write-Host "$MODEL : $DONE / $TOTAL"

        if ($DONE -ge $TOTAL) {
            Write-Host "$MODEL COMPLETE."
            break
        }

        & $PY $RUNNER --model $MODEL --max-new $MAX_NEW --save-every 5

        if ($LASTEXITCODE -ne 0) {
            Write-Host ""
            Write-Host "PROCESS FAILED FOR $MODEL."
            Write-Host "Inspect:"
            Write-Host (Join-Path $RESULTS "${MODEL}_CURRENT_STATUS.json")
            exit $LASTEXITCODE
        }

        Start-Sleep -Seconds 2
    }
}

Write-Host ""
Write-Host "ALL A0-A5 MODELS COMPLETE"
