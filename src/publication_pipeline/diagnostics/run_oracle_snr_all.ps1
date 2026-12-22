$ErrorActionPreference="Stop"
$ROOT = $env:SPEECH_PROJECT_ROOT
if (-not $ROOT) { throw "Set SPEECH_PROJECT_ROOT to the local research-project root before running this script." }
$PY=Join-Path $ROOT "speech_pub_env\Scripts\python.exe"
$RUNNER=Join-Path $ROOT "SPEECH_PUBLICATION_FINAL_PIPELINE\diagnostics\30_oracle_snr_batch.py"
$CSV=Join-Path $ROOT "outputs\ood_librispeech_dns_7snr_oracle_snr\A3_ORACLE.csv"
$TOTAL=18340

while ($true) {
    if (Test-Path $CSV) {
        $LINES=(Get-Content $CSV | Measure-Object -Line).Lines
        $DONE=$LINES-1
    } else {
        $DONE=0
    }

    Write-Host "A3_ORACLE : $DONE / $TOTAL"

    if ($DONE -ge $TOTAL) { break }

    & $PY $RUNNER --max-new 250 --save-every 5
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Start-Sleep -Seconds 2
}

Write-Host "A3 ORACLE-SNR COMPLETE"