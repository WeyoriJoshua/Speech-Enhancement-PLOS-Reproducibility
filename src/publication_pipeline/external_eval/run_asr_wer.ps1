$ErrorActionPreference="Stop"
$ROOT = $env:SPEECH_PROJECT_ROOT
if (-not $ROOT) { throw "Set SPEECH_PROJECT_ROOT to the local research-project root before running this script." }
$PY = (Get-Command python -ErrorAction Stop).Source
$RUNNER=Join-Path $PSScriptRoot "32_asr_wer_batch.py"
$OUT=Join-Path $ROOT "outputs\asr_wer_7snr"
$TOTAL=18340

foreach ($SYSTEM in @("Noisy","A0","A2","A3","A5")) {
    while ($true) {
        $CSV=Join-Path $OUT "$SYSTEM.csv"
        if (Test-Path $CSV) {
            $DONE=((Get-Content $CSV | Measure-Object -Line).Lines)-1
        } else {$DONE=0}
        Write-Host "$SYSTEM WER: $DONE / $TOTAL"
        if ($DONE -ge $TOTAL) { break }

        & $PY $RUNNER --system $SYSTEM --max-new 250 --save-every 5 --asr-device auto
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        Start-Sleep -Seconds 2
    }
}
Write-Host "ASR WER COMPLETE"