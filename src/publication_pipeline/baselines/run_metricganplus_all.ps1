$ErrorActionPreference="Stop"
$ROOT = $env:SPEECH_PROJECT_ROOT
if (-not $ROOT) { throw "Set SPEECH_PROJECT_ROOT to the local research-project root before running this script." }
$PY = (Get-Command python -ErrorAction Stop).Source
$RUNNER=Join-Path $PSScriptRoot "run_metricganplus_batch.py"
$CSV=Join-Path $ROOT "outputs\external_baselines\MetricGANplus\MetricGANplus.csv"
$TOTAL=18340

while ($true) {
    if (Test-Path $CSV) {$DONE=((Get-Content $CSV | Measure-Object -Line).Lines)-1} else {$DONE=0}
    Write-Host "MetricGAN+ : $DONE / $TOTAL"
    if ($DONE -ge $TOTAL) { break }
    & $PY $RUNNER --max-new 250 --save-every 5
    if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
    Start-Sleep -Seconds 2
}
Write-Host "MetricGAN+ COMPLETE"