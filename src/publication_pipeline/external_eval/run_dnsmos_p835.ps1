$ErrorActionPreference="Stop"
$ROOT = $env:SPEECH_PROJECT_ROOT
if (-not $ROOT) { throw "Set SPEECH_PROJECT_ROOT to the local research-project root before running this script." }
$PY=Join-Path $ROOT "speech_pub_env\Scripts\python.exe"
$EXPORT=Join-Path $ROOT "SPEECH_PUBLICATION_FINAL_PIPELINE\external_eval\34_export_dnsmos_audio_batch.py"
$MERGE=Join-Path $ROOT "SPEECH_PUBLICATION_FINAL_PIPELINE\external_eval\merge_dnsmos_scores.py"
$DNSROOT=Join-Path $ROOT "DNS-Challenge"
$OUT=Join-Path $ROOT "outputs\dnsmos_p835_eval"

# Default frozen DNSMOS subset = 500 cases at each of -20, -10, 0, +10 dB = 2,000/system.
$EXPECTED=2000

foreach ($SYSTEM in @("Noisy","A0","A2","A3","A5")) {
    $DIR=Join-Path $OUT "audio\$SYSTEM"

    while ($true) {
        if (Test-Path $DIR) {
            $DONE=(Get-ChildItem $DIR -Filter "*.wav" -File).Count
        } else {$DONE=0}

        Write-Host "$SYSTEM DNSMOS audio: $DONE / $EXPECTED"
        if ($DONE -ge $EXPECTED) { break }

        & $PY $EXPORT --system $SYSTEM --max-new 250 --per-snr 500 --snrs -20 -10 0 10
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    Push-Location $DNSROOT
    try {
        $SCORES=Join-Path $OUT "dnsmos_$SYSTEM.csv"
        & $PY ".\DNSMOS\dnsmos_local.py" -t $DIR -o $SCORES
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    finally {
        Pop-Location
    }
}

& $PY $MERGE
Write-Host "DNSMOS P.835 SIG/BAK/OVRL COMPLETE"