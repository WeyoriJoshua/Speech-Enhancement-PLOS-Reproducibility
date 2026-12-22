$ErrorActionPreference="Stop"
$ROOT = $env:SPEECH_PROJECT_ROOT
if (-not $ROOT) { throw "Set SPEECH_PROJECT_ROOT to the local research-project root before running this script." }
$PY=Join-Path $ROOT "speech_pub_env\Scripts\python.exe"
$RUN=Join-Path $ROOT "SPEECH_PUBLICATION_FINAL_PIPELINE\multiseed\eval_multiseed_ood_batch.py"
$OUT=Join-Path $ROOT "outputs\ood_multiseed"
$TOTAL=18340

$TOKENS=@{
    "A0"="a0_voicebank";
    "A2"="a2_contextual_phaseaware";
    "A3"="a3_snr_conditioned";
    "A5"="a5_snr_adaptive_adversarial"
}

foreach ($SYSTEM in @("A0","A2","A3","A5")) {
    foreach ($SEED in @(2026,3407)) {
        $CP=Join-Path $ROOT ("outputs\"+$TOKENS[$SYSTEM]+"_seed"+$SEED+"\best.pt")
        if (!(Test-Path $CP)) {
            throw "Missing checkpoint: $CP"
        }

        $CSV=Join-Path $OUT ($SYSTEM+"_seed"+$SEED+".csv")

        while ($true) {
            if (Test-Path $CSV) {$DONE=((Get-Content $CSV|Measure-Object -Line).Lines)-1} else {$DONE=0}
            Write-Host "$SYSTEM seed$SEED : $DONE / $TOTAL"
            if ($DONE -ge $TOTAL) {break}

            & $PY $RUN --system $SYSTEM --seed $SEED --checkpoint $CP --max-new 250 --save-every 5
            if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
            Start-Sleep -Seconds 2
        }
    }
}
Write-Host "MULTI-SEED OOD EVALUATION COMPLETE"