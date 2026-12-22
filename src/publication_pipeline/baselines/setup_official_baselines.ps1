$ROOT = $env:SPEECH_PROJECT_ROOT
if (-not $ROOT) { throw "Set SPEECH_PROJECT_ROOT to the local research-project root before running this script." }
$EXT=Join-Path $ROOT "external_models"
New-Item -ItemType Directory -Force -Path $EXT | Out-Null

Write-Host "MetricGAN+: use the included SpeechBrain adapter."
Write-Host "Install in the main env only if needed: pip install speechbrain"

if (!(Test-Path (Join-Path $EXT "MP-SENet"))) {
    git clone https://github.com/yxlu-0102/MP-SENet.git (Join-Path $EXT "MP-SENet")
}

if (!(Test-Path (Join-Path $EXT "CMGAN"))) {
    git clone https://github.com/ruizhecao96/CMGAN.git (Join-Path $EXT "CMGAN")
}

if (!(Test-Path (Join-Path $EXT "FullSubNet-plus"))) {
    git clone https://github.com/RookieJunChen/FullSubNet-plus.git (Join-Path $EXT "FullSubNet-plus")
}

Write-Host ""
Write-Host "Repositories cloned."
Write-Host "Use SEPARATE environments for MP-SENet, CMGAN, and FullSubNet+ if their dependency versions conflict."
Write-Host "Do not downgrade the frozen speech_pub_env to satisfy an external baseline."