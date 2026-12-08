# Runs the whole P1 pipeline end to end (Windows PowerShell). Linux: see README for the bash equivalent.
# Usage:  .\run_all.ps1            (uses the venv at $env:USERPROFILE\venvs\p1)
#         .\run_all.ps1 -SkipScene (reuse the downloaded / built Austin scene)
param([switch]$SkipScene)
$ErrorActionPreference = "Stop"
$py = Join-Path $env:USERPROFILE "venvs\p1\Scripts\python.exe"
Set-Location $PSScriptRoot

function Invoke-Step($name, $script, $argsList = @()) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    # Dr.Jit prints harmless warnings on stderr; don't let PowerShell treat them as errors
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $py $script @argsList
    $ErrorActionPreference = $prev
    if ($LASTEXITCODE -ne 0) { throw "$name failed" }
}

Invoke-Step "Versions" "common/versions.py"
Invoke-Step "Patch start dimensions" "01_antenna/patch_design.py"
$cfg = Get-Content config.yaml -Raw
if ($cfg -match "placeholder:\s*true") { Invoke-Step "Placeholder pattern" "01_antenna/make_placeholder_pattern.py" }
Invoke-Step "Pattern checks + fig1" "01_antenna/check_pattern.py"
if (-not $SkipScene) { Invoke-Step "Build Austin scene" "02_scene/build_scene.py" }
Invoke-Step "Sites + renders + fig0" "02_scene/render_scene.py"
Invoke-Step "Codebook free-space test" "tests/check_beam_sign.py"
Invoke-Step "Coverage (3 cases)" "03_coverage/coverage.py"
Invoke-Step "Beam dataset" "04_dataset/make_dataset.py"
Invoke-Step "Beam AI + mismatch" "05_beam_ai/train_eval.py"
Invoke-Step "Figures 2-4" "06_figures/make_figures.py"
Write-Host "`nDone. Results: 03_coverage/coverage_stats.json, 05_beam_ai/results.json, 06_figures/" -ForegroundColor Green
