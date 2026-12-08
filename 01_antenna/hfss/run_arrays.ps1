# Runs both 5x5 array solves (bare, then radome) as one detached job, logging to hfss_run.log.
# Writes ARRAY_DONE / ARRAY_FAILED markers so progress can be watched.
$ErrorActionPreference = "Continue"
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$py = Join-Path $env:USERPROFILE "venvs\p1\Scripts\python.exe"
$log = Join-Path $PSScriptRoot "hfss_run.log"
"START $(Get-Date -Format s)" | Out-File $log -Encoding utf8
foreach ($extra in @(@(), @("--radome"))) {
    $name = if ($extra.Count) { "radome" } else { "bare" }
    "STAGE $name $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    & $py 01_antenna/hfss/run_hfss.py --stage array --cores 8 @extra 2>&1 | ForEach-Object { "$_" } | Out-File $log -Append -Encoding utf8
    if ($LASTEXITCODE -ne 0) { "ARRAY_FAILED $name exit=$LASTEXITCODE $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8; exit 1 }
    "STAGE_OK $name $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
}
"ARRAY_DONE $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
