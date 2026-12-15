param(
    [Parameter(Mandatory=$true)][string]$RawDirectory,
    [Parameter(Mandatory=$true)][string]$ClosedThroughWeek,
    [switch]$ExecuteRetraining
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$taskPython = Join-Path $projectRoot '.venv/Scripts/python.exe'
Push-Location $projectRoot
try {
    $releasePath = (Get-Content -LiteralPath 'artifacts/completed_project/latest.json' | ConvertFrom-Json).run_dir
    & $taskPython -m src.workflow verify-project --run-dir $releasePath
    if ($LASTEXITCODE -ne 0) { throw 'Release verification failed' }
    $requestName = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ')
    & $taskPython -X utf8 -m src.workflow predict-research --run-dir $releasePath --raw-dir $RawDirectory --closed-through-week $ClosedThroughWeek --output-dir "artifacts/weekly_requests/$requestName"
    if ($LASTEXITCODE -ne 0) { throw 'Weekly inference failed' }
    $taskArgs = @('-X','utf8','-m','src.workflow','retrain-project','--run-dir',$releasePath,'--raw-dir',$RawDirectory,'--closed-through-week',$ClosedThroughWeek,'--monitoring-dir',"artifacts/weekly_requests/$requestName",'--if-triggered')
    if (-not $ExecuteRetraining) { $taskArgs += '--plan-only' }
    & $taskPython @taskArgs
    if ($LASTEXITCODE -ne 0) { throw 'Retraining policy check failed' }
} finally {
    Pop-Location
}
