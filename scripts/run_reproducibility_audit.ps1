$ErrorActionPreference = 'Stop'

$rawDir = Join-Path (Get-Location) 'data/raw'
$auditRoot = Join-Path (Get-Location) 'artifacts/reproducibility'
$evidenceDir = Join-Path $auditRoot 'reports'
$pythonExe = Join-Path (Get-Location) '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { $pythonExe = 'python' }
New-Item -ItemType Directory -Force $auditRoot, $evidenceDir | Out-Null

$raw = @(Get-ChildItem -LiteralPath $rawDir -File -Filter '*.csv' | Sort-Object Name)
if ($raw.Count -ne 27) {
    throw "Expected 27 raw CSV files in data/raw; found $($raw.Count)."
}

$raw | Select-Object Name, Length,
    @{Name='SHA256';Expression={(Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash.ToLowerInvariant()}} |
    Export-Csv (Join-Path $evidenceDir 'raw_manifest.csv') -NoTypeInformation -Encoding utf8

$commit = (& git rev-parse HEAD).Trim()
$gitStatus = (& git status --porcelain=v1) -join "`n"
$commit | Set-Content (Join-Path $evidenceDir 'commit.txt') -Encoding ascii
$gitStatus | Set-Content (Join-Path $evidenceDir 'git_status.txt') -Encoding utf8
(& $pythonExe --version 2>&1) | Set-Content (Join-Path $evidenceDir 'python_version.txt') -Encoding utf8
(& $pythonExe -m pip freeze) | Set-Content (Join-Path $evidenceDir 'pip_freeze.txt') -Encoding utf8

function Get-RunChain {
    param([string]$Label)
    $chain = [ordered]@{}
    foreach ($item in @(
        @{Key='end_to_end'; Path='artifacts/end_to_end/latest.json'},
        @{Key='four_models'; Path='artifacts/four_models/latest.json'},
        @{Key='missing_weeks'; Path='artifacts/missing_weeks/latest.json'},
        @{Key='stability'; Path='artifacts/model_stability_selection/latest.json'},
        @{Key='champion_refit'; Path='artifacts/stability_champions/latest.json'},
        @{Key='completed_project'; Path='artifacts/completed_project/latest.json'}
    )) {
        $latestPath = Join-Path (Get-Location) $item.Path
        if (-not (Test-Path -LiteralPath $latestPath)) { throw "Missing stage pointer: $($item.Path)" }
        $chain[$item.Key] = (Get-Content -LiteralPath $latestPath -Raw -Encoding utf8 | ConvertFrom-Json).run_dir
    }
    $chain | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $auditRoot "run_$Label.json") -Encoding utf8
}

foreach ($label in @('A', 'B')) {
    $stdoutLog = Join-Path $auditRoot "run_$label.stdout.log"
    $stderrLog = Join-Path $auditRoot "run_$label.stderr.log"
    Write-Host "Starting full pipeline run $label. Logs: $stdoutLog and $stderrLog"
    $process = Start-Process -FilePath $pythonExe `
        -ArgumentList @('-X', 'utf8', '-m', 'src.workflow', 'run') `
        -WorkingDirectory (Get-Location).Path `
        -WindowStyle Hidden -Wait -PassThru `
        -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog
    if ($process.ExitCode -ne 0) {
        throw "Full pipeline run $label failed with exit code $($process.ExitCode). See $stdoutLog and $stderrLog"
    }
    Get-RunChain -Label $label
    $chainPath = Join-Path $auditRoot "run_$label.json"
    $chain = Get-Content -LiteralPath $chainPath -Raw -Encoding utf8 | ConvertFrom-Json
    & $pythonExe scripts/verify_stability_release.py `
        --stability-run $chain.stability `
        --champion-run $chain.champion_refit `
        --four-model-run $chain.four_models
    if ($LASTEXITCODE -ne 0) { throw "Stability/champion verification failed for run $label." }
}

& $pythonExe scripts/compare_reproducibility_runs.py `
    --reference (Join-Path $auditRoot 'run_A.json') `
    --repeat (Join-Path $auditRoot 'run_B.json') `
    --output-dir $evidenceDir
if ($LASTEXITCODE -ne 0) { throw "Reproducibility comparison failed; inspect $evidenceDir/report.md" }

Write-Host "Audit complete. Report evidence: $evidenceDir"
