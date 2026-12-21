$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root
$audit = Join-Path $root 'artifacts/reproducibility'
$python = Join-Path $root '.venv/Scripts/python.exe'
$stdoutLog = Join-Path $audit 'run_B.stdout.log'
$stderrLog = Join-Path $audit 'run_B.stderr.log'
$process = Start-Process -FilePath $python -ArgumentList @('-X','utf8','-m','src.workflow','run') -WorkingDirectory $root -WindowStyle Hidden -Wait -PassThru -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog
if ($process.ExitCode -ne 0) { throw "Run B pipeline failed with exit code $($process.ExitCode). See logs." }
$chain = [ordered]@{}
foreach ($item in @(@{Key='end_to_end';Path='artifacts/end_to_end/latest.json'},@{Key='four_models';Path='artifacts/four_models/latest.json'},@{Key='missing_weeks';Path='artifacts/missing_weeks/latest.json'},@{Key='stability';Path='artifacts/model_stability_selection/latest.json'},@{Key='champion_refit';Path='artifacts/stability_champions/latest.json'},@{Key='completed_project';Path='artifacts/completed_project/latest.json'})) {
  $chain[$item.Key] = (Get-Content (Join-Path $root $item.Path) -Raw -Encoding utf8 | ConvertFrom-Json).run_dir
}
$chain | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $audit 'run_B.json') -Encoding utf8
& $python scripts/verify_stability_release.py --stability-run $chain.stability --champion-run $chain.champion_refit --four-model-run $chain.four_models
if ($LASTEXITCODE -ne 0) { throw 'Run B stability/champion verification failed.' }
& $python scripts/compare_reproducibility_runs.py --reference (Join-Path $audit 'run_A.json') --repeat (Join-Path $audit 'run_B.json') --output-dir (Join-Path $audit 'reports')
if ($LASTEXITCODE -ne 0) { throw 'A/B reproducibility comparison failed; inspect report.md.' }
