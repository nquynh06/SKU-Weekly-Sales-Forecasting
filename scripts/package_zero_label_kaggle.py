"""Create a private Kaggle input bundle/notebook; never upload credentials or raw sales."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = "sku-zero-label-ranking-input"
KERNEL = "sku-zero-label-paired-ranking"


def notebook():
    setup = '''from pathlib import Path
import hashlib, json, os, shutil, stat, subprocess, sys, zipfile

inputs = list(Path('/kaggle/input').rglob('zero-label-bundle.zip'))
expanded = list(Path('/kaggle/input').rglob('bundle-manifest.json'))
if len(inputs) != 1 and not (not inputs and len(expanded) == 1):
    raise ValueError('Attach exactly one private zero-label input dataset')
work = Path('/kaggle/working/zero-label-project')
if work.exists():
    raise ValueError('Working directory already exists; use a fresh session to avoid overwriting checkpoints')
work.mkdir()
if inputs:
    with zipfile.ZipFile(inputs[0]) as archive:
        for member in archive.infolist():
            destination = (work / member.filename).resolve()
            if not destination.is_relative_to(work.resolve()) or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError('Unsafe archive member')
        archive.extractall(work)
else:
    source = expanded[0].parent
    manifest = json.loads(expanded[0].read_text())
    for name in ['bundle-manifest.json', *manifest['sha256']]:
        original, destination = (source / name).resolve(), (work / name).resolve()
        if not original.is_relative_to(source.resolve()) or not destination.is_relative_to(work.resolve()):
            raise ValueError('Unsafe expanded bundle path')
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, destination)
provenance = json.loads((work / 'bundle-manifest.json').read_text())
for name, expected in provenance['sha256'].items():
    with (work / name).open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'Bundle checksum mismatch: {name}')
print('Bundle verified; completed origins:', provenance['completed_origins'])
print('CPU-only protocol; no credentials required inside this notebook.')
'''
    install = '''# Run training in a fresh subprocess after installing the recorded versions.
versions = provenance['runtime_versions']
subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                *[f'{name}=={version}' for name, version in versions.items() if name != 'torch']], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                '--index-url', 'https://download.pytorch.org/whl/cpu',
                f"torch=={versions['torch']}"], check=True)
'''
    run = '''import signal, time

output = work / 'run'
command = [sys.executable, '-u', str(work / 'scripts/run_zero_label_experiment.py'),
           '--baseline-run', str(work / 'baseline'), '--research-run', str(work / 'research'),
           '--output', str(output), '--rank']
env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
log_path = Path('/kaggle/working/ranking.log')
started = time.time()
timed_out = False
with log_path.open('w') as log:
    process = subprocess.Popen(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    try:
        # Stop before the typical hosted session ceiling; export the latest durable checkpoint.
        # ponytail: session limits vary; verify Kaggle's current account quota before starting.
        code = process.wait(timeout=10 * 3600)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid, signal.SIGTERM)
        try:
            code = process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            code = process.wait()
manifest_path = output / 'reports/ranking_manifest.json'
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
status = {'ranking_completed': code == 0 and manifest.get('status') == 'completed',
          'exit_code': code, 'time_budget_reached': timed_out, 'elapsed_seconds': time.time() - started,
          'pipeline_promoted': False}
Path('/kaggle/working/EXECUTION_STATUS.json').write_text(json.dumps(status, indent=2))
shutil.make_archive('/kaggle/working/zero-label-results', 'zip', output)
print(json.dumps(status, indent=2))
print(log_path.read_text()[-12000:])
if not status['ranking_completed']:
    print('INCOMPLETE: outputs contain checkpoints, NOT a completed six-origin ranking.')
else:
    print((output / 'reports/RESULTS.md').read_text())
'''
    cells = [{"cell_type": "markdown", "metadata": {}, "source": [
        "# Private strict/scenario zero-label ranking\n",
        "Run with **Save Version → Save & Run All** (CPU, Internet enabled). After Kaggle accepts the server job, the local computer may be turned off.\n",
        "No verified-zero claim, no pipeline promotion. Read EXECUTION_STATUS.json; a successful notebook can export an incomplete checkpoint.\n",
        "Use only this trusted, self-generated private bundle: joblib checkpoints execute Python when loaded. Never attach credentials.\n"]}]
    for source in (setup, install, run):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                      "outputs": [], "source": source.splitlines(keepends=True)})
    for cell in cells:
        cell["id"] = hashlib.sha256("".join(cell["source"]).encode()).hexdigest()[:12]
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}}, "cells": cells}


def package(base, research, run, output, owner=None):
    if output.exists():
        raise ValueError("Package output already exists; choose a fresh directory")
    if owner is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", owner):
        raise ValueError("Invalid Kaggle owner slug")
    sources = {}
    for directory in ("src", "configs"):
        for path in (ROOT / directory).rglob("*"):
            if path.suffix in {".py", ".json"} and "__pycache__" not in path.parts:
                sources[str(path.relative_to(ROOT))] = path
    for name in ("run_zero_label_experiment.py", "run_time_stable_model_selection.py", "audit_zero_week_cross_tables.py"):
        sources[f"scripts/{name}"] = ROOT / "scripts" / name
    sources["docs/zero_label_scenario_rules.md"] = ROOT / "docs/zero_label_scenario_rules.md"
    for name in ("ground_truth", "train", "validation", "test"):
        sources[f"baseline/splits/{name}.csv"] = base / "splits" / f"{name}.csv"
    for name in ("Products", "ProductVariants", "Subcategories"):
        sources[f"baseline/source_snapshot/{name}.csv"] = base / "source_snapshot" / f"{name}.csv"
    sources["research/inventory_weekly_features.csv"] = research / "inventory_weekly_features.csv"
    sources["run/label_panel.parquet"] = run / "label_panel.parquet"
    for name in ("ground_truth_verification.json", "source_27_table_audit.csv", "label_counts.csv"):
        sources[f"run/reports/{name}"] = run / "reports" / name
    for name in ("ranking_checkpoint.joblib", "paired_predictions.parquet"):
        if (run / name).is_file():
            sources[f"run/{name}"] = run / name
    for path in (run / "trial_cache").rglob("*.joblib"):
        sources[f"run/{path.relative_to(run)}"] = path
    # No old absolute-path manifests: the hosted run records its own paths/hashes.
    import joblib
    checkpoint = run / "ranking_checkpoint.joblib"
    checkpoint_data = checkpoint.read_bytes() if checkpoint.exists() else None
    completed = joblib.load(io.BytesIO(checkpoint_data))[-1] if checkpoint_data else []
    versions = {name: importlib.metadata.version(name) for name in
                ("pandas", "numpy", "scikit-learn", "scipy", "pyarrow", "joblib", "threadpoolctl", "torch", "tabm", "rtdl_num_embeddings", "deltalake", "matplotlib")}
    manifest = {"visibility_required": "private", "device": "cpu", "pipeline_promotion": False,
                "completed_origins": completed, "runtime_versions": versions,
                "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "sha256": {}}
    dataset, kernel = output / "dataset", output / "kernel"
    dataset.mkdir(parents=True)
    kernel.mkdir()
    with zipfile.ZipFile(dataset / "zero-label-bundle.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in sources.items():
            content = checkpoint_data if name == "run/ranking_checkpoint.joblib" else path.read_bytes()
            archive.writestr(name, content)
            manifest["sha256"][name] = hashlib.sha256(content).hexdigest()
        archive.writestr("bundle-manifest.json", json.dumps(manifest, indent=2))
    (kernel / "zero-label-ranking.ipynb").write_text(json.dumps(notebook(), indent=2), encoding="utf-8")
    (output / "bundle-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if owner:
        (dataset / "dataset-metadata.json").write_text(json.dumps({
            "title": "SKU Zero Label Ranking Input", "id": f"{owner}/{DATASET}",
            "licenses": [{"name": "unknown"}],
            "description": "Private experimental aggregates/catalog/checkpoints; source license unverified. Do not publish."}, indent=2))
        (kernel / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{owner}/{KERNEL}", "title": "SKU Zero Label Paired Ranking", "code_file": "zero-label-ranking.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": False, "enable_internet": True, "dataset_sources": [f"{owner}/{DATASET}"]}, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "research", "run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--owner", help="Kaggle username; omit to upload manually in the browser")
    args = parser.parse_args()
    result = package(args.baseline.resolve(), args.research.resolve(), args.run.resolve(), args.output.resolve(), args.owner)
    print(f"Private package: {args.output.resolve()}; completed origins: {result['completed_origins']}")


if __name__ == "__main__":
    main()