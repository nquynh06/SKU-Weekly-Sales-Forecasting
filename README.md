# SKU Weekly Sales Forecasting

This repository contains an end-to-end SKU-week sales forecasting and data-quality project. The current integrated workflow uses the shared four-model comparison and the stability-selected HGB release. See [the project structure](PROJECT_STRUCTURE.md) and [lecturer requirement completion map](docs/lecturer_requirements_completion.md).

For evidence on imputation, inventory/peer enrichment, clustering/outlier analysis, and the augmentation experiment and promotion decision, see [data improvement and enrichment decisions](docs/data_improvement_decisions.md).

## Run end-to-end

Restore the 27 source CSVs under `data/raw/`, install dependencies, and run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m src.workflow run --with-stability-selection
.\.venv\Scripts\python.exe -m streamlit run app/workflow_dashboard.py
```

The first command runs source ingestion, Bronze/Silver/Gold Delta layers, quality checks, feature preparation, train-only SKU-scale augmentation for supervised models, the comparable MA4/RF/HGB/TabM modeling path, temporal stability selection, final HGB release, serving outputs and BI tables. Artifacts are timestamped under `artifacts/`; prior runs remain available. The dashboard reads completed run outputs.

## Shared run history and artifacts

Static run reports are versioned in this repository. Models, run data, pointers, and Bronze/Silver/Enrich datasets stay outside Git and remain independent pipeline outputs. Large report files use Git LFS, so install Git LFS **before cloning** to download the reports:

```powershell
git lfs install
git clone https://github.com/nquynh06/SKU-Weekly-Sales-Forecasting.git
```

For an existing clone, run `git lfs pull` after `git pull`. Reports can be read without running the pipeline. To execute a fresh pipeline, `data/raw/` remains an external input and is intentionally not committed; restore the 27 source CSVs there first. The report-only files are not read as model or training inputs.

After creating a run, publish only its static reports (not snapshots, models, pointers, or processed data):

```powershell
git add -A -- artifacts
git commit -m "Record pipeline run artifacts"
git push
```

See [artifact storage and collaboration](docs/artifact_storage.md) for the report-only scope and quota notes.

The full `run` command enables stability selection by default; `--with-stability-selection` is retained for clarity and compatibility. It runs the six-origin augmented selection, refits the selected HGB on the shared RECOVERED contract, and creates a new completed-project release. `--quick` is a smoke run and does not create a release. The main CLI is `python -m src.workflow`; see [the stability results after augmentation](docs/data_improvement_decisions.md#stability-selection-after-augmentation).

To measure the same six SKU-week data-quality rules across Bronze, Silver and Gold and save a separate immutable dataset version:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\measure_six_dimensions.py --snapshot-layers
$assessment = (Get-Content artifacts/quality_assessment/latest.json | ConvertFrom-Json).run_dir
Get-Content "$assessment\REPORT.md" -Encoding utf8
```

The full end-to-end command runs this assessment automatically after it creates the HGB release and source audit. It also measures applicable quality dimensions for all 27 Bronze source tables. Each assessment is saved under `artifacts/quality_assessment/<run_id>/`; data copies are versioned under `data/{bronze,silver,enrich}/versions/<run_id>/`. The first assessment initializes `current/`; later assessments preserve it. On SKU-week layers, Accuracy is agreement with linked InventoryMovements reference rows, while Timeliness compares each layer's latest known event week with the same required cutoff. These compare layer snapshots; they do not assert an external audit or historical ingestion SLA. Run the command manually to remeasure without retraining.

## Stage layout

- `data/raw/`: source tables.
- `data/bronze/current/`, `data/silver/current/`, `data/enrich/current/`: stable selected Bronze, Silver and Gold/Enrich datasets; immutable measured versions are stored alongside under `versions/`.
- `src/ingest/`: source snapshot ingestion and Bronze handling.
- `src/process/`, `src/data/`, `src/quality/`: cleaning, SKU-week construction, splits and quality measurement.
- `src/enrich/`: causal enrichment and recovery methods.
- `src/modeling/`: common model contract, four-model comparisons and training.
- `src/serving/`, `src/monitoring/`: BI serving, inference, drift and operational monitoring.
- `src/pipeline/`: stage orchestration; `src/workflow/`: CLI and backwards-compatible imports only.
- `history/`: archived standalone models, old lab data notebooks, static reports and plots.
- `artifacts/`: timestamped experiment and pipeline outputs grouped by stage/experiment family.

Run-scoped Bronze/Silver/Gold Delta data lives under `artifacts/end_to_end/<run_id>/lakehouse/`. See [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for the path map and compatibility details.
