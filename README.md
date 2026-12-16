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

The full `run` command enables stability selection by default; `--with-stability-selection` is retained for clarity and compatibility. It runs the six-origin augmented selection, refits the selected HGB on the shared RECOVERED contract, and creates a new completed-project release. `--quick` is a smoke run and does not create a release. The main CLI is `python -m src.workflow`; see [the stability results after augmentation](docs/data_improvement_decisions.md#stability-selection-after-augmentation).

## Stage layout

- `data/raw/`: source tables.
- `src/ingest/`: source snapshot ingestion and Bronze handling.
- `src/process/`, `src/data/`, `src/quality/`: cleaning, SKU-week construction, splits and quality measurement.
- `src/enrich/`: causal enrichment and recovery methods.
- `src/modeling/`: common model contract, four-model comparisons and training.
- `src/serving/`, `src/monitoring/`: BI serving, inference, drift and operational monitoring.
- `src/pipeline/`: stage orchestration; `src/workflow/`: CLI and backwards-compatible imports only.
- `history/`: archived standalone models, old lab data notebooks, static reports and plots.
- `artifacts/`: timestamped experiment and pipeline outputs grouped by stage/experiment family.

Run-scoped Bronze/Silver/Gold Delta data lives under `artifacts/end_to_end/<run_id>/lakehouse/`. See [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for the path map and compatibility details.
