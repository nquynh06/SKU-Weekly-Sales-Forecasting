# SKU Weekly Sales Forecasting

This repository contains an end-to-end SKU-week sales forecasting and data-quality project. The current integrated workflow uses the shared four-model comparison and the stability-selected HGB release. See [the project structure](PROJECT_STRUCTURE.md) and [lecturer requirement completion map](docs/lecturer_requirements_completion.md).

## Run end-to-end

Restore the 27 source CSVs under `data/raw/`, install dependencies, and run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m src.workflow run --with-stability-selection
.\.venv\Scripts\python.exe -m streamlit run app/workflow_dashboard.py
```

The first command runs source ingestion, Bronze/Silver/Gold Delta layers, quality checks, feature preparation, the comparable MA4/RF/HGB/TabM modeling path, temporal stability selection, final HGB release, serving outputs and BI tables. Artifacts are timestamped under `artifacts/`; prior runs remain available. The dashboard reads completed run outputs.

To reproduce existing stability selection, run `python -m src.workflow complete-tabm` with existing verified runs, or use the standalone historical research runner described in [the stability analysis](docs/model_rank_instability_analysis.md). The main CLI remains `python -m src.workflow`.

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
