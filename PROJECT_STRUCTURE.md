# Project structure

## Main pipeline

Run the integrated seven-component workflow from the repository root:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.workflow run --with-stability-selection
```

`src/workflow/` is now the public CLI and compatibility layer. The implementation is separated by stage:

| Stage | Code | Inputs / outputs |
|---|---|---|
| Data sources | `data/raw/` | The 27 immutable source CSVs. |
| Ingest / Bronze | `src/ingest/` | Reads, fingerprints, and stores raw source snapshots. Per-run Delta tables: `artifacts/end_to_end/<run>/lakehouse/bronze/`. |
| Process / Silver | `src/process/`, `src/data/`, `src/quality/` | Canonical sales, SKU-week labels, split and data quality checks. Per-run outputs: `artifacts/end_to_end/<run>/silver/`, `.../splits/`, `.../lakehouse/silver/`. |
| Enrich / Gold | `src/enrich/` | Causal recovery, peer/inventory context, and value-added features. Per-run Delta outputs: `artifacts/end_to_end/<run>/lakehouse/gold/`; research outputs: `artifacts/missing_weeks/<run>/`. |
| Model | `src/modeling/` | Shared feature contract, MA4/RF/HGB/TabM comparison, HGB training and model metrics. Per-run artifacts: `artifacts/end_to_end/<run>/models/` and `artifacts/four_models/<run>/`. |
| Serve | `src/serving/` | Saved-model inference, release verification, and BI star tables. |
| Monitor | `src/monitoring/` | Data and model drift, quality alerts and retraining decisions. |
| Orchestration | `src/pipeline/` (including CLI), `src/workflow/__main__.py` (thin entry shim) | Thin stage coordination and stable command entry point `python -m src.workflow`. |

The storage layers are run-scoped so each snapshot is reproducible and does not overwrite prior evidence. `data/bronze/`, `data/silver/`, and `data/enrich/` explain those layer boundaries; the authoritative Delta data is inside each run under `artifacts/`. `data/silver/legacy_lab/` contains older static clean tables and split files, not inputs to the current champion release. `data/raw/` is the only checked-in project source-data location.

## Model choice and current evidence

The current completed champion is HGB, selected from equal shared inputs and multi-origin stability results. TabM's earlier sealed release remains under `artifacts/completed_project/` for comparison. Use the selected HGB release and evidence listed in `README.md` and `docs/completed_project_guide.md`.

## Historical experiments and reports

Older/non-pipeline material is grouped under `history/`:

- `history/legacy_models/` — standalone historical model implementations, separate from the integrated models in `src/modeling/`.
- `history/legacy_data/notebooks/` — earlier data lab notebooks.
- `history/legacy_plots/`, `history/legacy_reports/` — static EDA plots and spreadsheets.
- `artifacts/` — timestamped executable runs and experiment evidence; keep each experiment family in its existing subdirectory (`model_stability_selection`, `zero_week_model_sensitivity`, `missing_weeks`, etc.).

Root `reports/tables/` remains for the current ground-truth evidence/review tools. Root `notebooks/` holds current measurement and evidence notebooks.

## Compatibility

Imports such as `src.workflow.features` still work through small compatibility modules, so notebooks, scripts and the CLI keep the same public interfaces. New implementations belong in their stage packages, not in `src/workflow/`.
