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
| Ingest / Bronze | `src/ingest/` | Reads, fingerprints, and stores raw source snapshots. Per-run Delta tables: `artifacts/end_to_end/<run>/lakehouse/bronze/`. Stable selected dataset: `data/bronze/current/tables/`; immutable dataset versions: `data/bronze/versions/<version>/`. |
| Process / Silver | `src/process/`, `src/data/`, `src/quality/` | Canonical sales, SKU-week labels, split and data quality checks. Per-run outputs: `artifacts/end_to_end/<run>/silver/`, `.../splits/`, `.../lakehouse/silver/`. Stable selected dataset: `data/silver/current/`; immutable versions: `data/silver/versions/<version>/`. |
| Enrich / Gold | `src/enrich/` | Causal recovery, peer/inventory context, and value-added features. Per-run Delta outputs: `artifacts/end_to_end/<run>/lakehouse/gold/`; stable selected feature dataset: `data/enrich/current/recovered_features.parquet`; immutable versions: `data/enrich/versions/<version>/`. |
| Model | `src/modeling/` | Shared feature contract, MA4/RF/HGB/TabM comparison, HGB training and model metrics. Per-run artifacts: `artifacts/end_to_end/<run>/models/` and `artifacts/four_models/<run>/`. |
| Serve | `src/serving/` | Saved-model inference, release verification, and BI star tables. |
| Monitor | `src/monitoring/` | Data and model drift, quality alerts and retraining decisions. |
| Orchestration | `src/pipeline/` (including CLI), `src/workflow/__main__.py` (thin entry shim) | Thin stage coordination and stable command entry point `python -m src.workflow`. |

Every pipeline run remains immutable in `artifacts/`. At successful completion, the main pipeline publishes verified layer copies to `data/{bronze,silver,enrich}/current/` for convenient use; `data/enrich` is the Gold feature layer. It also publishes the stable demo BI tables and serving champion under `data/serve/current/`. `versions/<run_id>/` preserves each run's exact layer inputs, while the report-only assessment command does not change `current` unless `--promote-current` is explicitly requested. Previous artifacts are not inputs to a fresh main pipeline run. `data/silver/legacy_lab/` contains older static clean tables and split files, not inputs to the current champion release. `data/raw/` is the source snapshot used by the pipeline.

The full workflow runs the fixed six-dimension assessment automatically after completion. To rerun the assessment without retraining:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\measure_six_dimensions.py --snapshot-layers
$assessment = (Get-Content artifacts/quality_assessment/latest.json | ConvertFrom-Json).run_dir
Get-Content "$assessment\REPORT.md" -Encoding utf8
```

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
