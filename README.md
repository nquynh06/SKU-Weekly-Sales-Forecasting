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

## Instructor demo: ingest → process → predict → explain

For the live demonstration of the lecturer's flow, first prepare the verified serving release by running the full pipeline above once. Then open the dashboard and select **Dự báo H=1 → Giao dịch gốc**. This is a frozen-model inference demo; it does not retrain the model during the demo.

1. Download the `SalesOrders.csv` and `SalesOrderLines.csv` templates from that dashboard tab, fill them with a closed history that includes at least two completed weeks, and upload both files. Preserve the headers and SKU identifiers. The input must include the business history needed to construct model features, not just the single week being forecast.
2. Select the Monday of the latest fully closed week. The app applies the same transaction cleaner used in training, shows the cleaning summary and quarantined rows count, aggregates valid completed sales to SKU-week, and keeps no-sale weeks unknown unless verified evidence supports zero.
3. Select **Chạy dự báo từ mô hình đã lưu**. Inference loads the stability-selected HGB `RECOVERED.joblib` from `data/serve/current/model/` when its release matches the selected run; it uses the saved training feature contract and transforms. The model returns next-week SKU forecasts and an eligibility/reason field. Download the result as `forecast.csv`.
4. Explain the figures in business terms: predicted observed units by SKU for the next week, and the portfolio sum for planning. The dashboard's **Thực nghiệm** tab shows the offline validation/test metrics and model-selection evidence from the report. These are historical benchmark results, not a fresh accuracy score for uploaded data. A new forecast has no actual label yet; once actual sales arrive, compare them with that forecast to calculate realized MAE/RMSE/WAPE.

The dashboard also displays its precomputed BI snapshot from `data/serve/current/tables/`. That snapshot is for a convenient overview; the uploaded transaction demo produces a separate on-screen forecast and CSV and does not overwrite the snapshot or pipeline data. For a full ingest/retrain demonstration from all 27 source tables, put those files in `data/raw/` and run the end-to-end command again; that is a pipeline rebuild, not the saved-model inference demo.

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

The full end-to-end command runs this assessment automatically after it creates the HGB release and source audit. It also measures applicable quality dimensions for all 27 Bronze source tables. Each assessment is saved under `artifacts/quality_assessment/<run_id>/`; data copies are versioned under `data/{bronze,silver,enrich}/versions/<run_id>/`. After a successful full run, `current/` is promoted to those verified layer outputs; standalone measurement leaves the selected `current/` unchanged unless explicitly promoted. On SKU-week layers, Accuracy is agreement with linked InventoryMovements reference rows, while Timeliness compares each layer's latest known event week with the same required cutoff. These compare layer snapshots; they do not assert an external audit or historical ingestion SLA. Run the command manually to remeasure without retraining.

## Stage layout

- `data/raw/`: source tables.
- `data/bronze/current/`, `data/silver/current/`, `data/enrich/current/`: stable selected Bronze, Silver and Gold/Enrich datasets; immutable measured versions are stored alongside under `versions/`.
- `data/serve/current/`: stable BI star-schema tables, SQLite warehouse, next-week forecast and verified HGB stability serving model for the demo dashboard.
- `src/ingest/`: source snapshot ingestion and Bronze handling.
- `src/process/`, `src/data/`, `src/quality/`: cleaning, SKU-week construction, splits and quality measurement.
- `src/enrich/`: causal enrichment and recovery methods.
- `src/modeling/`: common model contract, four-model comparisons and training.
- `src/serving/`, `src/monitoring/`: BI serving, inference, drift and operational monitoring.
- `src/pipeline/`: stage orchestration; `src/workflow/`: CLI and backwards-compatible imports only.
- `history/`: archived standalone models, old lab data notebooks, static reports and plots.
- `artifacts/`: timestamped experiment and pipeline outputs grouped by stage/experiment family.

Run-scoped Bronze/Silver/Gold Delta data lives under `artifacts/end_to_end/<run_id>/lakehouse/`. See [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for the path map and compatibility details.
