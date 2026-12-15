
# SKU-Weekly-Sales-Forecasting

Source reconciliation, operational latency, Train-only SKU cost parameters,
36 auxiliary recurrent classification experiments and measured AccTEMPO are now
available through `python -m src.workflow finish-limitations`.
See [the sourced measurements](docs/evidence_extension_results.md) and
[notebook 08](notebooks/08_Evidence_SKU_Cost_AccTEMPO.ipynb).
`run --with-experiments` includes this stage; `record-arrivals` starts an actual
forward receipt journal and excludes initial historical backfill.

The completed RECOVERED serving path, sourced business policies, inventory-cost
scenarios, evidence contracts and retraining/promotion gates are documented in
[the completed-project guide](docs/completed_project_guide.md). Run
`python -m src.workflow complete-project` on existing full checkpoints, or
`python -m src.workflow run --with-experiments` from the 27 raw CSVs.

## Complete seven-component workflow

The integrated workflow covers real Delta Bronze/Silver/Gold storage, six-dimensional
quality measurement, causal enrichment, MA4/RF/HGB/official TabM comparison, a BI star schema,
saved-model inference, monitoring, and a Streamlit dashboard.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m src.workflow run
.\.venv\Scripts\python.exe -m streamlit run app/workflow_dashboard.py
```

Restore the 27 source CSVs under `data/raw/` first. See the Vietnamese
[end-to-end guide and lecturer requirement mapping](docs/end_to_end.md) and
[measurement notebook](notebooks/04_end_to_end_measurement.ipynb).
[Verified full-run results](docs/end_to_end_results.md) include the common-cohort
comparison, coverage, enrichment effects, checks and evidence limitations.

For missing-week recovery, causal gap/peer/inventory enrichment and separate
intermittent-demand sensitivity experiments, run:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.workflow experiment
```

See the [experiment design and commands](docs/missing_weeks_experiments.md).
To complete TabM using existing verified baseline/research runs, execute
`python -m src.workflow complete-tabm`. From raw CSVs, `python -m src.workflow run --with-experiments`
executes the workflow, missing-week experiments and four-model comparison.
See the [shared TabM pipeline](docs/tabm_shared_pipeline.md),
[four-model measurements](docs/four_models_results.md) and
[verification notebook](notebooks/06_four_models_shared_input.ipynb).
The [measured missing-week results](docs/missing_weeks_results.md) distinguish
observed-label forecasting, controlled recovery, and unverified zero assumptions.
Successful runs appear under `artifacts/end_to_end/`; `latest.json` points to the
latest verified run. Unknown no-sale labels remain missing. Original AccTEMPO
is provided for multiclass evidence and is explicitly marked inapplicable to
unadapted sales regression. The older model-specific instructions below describe
the standalone pipelines, not this integrated entry point.

## Project file guide: current sources vs. legacy files

Use the integrated workflow as the source of current results. This guide separates
the files to read/use from historical files that should not be cited as current
evidence. Do not delete legacy files; keep them for traceability.

### Read these first for the report

| Priority | File | Use |
|---|---|---|
| 1 | `docs/lecturer_requirements_completion.md` | Current mapping to all 8 lecturer rubric steps, implementation status, results, limitations, and evidence files. |
| 2 | `docs/end_to_end.md` | Problem definition, seven-component architecture, Delta rationale, star schema/KPIs, split, leakage controls, metrics, and workflow. |
| 3 | `docs/eda_data_report.md`, `docs/ground_truth_evaluation.md`, `docs/preprocessing_plan.md` | Data profile, cleaning rules, target labels, unknown/zero policy, and dataset limitations. |
| 4 | `docs/end_to_end_results.md`, `docs/four_models_results.md`, `docs/missing_weeks_results.md` | Full baseline, comparable model results, and missing-week experiments. Preserve each table's cohort and split when quoting metrics. |
| 5 | `docs/evidence_extension_results.md`, `docs/additional_algorithm_criteria.md` | Supplemental AccTEMPO, evidence, algorithm criteria, business scenarios, and limitations. |
| 6 | `docs/completed_project_guide.md`, `docs/business_data_contract.md`, `docs/business_standards_sources.md` | Demo and serving instructions, evidence contracts, and business-policy references. |
| 7 | `notebooks/04_end_to_end_measurement.ipynb` through `notebooks/08_Evidence_SKU_Cost_AccTEMPO.ipynb` | Topic-specific analysis/verification notebooks. Read after the Markdown reports; do not rerun just to view saved results. |

### Current code and configuration

| File/folder | Use |
|---|---|
| `src/workflow/` | Integrated pipeline, data quality, features, modeling, research, serving, monitoring, and completion entry points. |
| `configs/end_to_end.json`, `configs/tabm_shared.json` | Main chronological split/model settings and TabM candidates. |
| `app/workflow_dashboard.py` | Current integrated dashboard. |
| `tests/` | Contract and behavior checks; run after code changes or when reproducing the environment. |
| `scripts/run_weekly_review.ps1` | Weekly review on a new snapshot; does not execute retraining by default. |

### Current full-run evidence

The following are the full runs currently referenced by their `latest.json` pointers:

| Stage | Run directory |
|---|---|
| Baseline | `artifacts/end_to_end/20261214T193839853759Z` |
| Missing-weeks research | `artifacts/missing_weeks/20261214T194633599912Z` |
| Four-model comparison | `artifacts/four_models/20261214T200105032439Z` |
| Completion/serving | `artifacts/completed_project/20261215T032433879481Z` |
| Latest evidence extension | `artifacts/limitations_completed/20261215T060127814985Z` |

Use these full runs for the current results. When quoting a number, include its
run ID, metric, split, and cohort. `artifacts/` is excluded from Git, so preserve
the local runs or archive them separately if they must be reproduced.

### Historical/legacy files: do not cite as current integrated results

| File/folder | Correct use |
|---|---|
| `docs/lecturer_requirements_audit.md` | Pre-completion audit; retain for history, but use `docs/lecturer_requirements_completion.md` for current status and run IDs. |
| Standalone model folders `models/random forest/`, `models/HGB/`, `models/TabM/`; `docs/random_forest_*`, `docs/hgb_pipeline_workflow.md`, `docs/tabm_pipeline_workflow.md` | Separate/legacy pipelines. Do not use their standalone outputs to describe the integrated `src/workflow/` results. The standalone TabM instructions are not the current official adapter workflow. |
| `app/app.py` | Older dashboard with a different model contract; use `app/workflow_dashboard.py` for the integrated demo. |
| `data/notebooks/00_data_collection.ipynb`–`03_data_preprocessing.ipynb`, `reports/*.xlsx`, `plots/` | Earlier Lab/EDA outputs. Use only to reproduce those historical steps, not as evidence for the latest integrated EDA or model metrics. |
| `artifacts/four_model_e2e_smoke/`, older runs not listed above, `artifacts/notebook_checks/executed_*.ipynb` | Smoke tests, historical experiments, or executed notebook copies. Do not report smoke metrics as final results. |
| `.venv/`, `.pytest_cache/`, `__pycache__/` | Environment and generated caches; not report sources and do not need to be cleaned for the project report. |

“Do not use” means do not treat these as current evidence, not that they should
be deleted. Keep them to reproduce the specific historical or standalone workflow.

### Lecturer documents to read

There are no `.docx` files inside this repository. Of the instructor documents
previously shared outside the repository:

1. **Read the official requirements:** `C:\Users\admin\Downloads\DS317_Yeu_cau_noi_dung_do_an (1).pdf`, together with the latest rubric screenshots.
2. **Read the Word document for group progress and milestones:** `C:\Users\admin\Downloads\BT-Tiến độ đồ án.docx`. It supplements the official PDF/rubric; it does not override them.

No other DOCX was found in the repository. This inventory does not include any
unshared DOCX files that may exist elsewhere on the computer.

## 1. Project Overview

This project focuses on weekly sales quantity forecasting at the SKU level, combined with data quality assessment and improvement.

The project aims to:

- Analyze and assess data quality.
- Construct SKU-week ground truth datasets.
- Engineer time-series features.
- Develop and compare forecasting models.
- Evaluate the impact of data quality on forecasting performance.

## 2. Dataset

**Source:** [Electronics Sales Dataset – B-Tech Style (Kaggle)](https://www.kaggle.com/datasets/fahdelatiby/electronics-sales-dataset-b-tech-style)

The raw dataset is stored in Google Drive and is not included in this repository.

## 3. Methods

The project uses the following forecasting methods:

- Moving Average (Baseline)
- Random Forest Regressor
- HistGradientBoosting Regressor
- TabM (official `tabm==0.0.3`, shared inputs and chronological splits)

## 4. Project Structure

```text
sku-weekly-sales-forecasting/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── configs/
├── notebooks/
├── models/
│   └── random forest/       # Implemented standalone quantity H=1 pipeline
├── src/
│   ├── data/
│   ├── quality/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   └── utils/
│
├── tests/
├── reports/
│   ├── tables/
│   └── figures/
│
├── docs/
└── app/
```

### Directory Description

| Directory | Description |
|---|---|
| `configs/` | Configuration files for data paths, features, and models. |
| `notebooks/` | Notebooks for EDA and data processing in Google Colab. |
| `src/data/` | Data loading, joining, and preprocessing. |
| `src/quality/` | Data quality assessment and D0–D4 experiments. |
| `src/features/` | SKU-week dataset construction and feature engineering. |
| `src/models/` | Forecasting models (MA4, RF, HGB) and training scripts. |
| `src/evaluation/` | Model evaluation using MAE, RMSE, WAPE, and comparison. |
| `src/utils/` | Shared utilities and Google Drive configuration. |
| `tests/` | Unit tests and data validation tests. |
| `reports/` | Experimental results, tables, and figures. |
| `docs/` | Project documentation, workflow, and data descriptions. |
| `app/` | Dashboard or demo application. |

## 5. Technology Stack

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Data Visualization:** Matplotlib, Seaborn
- **Development Environment:** VS Code, Google Colab
- **Data Storage:** Google Drive
- **Version Control:** Git, GitHub

## 6. Data Storage

Google Drive is used to store:

- Raw datasets.
- Preprocessed datasets.
- Data quality experiment datasets (D0–D4).
- SKU-week feature datasets.
- Trained models and experimental results.

GitHub is used to manage source code, notebooks, configuration files, documentation, and selected experimental reports.

Large datasets and model artifacts are not stored in this repository.

## 7. Project Status

**Status:** In Progress

## 8. Random Forest pipeline

The implemented RF pipeline lives in [models/random forest](<models/random forest/README.md>)
as requested for this model assignment. The broader structure above remains the project plan;
this implementation does not silently relocate or replace other models under `src/models/`.

- [Pipeline documentation: input tables, label rules, features, evaluation and outputs](<docs/random_forest_pipeline.md>)
- [Workflow diagram](<docs/figures/random_forest_workflow.svg>)
- [Local verification results and review checklist](<docs/random_forest_review.md>)

## 9. Reproducing Lab 1–4 data outputs

Raw and processed datasets are intentionally excluded from Git. After cloning,
download the 27 source CSV files into `data/raw/`, create the Python environment,
and run the notebooks in order:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install jupyter
code .
```

In VS Code, select the `.venv` kernel and run:

1. `data/notebooks/00_data_collection.ipynb`
2. `data/notebooks/01_data_understanding.ipynb`
3. `data/notebooks/02_data_quality_assessment.ipynb`
4. `data/notebooks/03_data_preprocessing.ipynb`

This recreates:

- `reports/data_inventory.xlsx`
- `reports/relationship_candidates.xlsx`
- `reports/data_understanding_report.xlsx`
- `reports/data_quality_report.xlsx`
- `reports/preprocessing_report.xlsx`
- `plots/*.png`
- `data/processed/*_cleaned.csv`
- `data/processed/joined_sales_data.csv`
- duplicate and negative-quantity quarantine folders

## 10. Controlled preprocessing

The repository also provides a reproducible preprocessing entry point that
reports missing values, exact duplicates, IQR outliers and join-key conflicts
without silently imputing or deleting uncertain records:

```powershell
python src/data/preprocess_lab.py --raw-dir data/raw --processed-dir data/processed --report-dir reports/tables
```

Outputs include `missing_values_report.csv`, `inconsistency_report.csv`,
`join_log.csv`, cleaned per-table CSVs and quarantine folders.

Current invariant results:

- 556,094 valid completed sales lines.
- 23,478 canceled-order lines excluded and listed in `excluded_sales_lines.csv`.
- 845 duplicate order rows removed before cleaning.
- No surviving non-completed status, nonpositive Quantity or duplicate line ID.

## 11. Recommended rerun order after cloning

The repository does not track raw or processed datasets. A new clone should
restore/download `data/raw/27-CSV-snapshot` first.

Minimal order:

1. Install dependencies and restore 27 raw CSV files.
2. Run the 4 Lab notebooks only when reports, plots or notebook outputs are needed.
3. Run `src/data/audit_sources.py` to confirm source structure and relationships.
4. Run `src/data/clean_transactions.py` to create the clean Silver transaction file.
5. Run `src/data/preprocess_lab.py` for the notebook-compatible inventory, quarantine and join reports.
6. Run `src/data/sku_lifecycle.py` and `src/data/build_ground_truth.py` for the SKU-week Gold data.
7. Run quality, EDA and validation scripts for the final evidence package.
8. Run the Random Forest pipeline; it consumes the raw contract, not `joined_sales_data.csv`.

Recommended files to preserve locally or on shared storage:

- `data/raw/` — original snapshot.
- `data/processed/clean_sales_transactions.csv` — reusable Silver transaction data.
- `data/processed/sku_week_ground_truth_provisional.csv` — reusable Gold ground truth.
- `reports/tables/` — validation, quality and provenance reports.
- `reports/random_forest/` — model experiments and metrics.

No need to rerun notebook 01–02 or regenerate every table if the preserved
checkpoints above are still valid and their source snapshot is unchanged.

Run from the repository root (quote the path containing a space):

```bash
python "models/random forest/run.py" run \
  --config "models/random forest/configs/random_forest.json" \
  --data-dir /path/to/raw \
  --output-dir reports/random_forest/my_run
```

The target is **gross completed sales units per SKU in the next calendar week (H=1)**,
not revenue, price or unconstrained demand. Raw CSV files stay outside Git.
The local config explicitly assumes complete weekly feeds if no coverage table is supplied;
this is an unverified assumption awaiting group review, not a data-quality finding.
The implementation is prepared on `feat/random-forest-weekly-pipeline` for a pull request
into `main`. GitHub publication and the secretary's review are tracked separately;
the pipeline does not push, merge, or request reviews automatically.
