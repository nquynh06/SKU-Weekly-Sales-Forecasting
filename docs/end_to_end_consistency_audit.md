# End-to-end audit against lecturer requirements

Audit date: 15 December 2026. This review uses the latest saved runs and their verification reports. It does not rerun model training.

**Current-state correction:** The initial audit text below describes the pre-promotion state. The HGB stability decision has since been connected to a new serving release. Read the [status update at the end of this audit](#status-update-hgb-stability-release) for current champion and verification evidence.

## Overall conclusion

The project has a substantially connected batch pipeline from CSV sources through SKU-week data, features, model artifacts, serving outputs, BI tables, and Streamlit. The sealed pipeline reports and saved verification files support that the outputs were linked for the runs listed below.

The project is **not fully consistent at the model-selection/release boundary**. The six-origin stability experiment selects HGB by its pre-Test temporal criterion, while `artifacts/completed_project/20261215T032433879481Z` and the dashboard still serve TabM, selected on the earlier Validation result. These are two different decisions. The stability result has not been promoted into the serving package, and its origin-level scores were recovered from training console output because the first run did not save per-row prequential predictions. The same old Test period had already been examined. Therefore report HGB as the strongest family under that stability protocol, and report TabM as the current frozen release; do not say the HGB stability run is the deployed champion.

The four learned-model comparison is aligned: RF, HGB, and TabM use the same 190 named `RESEARCH_RECOVERED` features, key/label rows, eligibility rules, and split hashes. MA4 is deliberately a four-lag statistical baseline, so it has the same calendar and labels but does not consume the 190-column feature matrix. On the common learned-model cohort, the saved run has 10,934 Validation rows and 12,320 Test rows. Labels remain strict: 68,317 observed positive SKU-weeks, 48,943 unknown weeks, and no verified zero labels.

## Rubric checklist

### Step 1 — Define the problem

- **Five-part problem statement (given / need / input / output / constraints): Complete.** `docs/end_to_end.md` defines an H=1 forecast of observed completed gross units by SKU-week from information available before the forecast week. Output is forecast, evaluation and BI KPIs. Constraints include chronological evaluation, no future leakage, and preserving unresolved targets as unknown.
- **Task type, end users, and decision supported: Complete.** The main task is supervised global time-series regression for retail replenishment planning, used by sales, inventory, and data-quality stakeholders. It predicts recorded sales, not unconstrained demand or net revenue.

### Step 2 — Data architecture and BI

- **Seven components and architecture choice: Implemented as a local batch Delta-style pipeline.** Sources → ingest → store → process → enrich → serve → business users are represented in `docs/end_to_end.md`, `src/pipeline/pipeline.py`, `src/serving/completion.py`, and `app/workflow_dashboard.py`. Delta is a reasonable choice for versioned batch snapshots and lineage. This is not a distributed production lakehouse.
- **Bronze / Silver / Gold: Present in pipeline artifacts.** Raw snapshots, cleaned SKU-week data, and enriched/recovered features are versioned in the end-to-end and completion runs. Completion verification records 13 serving Delta tables; the baseline verification records 42 Delta tables.
- **Star schema and dashboard KPIs: Implemented.** `src/serving/serving.py` and `src/serving/completion.py` create forecast, weekly-sales, and SKU-week-label facts with SKU, week, channel, location, model, and business-segment dimensions. The dashboard is `app/workflow_dashboard.py`. The saved star is a project BI deliverable, not a separate warehouse service.

### Step 3 — Understand and prepare data

- **Classify source data and provide a dictionary: Complete for supplied snapshot.** The saved source snapshot contains 27 structured CSVs; the data dictionary covers 159 fields. See `docs/eda_data_report.md`, `docs/business_data_contract.md`, and the run's `reports/data_dictionary.csv`.
- **EDA with at least five charts and business interpretation: Complete in saved report.** The EDA report records seven charts and the workflow also has experimental charts. See `src/process/eda.py` and `docs/eda_data_report.md`.
- **Plan cleaning from findings and state ground-truth rules: Implemented; some source semantics remain provisional.** Cleaning, deduplication, invalid/cancelled transaction handling, lifecycle conflicts, and an evidence-based zero policy are documented in `docs/preprocessing_plan.md`, `docs/ground_truth_evaluation.md`, and `src/data/build_ground_truth.py`. Current panel: 117,260 SKU-weeks, 68,317 known positive labels, 48,943 unknowns, 0 verified zeros. Historical missing weeks are not silently changed to zero.
- **Chronological split and leakage control: Implemented, with retrospective Test limitation.** Train ends 2025-03-24; Validation is 2025-03-31 to 2025-08-04; Test is 2025-08-11 to 2025-12-22. Split checks and causal prefix/cross-fit recovery are in `src/process/features.py`, `src/enrich/recovery.py`, and the saved verification JSONs. The Test period has been inspected in earlier experiments, so it is not a blind final holdout.

### Step 4 — Measure and monitor data quality

- **Six dimensions at the data level: Implemented with explicit unavailable states.** `src/process/quality.py` reports completeness, uniqueness, timeliness, validity, accuracy, and consistency. Accuracy and historical timeliness are marked unavailable where independent evidence or arrival logs do not exist; these are not fabricated as perfect scores.
- **Per-table/version/time summaries and trends: Implemented for available measures.** Quality outputs are saved by week/layer and surfaced in the completion dashboard. Historical arrival SLAs cannot be reconstructed without historical arrival records.
- **At least one improvement evaluated with the same metric: Complete for measured checks, with scope limits.** The saved before/after report gives uniqueness 99.738% → 100%; recovery point/block MAE changes of 5.22%/6.17%; and coverage of history estimates from 58.26% → 72.18%, while actual label coverage remains 58.26%. These recovery estimates are features, not verified ground-truth labels. See `quality_before_after.csv`, `docs/evidence_extension_results.md`, and recovery summaries.

### Step 5 — Analyze and enrich data

- **Clustering and outlier detection: Implemented.** `src/enrich/enrichment.py` uses MiniBatchKMeans (saved K=2, silhouette 0.425804) and IsolationForest flags. Outlier flags are retained as features; peaks are not automatically removed.
- **Five-criterion algorithm comparison: Partially complete.** Method, time, idea, pros/cons, and business interpretation are documented in `docs/additional_algorithm_criteria.md`. Several business/external metrics use volume bins or policy references as proxies, not independently adjudicated expert labels. Saved reference results include ARI −0.036221, so the project appropriately does not claim the clusters reproduce expert business segments.
- **Internal, external, visual, and business validation: Implemented with evidence caveats.** Silhouette, proxy purity/entropy/ARI, cluster plots/profiles, and ABC/XYZ actions are present in `src/modeling/business.py` and reports. External labels are proxies; no reviewer-ground-truth set exists.
- **Raw versus enriched under the same experiment: Complete for saved four-model run.** `artifacts/four_models/20261214T200105032439Z/verification.json` reports same-input verification and recomputed Test metrics across RAW, ENRICHED, and RESEARCH_RECOVERED, each with 10,662 rows for that experiment's common all-family cohort. On that cohort, HGB MAE is 2.9624 / 2.7645 / 2.6649 respectively; these are historical Test results already examined. The separate common learned cohort has 12,320 rows because MA4 requires four prior lags and loses more rows.

### Step 6 — Model

- **Learning approaches identified: Complete.** MA4 is the statistical baseline; RF, HGB, and TabM are supervised regressors; KMeans and IsolationForest are unsupervised analysis tools. See `docs/four_models_results.md` and `docs/additional_algorithm_criteria.md`.
- **At least three methods, baseline, tuning, and experiment logs: Complete.** The four-model run compares MA4/RF/HGB/TabM. Validation searches and TabM checkpoints/configuration are saved. All three learned methods share the 190-feature contract for `RESEARCH_RECOVERED`; input checksums in `shared_input_contract.json` match across RF/HGB/TabM for each split.
- **Temporal robustness and winner: New evidence exists, release is not aligned to it.** `artifacts/model_stability_selection/20261215T115052525811Z/REPORT.md` reports HGB mean MAE 2.5122 across six pre-Test rolling origins, winning five of six; TabM wins one. HGB is strongest by that declared temporal-stability criterion. However, the origin metrics were assembled from console output after a serialization error; no row-level origin predictions or paired bootstrap were saved. The script is fixed for a future reproducible rerun. The final HGB refit scores 2.4929 on the previously inspected Test versus old HGB 2.4837 on the same 12,320 rows, so it does not show a Test improvement.

### Step 7 — Evaluate results

- **Metrics and acceptance criteria: Implemented.** MAE is primary, with RMSE, WAPE, bias, coverage, and normalized cost scenarios. `docs/four_models_results.md`, `src/modeling/sku_costs.py`, and `docs/evidence_extension_results.md` report scores. Business costs/service ratios are scenarios, not measured actual financial loss.
- **Experimental scenario and comparable inputs: Implemented.** Split, feature-case, model-family, seed, and cohort details are recorded. The four-model verification reports common inputs and recomputed metrics.
- **Stability, errors, and business interpretation: Partially complete.** Prior three-seed/error analyses and the newer six-origin summary exist. The latest six-origin evidence lacks paired per-SKU predictions and confidence intervals; the old Test has been repeatedly examined. Use it as descriptive historical evidence, not an independent significance claim. Error and cost analysis should be tied to the chosen criterion when the release model is resolved.

### Step 8 — Deploy, monitor, and demo

- **Monitoring plan, indicators, thresholds, and retraining: Implemented as a reproducible project workflow.** Monitoring includes PSI, missingness, weekly MAE versus Validation reference, group coverage/volume share, and retraining/promotion gates. Thresholds and intervals are explicit in `configs/business_policy.json` and the completion manifest; they are configurable project policies, not universal standards.
- **Failure modes and response: Implemented.** Schema/source changes, missingness, drift, unresolved labels, duplicate keys, future leakage, inventory prefix errors, and retraining without new labeled rows are checked or surfaced in `src/monitoring/monitoring.py`, `src/serving/research_serving.py`, and `src/serving/release.py`.
- **Demo from data to prediction and business explanation: Verified for frozen TabM release.** Completion verification records online/offline feature and prediction replay for 902 SKU rows, 190 columns, and all four model families. The Streamlit application supports raw-source inference and shows forecast, quality, model comparison, and business views. This verifies the TabM release package, not the newer HGB stability model.
- **Production status: Partial.** The project has a local Streamlit/CLI demo and weekly review/retrain workflow. It is not an always-on production deployment with an external scheduler, live transaction feed, or historically validated SLA.

## Seven-component input/output trace

| Component | Input → output in this project | Evidence / connection |
|---|---|---|
| 1. Data sources | Supplied sales, product, inventory, customer, supplier, location, payment, and logistics CSVs → source snapshot | `data/raw`, baseline `source_snapshot`, `docs/business_data_contract.md` |
| 2. Ingest | CSVs → normalized files, source hashes, schema/arrival metadata | `src/ingest/io.py`, `src/pipeline/pipeline.py`, saved run manifests |
| 3. Store | Raw snapshot → Bronze/Silver/Gold and Delta versioned tables | `src/pipeline/pipeline.py`, completion `lakehouse/`, verification counts |
| 4. Process | Transactions and dimensions → cleaned sales, SKU-week panel, ground truth, temporal split | `src/pipeline/pipeline.py`, `src/data/clean_transactions.py`, `src/data/build_ground_truth.py` |
| 5. Enrich | Causal history/panel → clustering, outlier, peer/catalog/inventory/history features; unknown targets stay unknown | `src/enrich/enrichment.py`, `src/enrich/recovery.py`, `src/enrich/research_features.py` |
| 6. Serve | Frozen 190-feature model bundle + request history → H=1 predictions; facts/dimensions → BI star schema | `src/serving/completion.py`, `src/serving/research_serving.py`, `src/serving/serving.py` |
| 7. Business users | Forecast, quality, monitoring, model/business KPIs → Streamlit dashboard and downloads | `app/workflow_dashboard.py`, `artifacts/completed_project/20261215T032433879481Z/serve/` |

## Required consistency decision before reporting

There are two valid but separate statements today:

1. **Current serving package:** TabM, selected by the sealed four-model Validation run and verified in the online/offline demo.
2. **Best supported family under the newer stability rule:** HGB, selected by mean MAE over six historical rolling origins, with descriptive evidence quality limitations stated above.

The completion artifact, dashboard and lecturer-completion document still identify TabM as champion. The HGB stability artifact is separate and not loaded by serving. To make the project fully consistent, run a clean, reproducible six-origin experiment with saved per-row predictions, lock the model-selection rule before a future untouched period, and then either keep TabM with a stated Validation selection rule or create a new HGB release through the promotion workflow. Do not alter the sealed existing run or claim a prospective Test win from the reused historical Test.

## Main references

- `docs/lecturer_requirements_completion.md`
- `docs/end_to_end.md`
- `docs/four_models_results.md`
- `docs/evidence_extension_results.md`
- `artifacts/four_models/20261214T200105032439Z/RESEARCH_RECOVERED/shared_input_contract.json`
- `artifacts/four_models/20261214T200105032439Z/verification.json`
- `artifacts/completed_project/20261215T032433879481Z/verification.json`
- `artifacts/model_stability_selection/20261215T115052525811Z/REPORT.md`

## Status update: HGB stability release

The audit above records the state before promotion. On 15 December 2026, the six-origin experiment was rerun with saved per-SKU-week predictions, paired weekly bootstrap intervals, full output hashes, and completed candidate logs at `artifacts/model_stability_selection/20261215T154704937381Z/`. HGB was selected by mean origin MAE (2.5122, SD 0.0624, 5/6 origin wins), compared with RF 2.5517 (SD 0.0734, 0/6) and TabM 2.5721 (SD 0.0854, 1/6). HGB−TabM paired pooled MAE difference was −0.0625 (95% weekly-bootstrap interval −0.0895 to −0.0370); HGB−RF was −0.0428 (−0.0530 to −0.0321).

A new timestamped HGB serving release is `artifacts/completed_project/20261215T171455969382Z`; the previous TabM release remains immutable for comparison and rollback. The release's `reports/model_selection.json` records the stability-run provenance and the shared canonical 190-feature HGB artifact source. Its independent `verification.json` reports `passed`, 77 hashes, successful online/offline replay, 13 Delta tables, and unchanged unknown labels. The historical Test MAE is 2.4929 on 12,320 rows; it is retrospective because the period had been inspected previously, and should not be presented as a new blind test.
