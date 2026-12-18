# Data improvement and enrichment: evidence and decisions

Updated 16 December 2026. This note distinguishes deployed pipeline steps from research-only diagnostics and records the controlled augmentation experiment. The source of truth for the experiment is the run manifest and row-level artifacts linked below.

## What is already implemented

| Method | Implementation | Evidence / decision |
|---|---|---|
| Missing-history imputation | `src/enrich/recovery.py` benchmarks global median, SKU median, LOCF, rolling mean, hierarchical peer and HGB repair. Train history is forward cross-fit; later periods use a model frozen on Train. Repaired values create additional lag features only; they never become supervised targets or verified zeros. | On synthetic point/block masks of known labels, selected recovery is HGB. This validates repair as a feature-generation method only; it does not identify the truth of naturally absent labels. See the [archived experiment report](archive/missing_weeks_results.md). |
| Business/catalog enrichment | `src/enrich/research_features.py` joins Category/Brand/Subcategory and creates causal peer aggregates from prior sales, with Train-fitted categorical encoding. | Included in the 190-feature RECOVERED contract and compared on a common cohort. |
| Inventory enrichment | The same module reconstructs available stock from dated opening/movement events and creates lagged inventory, receipts, sales, returns and availability features. No stock snapshot or post-origin movement enters a forecast feature. | Largest measured gain: HGB MAE 2.580588 → 2.486744 for BASE_HGB → HGB_INVENTORY on 12,320 common labeled SKU-weeks; paired weekly bootstrap delta −0.093844, 95% CI [−0.115230, −0.073082]. The inventory audit explicitly says balance reconciliation does not prove complete historical logs or latent demand. Keep in the main RECOVERED feature set, with that limitation. |
| History recovery beyond inventory | HGB_RECOVERED adds causal gap, peer and repaired-history features on top of inventory. | HGB MAE 2.483699; incremental delta vs HGB_INVENTORY −0.003044, 95% CI [−0.008133, 0.001658]. Since the interval crosses zero, this is not evidence of a reliable additional gain. Keep the already specified RECOVERED contract for comparable release/reproducibility; do not claim this incremental part independently improves accuracy. |
| Clustering | `src/enrich/enrichment.py`: Train-only imputation/scaling, MiniBatchKMeans search over K=2,3,4; select by sampled Silhouette; save cluster profiles. Current reference K=2, Silhouette 0.425804. | External Purity/Entropy/ARI compare to Train-only sales-volume terciles, explicitly a proxy rather than expert labels. Reference ARI −0.036221 does not show alignment with volume segments. Use cluster profiles for exploration; cluster features did not improve HGB (HGB_RECLUSTERED MAE 2.485912 vs HGB_RECOVERED 2.483699; delta +0.002212, CI [−0.002476, 0.006718]). Do not promote a second clustering pass as an accuracy improvement. |
| Outlier detection | IsolationForest flags unusual histories in `src/enrich/enrichment.py`; outputs are retained as diagnostic/model features, never automatically deleted. | Saved outlier scores/flags and visual/business profiles support investigation. Without reviewed examples, they are anomaly candidates, not confirmed errors. |
| Zero/unknown weekly labels | `src/quality/apply_ground_truth_evidence.py` applies only evidenced decisions. Missing transaction rows alone, SKU catalog membership, active dates, and zero stock are not treated as proof of zero sales. | Unverified weeks remain NULL / unresolved. This protects the target from converting missing logging into false zero labels. |

The pipeline therefore includes substantive imputation and enrichment, not only duplicate removal and joins. The newly measured gain is primarily inventory context. Estimates used to repair history remain features, not new ground truth.

## Controlled augmentation experiment

Script: `scripts/run_sales_scale_augmentation.py`. Each candidate used the same 190 RECOVERED features, the same Train/Validation/Test partitions and known-label cohort, and the same HGB hyperparameters. Three matched seeds (317/318/319) were run for both baseline and each augmentation. Validation MAE selected the candidate. Test was scored only after selection and is historical, previously inspected data, so its confidence interval is descriptive rather than a fresh confirmatory test.

For each eligible Train SKU, the script creates one synthetic copy of all its Train rows with a single SKU-level multiplicative scale. It scales target magnitude and only magnitude-valued sales-history/peer features. Calendar, categorical, inventory, ratios, label-status/missingness, and all Validation/Test rows remain unchanged. No missing target is imputed or relabeled by this experiment. Final matched-seed run: `20261216T052525265043Z`.

The two scenarios are mild scale 0.90–1.10 and wider scale 0.75–1.25. Full scores, paired predictions, weekly bootstrap intervals, and code/input hashes are under `artifacts/data_improvement/` (see `latest.json`).

**HGB-only matched-seed result:** baseline Validation MAE is 2.471623. Mild scaling averages 2.472580 (worse); wide scaling is selected at 2.468882 (gain 0.002741, about 0.11%). On historical Test, selected wide scaling averages 2.487466 versus 2.490334 (gain 0.002867, about 0.12%). All three paired weekly-bootstrap intervals cross zero: seed 317 delta −0.001882 [−0.009148, 0.005177]; seed 318 −0.002279 [−0.008469, 0.003944]; seed 319 −0.004441 [−0.011823, 0.003065].

### Four-model comparison on the same enriched inputs

Run `20261216T053855653493Z` retrained RF, HGB and TabM with/without the selected wide augmentation, while leaving MA4 unchanged. All used the same 190 RECOVERED columns and temporal partitions; Test refits used Train+Validation. The common cohort where all four families and both treatments have predictions contains 9,471 Validation and 10,662 Test SKU-weeks.

| Split / common cohort | Model | Baseline MAE | Augmented MAE | Delta (aug − base) | Paired weekly 95% CI |
|---|---:|---:|---:|---:|---:|
| Validation, n=9,471 | MA4 | 2.960907 | 2.960907 | 0.000000 | [0.000000, 0.000000] |
| Validation, n=9,471 | RF | 2.687649 | 2.689072 | +0.001424 | [−0.007317, 0.010562] |
| Validation, n=9,471 | HGB | 2.658442 | 2.658122 | −0.000320 | [−0.008697, 0.008150] |
| Validation, n=9,471 | TabM | 2.637633 | 2.635665 | −0.001968 | [−0.011219, 0.007995] |
| Test, n=10,662 | MA4 | 3.098199 | 3.098199 | 0.000000 | [0.000000, 0.000000] |
| Test, n=10,662 | RF | 2.755085 | 2.755251 | +0.000166 | [−0.010640, 0.011032] |
| Test, n=10,662 | HGB | 2.664915 | 2.662655 | −0.002260 | [−0.008361, 0.003437] |
| Test, n=10,662 | TabM | 2.810776 | 2.766052 | −0.044724 | [−0.072243, −0.018639] |

Validation intervals cross zero for all learned models. The historical Test shows a TabM gain on this run; it is previously inspected and does not establish future performance. RF's observed movement is tiny and its paired interval includes zero. Taken together, this comparison shows no material degradation and small improvements for HGB/TabM, with the strongest Test signal for TabM.

**Pipeline decision:** keep the SKU-scale step in the main supervised training path as a train-only augmentation for RF/HGB/TabM. MA4 is unchanged. It duplicates only known Train fit rows, leaves Validation/Test untouched, and does not create zero labels. The final stable HGB uses the same policy when each historical origin is fitted and at release refit. Record this as an empirically supported candidate step with retrospective evidence, not as proof of prospective stability. The implementation is centralized in `src/enrich/augmentation.py`; it is invoked by `src/modeling/modeling.py`, `src/experiments/experiments.py`, `src/modeling/four_models.py`, and the stability selection/refit scripts.

### Stability selection after augmentation

The previous unaugmented six-origin stability run was `artifacts/model_stability_selection/20261215T154704937381Z`. To answer whether augmentation also helps under the actual time-stability selection protocol, the full protocol was rerun with train-only augmentation enabled at every origin; each validation/outer scoring period remained unchanged. The new, sealed run is `artifacts/model_stability_selection/20261216T060441407830Z` and records the augmentation policy and hashes in its manifest.

| Family | Mean MAE across 6 origins | SD across origins | Worst origin MAE | Wins | Pooled MAE |
|---|---:|---:|---:|---:|---:|
| HGB | 2.504777 | 0.056175 | 2.615129 | 5/6 | 2.510218 |
| RF | 2.543879 | 0.069801 | 2.653090 | 0/6 | 2.552586 |
| TabM | 2.567038 | 0.087059 | 2.710872 | 1/6 | 2.575622 |

HGB remains selected by the predeclared lowest mean outer-origin MAE rule. Compared descriptively with the prior unaugmented run, HGB mean origin MAE moved from 2.512191 to 2.504777 and its across-origin SD from 0.062421 to 0.056175; it still won 5/6 origins in both runs. This is a modest improvement on the observed snapshot, not a guarantee for future weeks. The paired weekly bootstrap for the augmented run gives HGB-vs-TabM pooled MAE delta -0.065405, 95% CI [-0.090213, -0.041701], and HGB-vs-RF delta -0.042368, 95% CI [-0.053386, -0.031664].

The augmented run's retrospective Test MAE is 2.489297 (WAPE 28.1713%, n=12,320). Test was not used in model selection, but had been inspected in earlier project analyses, so this is retrospective evidence, not a blind test. The final stability-refit shared-contract HGB artifact is `artifacts/stability_champions/20261216T070544451756Z/champion.joblib` (190 features; 55,102 original Train+Validation rows plus one synthetic copy per eligible row). Its historical test diagnostic is MAE 2.487491; its Validation diagnostic is 2.377571 and is in-sample because the final refit includes Train+Validation. Neither diagnostic determined selection. The completed serving/BI release `artifacts/completed_project/20261216T070814719691Z` selects this stability HGB, and its manifest records that Validation alone selected TabM while the six-origin criterion selected HGB.

## Expert confirmation and defensible proxy evaluation

No external domain expert is required to fit or compare an unsupervised model, calculate internal clustering scores, or complete the course project. The rubric requests external and business validation; it does not require an expert panel. The project uses a transparent ABC/XYZ policy based on observed Train data as a **reference proxy**, evaluates Purity/Entropy/ARI against it, and reports cluster profiles and proposed review actions. The chosen thresholds are project configuration, not universal standards and not expert ground truth; see `docs/business_standards_sources.md` and `configs/business_policy.json`.

Expert/source-owner evidence becomes necessary only for claims that the data cannot establish itself: whether a transaction source was complete, whether a zero-sale week is truly zero, whether a product was actually orderable, what historical timestamp a file arrived, or whether a cluster warrants a real inventory action. Without that evidence, record `UNKNOWN` / `UNVERIFIED`, report proxy validation and its limits, and do not claim factual zero labels, independently verified accuracy, or realized savings. Independent reviewer agreement (for example Cohen's kappa) is measurable only after actual independent annotations exist; it must not be fabricated for the assignment.

## Method selection framework

The required five criteria (runtime, model type, idea, strengths, limitations) are in `docs/additional_algorithm_criteria.md`. For this dataset, the measured comparison favors a conservative policy:

1. Keep inventory enrichment because the controlled common-cohort HGB comparison shows a sizeable and stable reduction in error.
2. Keep the causal RECOVERED contract for release consistency, but attribute most gain to inventory; do not overstate the small recovery increment.
3. Keep one Train-only clustering/anomaly analysis for unsupervised discovery and monitoring. Its use is diagnostic/business exploration, not a demonstrated accuracy boost.
4. Keep the modest SKU-coherent scale augmentation in the main training path: the augmented stability rerun retained HGB as champion, modestly lowered its mean/SD across the six observed origins, and did not alter Validation/Test data. Recheck it as new forward weeks arrive; current evidence is historical and cannot guarantee future gains.
5. Never replace unknown labels with zero just to improve apparent model scores.

The cautious augmentation decision is consistent with forecasting research that reports mixed results and emphasizes dataset/model dependence; augmentation must be tested on the actual forecast task, not assumed beneficial from image-style duplication. See [empirical augmentation evaluation for univariate forecasting](https://www.sciencedirect.com/science/article/pii/S0031320322006124) and the [time-series augmentation survey and taxonomy](https://link.springer.com/article/10.1007/s00521-023-08459-3).
