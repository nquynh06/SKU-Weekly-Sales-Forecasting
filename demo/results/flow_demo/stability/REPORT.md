# Time-stable model selection on the main RECOVERED pipeline

Run: `20261220T134208408653Z`. Model selection uses six pre-Test rolling origins. The final test window is scored only after the family and configuration protocol are locked.

## Outer prequential results

| Family | Origins | Mean origin MAE | SD across origins | Worst origin MAE | Pooled MAE | Mean WAPE % | Mean bias | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HGB | 6 | 2.5048 | 0.0562 | 2.6151 | 2.5102 | 28.13 | -0.1270 | 5 |
| RF | 6 | 2.5439 | 0.0698 | 2.6531 | 2.5526 | 28.57 | -0.0301 | 0 |
| TabM | 6 | 2.5670 | 0.0871 | 2.7109 | 2.5756 | 28.82 | -0.2674 | 1 |

Family selected by the predeclared primary criterion, lowest mean outer-origin MAE: **HGB**.
Final historical Test score (2025-08-11–2025-12-22), selected family/configuration fixed before scoring: MAE 2.4893, RMSE 3.4324, WAPE 28.17%, bias -0.1325, n=12,320.

## Protocol and limitations

- Every fold rebuilds the baseline history cluster, catalog encoder, gap cluster and inventory/peer features from the same source snapshot. Learned transforms fit only on the fold's training rows.
- RF, HGB and TabM receive the same fold-specific full RECOVERED-style feature columns and the same known-label eligible rows. Each has four candidate configurations. MA4 remains a fixed comparator in the original pipeline, not a tuned learned family in this experiment.
- The final pre-Test validation window is five weeks, shorter than the six 13-week windows; it only scores the final outer period with settings selected earlier. The six outer scored origins are the primary stability evidence.
- History repair is fixed to causal rolling13 and used only to make lag features. Unknown labels remain NULL and are never added to supervised fitting or scoring.
- The source snapshot contains only 130 weekly dates and current verified labels; results establish performance for this observed-label cohort, not latent demand during unknown weeks.
- The historical test has been viewed in prior analyses. Treat its result as retrospective evidence, not a new blind confirmation.

## Files

- `prequential_scores.csv`: fold-level scored model results.
- `candidate_search.json`: every candidate and tuning score.
- `origin_feature_contracts.json`: fold size and exact feature list.
- `selected_configurations.json`: locked family configurations by origin.
- `prequential_predictions.parquet`: paired predictions for each scored SKU-week.
- `paired_week_bootstrap.csv`: uncertainty on paired model differences.
- `final_model.joblib` and `final_test_predictions.csv`: selected historical refit and its retrospective test predictions.
