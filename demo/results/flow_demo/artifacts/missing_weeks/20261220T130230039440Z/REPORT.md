# Missing-week experiments

Run: `20261220T130230039440Z`; baseline: `20261220T124308335461Z`.

## Main experiment: original observed ground truth

All original targets and time splits are unchanged. Rows with unknown labels are never scored or used as pseudo-labels. Validation selects hyperparameters and the challenger before Test is scored. Historical Test was previously examined, so this is not a blind prospective holdout.

| model | n | mae | rmse | wape_pct |
|---|---|---|---|---|
| HGB_RECLUSTERED | 12320 | 2.480435 | 3.417242 | 28.071028 |
| HGB_RECOVERED | 12320 | 2.481341 | 3.416297 | 28.081281 |
| HGB_INVENTORY | 12320 | 2.484123 | 3.420186 | 28.112757 |
| RF_RECLUSTERED | 12320 | 2.540677 | 3.524955 | 28.752777 |
| RF_RECOVERED | 12320 | 2.542211 | 3.524972 | 28.770139 |
| RF_INVENTORY | 12320 | 2.560750 | 3.562608 | 28.979951 |
| HGB_PEER | 12320 | 2.570424 | 3.591220 | 29.089430 |
| BASE_HGB | 12320 | 2.574994 | 3.605528 | 29.141149 |
| HGB_GAP | 12320 | 2.579806 | 3.619208 | 29.195599 |
| BASE_RF | 12320 | 2.618313 | 3.682049 | 29.631385 |
| RF_PEER | 12320 | 2.636318 | 3.705509 | 29.835151 |
| RF_GAP | 12320 | 2.642121 | 3.723815 | 29.900824 |

## Paired improvement relative to BASE_HGB

| model | n | delta_mae | ci95_low | ci95_high |
|---|---|---|---|---|
| BASE_RF | 12320 | 0.043319 | 0.023707 | 0.064006 |
| RF_GAP | 12320 | 0.067127 | 0.035670 | 0.099384 |
| HGB_GAP | 12320 | 0.004811 | -0.011797 | 0.020994 |
| RF_PEER | 12320 | 0.061324 | 0.029331 | 0.097089 |
| HGB_PEER | 12320 | -0.004570 | -0.012049 | 0.002693 |
| RF_INVENTORY | 12320 | -0.014244 | -0.041761 | 0.019012 |
| HGB_INVENTORY | 12320 | -0.090872 | -0.109660 | -0.071167 |
| RF_RECOVERED | 12320 | -0.032783 | -0.056469 | -0.006245 |
| HGB_RECOVERED | 12320 | -0.093653 | -0.113344 | -0.074656 |
| RF_RECLUSTERED | 12320 | -0.034318 | -0.056707 | -0.008458 |
| HGB_RECLUSTERED | 12320 | -0.094559 | -0.112246 | -0.075421 |

Negative delta MAE favors the candidate. Confidence intervals resample whole test weeks; they are descriptive, do not account for searching many variants, and do not validate naturally missing labels.

## Masked and censored observations

| pattern | method | mean_mae | sd_mae | mean_rmse | total_scored |
|---|---|---|---|---|---|
| blocks | global_median | 5.447407 | 0.212982 | 7.816735 | 3669 |
| blocks | hgb | 2.532954 | 0.050401 | 3.526021 | 3669 |
| blocks | hierarchical_peer | 3.127294 | 0.087883 | 4.328460 | 3669 |
| blocks | locf | 3.617479 | 0.078234 | 5.183506 | 3669 |
| blocks | rolling13 | 2.699555 | 0.060460 | 3.896599 | 3669 |
| blocks | sku_median | 3.015048 | 0.139106 | 4.468258 | 3669 |
| censored | global_median | 4.959850 | 0.149396 | 6.697549 | 3669 |
| censored | hgb | 2.509478 | 0.046359 | 3.475252 | 3669 |
| censored | hierarchical_peer | 3.091003 | 0.087063 | 4.231459 | 3669 |
| censored | locf | 3.512824 | 0.060587 | 4.964344 | 3669 |
| censored | rolling13 | 2.658448 | 0.064677 | 3.797949 | 3669 |
| censored | sku_median | 2.937256 | 0.117035 | 4.276332 | 3669 |
| censored | uncorrected | 5.842677 | 0.172899 | 7.639445 | 3669 |
| points | global_median | 5.324728 | 0.077000 | 7.531849 | 7437 |
| points | hgb | 2.593675 | 0.076977 | 3.550630 | 7437 |
| points | hierarchical_peer | 3.069345 | 0.086131 | 4.168357 | 7437 |
| points | locf | 3.588678 | 0.179554 | 5.202213 | 7437 |
| points | rolling13 | 2.736536 | 0.105165 | 3.861392 | 7437 |
| points | sku_median | 3.007799 | 0.096231 | 4.387367 | 7437 |

Masks remove originally observed labels at isolated points or four-calendar-week blocks. Three fixed seeds are used. Partial censoring is simulated and supplies a lower bound; it is not an annotation of actual stockouts. Because this snapshot has only positive verified targets, these recovery tests measure positive-label reconstruction only.

## Unverified zero sensitivity scenario

| model | n | mae | rmse | wape_pct |
|---|---|---|---|---|
| MA4 | 16513 | 2.225474 | 3.567956 | 34.185667 |
| HGB | 16513 | 1.962024 | 3.034263 | 30.138795 |
| RF | 16513 | 2.002394 | 3.149118 | 30.758928 |
| OCCURRENCE_SIZE | 16513 | 1.949218 | 3.039904 | 29.942073 |
| Croston | 16513 | 3.610632 | 5.554888 | 55.463179 |
| SBA | 16513 | 3.458497 | 5.213461 | 53.126228 |
| TSB | 16513 | 2.147693 | 3.438194 | 32.990871 |
| HGB_TSB_BLEND | 16513 | 1.962024 | 3.034263 | 30.138795 |

These zeros assume a complete feed and continued SKU activity after its first observed sale. They are labeled ASSUMED_ZERO_NOT_VERIFIED, live in separate files, and never alter the main ground truth. Scores here must not be ranked against main-experiment scores. Occurrence-size, Croston, SBA, TSB and an HGB/TSB hybrid are tested in this conditional scenario only; supervised occurrence cannot be validated from the original positive-only labels.

## Inventory and methodology

Inventory is reconstructed from dated opening balances and available-condition inflows/outflows. The initial state before an SKU's first movement is assumed zero. Features use only the previous closed week. End-balance reconciliation is diagnostic, not independent proof of log completeness. The target remains completed sales, not latent unconstrained demand.

Research adaptations: [Svetunkov & Sroginis (2025)](https://arxiv.org/html/2504.05894v2), [FreshRetailNet-50K (2025, revised 2026)](https://arxiv.org/html/2505.16319v6), [Kislinskii & Hameed (2026 preprint)](https://arxiv.org/html/2609.14718v1). This implements causal gap features, peer information, a ledger, recovery experiments, occurrence-size and classical/hybrid baselines; it does not claim to reproduce AID model selection or the exact FreshRetailNet neural architecture.

Inspect validation_search.json, locked_selection.json, inventory_audit.json, forward_crossfit_folds.json, seed_stability.csv, metrics_by_gap.csv, and manifest.json for full evidence.
