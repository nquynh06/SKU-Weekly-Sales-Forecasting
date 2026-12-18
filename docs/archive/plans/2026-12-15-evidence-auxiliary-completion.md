# Evidence and Auxiliary AccTEMPO Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans inline. Track results below; existing authorized branch and working tree are retained.

**Goal:** Finish every measurable limitation using actual cross-source records, operational timestamps, SKU-specific economics, source-agreement kappa and a separately named auxiliary classification AccTEMPO experiment.

**Architecture:** Versioned extension of the verified completion release. Never overwrite main regression targets or old artifacts. Cross-source audits are retrospective diagnostics; only Train records estimate cost parameters, label thresholds and preprocessing. Auxiliary phases expose chronological history prefixes with fixed targets and fixed cohorts.

**Tech Stack:** pandas/sklearn, CPU PyTorch RNN/GRU/LSTM probes, delta-rs, Streamlit, nbclient, pytest.

**Spec:** Latest user request plus `docs/lecturer_requirements_completion.md` and `docs/business_standards_sources.md`.

## Global Constraints
- Missing natural labels remain NA; absent corroboration is not zero.
- Audit records and final-status timestamps never enter historical predictors.
- Source agreement is not renamed independent human annotation; operational latency is not ingest arrival.
- SKU price/cost/lead-time estimates and class cutoffs fit Train only; calibration/tuning use Validation only.
- Retain all six measured AccTEMPO factors; no factor is filled with a convenient 1.
- Explicitly record adaptation: sales-level auxiliary task, three recurrent probes, tabular-to-sequence masks and phase windows; main H=1 regression stays separate.

## Review Focus
- Orphan/duplicate linked movements, partial payments and missing status dates.
- Negative event delays and right-censored observations at audit horizon.
- Missing/invalid price or cost, margins <=0, and cost calibration cohort mismatch.
- Phase-cohort shifts, future-label leakage, all-empty early sequences and invalid probabilities.
- Weighted phase/model aggregation and misleading human/causal/profit claims.

### Task 1: Source audit and operational latency
Files: `source_audit.py`, tests, `configs/evidence_extension.json`.
- [x] Tests fail: linked multi-movement aggregation, missing corroboration stays NA, horizon cutoff, timestamp chronology and train-only economics.
- [x] Implement line/order/SKU-week reconciliation for inventory/payment/shipment; emit actual agreement and mismatch queues.
- [x] Measure order-to-sale/payment/delivery plus receipt lead times; expose right censoring and distinguish from ingest SLA.
- [x] Calculate weighted train-only SKU prices/costs and observed receipt lead times, then source-unit loss scenarios on common Test populations.

### Task 2: Auxiliary classifiers and AccTEMPO
Files: `auxiliary_classification.py`, weighted `quality.acc_tempo`, tests.
- [x] Test phase prefixes, locked train cutoffs, skip unknown labels, effective masks and softmax/sanity equations.
- [x] Fit Train-only three-tier sales labels, RAW/MEDIAN/MEAN, four cumulative history prefixes, RNN/GRU/LSTM committee.
- [x] Train missingness-only logistic probe and compute actual macro-AUC, all six sanity factors, F1/BalAcc/MCC/kappa and original M3 equations.
- [x] Aggregate uniform models and weighted early phases to M2/M1, preserve predictions/curves/checkpoints/config/hash provenance.

### Task 3: Integrate, measure and deliver
Files: `limitation_completion.py`, CLI, dashboard, notebook 08, result and source docs.
- [x] Versioned extension command; add reports to Delta/SQLite and dashboard without modifying sealed completion.
- [x] Run full source audit and all auxiliary experiments; run test suite and notebook; recompute metrics and cross-check labels/keys.
- [x] Read-only review, fix substantive findings, write exact end-to-end commands and update requirement statuses.

## Ledger
- Execution already authorized; no approval handoff or publishing requested.
- Research: Appendix A/B/C of TEMPO-DQ is now readable via indexed PDF text; direct PDF download returned HTTP 403, so provenance cites indexed primary pages.
- Main forecasting release stays immutable; no replacement of verified labels by reconciled quantities or class outputs.

- Completed sealed run: 20261215T040208897319Z; 125 artifact hashes, 7 real Delta tables, 72 probability model replays, 72 metric rows and 144 cost rows recomputed.
- Notebook 08: seven code cells executed. Dashboard actual raw-source button: 902 SKU rows/all four families; supplementary evidence views loaded.
- Read-only review: fixed datetime JSON serialization and shipment-status-before-dispatch handling using failing-to-passing regression tests. Invalid payments cannot establish settlement.
- Actual receipt collector captured 68,317 historical versions as backfill, prospective sample=0; no fabricated historical SLA.
- Final workflow suite: 62 passed in 55.43s; compilation and real dashboard replay passed. No remote publication or commit.
