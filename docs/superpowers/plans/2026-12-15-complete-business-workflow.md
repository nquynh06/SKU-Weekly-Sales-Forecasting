# Complete Business Workflow Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the lecturer audit with sourced operational policies, live RECOVERED inference, business evaluation, monitoring, evidence ingestion and honest limitations.

**Architecture:** Preserve sealed training artifacts. A versioned completion run packages saved models and frozen research transforms, reconstructs research inputs from uploaded histories and inventory, writes actual Delta Gold/Serve tables and measures business scenarios on unchanged labeled cohorts. Research-backed rules are explicitly policy assumptions, not human approvals or missing real-world evidence.

**Tech Stack:** Python/pandas/sklearn, official TabM, delta-rs, Streamlit, pytest, nbformat.

**Spec:** `docs/lecturer_requirements_audit.md` and current user authorization to implement missing items with researched sources.

## Global Constraints

- Keep all original unknown targets NA; never claim inferred rules are human truth.
- Fit policies/calibration on Train/Validation only; Test only reporting.
- Preserve old runs and input hashes; no commit or push requested.
- Windows workspace; native PowerShell; CPU two threads.
- Accuracy/timeliness evidence must carry source provenance; absent evidence stays unavailable.

## Review Focus

- Short post-fit histories need enough prefix for frozen recovery; reject insufficient context rather than silently change features.
- Future movements and target-week labels must not affect origin features.
- New SKU/category, duplicate keys, malformed or incomplete inventories must fail clearly or use explicit unknown policy.
- Missing labels cannot improve measured completeness or enter cost/accuracy denominators.
- No cost threshold, cluster reference, alert or service-level scenario may masquerade as an industry-mandated number or independent annotation.

### Task 1: Research and policies
Files: `configs/business_policy.json`, `docs/business_standards_sources.md`, `docs/business_data_contract.md`.
- [ ] Read SAP ABC/XYZ, MIT inventory economics, GOV.UK DQ, operational model-monitoring guidance and AccTEMPO primary methods.
- [ ] Record exact applied vs configurable rules, provenance, units and unavailable facts.
- [ ] Define semantic contracts, required evidence schemas and acceptance limits.

### Task 2: Frozen research input reconstruction
Files: `src/workflow/research_serving.py`, `tests/test_business_completion.py`.
Interfaces: `prepare_research(history, metadata, inventory, transforms, config, through_week)` -> frame; `predict_research(...)` -> keyed forecasts and diagnostics.
- [ ] Failing tests: missing-week lag preservation, frozen recovery, target/future perturbation, duplicate/schema rejection, replay saved features.
- [ ] Reuse existing feature builders and frozen model; no refits at inference.
- [ ] Verify next-week and historical Test inputs/predictions equal sealed artifact.

### Task 3: Operational analysis and evidence
Files: `src/workflow/business.py`, `src/workflow/evidence.py`, `src/workflow/operations.py`, tests.
Interfaces: Train-only ABC/XYZ policy reference, aligned model cost scenarios, group monitoring/retrain events, evidence-based independent accuracy/arrival/annotation metrics.
- [ ] Failing tests: ABC boundary, unknown coverage, cost sign and calibration cutoff, absent evidence, invalid corroboration, persistent-alert decision.
- [ ] Implement sourced policies with explicit missing/assumption statuses and source URLs.
- [ ] Evaluate cluster reference and actionable profiles; no assertion of independent human ground truth.
- [ ] Add failure-mode injection tests and regression cohort guards.

### Task 4: Versioned seven-component completion
Files: `src/workflow/completion.py`, CLI, dashboard.
- [ ] Failing integration checks for immutable inputs, real Delta Gold/Serve, model replay and new-source inference.
- [ ] `complete-project` packages verified baseline/research/four-model lineage, business analysis, monitoring, evidence status and release manifest.
- [ ] `predict-research` accepts actual source folder or weekly history plus catalog/inventory, records ingest timestamps and diagnostics.
- [ ] Dashboard supports RECOVERED upload inference and shows policies, costs, profiles, monitoring and caveats.

### Task 5: Measurement and delivery
Files: notebook 07, generated result report, lecturer audit update, README and architecture diagram.
- [ ] Run the complete test suite and actual full completion on existing full artifacts.
- [ ] Execute notebook with recomputed metrics, read actual Delta, test dashboard/source upload parity.
- [ ] Review code once, fix material findings, record residual evidence limits without inventing approvals.
- [ ] Publish exact commands and result paths; no remote publish or commit.

## Execution ledger

- Plan authorized by current user request; execute inline without another approval handoff.
- Existing working tree contains user work; preserve it. No worktree copy or commit of unrelated files.
- Tasks 2 -> 4: frozen transforms must reconstruct the same 190 ordered inputs.
- Tasks 1 -> 3 -> 4: policy config fixes thresholds before any Test metrics are examined.
- Task 1: complete — SAP ABC/XYZ, MIT newsvendor, GOV.UK DQ, GS1 timing, Databricks monitoring and primary AccTEMPO scope recorded with configurable project policies.
- Task 2: complete — frozen feature parity demonstrated on 190 columns and 902 SKU rows, all four forecast families; no refit in inference.
- Task 3: complete — business cost/reference, independent-evidence contracts, group monitoring, consecutive-week triggers, checkpoint/input guards implemented and regression-tested.
- Task 4: complete — real Delta Gold/Serve and raw-source dashboard tested; candidate releases separated from promotion, gate excludes prior-fitted dates and Test.
- Review: read-only review found six material issues plus history/checkpoint integrity; corrected with targeted failing tests before fixes. No remaining review finding is intentionally ignored.
- Ruling: commit/push omitted — user authorized implementation, not publication; unrelated working-tree changes preserved on local branch `complete-business-workflow`.
- Task 5: complete — final release `artifacts/completed_project/20261215T032433879481Z`, verification passed; 79 tests + 5 subtests passed (one pre-existing HGB sMAPE warning); notebook 07 executed seven code cells; real dashboard raw-source button replayed 902 SKU rows/all four families. Unchanged snapshot retraining plan correctly returned observe. Results, sources and all 18 lecturer bullets are in `docs/lecturer_requirements_completion.md`; exact commands in `docs/completed_project_guide.md`.
