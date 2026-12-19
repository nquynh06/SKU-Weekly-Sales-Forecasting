"""Standalone strict/scenario label audit and paired stability ranking; no promotion."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_time_stable_model_selection as stability
from scripts.audit_zero_week_cross_tables import run as screen
from src.data.build_ground_truth import build
from src.data.clean_transactions import clean_transactions, load_csv
from src.data.sku_lifecycle import make_audit
from src.enrich.augmentation import SALES_SCALE_POLICY
from src.enrich.research_features import catalog
from src.ingest.source_audit import linked_movement_comparison
from src.process.features import KEYS, TARGET, validate_panel

STATUS = "ASSUMED_ZERO_STATIC_EXTRACT_NOT_VERIFIED"
ASSUMPTION = "Complete static order extract across all relevant channels/days; NOT VERIFIED"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def label_scenario(strict, screening, blocked_skus=()):
    """Preserve strict columns; put assumptions in explicitly separate columns."""
    validate_panel(strict)
    if screening[KEYS].isna().any().any() or screening.duplicated(KEYS).any():
        raise ValueError("Missing/duplicate screening keys")
    check = screening.merge(strict[KEYS + [TARGET]], on=KEYS, how="left",
                            validate="one_to_one", indicator=True)
    if (check._merge.ne("both").any() or check[TARGET].notna().any()
            or len(screening) != int(strict[TARGET].isna().sum())):
        raise ValueError("Screening must contain only unknown keys present in strict truth")
    extra = ["reconstructed_stock_days_positive", "reconstructed_week_min_stock",
             "linked_accepted_receipt_units", "linked_receipt_lines"]
    extra += [c for c in ("ProductID", "DateConflictSalesLines", "ProductWindowEvidence") if c not in strict]
    out = strict.merge(screening[KEYS + extra], on=KEYS, how="left", validate="one_to_one")
    out = out.astype(strict.dtypes.to_dict())
    unknown = out[TARGET].isna()
    safe = (unknown & out.ProductID.notna() & out.DateConflictSalesLines.eq(0)
            & out.ProductWindowEvidence.eq("within_recorded_product_window")
            & ~out.SKU_ID.isin(blocked_skus))
    tier_a = safe & out.reconstructed_stock_days_positive.eq(7)
    # ponytail: Tier B is review-only; a separate protocol is needed to train on it.
    tier_b = safe & ~tier_a & (out.reconstructed_stock_days_positive.gt(0)
                             | out.linked_accepted_receipt_units.gt(0))
    out["zero_rule_tier"] = np.select([~unknown, tier_a, tier_b],
                                      ["OBSERVED", "A", "B_REVIEW_ONLY"], default="C_KEEP_NULL")
    out["scenario_quantity"] = out[TARGET].astype(float)
    out.loc[tier_a, "scenario_quantity"] = 0.0
    out["scenario_label_status"] = out.label_status
    out.loc[tier_a, "scenario_label_status"] = STATUS
    out["scenario_assumption"] = np.where(tier_a, ASSUMPTION, "")
    out["zero_rule_evidence"] = np.where(tier_a,
        "Products full-week window; no lifecycle/reconciliation conflict; "
        "InventoryMovements reconstructed available end-of-day stock > 0 on 7 days; "
        "PurchaseReceiptLines linked via PurchaseOrderLines (supporting only)", "")
    out["review_decision"] = np.where(tier_a, "PENDING_HUMAN_REVIEW_NOT_CERTIFIED", "NOT_APPROVED")
    pd.testing.assert_frame_equal(out[strict.columns], strict.reset_index(drop=True))
    return out


def audit(base, output):
    reports = output / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    snapshot = base / "source_snapshot"
    paths = sorted(snapshot.glob("*.csv"))
    if len(paths) != 27:
        raise ValueError(f"Expected 27 source tables, found {len(paths)}")
    inventory = []
    for path in paths:
        rows = sum(len(chunk) for chunk in pd.read_csv(path, dtype="string", chunksize=50000))
        columns = pd.read_csv(path, nrows=0).columns.tolist()
        digest = stability.sha256(path)
        if digest != stability.sha256(ROOT / "data/raw" / path.name):
            raise ValueError(f"Raw/snapshot hash mismatch: {path.name}")
        inventory.append({"table": path.stem, "rows": rows, "columns": ";".join(columns),
                          "sha256": digest, "feed_completeness_certified": False})
    pd.DataFrame(inventory).to_csv(reports / "source_27_table_audit.csv", index=False)
    strict_path = base / "splits/ground_truth.csv"
    strict_hash = stability.sha256(strict_path)
    strict = pd.read_csv(strict_path, dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    strict = strict.sort_values(KEYS).reset_index(drop=True)
    clean, excluded, cleaning = clean_transactions(load_csv(snapshot / "SalesOrders.csv"),
                                                  load_csv(snapshot / "SalesOrderLines.csv"))
    cleaning.to_csv(reports / "transaction_cleaning_summary.csv", index=False)
    clean_path = output / "clean_sales.csv"
    clean.to_csv(clean_path, index=False)
    lifecycle, candidates, summary = make_audit(snapshot, clean_path, strict.WeekStart.min(), strict.WeekStart.max())
    summary.to_csv(reports / "lifecycle_summary.csv", index=False)
    lifecycle.to_csv(reports / "sku_lifecycle_audit.csv", index=False)
    candidate_path = output / "activity_candidates.csv"
    candidates.to_csv(candidate_path, index=False)
    rebuilt, _ = build(candidate_path, clean_path)
    rebuilt = rebuilt.sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(rebuilt[KEYS], strict[KEYS])
    np.testing.assert_allclose(rebuilt[TARGET].astype(float), strict[TARGET].astype(float), equal_nan=True)
    pd.testing.assert_series_equal(rebuilt.label_status, strict.label_status)
    screening, _ = screen(snapshot, candidate_path, output / "cross_table")
    movements = pd.read_csv(snapshot / "InventoryMovements.csv", dtype="string")
    horizon = pd.to_datetime(movements.MovementDateTime, format="mixed").max() + pd.Timedelta(days=1)
    lines, _, orphans = linked_movement_comparison(clean, movements, horizon)
    bad_lines = lines.loc[lines.reference_status.ne("MATCH")]
    bad_excluded = excluded.loc[~excluded._ExcludeReason.isin(["exact_duplicate_sales_line", "cancelled_order"])]
    blocked = set(bad_lines.SKU_ID.dropna()) | set(orphans.SKU_ID.dropna()) | set(bad_excluded.SKU_ID.dropna())
    scenario = label_scenario(strict, screening, blocked)
    scenario["split"] = np.select([scenario.WeekStart.le("2025-03-24"),
                                    scenario.WeekStart.le("2025-08-04")],
                                   ["train", "validation"], default="test")
    scenario.to_parquet(output / "label_panel.parquet", index=False)
    scenario.to_csv(reports / "ground_truth_labels.csv.gz", index=False,
                    compression={"method": "gzip", "mtime": 0})
    scenario.loc[scenario.zero_rule_tier.eq("A")].to_csv(reports / "tier_a_labels_review.csv", index=False)
    scenario.loc[scenario.zero_rule_tier.eq("B_REVIEW_ONLY")].to_csv(reports / "tier_b_review_only.csv", index=False)
    counts = scenario.groupby(["split", "zero_rule_tier"], observed=True).size().rename("rows").reset_index()
    counts.to_csv(reports / "label_counts.csv", index=False)
    checks = {"strict_hash_before": strict_hash, "strict_hash_after": stability.sha256(strict_path),
              "source_tables": len(paths), "rows": len(strict), "skus": int(strict.SKU_ID.nunique()),
              "observed_positive": int(strict[TARGET].gt(0).sum()), "verified_zero": int(strict[TARGET].eq(0).sum()),
              "assumed_zero": int(scenario.zero_rule_tier.eq("A").sum()),
              "remaining_unknown": int(scenario.scenario_quantity.isna().sum()),
              "observed_units_preserved": float(strict[TARGET].sum()),
              "movement_status_counts": lines.reference_status.value_counts().to_dict(),
              "orphan_sale_movements": len(orphans), "blocked_skus": sorted(blocked),
              "human_review_completed": False, "external_llm_data_upload": False,
              "stock_interpretation": "7 positive end-of-day balances; not continuous in-stock proof",
              "strict_rebuilt_from_raw_and_reconciled": True}
    if checks["strict_hash_before"] != checks["strict_hash_after"]:
        raise AssertionError("Strict truth changed")
    write_json(reports / "ground_truth_verification.json", checks)
    print(json.dumps(checks, indent=2), flush=True)
    return scenario


def training_branch(frame, scenario, train_end, branch):
    """Only change past training targets; never recalculate X from assumed labels."""
    if branch not in {"strict", "scenario"}:
        raise ValueError(f"Unknown branch: {branch}")
    result = frame.copy()
    pd.testing.assert_frame_equal(result[KEYS], scenario[KEYS])
    pd.testing.assert_series_equal(frame[TARGET], scenario[TARGET])
    added = (scenario.zero_rule_tier.eq("A") & frame.WeekStart.le(pd.Timestamp(train_end))
             & frame.eligible)
    if branch == "scenario":
        result.loc[added, TARGET] = 0.0
    fit = result.WeekStart.le(pd.Timestamp(train_end)) & result.eligible & result[TARGET].notna()
    return result, fit, int(added.sum()) if branch == "scenario" else 0


def metrics(y, pred):
    y, pred = np.asarray(y, dtype=float), np.maximum(0, np.asarray(pred, dtype=float))
    if not len(y) or not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("Empty/nonfinite scoring cohort")
    error = pred - y
    return {"n": len(y), "mae": float(abs(error).mean()), "rmse": float(np.sqrt((error ** 2).mean())),
            "wape_pct": float(100 * abs(error).sum() / abs(y).sum()) if abs(y).sum() else None,
            "bias": float(error.mean())}


def bootstrap(block):
    delta = block.assign(delta=abs(block.scenario - block[TARGET]) - abs(block.strict - block[TARGET]))
    weekly = delta.groupby(["origin", "WeekStart"]).delta.agg(["sum", "count"]).reset_index()
    rng = np.random.default_rng(stability.SEED)
    numerator, denominator = np.zeros(5000), np.zeros(5000)
    for _, fold in weekly.groupby("origin", sort=False):
        ix = rng.integers(0, len(fold), size=(5000, len(fold)))
        numerator += fold["sum"].to_numpy()[ix].sum(axis=1)
        denominator += fold["count"].to_numpy()[ix].sum(axis=1)
    return {"mae_delta_scenario_minus_strict": float(delta.delta.mean()),
            "ci95_low": float(np.quantile(numerator / denominator, .025)),
            "ci95_high": float(np.quantile(numerator / denominator, .975))}


def tuning_trial(family, params, branch_frame, features, fit, valid, cache=None):
    if cache is not None and cache.exists():
        return joblib.load(cache)
    with threadpool_limits(limits=stability.THREADS):
        model = stability.fit_candidate(family, params, branch_frame, features, fit, valid)
        pred = np.maximum(0, model.predict(branch_frame.loc[valid, features]))
        result = metrics(branch_frame.loc[valid, TARGET], pred)
        trial = result, getattr(model, "best_epoch_", None), pred
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(trial, cache.with_suffix(".tmp"))
            cache.with_suffix(".tmp").replace(cache)
        return trial


def rank(base, research, output, scenario):
    reports = output / "reports"
    strict = pd.read_csv(base / "splits/ground_truth.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    strict = strict.sort_values(KEYS).reset_index(drop=True)
    inventory = pd.read_csv(research / "inventory_weekly_features.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    metadata = catalog(base / "source_snapshot")
    grid = stability.candidates()
    searches, scores, predictions, contracts = [], [], [], []
    locked = {branch: {} for branch in ("strict", "scenario")}
    completed = []
    checkpoint = output / "ranking_checkpoint.joblib"
    if checkpoint.exists():
        state = joblib.load(checkpoint)
        searches, scores, predictions, contracts, locked, completed = state

    def run_origin(name, train_end, valid_end, tune, previous=None):
        if name in completed:
            print(f"Resume completed origin: {name}", flush=True)
            return
        frame, features, _, _, _ = stability.prepare_origin(
            strict, metadata, inventory, name, train_end, min(valid_end, stability.FINAL_TEST_START), output)
        valid = frame.WeekStart.gt(train_end) & frame.WeekStart.le(valid_end) & frame.eligible & frame[TARGET].notna()
        assumed = (frame.WeekStart.gt(train_end) & frame.WeekStart.le(valid_end) & frame.eligible
                   & scenario.zero_rule_tier.eq("A"))
        infer = valid | assumed
        x_hash = pd.util.hash_pandas_object(frame[features], index=True).to_numpy().tobytes()
        contracts.append({"origin": name, "train_end": train_end, "validation_end": valid_end,
                          "features": features, "feature_count": len(features),
                          "shared_X_sha256": hashlib.sha256(x_hash).hexdigest(),
                          "feature_fit_policy": "refit strict-known training prefix; identical X/eligibility in both branches"})
        for branch in locked:
            branch_frame, fit, added = training_branch(frame, scenario, train_end, branch)
            pd.testing.assert_frame_equal(branch_frame[features], frame[features])
            selected = {}
            for family, configs in grid.items():
                if previous is not None:
                    choice = locked[branch][previous][family]
                    model = stability.fit_candidate(family, choice["params"], branch_frame, features, fit, valid,
                                                    validation=False, epochs=choice["best_epoch"])
                    pred = np.maximum(0, model.predict(frame.loc[infer, features]))
                    part = frame.loc[infer, KEYS + [TARGET]].copy()
                    part["prediction"], part["branch"], part["model"], part["origin"] = pred, branch, family, name
                    part["cohort"] = np.where(part[TARGET].notna(), "strict_known", "assumed_zero_NOT_VERIFIED")
                    part["scored_quantity"] = part[TARGET].fillna(0)
                    predictions.append(part)
                    for cohort, group in part.groupby("cohort"):
                        scores.append({"branch": branch, "model": family, "origin": name, "cohort": cohort,
                                       "train_rows": int(fit.sum()), "train_assumed_zero_rows": added,
                                       "strict_known_available": int(valid.sum()), "coverage": 1.0,
                                       **metrics(group.scored_quantity, group.prediction)})
                    scores.append({"branch": branch, "model": family, "origin": name,
                                   "cohort": "scenario_all_labeled_NOT_VERIFIED",
                                   "train_rows": int(fit.sum()), "train_assumed_zero_rows": added,
                                   "strict_known_available": int(valid.sum()), "coverage": 1.0,
                                   **metrics(part.scored_quantity, part.prediction)})
                    print(f"{name} {branch} {family}: {scores[-1]}", flush=True)
                    del model
                if tune:
                    trials = []
                    cache_key = hashlib.sha256(pd.util.hash_pandas_object(
                        branch_frame[[*features, TARGET]], index=True).to_numpy().tobytes()
                        + json.dumps(configs, sort_keys=True).encode()).hexdigest()
                    cache_dir = output / "trial_cache" / name / branch / cache_key
                    with joblib.parallel_config(backend="loky", n_jobs=3, inner_max_num_threads=2):
                        results = joblib.Parallel()(joblib.delayed(tuning_trial)(
                            family, params, branch_frame, features, fit, valid,
                            cache_dir / f"{family}_{candidate}.joblib") for candidate, params in enumerate(configs))
                    for candidate, (params, (result, epoch, _)) in enumerate(zip(configs, results)):
                        searches.append({"branch": branch, "origin": name, "model": family, "candidate": candidate,
                                         "params": params, "best_epoch": epoch, **result})
                        trials.append((result["mae"], candidate, params, epoch))
                        print(f"{name} {branch} {family} candidate {candidate}: {result['mae']:.5f}", flush=True)
                    _, candidate, params, epoch = min(trials, key=lambda row: (row[0], row[1]))
                    selected[family] = {"candidate": candidate, "params": params, "best_epoch": epoch}
                    if name == "official_validation":
                        result, _, pred = results[candidate]
                        part = frame.loc[valid, KEYS + [TARGET]].copy()
                        part["prediction"], part["branch"], part["model"], part["origin"] = pred, branch, family, name
                        predictions.append(part.assign(cohort="strict_known", scored_quantity=part[TARGET]))
                        scores.append({"branch": branch, "model": family, "origin": name, "cohort": "strict_known",
                                       "train_rows": int(fit.sum()), "train_assumed_zero_rows": added,
                                       "strict_known_available": int(valid.sum()), "coverage": 1.0, **result})
            if tune:
                locked[branch][name] = selected
        # MA4 is unchanged: comparator only, not a learned stability-ranked family.
        ma = frame.loc[valid & frame.MA4.notna(), KEYS + [TARGET, "MA4"]].rename(columns={"MA4": "prediction"})
        for branch in locked:
            predictions.append(ma.assign(branch=branch, model="MA4", origin=name, cohort="ma4_available_strict_known", scored_quantity=ma[TARGET]))
            if len(ma):
                scores.append({"branch": branch, "model": "MA4", "origin": name,
                               "cohort": "ma4_available_strict_known", "train_rows": 0,
                               "train_assumed_zero_rows": 0, "strict_known_available": int(valid.sum()),
                               "coverage": len(ma) / int(valid.sum()), **metrics(ma[TARGET], ma.prediction)})
        pd.DataFrame(scores).to_csv(reports / "origin_scores.csv", index=False)
        write_json(reports / "candidate_search.json", searches)
        write_json(reports / "locked_configurations.json", locked)
        write_json(reports / "feature_contracts.json", contracts)
        pd.concat(predictions, ignore_index=True).to_parquet(output / "paired_predictions.parquet", index=False)
        completed.append(name)
        joblib.dump((searches, scores, predictions, contracts, locked, completed), checkpoint.with_suffix(".tmp"))
        checkpoint.with_suffix(".tmp").replace(checkpoint)

    for i, (name, train_end, valid_end) in enumerate(stability.ORIGINS):
        run_origin(name, train_end, valid_end, i < len(stability.ORIGINS) - 1,
                   stability.ORIGINS[i - 1][0] if i else None)
    scored = pd.DataFrame(scores)
    primary = scored.loc[scored.cohort.eq("strict_known") & scored.origin.isin([o[0] for o in stability.ORIGINS[1:]])]
    summary = primary.groupby(["branch", "model"]).agg(
        origins=("origin", "nunique"), mean_origin_mae=("mae", "mean"),
        sd_origin_mae=("mae", lambda x: x.std(ddof=0)), worst_origin_mae=("mae", "max"))
    summary = summary.reset_index().sort_values(["branch", "mean_origin_mae", "sd_origin_mae", "model"])
    summary["rank"] = summary.groupby("branch").cumcount() + 1
    if not summary.origins.eq(6).all():
        raise AssertionError("Expected six scored origins for every family/branch")
    summary.to_csv(reports / "stability_ranking.csv", index=False)
    write_json(reports / "selection_before_test.json", {"ranking": summary.to_dict("records"), "test_used_for_selection": False})
    # Official split: tune on original Validation, lock before any Test prediction.
    run_origin("official_validation", "2025-03-24", "2025-08-04", True)
    run_origin("retrospective_test", "2025-08-04", "2025-12-22", False, "official_validation")
    all_pred = pd.concat(predictions, ignore_index=True)
    known = all_pred.loc[all_pred.cohort.eq("strict_known")]
    wide = known.pivot(index=["origin", "model", *KEYS, TARGET], columns="branch", values="prediction").reset_index()
    if wide[["strict", "scenario"]].isna().any().any():
        raise AssertionError("Unpaired prediction keys")
    paired = []
    for (origin, model), group in wide.groupby(["origin", "model"]):
        paired.append({"origin": origin, "model": model, "n": len(group), **bootstrap(group)})
    prequential = wide.loc[wide.origin.isin([x[0] for x in stability.ORIGINS[1:]])]
    for model, group in prequential.groupby("model"):
        paired.append({"origin": "six_origin_pooled", "model": model, "n": len(group), **bootstrap(group)})
    pd.DataFrame(paired).to_csv(reports / "paired_week_bootstrap.csv", index=False)
    grouped = wide.assign(delta=abs(wide.scenario - wide[TARGET]) - abs(wide.strict - wide[TARGET]))
    grouped.groupby(["origin", "model", "SKU_ID"]).delta.agg(["mean", "count"]).to_csv(reports / "paired_sku_errors.csv")
    grouped.groupby(["origin", "model", "WeekStart"]).delta.agg(["mean", "count"]).to_csv(reports / "paired_week_errors.csv")
    score_table = pd.DataFrame(scores)
    paired_table = pd.DataFrame(paired)
    score_table = score_table.merge(paired_table.drop(columns="n"), on=["origin", "model"], how="left", validate="many_to_one")
    score_table.loc[score_table.cohort.ne("strict_known"),
                    ["mae_delta_scenario_minus_strict", "ci95_low", "ci95_high"]] = np.nan
    score_table = score_table.merge(summary[["branch", "model", "rank"]], on=["branch", "model"], how="left", validate="many_to_one")
    score_table.to_csv(reports / "comparison_with_ranks_and_ci.csv", index=False)
    four = []
    for (origin, branch), block in all_pred.groupby(["origin", "branch"]):
        eligible = block.loc[block[TARGET].notna()]
        pivot = eligible.pivot(index=[*KEYS, TARGET], columns="model", values="prediction").dropna()
        if {"MA4", "RF", "HGB", "TabM"}.issubset(pivot.columns):
            for model in ("MA4", "RF", "HGB", "TabM"):
                four.append({"origin": origin, "branch": branch, "model": model,
                             "cohort": "exact_four_model_common_strict_known", **metrics(pivot.index.get_level_values(TARGET), pivot[model])})
    pd.DataFrame(four).to_csv(reports / "four_model_common_metrics.csv", index=False)
    report = ["# Strict / assumed-zero stability experiment", "",
              "Retrospective comparison, not independent zero-label certification. No pipeline promotion.", "",
              "| Branch | Model | Origins | Mean MAE | SD MAE | Rank |", "|---|---|---:|---:|---:|---:|"]
    for row in summary.itertuples():
        report.append(f"| {row.branch} | {row.model} | {row.origins} | {row.mean_origin_mae:.6f} | {row.sd_origin_mae:.6f} | {row.rank} |")
    report += ["", "## Paired six-origin bootstrap (scenario minus strict)", "",
               "| Model | n | MAE delta | 95% CI low | 95% CI high |", "|---|---:|---:|---:|---:|"]
    for row in paired_table.loc[paired_table.origin.eq("six_origin_pooled")].itertuples():
        report.append(f"| {row.model} | {row.n} | {row.mae_delta_scenario_minus_strict:+.6f} | {row.ci95_low:+.6f} | {row.ci95_high:+.6f} |")
    report += ["", "Selection: mean MAE across six prequential windows; tie-break population SD, then model name.",
               "Validation-only tuning uses original strict-known labels; assumed Validation/Test rows are not tuning labels.",
               "Shared X/eligibility and fold-refit strict-history transforms; augmentation applies only to training rows.",
               "MA4 is a comparator; four_model_common_metrics.csv uses the exact four-way intersection, separately from ranking.",
               "Zero-only and scenario-all scores are assumption-dependent; WAPE is undefined on an all-zero cohort.",
               "Historical Test has previously been inspected; it is not a blind holdout.",
               "No multi-seed or deliberately corrupted-label robustness claim; do not promote the treatment from this run alone.", ""]
    (reports / "RESULTS.md").write_text("\n".join(report), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--research-run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", action="store_true", help="Use an existing audited label panel; run full candidate budget")
    args = parser.parse_args()
    base, output = args.baseline_run.resolve(), args.output.resolve()
    if output == base or output.is_relative_to(base) or output.is_relative_to(ROOT / "data"):
        parser.error("Output must be separate from baseline and pipeline data")
    if args.rank and args.research_run is None:
        parser.error("--rank requires --research-run")
    output.mkdir(parents=True, exist_ok=True)
    protected = [base / "splits" / f"{name}.csv" for name in ("ground_truth", "train", "validation", "test")]
    protected += [p for p in (ROOT / "data").rglob("*") if p.is_file() and ("current" in p.parts or p.name == "latest.json")]
    protected += list((ROOT / "artifacts").glob("*/latest.json"))
    before = {str(p): stability.sha256(p) for p in protected}
    manifest_path = output / "reports" / ("ranking_manifest.json" if args.rank else "label_manifest.json")
    (output / "reports").mkdir(exist_ok=True)
    previous_manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if args.rank and previous_manifest:
        for path, digest in previous_manifest["protected_input_hashes"].items():
            if stability.sha256(Path(path)) != digest:
                raise ValueError(f"Protected input changed since prior attempt: {path}")
    lineage = [*sorted((base / "source_snapshot").glob("*.csv")),
               ROOT / "scripts/run_time_stable_model_selection.py", ROOT / "src/enrich/augmentation.py"]
    if args.rank:
        lineage += [output / "label_panel.parquet", args.research_run.resolve() / "inventory_weekly_features.csv"]
    input_hashes = {str(p): stability.sha256(p) for p in lineage}
    if args.rank and previous_manifest.get("input_hashes") not in (None, input_hashes):
        raise ValueError("Ranking inputs changed; choose a fresh output directory")
    manifest = {"status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
                "baseline_run": str(base), "research_run": str(args.research_run),
                "rules_sha256": stability.sha256(ROOT / "docs/zero_label_scenario_rules.md"),
                "script_sha256": stability.sha256(Path(__file__)), "seed": stability.SEED,
                "origins": stability.ORIGINS, "candidates": stability.candidates(),
                "training_augmentation": SALES_SCALE_POLICY, "feature_policy": "identical strict-history X; training targets only",
                "historical_test_not_blind": True, "pipeline_promotion": False, "protected_input_hashes": before,
                "input_hashes": input_hashes, "resumed_from_checkpoint": (output / "ranking_checkpoint.joblib").exists(),
                "prior_attempt_script_hash": previous_manifest.get("script_sha256")}
    write_json(manifest_path, manifest)
    try:
        with threadpool_limits(limits=stability.THREADS):
            if args.rank:
                scenario = pd.read_parquet(output / "label_panel.parquet")
                rank(base, args.research_run.resolve(), output, scenario)
            else:
                if (output / "label_panel.parquet").exists():
                    raise ValueError("Label output already exists; choose a fresh output directory")
                audit(base, output)
        if any(stability.sha256(Path(p)) != digest for p, digest in before.items()):
            raise AssertionError("Protected pipeline input/output changed")
        manifest.update(status="completed", protected_pipeline_files_unchanged=True)
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["report_hashes"] = {p.name: stability.sha256(p) for p in (output / "reports").iterdir()
                                     if p.is_file() and p != manifest_path}
        write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()