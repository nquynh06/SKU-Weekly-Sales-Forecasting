"""Pre-test rolling-origin HGB vs TabM check on causal base features only.

This is a robustness diagnostic, not a replacement for the richer 190-feature
benchmark. Each fold recomputes lags on the original label history; no test
period rows are used to fit or select either model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/end_to_end/20261214T193839853759Z"
FOUR = ROOT / "artifacts/four_models/20261214T200105032439Z"
OUT = ROOT / "artifacts/model_rank_diagnostics/20261215/rolling_origins"


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from src.workflow.features import RAW, HISTORY, KEYS, TARGET, build_features
    from src.workflow.modeling import estimator, metrics

    panel = pd.read_csv(BASE / "splits/ground_truth.csv", dtype={"SKU_ID":"string"}, parse_dates=["WeekStart"])
    config = json.loads((FOUR / "manifest.json").read_text(encoding="utf-8"))["config"]
    hgb_locked = json.loads((ROOT / "artifacts/missing_weeks/20261214T194633599912Z/main/locked_selection.json").read_text(encoding="utf-8"))["models"]["HGB_RECOVERED"]
    tabm_locked = json.loads((FOUR / "RESEARCH_RECOVERED/locked_tabm.json").read_text(encoding="utf-8"))["selected"]
    features = RAW + HISTORY
    folds = [
        ("origin_1", "2024-06-24", "2024-11-04"),
        ("origin_2", "2024-11-04", "2025-03-17"),
        ("origin_3_current_validation", "2025-03-24", "2025-08-04"),
    ]
    results = []
    for fold, train_end, val_end in folds:
        frame = build_features(panel[KEYS + [TARGET, "label_status"]], train_end, val_end)
        fit = frame.split.eq("train") & frame.eligible & frame[TARGET].notna()
        valid = frame.split.eq("validation") & frame.eligible & frame[TARGET].notna()
        if not fit.any() or not valid.any():
            raise ValueError(f"Empty train/validation for {fold}")
        hgb = estimator("HGB", hgb_locked["params"], config)
        hgb.fit(frame.loc[fit, features], frame.loc[fit, TARGET])
        hgb_pred = np.maximum(0, hgb.predict(frame.loc[valid, features]))
        tabm = estimator("TabM", tabm_locked["params"], config)
        tabm.fit(frame.loc[fit, features], frame.loc[fit, TARGET],
                 validation_frame=frame.loc[valid, features], validation_y=frame.loc[valid, TARGET])
        tabm_pred = tabm.predict(frame.loc[valid, features])
        for model, pred in (("HGB", hgb_pred), ("TabM", tabm_pred)):
            results.append({"fold":fold,"train_end":train_end,"validation_end":val_end,
                "validation_start":str(frame.loc[valid,"WeekStart"].min().date()),
                "validation_weeks":int(frame.loc[valid,"WeekStart"].nunique()),
                "train_rows":int(fit.sum()),"validation_scored_rows":int(valid.sum()),
                "feature_set":"RAW+HISTORY (13 causal columns)","model":model,
                "best_epoch":int(tabm.best_epoch_) if model=="TabM" else None,
                **metrics(frame.loc[valid,TARGET],pred)})
        print(f"{fold}: HGB={results[-2]['mae']:.4f}; TabM={results[-1]['mae']:.4f}; weeks={frame.loc[valid,'WeekStart'].nunique()}",flush=True)
    table = pd.DataFrame(results)
    OUT.mkdir(parents=True,exist_ok=True)
    table.to_csv(OUT / "fold_metrics.csv",index=False)
    wide = table.pivot(index="fold",columns="model",values="mae").reset_index()
    wide["delta_tabm_minus_hgb"] = wide.TabM-wide.HGB
    wide.to_csv(OUT / "fold_rank.csv",index=False)
    summary = {"status":"completed","test_used":False,"fit_features":features,
        "feature_lineage":"causal lags, history windows, calendar only; no fitted cluster/catalog transforms from later dates",
        "locked_hgb_params":hgb_locked["params"],"locked_tabm_params":tabm_locked["params"],
        "fold_count":len(folds),"tabm_fold_wins":int(wide.delta_tabm_minus_hgb.lt(0).sum()),
        "hgb_fold_wins":int(wide.delta_tabm_minus_hgb.gt(0).sum()),
        "mean_hgb_mae":float(table.query("model=='HGB'").mae.mean()),
        "mean_tabm_mae":float(table.query("model=='TabM'").mae.mean()),
        "fold_mean_delta_tabm_minus_hgb":float(wide.delta_tabm_minus_hgb.mean()),
        "important_limit":"Different, intentionally reduced causal feature set from the main 190-feature run. Use to diagnose temporal rank stability, not to replace its reported metrics or select the final production model."}
    (OUT / "summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    md=["# Rolling-origin rank check (pre-test only)","",
        "This diagnostic applies the already selected HGB and TabM hyperparameters to three expanding origins before the final test. It uses only 13 causal `RAW+HISTORY` features, avoiding fitted cluster/catalog/recovery transforms trained with later rows. Validation uses the next 19 weeks. Test rows are not scored or used.","",
        "| Fold | Validation start–end | HGB MAE | TabM MAE | TabM − HGB | Weeks |",
        "|---|---|---:|---:|---:|---:|"]
    for row in wide.itertuples():
        bounds=table.loc[table.fold.eq(row.fold)].iloc[0]
        md.append(f"| {row.fold} | {bounds.validation_start}–{bounds.validation_end} | {row.HGB:.4f} | {row.TabM:.4f} | {row.delta_tabm_minus_hgb:+.4f} | {int(bounds.validation_weeks)} |")
    md += ["",f"Across these folds: TabM won {summary['tabm_fold_wins']}, HGB won {summary['hgb_fold_wins']}; mean MAE was HGB {summary['mean_hgb_mae']:.4f}, TabM {summary['mean_tabm_mae']:.4f}.","",
        "This is a temporal robustness diagnostic on a reduced feature contract. Do not compare its raw MAEs directly with the main 190-feature results. It tests whether the winner is stable across pre-test calendar windows.",""]
    (OUT / "REPORT.md").write_text("\n".join(md),encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
