"""Post-run robustness check for order dates preceding/following stock movements.

This diagnoses source chronology and never changes labels, training or selection.
Outputs live outside the checksum-sealed experiment directory.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--research-run", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run = args.research_run or Path(json.loads((root / "artifacts/missing_weeks/latest.json").read_text())["run_dir"])
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    baseline = Path(manifest["baseline_run"])
    output = root / "artifacts/missing_weeks/posthoc_audits" / manifest["run_id"]
    output.mkdir(parents=True, exist_ok=True)
    clean = pd.read_csv(baseline / "silver/clean_sales_transactions.csv",
        usecols=["SalesOrderLineID", "SKU_ID", "OrderDate", "Quantity"],
        dtype={"SalesOrderLineID": "string", "SKU_ID": "string"}, parse_dates=["OrderDate"])
    movements = pd.read_csv(baseline / "source_snapshot/InventoryMovements.csv",
        usecols=["SalesOrderLineID", "MovementDateTime", "MovementType"], dtype="string")
    sale = movements.loc[movements.MovementType.eq("Sale")].copy()
    sale["MovementDateTime"] = pd.to_datetime(sale.MovementDateTime)
    joined = clean.merge(sale[["SalesOrderLineID", "MovementDateTime"]], on="SalesOrderLineID", how="left", validate="one_to_one")
    joined["day_delta"] = (joined.MovementDateTime.dt.normalize() - joined.OrderDate.dt.normalize()).dt.days
    joined["WeekStart"] = joined.OrderDate.dt.normalize() - pd.to_timedelta(joined.OrderDate.dt.dayofweek, unit="D")
    joined["MovementWeek"] = joined.MovementDateTime.dt.normalize() - pd.to_timedelta(joined.MovementDateTime.dt.dayofweek, unit="D")
    scoped = joined.WeekStart.between(manifest["config"]["start_week"], manifest["config"]["end_week"])
    # Predefined quality criterion, not a filter chosen from model residuals.
    affected = joined.loc[scoped & joined.MovementWeek.lt(joined.WeekStart), ["SKU_ID", "WeekStart"]].drop_duplicates()
    affected.to_csv(output / "affected_sku_weeks.csv", index=False, date_format="%Y-%m-%d")
    status = {"sale_lines": len(joined), "movement_before_order_day": int(joined.day_delta.lt(0).sum()),
        "study_lines_with_movement_in_earlier_week": int((scoped & joined.MovementWeek.lt(joined.WeekStart)).sum()),
        "affected_study_sku_weeks": len(affected), "missing_sale_movement": int(joined.MovementDateTime.isna().sum()),
        "labels_changed": False, "selection_changed": False,
        "interpretation": "Chronology inconsistency; audit cannot establish which date is authoritative"}
    prediction_path = run / "main/predictions.csv"
    if prediction_path.exists():
        p = pd.read_csv(prediction_path, dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
        keys = pd.MultiIndex.from_frame(affected)
        eligible = ~pd.MultiIndex.from_frame(p[["SKU_ID", "WeekStart"]]).isin(keys)
        names = [c for c in p if c.startswith(("BASE_", "RF_", "HGB_"))]
        common = p["split"].eq("test") & p.WeeklyQuantity.notna() & p[names].notna().all(axis=1)
        rows = []
        for cohort, mask in [("original_common", common), ("exclude_chronology_conflicts", common & eligible)]:
            actual = p.loc[mask, "WeeklyQuantity"]
            for name in names:
                error = p.loc[mask, name] - actual
                rows.append({"cohort": cohort, "model": name, "n": int(mask.sum()), "mae": abs(error).mean(),
                    "rmse": np.sqrt((error ** 2).mean()), "wape_pct": 100 * abs(error).sum() / abs(actual).sum()})
        pd.DataFrame(rows).to_csv(output / "chronology_robustness.csv", index=False)
    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2))
    print(output)


if __name__ == "__main__":
    main()
