"""Check output contracts, reconciliations, storage and reproducibility hashes."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from deltalake import DeltaTable

from src.workflow.features import KEYS, TARGET, validate_panel
from src.workflow.io import sha256


def verify(output: Path):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed":
        raise ValueError("Run did not complete")
    checked = 0
    for name, expected in manifest["output_hashes"].items():
        if sha256(output / name) != expected:
            raise AssertionError(f"Changed/missing output: {name}")
        checked += 1
    panel = pd.read_csv(output / "splits/ground_truth.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    validate_panel(panel)
    parts = [pd.read_csv(output / f"splits/{s}.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"]) for s in ("train", "validation", "test")]
    if not parts[0].WeekStart.max() < parts[1].WeekStart.min() <= parts[1].WeekStart.max() < parts[2].WeekStart.min():
        raise AssertionError("Overlapping temporal splits")
    combined = pd.concat(parts).sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(combined, panel.sort_values(KEYS).reset_index(drop=True))
    if panel.loc[panel.label_status.eq("unverified_no_sale"), TARGET].notna().any():
        raise AssertionError("Unknown labels were manufactured")
    if len(panel) != manifest["total_rows"] or int(panel[TARGET].isna().sum()) != manifest["unknown_rows"]:
        raise AssertionError("Manifest count mismatch")
    tables = pd.read_csv(output / "reports/delta_tables.csv")
    for row in tables.itertuples():
        table = DeltaTable(str(output / "lakehouse" / row.layer / row.table), version=int(row.version))
        if table.count() != row.rows:
            raise AssertionError(f"Delta count mismatch: {row.table}")
    quality = pd.read_csv(output / "reports/quality_measurements.csv")
    if set(quality.dimension) != {"completeness", "uniqueness", "timeliness", "validity", "accuracy", "consistency"}:
        raise AssertionError("Missing quality dimension")
    if not quality.score.dropna().between(0, 1).all():
        raise AssertionError("Invalid quality score")
    comparison = pd.read_csv(output / "models/comparison.csv")
    common = comparison.loc[comparison.split.eq("test") & comparison.cohort.eq("common")]
    families = manifest.get("model_families", ["MA4", "RF", "HGB"])
    expected = {"MA4", *[f"{family}_{variant}" for family in families if family != "MA4" for variant in ("RAW", "ENRICHED")]}
    if set(common.model) != expected or common.n.nunique() != 1 or common.n.iloc[0] == 0:
        raise AssertionError("Models were not evaluated on a nonempty common cohort")
    if "TabM" in families:
        from src.workflow.contracts import check_input_contract
        check_input_contract(json.loads((output / "models/shared_input_contract.json").read_text(encoding="utf-8")))
    with sqlite3.connect(output / "serve/warehouse.sqlite") as connection:
        units = connection.execute("SELECT SUM(gross_units) FROM fact_sales").fetchone()[0]
        star_tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        expected_star = {"dim_date", "dim_sku", "dim_location", "dim_channel", "dim_promotion", "fact_sales"}
        if star_tables != expected_star:
            raise AssertionError(f"SQL BI star tables differ from DDL: {sorted(star_tables ^ expected_star)}")
    clean = pd.read_csv(output / "silver/clean_sales_transactions.csv", usecols=["Quantity"])
    if not np.isclose(units, clean.Quantity.sum()):
        raise AssertionError("BI total does not reconcile")
    if len(list((output / "figures").glob("*.png"))) < 5:
        raise AssertionError("Missing EDA charts")
    return {"status": "passed", "hashed_outputs": checked, "delta_tables": len(tables),
            "test_common_rows": int(common.n.iloc[0]), "labels_not_imputed": True,
            "split_reconciliation": True, "bi_unit_reconciliation": True}
