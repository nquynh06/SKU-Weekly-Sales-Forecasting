"""Data sources -> ingest -> Delta -> process -> enrich -> serve -> users."""
from __future__ import annotations

import platform
import re
from contextlib import redirect_stderr, redirect_stdout
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from src.data.build_ground_truth import build
from src.data.clean_transactions import clean_transactions, load_csv
from src.data.sku_lifecycle import make_audit
from src.workflow.eda import experiment_plots, make_eda
from src.workflow.enrichment import Enricher
from src.workflow.features import HISTORY, KEYS, RAW, TARGET, build_features
from src.workflow.io import Lake, csv_write, json_write, sha256
from src.workflow.modeling import train_compare, model_families
from src.workflow.monitoring import monitor
from src.workflow.quality import measure, panel_quality, weekly_dimension_quality, weekly_quality
from src.workflow.serving import create_star, predict_next, safe_dimension

REQUIRED = {"SalesOrders", "SalesOrderLines", "Products", "ProductVariants", "Brands", "Subcategories", "Categories", "SalesChannels", "Locations"}


def source_profile(frame, name):
    meanings = {
        "SKU_ID": "Stock keeping unit / product variant identifier; forecasting entity",
        "SalesOrderID": "Sales order identifier; joins header to order lines",
        "SalesOrderLineID": "Sales line identifier; transaction grain",
        "Quantity": "Units on this transaction (strictly positive for completed sales target)",
        "OrderDate": "Order event date; determines Monday-Sunday sales week",
        "OrderStatus": "Final snapshot order state; completed orders define gross sales",
        "ActualSellingPrice": "Observed unit selling price; revenue component, not forecast target",
        "RegularUnitPrice": "Regular unit list price before observed discounts",
        "UnitCostAtSale": "Unit cost at sale; may be unknown; not a target exclusion rule",
        "ActiveFrom": "Recorded product-level activity start; not proof of SKU sellability",
        "ActiveTo": "Recorded product-level activity end; NULL is not proof of continuing availability",
        "PromotionID": "Optional promotion reference; NULL may mean no promotion",
        "SalesLocationID": "Physical sales location; may be absent for online channels",
    }
    table_context = {
        "Brands": "brand catalogue",
        "BrandSubcategoryMap": "brand-to-subcategory mapping",
        "Categories": "product category catalogue",
        "CustomerReturns": "customer return and refund records",
        "Customers": "customer records",
        "Governorates": "governorate catalogue",
        "InventoryBalances": "inventory snapshot by SKU and location",
        "InventoryMovements": "inventory movement events",
        "Locations": "store, warehouse, or fulfillment locations",
        "PaymentMethods": "payment method catalogue",
        "Payments": "payment transactions",
        "Products": "product catalogue",
        "ProductVariants": "sellable product variants identified by SKU",
        "Promotions": "promotion catalogue",
        "PurchaseOrderLines": "supplier purchase order lines",
        "PurchaseOrders": "supplier purchase orders",
        "PurchaseReceiptLines": "received purchase order lines",
        "PurchaseReceipts": "purchase receipt headers",
        "PurchaseReturns": "returns to suppliers",
        "SalesChannels": "sales channel catalogue",
        "SalesOrderLines": "customer sales order lines",
        "SalesOrders": "customer sales order headers",
        "Shipments": "sales order shipment records",
        "ShippingProviders": "shipping provider catalogue",
        "SKUSuppliers": "SKU-to-supplier mapping",
        "Subcategories": "product subcategory catalogue",
        "Suppliers": "supplier records",
    }

    def describe_field(table, column):
        if column == "Quantity" and table != "SalesOrderLines":
            context = table_context.get(table, "source table")
            return f"Source-record quantity for the {context}; meaning, direction, and unit are not assumed to be sales."
        if column in meanings:
            return meanings[column]
        context = table_context.get(table, "source table")
        words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", column.replace("_", " ")).lower()
        if column.endswith("ID"):
            entity_words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", column[:-2].replace("_", " ")).lower()
            return f"Identifier for the {entity_words}; used to identify or relate records in the {context}."
        if "date" in column.lower() or column.lower().endswith("at"):
            return f"Source event or effective date/time for the {context}; exact business timestamp semantics need source confirmation."
        if any(token in column.lower() for token in ("quantity", "units")):
            return f"Quantity associated with the {context}; unit and sign convention follow the source system."
        if any(token in column.lower() for token in ("amount", "price", "cost", "fee")):
            return f"Monetary value associated with the {context}; currency and tax treatment are not confirmed."
        if "status" in column.lower() or "condition" in column.lower():
            return f"Source status or condition for the {context}; permitted values depend on the source workflow."
        if any(token in column.lower() for token in ("name", "type", "role", "reason", "format", "zone", "focus", "term", "scope", "description")):
            return f"Descriptive {words} value for the {context}; meaning is based on the source field name."
        return f"Source-provided {words} attribute for the {context}; confirm its definition with the data owner."

    dictionary = []
    for column in frame.columns:
        values = frame[column].dropna()
        numeric = pd.to_numeric(values, errors="coerce")
        logical = "identifier" if column.endswith("ID") else "numeric" if len(values) and numeric.notna().all() else "date/time" if "Date" in column or column in ("ActiveFrom", "ActiveTo") else "categorical/text"
        dictionary.append({"table": name, "column": column, "storage_type": "CSV string",
                           "logical_type": logical, "rows": len(frame), "missing": int(frame[column].isna().sum()),
                           "description": describe_field(name, column),
                           "unit": "source units, unverified" if "Quantity" in column else "source currency, unverified" if any(v in column for v in ("Price", "Cost", "Amount")) else "not applicable",
                           "distinct_nonnull": frame[column].nunique(), "data_class": "structured",
                           "role": "join key" if logical == "identifier" else "attribute",
                           "note": "Description is inferred from the source field name; verify ambiguous definitions with the data owner. Optional NULL is not automatically a defect."})
    return dictionary


def ingest(raw_dir, output, lake):
    paths = sorted(raw_dir.rglob("*.csv"))
    names = [p.stem for p in paths]
    if len(set(n.casefold() for n in names)) != len(names):
        raise ValueError("Multiple source snapshots under raw_dir; supply exactly one snapshot")
    if REQUIRED - set(names):
        raise ValueError(f"Missing source tables: {sorted(REQUIRED - set(names))}")
    inventory, dictionary = [], []
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    for path in paths:
        dest = snapshot / path.name
        before = sha256(path)
        shutil.copy2(path, dest)
        if sha256(dest) != before or sha256(path) != before:
            raise ValueError(f"Source changed during ingest: {path}")
        frame = load_csv(dest).drop(columns="_SourceRow")
        lake.write("bronze", path.stem, frame)
        dictionary.extend(source_profile(frame, path.stem))
        inventory.append({"table": path.stem, "source": str(path.resolve()), "snapshot": str(dest),
                          "sha256": before, "rows": len(frame), "columns": len(frame.columns),
                          "bytes": path.stat().st_size, "data_class": "structured"})
        print(f"  bronze {path.stem}: {len(frame):,} rows", flush=True)
    csv_write(pd.DataFrame(inventory), output / "reports/source_inventory.csv")
    csv_write(pd.DataFrame(dictionary), output / "reports/data_dictionary.csv")
    return snapshot


def transaction_quality(orders, lines, variants, layer, end):
    quantity = pd.to_numeric(lines.Quantity, errors="coerce")
    date = pd.to_datetime(orders.OrderDate, errors="coerce", format="mixed")
    status = orders.OrderStatus.astype("string").str.strip().str.lower()
    rules = measure(orders, layer=layer, table="SalesOrders", keys=["SalesOrderID"],
        required=["SalesOrderID", "OrderDate", "OrderStatus"], date_col="OrderDate", reference_end=end,
        valid=date.notna(), consistent=status.isin(["complete", "completed", "canceled", "cancelled"]))
    rules += measure(lines, layer=layer, table="SalesOrderLines", keys=["SalesOrderLineID"],
        required=["SalesOrderLineID", "SalesOrderID", "SKU_ID", "Quantity"],
        valid=quantity.gt(0) & np.isfinite(quantity),
        consistent=lines.SalesOrderID.isin(orders.SalesOrderID) & lines.SKU_ID.isin(variants.SKU_ID))
    return rules


class Tee:
    def __init__(self, terminal, logfile):
        self.terminal, self.logfile = terminal, logfile

    def write(self, value):
        self.terminal.write(value)
        self.logfile.write(value)
        self.logfile.flush()
        return len(value)

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()


def run(config, output_base: Path, raw_dir: Path, quick=False):
    from src.workflow.tabm_adapter import tabm_settings
    config = {**config, "tabm": tabm_settings(config)}
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log_path = output_base / "logs" / f"{run_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            return _run(config, output_base, raw_dir, quick, run_id, log_path)


def _run(config, output_base, raw_dir, quick, run_id, log_path):
    start = time.perf_counter()
    output = output_base / run_id
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"run_id": run_id, "status": "running", "mode": "smoke" if quick else "full",
                "started_utc": datetime.now(timezone.utc).isoformat(), "config": config,
                "python": platform.python_version(), "sklearn": sklearn.__version__,
                "pandas": pd.__version__, "numpy": np.__version__, "command": sys.argv,
                "execution_log": str(log_path),
                "limitations": ["Unverified no-sale weeks remain unknown, never zero.",
                    "Final order status lacks historical availability timestamps; rolling H=1 assumes prior labels available.",
                    "Timeliness arrival SLA and external real-world accuracy are unavailable in source.",
                    "Previously inspected historical test data is not a blind prospective holdout."]}
    json_write(output / "manifest.json", manifest)
    code_paths = [*Path("src").rglob("*.py"), Path("configs/end_to_end.json"),
                  Path("src/data/clean_transactions.py"), Path("src/data/sku_lifecycle.py"), Path("src/data/build_ground_truth.py")]
    initial_code_hashes = {str(p): sha256(p) for p in code_paths}
    lake = Lake(output / "lakehouse")
    try:
        print(f"Run: {output}\n[1-3] Snapshot, ingest, Delta Bronze", flush=True)
        snapshot = ingest(raw_dir, output, lake)
        print("[4] Cleaning, reconciliation, lifecycle and common chronological splits", flush=True)
        orders, lines = lake.read("bronze", "SalesOrders"), lake.read("bronze", "SalesOrderLines")
        variants = lake.read("bronze", "ProductVariants")
        rules = transaction_quality(orders, lines, variants, "bronze", pd.Timestamp(config["end_week"]) + pd.Timedelta(days=6))
        for frame in (orders, lines):
            frame.insert(0, "_SourceRow", np.arange(2, len(frame) + 2))
        clean, excluded, cleaning = clean_transactions(orders, lines)
        csv_write(clean, output / "silver/clean_sales_transactions.csv")
        csv_write(excluded, output / "reports/excluded_sales_lines.csv")
        csv_write(cleaning, output / "reports/transaction_cleaning_report.csv")
        lake.write("silver", "clean_sales_transactions", clean)
        lake.write("silver", "excluded_sales_lines", excluded)
        clean_orders = safe_dimension(orders, "SalesOrderID")
        lake.write("silver", "SalesOrders", clean_orders)
        rules += transaction_quality(clean_orders, clean, variants, "silver", pd.Timestamp(config["end_week"]) + pd.Timedelta(days=6))
        audit, candidates, lifecycle = make_audit(snapshot, output / "silver/clean_sales_transactions.csv",
            pd.Timestamp(config["start_week"]), pd.Timestamp(config["end_week"]))
        csv_write(audit, output / "reports/sku_lifecycle_audit.csv")
        csv_write(candidates, output / "reports/sku_week_activity_candidates.csv")
        csv_write(lifecycle, output / "reports/sku_lifecycle_summary.csv")
        ground_truth, gt_summary = build(output / "reports/sku_week_activity_candidates.csv", output / "silver/clean_sales_transactions.csv")
        csv_write(ground_truth, output / "silver/ground_truth_audit.csv")
        csv_write(gt_summary, output / "reports/ground_truth_summary.csv")
        panel = ground_truth[KEYS + [TARGET, "label_status"]].copy()
        panel[TARGET] = panel[TARGET].astype(float)
        lake.write("silver", "sku_week", panel)
        features = build_features(panel, config["train_end"], config["validation_end"])
        for name in ("train", "validation", "test"):
            csv_write(features.loc[features.split.eq(name), KEYS + [TARGET, "label_status"]], output / f"splits/{name}.csv")
        csv_write(panel, output / "splits/ground_truth.csv")
        summary = features.groupby("split", as_index=False).agg(first_week=("WeekStart", "min"), last_week=("WeekStart", "max"),
            sku_weeks=("SKU_ID", "size"), labeled=(TARGET, "count"), weeks=("WeekStart", "nunique"))
        csv_write(summary, output / "reports/split_summary.csv")
        rules += panel_quality(panel, panel, "silver")
        print("[5] Train-only enrichment, SKU-scale augmentation and model selection", flush=True)
        fit = features.split.eq("train") & features.eligible & features[TARGET].notna()
        enricher = Enricher(config["seed"], config["cluster_candidates"], config["outlier_contamination"]).fit(features.loc[fit])
        features = enricher.transform(features)
        csv_write(pd.DataFrame(enricher.search), output / "reports/clustering_search.csv")
        csv_write(enricher.profile, output / "reports/cluster_profiles.csv")
        csv_write(features.loc[features.eligible & features.outlier_flag.eq(1), KEYS + HISTORY + ["anomaly_score", "split"]], output / "reports/outliers.csv")
        lake.write("gold", "sku_week_features", features)
        features.to_parquet(output / "gold_features.parquet", index=False)
        rules += panel_quality(features, panel, "gold", RAW + enricher.columns)
        quality = pd.DataFrame(rules)
        csv_write(quality, output / "reports/quality_measurements.csv")
        lake.write("monitoring", "quality_measurements", quality)
        weekly = pd.concat([weekly_quality(panel, "silver"), weekly_quality(features, "gold")], ignore_index=True)
        weekly["label_coverage"] = weekly.known_targets / weekly.rows
        csv_write(weekly, output / "reports/quality_by_week.csv")
        weekly_dimensions = pd.concat([
            weekly_dimension_quality(panel, "silver", clean),
            weekly_dimension_quality(features, "gold", clean),
        ], ignore_index=True)
        csv_write(weekly_dimensions, output / "reports/quality_dimensions_by_week.csv")
        # Compare same rule at the same grain, with explicit retained-population counts.
        before = quality.loc[quality.layer.eq("bronze")]
        after = quality.loc[quality.layer.eq("silver") & quality.table.isin(["SalesOrders", "SalesOrderLines"])]
        before_after = before.merge(after, on=["table", "dimension", "rule"], suffixes=("_before", "_after"))
        before_after["score_delta"] = before_after.score_after - before_after.score_before
        csv_write(before_after, output / "reports/quality_before_after.csv")
        predictions, comparison, champion = train_compare(features, enricher, config, output / "models")
        print("[6] Serving star schema, saved-model forecast, monitoring and reports", flush=True)
        sources = {name: lake.read("bronze", name) for name in REQUIRED - {"SalesOrderLines"}}
        sources["SalesOrders"] = clean_orders
        star = create_star(clean, panel, predictions, sources, output / "serve", lake)
        forecast = predict_next(panel, champion)
        csv_write(forecast, output / "serve/next_week_forecast.csv")
        lake.write("serve", "next_week_forecast", forecast)
        drift, performance = monitor(features, predictions, champion["name"], config)
        csv_write(drift, output / "reports/drift_by_week.csv")
        csv_write(performance, output / "reports/performance_monitoring.csv")
        make_eda(panel, clean, quality, output / "figures")
        experiment_plots(features, comparison, predictions, champion["name"], output / "figures")
        test_score = comparison.loc[comparison.model.eq(champion["name"]) & comparison.split.eq("test") & comparison.cohort.eq("own")].iloc[0]
        accepted = bool(pd.notna(test_score.wape_pct) and test_score.wape_pct <= config["acceptance"]["wape_pct"] and test_score.prediction_coverage >= config["acceptance"]["prediction_coverage"])
        json_write(output / "reports/acceptance.json", {"champion": champion["name"], "accepted": accepted,
            "thresholds": config["acceptance"], "test": test_score.to_dict(),
            "note": "Proposed course-demo thresholds; need business validation. Champion selected by validation MAE, not test."})
        json_write(output / "reports/acctempo_status.json", {
            "status": "MEASURE_SEPARATELY_ON_ADAPTED_MULTICLASS_TASK",
            "main_sales_regression": {"status": "NOT_APPLICABLE_TO_REGRESSION", "value": None,
                "reason": "AccTEMPO's S_perf requires multiclass Macro-F1, Balanced Accuracy, MCC and Cohen's kappa; regression losses are not substitutes."},
            "adapted_accTempo": {"status": "GENERATED_BY_FINISH_LIMITATIONS_STAGE",
                "task": "early three-tier sales classification; reported separately from H=1 sales regression",
                "artifact": "artifacts/limitations_completed/<matching_run>/reports/acctempo_assessment.json",
                "evidence": "auxiliary/validation_AccTEMPO_M1.csv, auxiliary/test_AccTEMPO_M1.csv, auxiliary/layers/layer_acctempo_m1.csv"},
            "reference": "https://doi.org/10.1016/j.ipm.2026.105175"})
        csv_write(pd.DataFrame(lake.versions), output / "reports/delta_tables.csv")
        manifest.update(status="completed", elapsed_seconds=time.perf_counter() - start,
            model_families=["MA4", *[family for family, _ in model_families(config)]],
            champion=champion["name"], label_rows=int(panel[TARGET].notna().sum()), unknown_rows=int(panel[TARGET].isna().sum()),
            total_rows=len(panel), verified_zero_rows=int(panel[TARGET].eq(0).sum()),
            acceptance=accepted, artifact_reload="passed", delta_tables=len(lake.versions))
        # Hash implementation and reviewable outputs, not massive unchanged raw snapshots twice.
        if initial_code_hashes != {str(p): sha256(p) for p in code_paths}:
            raise RuntimeError("Implementation changed during this run; rerun with stable source files")
        manifest["code_hashes"] = initial_code_hashes
        manifest["output_hashes"] = {str(p.relative_to(output)): sha256(p) for p in output.rglob("*")
            if p.is_file() and p.suffix in (".csv", ".json", ".joblib", ".png", ".sqlite") and "source_snapshot" not in p.parts and p.name != "manifest.json"}
        json_write(output / "manifest.json", manifest)
        from src.workflow.verify import verify
        result = verify(output)
        json_write(output / "verification.json", result)
        json_write(output_base / "latest.json", {"run_dir": str(output.resolve()), "run_id": run_id})
        history = quality.assign(run_id=run_id, measured_utc=datetime.now(timezone.utc).isoformat())
        history_path = output_base / "quality_history.csv"
        if history_path.exists():
            history = pd.concat([pd.read_csv(history_path), history], ignore_index=True)
        csv_write(history, history_path)
        print(f"[7] Completed. Champion: {champion['name']}. Report: {output}", flush=True)
        print(comparison.loc[comparison.split.eq("test") & comparison.cohort.eq("common"), ["model", "n", "mae", "rmse", "wape_pct"]].to_string(index=False), flush=True)
        return output
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=time.perf_counter() - start)
        json_write(output / "manifest.json", manifest)
        raise
