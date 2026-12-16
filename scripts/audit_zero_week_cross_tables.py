"""Cross-table screening of no-sale SKU-weeks; never authorizes target zeros.

Reads the raw source tables and writes an auditable candidate table plus summary.
Reconstructed inventory is a screening signal only: the ledger starts at zero
before its first event and source completeness/location-level availability are
not certified by the dataset.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read(path: Path, usecols=None) -> pd.DataFrame:
    df = pd.read_csv(path, dtype="string", encoding="utf-8-sig", usecols=usecols, low_memory=False)
    df.columns = df.columns.str.strip()
    return df


def run(raw: Path, candidates_path: Path, out_dir: Path) -> tuple[pd.DataFrame, dict]:
    cand = read(candidates_path)
    cand["WeekStart"] = pd.to_datetime(cand["WeekStart"], errors="raise").dt.normalize()
    cand["DateConflictSalesLines"] = pd.to_numeric(cand["DateConflictSalesLines"], errors="raise")
    no_sale = cand.loc[~cand["HasObservedSale"].astype("string").str.lower().isin(["true", "1"])].copy()

    # Inventory movement ledger: reconstruct aggregate SKU availability by day.
    cols = ["InventoryMovementID", "MovementDateTime", "SKU_ID", "MovementType", "Quantity",
            "FromLocationID", "ToLocationID", "FromCondition", "ToCondition"]
    mov = read(raw / "InventoryMovements.csv", cols).drop_duplicates().copy()
    if mov["InventoryMovementID"].isna().any() or mov["InventoryMovementID"].duplicated().any():
        raise ValueError("InventoryMovementID is missing or has conflicting records")
    mov["date"] = pd.to_datetime(mov["MovementDateTime"], errors="coerce", format="mixed")
    mov["qty"] = pd.to_numeric(mov["Quantity"], errors="coerce")
    invalid = mov["date"].isna() | mov["SKU_ID"].isna() | mov["qty"].isna() | mov["qty"].lt(0)
    if invalid.any():
        raise ValueError(f"Cannot reconstruct ledger: {int(invalid.sum())} invalid movement rows")
    incoming = mov["ToLocationID"].notna() & mov["ToCondition"].eq("Available").fillna(False)
    outgoing = mov["FromLocationID"].notna() & mov["FromCondition"].eq("Available").fillna(False)
    mov["delta"] = mov["qty"] * (incoming.astype(int) - outgoing.astype(int))
    mov["day"] = mov["date"].dt.normalize()
    daily = mov.groupby(["SKU_ID", "day"], as_index=False).agg(delta=("delta", "sum"))
    sku_ids = sorted(cand["SKU_ID"].dropna().astype(str).unique())
    first = min(daily.day.min(), no_sale.WeekStart.min() - pd.Timedelta(days=7))
    last = max(daily.day.max(), no_sale.WeekStart.max() + pd.Timedelta(days=6))
    grid = pd.MultiIndex.from_product([sku_ids, pd.date_range(first, last)], names=["SKU_ID", "day"])
    daily = daily.set_index(["SKU_ID", "day"]).reindex(grid).fillna({"delta": 0}).reset_index()
    daily["available_reconstructed"] = daily.groupby("SKU_ID", sort=False)["delta"].cumsum()
    daily["week_start"] = daily["day"] - pd.to_timedelta(daily["day"].dt.dayofweek, unit="D")
    weekly_stock = daily.groupby(["SKU_ID", "week_start"], as_index=False).agg(
        reconstructed_stock_days_positive=("available_reconstructed", lambda s: int(s.gt(0).sum())),
        reconstructed_week_end_stock=("available_reconstructed", "last"),
        reconstructed_week_min_stock=("available_reconstructed", "min"),
    ).rename(columns={"week_start": "WeekStart"})
    no_sale = no_sale.merge(weekly_stock, on=["SKU_ID", "WeekStart"], how="left", validate="one_to_one")

    # Evidence of purchase receipts, linked through receipt line -> PO line -> SKU.
    po_lines = read(raw / "PurchaseOrderLines.csv", ["PurchaseOrderLineID", "SKU_ID"])
    receipts = read(raw / "PurchaseReceipts.csv", ["PurchaseReceiptID", "ReceiptDate"])
    receipt_lines = read(raw / "PurchaseReceiptLines.csv", ["PurchaseReceiptID", "PurchaseOrderLineID", "AcceptedQuantity"])
    receipt_lines = receipt_lines.merge(receipts, on="PurchaseReceiptID", how="left", validate="many_to_one")
    receipt_lines = receipt_lines.merge(po_lines, on="PurchaseOrderLineID", how="left", validate="many_to_one")
    receipt_lines["ReceiptDate"] = pd.to_datetime(receipt_lines["ReceiptDate"], errors="coerce", format="mixed").dt.normalize()
    receipt_lines["AcceptedQuantity"] = pd.to_numeric(receipt_lines["AcceptedQuantity"], errors="coerce")
    receipt_lines["WeekStart"] = receipt_lines["ReceiptDate"] - pd.to_timedelta(receipt_lines["ReceiptDate"].dt.dayofweek, unit="D")
    r = receipt_lines.groupby(["SKU_ID", "WeekStart"], as_index=False).agg(
        linked_accepted_receipt_units=("AcceptedQuantity", "sum"), linked_receipt_lines=("PurchaseReceiptID", "size"))
    no_sale = no_sale.merge(r, on=["SKU_ID", "WeekStart"], how="left", validate="one_to_one")
    no_sale[["linked_accepted_receipt_units", "linked_receipt_lines"]] = no_sale[["linked_accepted_receipt_units", "linked_receipt_lines"]].fillna(0)

    # Source catalog contains channel names/roles but no per-channel/day ingest
    # manifest; report that explicit evidence gap rather than guessing coverage.
    channels = read(raw / "SalesChannels.csv")
    orders = read(raw / "SalesOrders.csv", ["SalesOrderID", "OrderDate", "SalesChannelID", "OrderStatus"])
    orders["OrderDate"] = pd.to_datetime(orders["OrderDate"], errors="coerce", format="mixed")
    observed_channels = orders.merge(channels, on="SalesChannelID", how="left", validate="many_to_one")
    channel_periods = observed_channels.groupby(["SalesChannelID", "ChannelName"], dropna=False).agg(
        observed_order_headers=("SalesOrderID", "nunique"),
        first_observed_order=("OrderDate", "min"), last_observed_order=("OrderDate", "max")).reset_index()
    channel_periods["proves_zero_activity_or_feed_completeness"] = False

    out_dir.mkdir(parents=True, exist_ok=True)
    channel_path = out_dir / "observed_sales_channel_periods.csv"
    channel_periods.to_csv(channel_path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    out_path = out_dir / "no_sale_cross_table_screening.csv"
    no_sale["inventory_signal_status"] = np.select(
        [no_sale.reconstructed_stock_days_positive.eq(7), no_sale.reconstructed_stock_days_positive.gt(0)],
        ["RECONSTRUCTED_POSITIVE_ALL_7_DAYS_REVIEW_ONLY", "RECONSTRUCTED_POSITIVE_SOME_DAYS_REVIEW_ONLY"],
        default="NO_RECONSTRUCTED_AVAILABLE_STOCK",
    )
    no_sale["zero_authorized_by_this_audit"] = False
    no_sale["log_completeness_evidence_available"] = False
    no_sale["cross_table_review_tier"] = np.select(
        [no_sale.ProductWindowEvidence.eq("within_recorded_product_window") &
         no_sale.reconstructed_stock_days_positive.eq(7) & no_sale.DateConflictSalesLines.eq(0),
         no_sale.ProductWindowEvidence.eq("within_recorded_product_window")],
        ["T1_REVIEW_FIRST", "T2_REVIEW_AFTER_T1"], default="T3_RESOLVE_SCOPE_OR_METADATA",
    )
    no_sale.to_csv(out_path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    priority_path = out_dir / "priority_zero_review_candidates.csv"
    no_sale.loc[no_sale.cross_table_review_tier.eq("T1_REVIEW_FIRST")].to_csv(
        priority_path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")

    counts = no_sale.groupby("ProductWindowEvidence", dropna=False).agg(
        sku_weeks=("SKU_ID", "size"),
        positive_stock_all_7d=("reconstructed_stock_days_positive", lambda s: int(s.eq(7).sum())),
        positive_stock_any_day=("reconstructed_stock_days_positive", lambda s: int(s.gt(0).sum())),
        linked_receipt_any=("linked_receipt_lines", lambda s: int(s.gt(0).sum())),
    ).reset_index()
    summary = {
        "scope": "CROSS_TABLE_SCREENING_ONLY_NOT_ZERO_LABEL_AUTHORIZATION",
        "no_sale_sku_weeks": int(len(no_sale)),
        "tier_1_candidate_rows_not_approved": int(no_sale.cross_table_review_tier.eq("T1_REVIEW_FIRST").sum()),
        "tier_1_distinct_skus": int(no_sale.loc[no_sale.cross_table_review_tier.eq("T1_REVIEW_FIRST"), "SKU_ID"].nunique()),
        "product_window_counts": counts.to_dict(orient="records"),
        "no_sale_reconstructed_stock_positive_all_7_days": int(no_sale.reconstructed_stock_days_positive.eq(7).sum()),
        "no_sale_reconstructed_stock_positive_any_day": int(no_sale.reconstructed_stock_days_positive.gt(0).sum()),
        "no_sale_with_same_week_linked_purchase_receipt": int(no_sale.linked_receipt_lines.gt(0).sum()),
        "channel_catalog_rows": int(len(channels)),
        "channel_periods_with_orders": int(len(channel_periods)),
        "per_channel_day_feed_completeness_manifest_found": False,
        "human_activity_review_found": False,
        "zero_labels_authorized": 0,
        "inventory_reconstruction_caveat": "Aggregate SKU ledger initialized at zero before first recorded event; end-balance reconciliation and stock signals are not independent proof of historical completeness, location-level availability, or sale eligibility.",
        "outputs": {"candidate_table": str(out_path), "priority_review_candidates": str(priority_path), "channel_periods": str(channel_path)},
    }
    summary_path = out_dir / "cross_table_screening_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return no_sale, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--candidates", type=Path, default=Path("data/silver/legacy_lab/ground_truth_splits/audit/sku_week_activity_candidates.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/zero_week_review/current/cross_table"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _, summary = run(args.raw_dir, args.candidates, args.out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
