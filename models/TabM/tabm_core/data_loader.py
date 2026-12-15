"""Flexible data loader for TabM SKU-Weekly Pipeline.

Supports 3 input modes automatically:
  1. Preprocessed SKU-weekly CSV (D0..D4: SKU_ID, week_start/Forecast_Week, Quantity/Actual_Quantity).
  2. Cleaned transaction CSVs (clean_sales_transactions.csv + optional joined_sales_data.csv).
  3. Raw Kaggle tables (SalesOrders.csv + SalesOrderLines.csv).
"""
import re
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd

SKU_ALIASES = ["sku_id", "SKU_ID", "sku", "SKU", "product_sku"]
DATE_ALIASES = ["WeekStart", "week_start", "Week_Start", "Forecast_Week", "forecast_week", "week", "OrderDate", "order_date", "date"]
QTY_ALIASES = ["WeeklyQuantity", "qty", "Quantity", "quantity", "Actual_Quantity", "sales_qty", "y_qty", "Weekly_Quantity"]


def _find_col(columns, aliases) -> Optional[str]:
    col_map = {c.lower(): c for c in columns}
    for a in aliases:
        if a in columns:
            return a
        if a.lower() in col_map:
            return col_map[a.lower()]
    return None


def infer_dataset_version(file_path: Path) -> str:
    m = re.search(r"(D[0-4])", file_path.stem, flags=re.IGNORECASE)
    return m.group(1).upper() if m else "D0"


def _aggregate_transactions_to_weekly_panel(
    tx: pd.DataFrame,
    history_start: Optional[str] = None,
    history_end: Optional[str] = None,
    demand_scale: float = 1.0,
) -> pd.DataFrame:
    if "OrderStatusCanonical" in tx.columns:
        tx = tx[tx["OrderStatusCanonical"].astype(str).str.lower() == "completed"].copy()
    elif "OrderStatus" in tx.columns:
        tx = tx[tx["OrderStatus"].astype(str).str.strip().str.lower().isin(["completed", "complete"])].copy()

    tx["SKU_ID"] = tx["SKU_ID"].astype(str).str.strip()
    tx["Quantity"] = pd.to_numeric(tx["Quantity"], errors="coerce")
    if tx.Quantity.isna().any() or tx.Quantity.le(0).any():
        raise ValueError("Invalid transaction quantities: run the shared transaction cleaner first")
    tx["OrderDate"] = pd.to_datetime(tx["OrderDate"], errors="coerce")
    tx = tx.dropna(subset=["OrderDate", "SKU_ID"]).copy()

    if history_start:
        tx = tx[tx["OrderDate"] >= pd.to_datetime(history_start)]
    if history_end:
        tx = tx[tx["OrderDate"] <= pd.to_datetime(history_end)]

    tx["week_start"] = tx["OrderDate"] - pd.to_timedelta(tx["OrderDate"].dt.weekday, unit="D")

    price_col = "ActualSellingPrice" if "ActualSellingPrice" in tx.columns else "RegularUnitPrice"
    tx["_price"] = pd.to_numeric(tx[price_col], errors="coerce") if price_col in tx.columns else np.nan
    tx["_cost"] = pd.to_numeric(tx["UnitCostAtSale"], errors="coerce") if "UnitCostAtSale" in tx.columns else np.nan
    tx["_promo"] = tx["PromotionID"].notna().astype(float) if "PromotionID" in tx.columns else 0.0

    agg_map = {"Quantity": "sum", "_price": "mean", "_cost": "mean", "_promo": "max"}
    for c in ["BrandID", "SubcategoryID", "CategoryName", "SubcategoryName", "BrandName"]:
        if c in tx.columns:
            agg_map[c] = "first"

    wk = tx.groupby(["SKU_ID", "week_start"], as_index=False).agg(agg_map).rename(
        columns={"_price": "avg_selling_price", "_cost": "avg_unit_cost", "_promo": "promo_flag"}
    )

    all_weeks = pd.date_range(wk["week_start"].min(), wk["week_start"].max(), freq="7D")
    spans = wk.groupby("SKU_ID", as_index=False)["week_start"].agg(first_wk="min", last_wk="max")
    grid = pd.concat(
        [
            pd.DataFrame({
                "SKU_ID": r["SKU_ID"],
                "week_start": all_weeks[(all_weeks >= r["first_wk"]) & (all_weeks <= r["last_wk"])],
            })
            for _, r in spans.iterrows()
        ],
        ignore_index=True,
    )

    panel = grid.merge(wk, on=["SKU_ID", "week_start"], how="left")
    # Absence of a transaction is not evidence of zero sales. The unified
    # entrypoint uses the shared full calendar and label_status directly.
    panel["Quantity"] = panel["Quantity"] * float(demand_scale)
    panel["promo_flag"] = panel["promo_flag"].fillna(0.0)
    for c in ["BrandID", "SubcategoryID", "CategoryName", "SubcategoryName", "BrandName"]:
        if c in panel.columns:
            panel[c] = panel.groupby("SKU_ID")[c].ffill().bfill().fillna("UNKNOWN").astype(str)

    return panel.sort_values(["SKU_ID", "week_start"]).reset_index(drop=True)


def load_data_source(
    input_path: Path,
    history_start: Optional[str] = None,
    history_end: Optional[str] = None,
    demand_scale: float = 1.0,
) -> Tuple[pd.DataFrame, dict]:
    """Load SKU-weekly panel from either a single CSV or a directory containing cleaned/raw CSVs."""
    input_path = Path(input_path)

    # Mode A: Directory with clean_sales_transactions.csv or raw SalesOrders + SalesOrderLines
    if input_path.is_dir():
        clean_tx = input_path / "clean_sales_transactions.csv"
        joined_tx = input_path / "joined_sales_data.csv"
        raw_orders = input_path / "SalesOrders.csv"
        raw_lines = input_path / "SalesOrderLines.csv"

        if clean_tx.exists():
            tx = pd.read_csv(clean_tx, low_memory=False)
            source_name = clean_tx.name
            if joined_tx.exists():
                jsd = pd.read_csv(
                    joined_tx,
                    usecols=lambda c: c in {"SKU_ID", "BrandID", "SubcategoryID"},
                    low_memory=False,
                )
                meta_cols = [c for c in ["BrandID", "SubcategoryID"] if c in jsd.columns]
                if meta_cols:
                    tx = tx.merge(jsd.dropna(subset=["SKU_ID"]).drop_duplicates(subset=["SKU_ID"]), on="SKU_ID", how="left")
                    source_name += " + joined_sales_data.csv"
            df = _aggregate_transactions_to_weekly_panel(tx, history_start, history_end, demand_scale)
            ver = "D0"
        elif raw_orders.exists() and raw_lines.exists():
            orders = pd.read_csv(raw_orders, low_memory=False).drop_duplicates(subset=["SalesOrderID"])
            lines = pd.read_csv(raw_lines, low_memory=False)
            tx = lines.merge(orders, on="SalesOrderID", how="inner")
            source_name = "SalesOrders.csv + SalesOrderLines.csv"
            df = _aggregate_transactions_to_weekly_panel(tx, history_start, history_end, demand_scale)
            ver = "D0"
        else:
            csvs = sorted(input_path.glob("*.csv"))
            if not csvs:
                raise FileNotFoundError(f"No CSV files found in {input_path}")
            return load_data_source(csvs[0], history_start, history_end, demand_scale)

    # Mode B: Single CSV file (either transaction-level or already SKU-weekly D0..D4)
    else:
        raw_df = pd.read_csv(input_path, low_memory=False, dtype={"SKU_ID": "string"})
        source_name = input_path.name
        ver = infer_dataset_version(input_path)

        if "SalesOrderLineID" in raw_df.columns and "OrderDate" in raw_df.columns:
            # Transaction-level cleaned file
            joined_sibling = input_path.parent / "joined_sales_data.csv"
            if input_path.name == "clean_sales_transactions.csv" and joined_sibling.exists():
                jsd = pd.read_csv(
                    joined_sibling,
                    usecols=lambda c: c in {"SKU_ID", "BrandID", "SubcategoryID"},
                    low_memory=False,
                )
                meta_cols = [c for c in ["BrandID", "SubcategoryID"] if c in jsd.columns]
                if meta_cols:
                    raw_df = raw_df.merge(
                        jsd.dropna(subset=["SKU_ID"]).drop_duplicates(subset=["SKU_ID"]),
                        on="SKU_ID",
                        how="left",
                    )
                    source_name += " + joined_sales_data.csv"
            df = _aggregate_transactions_to_weekly_panel(raw_df, history_start, history_end, demand_scale)
        else:
            sku_col = _find_col(raw_df.columns, SKU_ALIASES)
            date_col = _find_col(raw_df.columns, DATE_ALIASES)
            qty_col = _find_col(raw_df.columns, QTY_ALIASES)
            if not (sku_col and date_col and qty_col):
                raise ValueError(
                    f"Missing required columns in {input_path.name}. Found: {list(raw_df.columns)}"
                )
            df = raw_df.rename(columns={sku_col: "SKU_ID", date_col: "week_start", qty_col: "Quantity"})
            df["SKU_ID"] = df["SKU_ID"].astype(str).str.strip()
            df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
            df = df.dropna(subset=["week_start"]).copy()
            df["week_start"] = df["week_start"] - pd.to_timedelta(df["week_start"].dt.weekday, unit="D")
            df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")

            if df.duplicated(subset=["SKU_ID", "week_start"]).any():
                agg_dict = {"Quantity": lambda s: np.nan if s.isna().all() else s.sum(min_count=1)}
                for c in df.columns:
                    if c not in ("SKU_ID", "week_start", "Quantity"):
                        agg_dict[c] = "mean" if pd.api.types.is_numeric_dtype(df[c]) else "first"
                df = df.groupby(["SKU_ID", "week_start"], as_index=False).agg(agg_dict)

            if history_start:
                df = df[df["week_start"] >= pd.to_datetime(history_start)]
            if history_end:
                df = df[df["week_start"] <= pd.to_datetime(history_end)]
            if demand_scale != 1.0:
                df["Quantity"] = df["Quantity"] * float(demand_scale)
            df = df.sort_values(["SKU_ID", "week_start"]).reset_index(drop=True)

    meta = {
        "source_file": source_name,
        "dataset_version": ver,
        "n_rows": int(len(df)),
        "n_skus": int(df["SKU_ID"].nunique()),
        "n_weeks": int(df["week_start"].nunique()),
        "date_min": str(df["week_start"].min().date()) if len(df) else None,
        "date_max": str(df["week_start"].max().date()) if len(df) else None,
        "unverified_null_qty": int(df["Quantity"].isna().sum()),
        "demand_scale": float(demand_scale),
    }
    return df, meta
