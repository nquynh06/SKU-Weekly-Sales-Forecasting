"""
Explicit 7-Table Bronze ETL Pipeline (RECOVERED HGB Source Contract)
--------------------------------------------------------------------
Accepts multiple raw source CSV files (or a .zip archive containing them):
  Required (2):
    1. SalesOrders.csv
    2. SalesOrderLines.csv
  Catalog & Inventory Enrichment (5):
    3. Products.csv
    4. ProductVariants.csv
    5. Subcategories.csv
    6. InventoryBalances.csv
    7. InventoryMovements.csv

Performs silent Bronze -> Silver cleaning, aligns with project rules
(Completed orders only, Monday-Sunday weekly grain, __UNKNOWN__ for online
orders without physical location, 100% source-grounded columns with no ABC/XYZ),
and loads the clean 1-Fact + 5-Dimension Weekly Star Schema into SQL Server.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import APP_DIR, SQLServerConfig
from db.connection import bulk_insert, ensure_database_and_schema, get_connection

BRONZE_TABLE_SPECS: List[Tuple[str, str, bool]] = [
    ("sales_orders", "SalesOrders.csv", True),
    ("sales_order_lines", "SalesOrderLines.csv", True),
    ("products", "Products.csv", False),
    ("product_variants", "ProductVariants.csv", False),
    ("subcategories", "Subcategories.csv", False),
    ("inventory_balances", "InventoryBalances.csv", False),
    ("inventory_movements", "InventoryMovements.csv", False),
]

CANONICAL_BRONZE_FILENAMES: Dict[str, str] = {key: fname for key, fname, _ in BRONZE_TABLE_SPECS}

RAW_STAGING_DIR: Path = APP_DIR / "upload_ready" / "_staged_bronze"

COMPLETED_STATUSES = {"complete", "completed"}

CHANNEL_LABELS = {
    "CHN0000001": "Cửa hàng bán lẻ",
    "CHN0000002": "Thương mại điện tử",
    "CHN0000003": "Kênh doanh nghiệp (B2B)",
    "CHN_DIRECT": "Kênh mặc định",
}


@dataclass
class BronzeSourceBundle:
    tables: Dict[str, pd.DataFrame] = field(default_factory=dict)
    filenames: Dict[str, str] = field(default_factory=dict)
    raw_bytes: Dict[str, bytes] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def has_required_sales(self) -> bool:
        has_pair = ("sales_orders" in self.tables) and ("sales_order_lines" in self.tables)
        has_prejoined = "prejoined_sales" in self.tables
        return has_pair or has_prejoined

    @property
    def has_all_seven_recovered_tables(self) -> bool:
        return all(key in self.raw_bytes for key, _, _ in BRONZE_TABLE_SPECS)

    def missing_required_labels(self) -> List[str]:
        if self.has_required_sales:
            return []
        missing = []
        if "sales_orders" not in self.tables:
            missing.append("SalesOrders.csv")
        if "sales_order_lines" not in self.tables:
            missing.append("SalesOrderLines.csv")
        return missing


def _identify_bronze_table(filename: str, columns: List[str]) -> Optional[str]:
    """Identify which of the 7 Bronze templates (or pre-joined sales) a CSV represents."""
    cols = {c.strip() for c in columns}
    fname = filename.lower().replace("_cleaned", "").replace("-", "").replace("_", "")

    if {"SalesOrderLineID", "SalesOrderID", "SKU_ID", "Quantity"}.issubset(cols):
        if "OrderDate" in cols:
            return "prejoined_sales"
        return "sales_order_lines"
    if {"SalesOrderID", "OrderDate"}.issubset(cols) and "SKU_ID" not in cols:
        return "sales_orders"
    if {"InventoryMovementID", "MovementDateTime", "SKU_ID"}.issubset(cols):
        return "inventory_movements"
    if {"SKU_ID", "AvailableQuantity"}.issubset(cols) or {"SKU_ID", "InventoryOnHand"}.issubset(cols):
        return "inventory_balances"
    if {"ProductID", "ModelName"}.issubset(cols) or {"ProductID", "SubcategoryID", "BrandID"}.issubset(cols):
        return "products"
    if {"SKU_ID", "ProductID"}.issubset(cols) and "Quantity" not in cols:
        return "product_variants"
    if {"SubcategoryID", "SubcategoryName"}.issubset(cols):
        return "subcategories"
    if {"OrderDate", "SKU_ID", "Quantity"}.issubset(cols) or {"WeekStart", "SKU_ID", "WeeklyQuantity"}.issubset(cols):
        return "prejoined_sales"

    name_map = {
        "salesorders.csv": "sales_orders",
        "salesorderlines.csv": "sales_order_lines",
        "products.csv": "products",
        "productvariants.csv": "product_variants",
        "subcategories.csv": "subcategories",
        "inventorybalances.csv": "inventory_balances",
        "inventorymovements.csv": "inventory_movements",
    }
    base = fname.split("/")[-1].split("\\")[-1]
    return name_map.get(base)


def inspect_uploaded_items(items: List[Tuple[str, bytes]]) -> BronzeSourceBundle:
    """Inspect uploaded CSV / ZIP files (headers only) to show live detection status in UI."""
    return _parse_uploaded_items(items, headers_only=True)


def parse_uploaded_items(items: List[Tuple[str, bytes]]) -> BronzeSourceBundle:
    """Parse full DataFrames and preserve original raw CSV bytes for RECOVERED HGB parity."""
    return _parse_uploaded_items(items, headers_only=False)


def _parse_uploaded_items(items: List[Tuple[str, bytes]], headers_only: bool) -> BronzeSourceBundle:
    bundle = BronzeSourceBundle()
    csv_blobs: List[Tuple[str, bytes]] = []

    for fname, raw_bytes in items:
        low = fname.lower()
        if low.endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                    for info in zf.infolist():
                        if info.is_dir() or "__MACOSX" in info.filename:
                            continue
                        if info.filename.lower().endswith(".csv"):
                            csv_blobs.append((info.filename.split("/")[-1], zf.read(info.filename)))
            except Exception as exc:
                bundle.warnings.append(f"Không thể giải nén `{fname}`: {exc}")
        elif low.endswith(".csv"):
            csv_blobs.append((fname, raw_bytes))

    for cname, cbytes in csv_blobs:
        try:
            read_kwargs = {"nrows": 1} if headers_only else {"low_memory": False}
            df = pd.read_csv(io.BytesIO(cbytes), **read_kwargs)
        except Exception as exc:
            bundle.warnings.append(f"Lỗi đọc tệp `{cname}`: {exc}")
            continue

        key = _identify_bronze_table(cname, list(df.columns))
        if key is None:
            bundle.warnings.append(f"Không nhận diện được cấu trúc bảng từ `{cname}` (đã bỏ qua).")
            continue

        if not headers_only and df.empty:
            bundle.warnings.append(f"Tệp `{cname}` chỉ có tiêu đề (0 dòng dữ liệu).")
            continue

        bundle.tables[key] = df
        bundle.filenames[key] = cname
        if not headers_only:
            bundle.raw_bytes[key] = cbytes

    return bundle


def stage_bronze_files_for_recovered_hgb(bundle: BronzeSourceBundle) -> Optional[Path]:
    """
    Save the uploaded canonical 7 Bronze CSV files into `app/upload_ready/_staged_bronze/`
    so the official RECOVERED HGB serving pipeline (`predict_research`) can run on them
    for 100% bit-for-bit forecast parity with `app/workflow_dashboard.py`.
    """
    if not bundle.raw_bytes:
        return None
    RAW_STAGING_DIR.mkdir(parents=True, exist_ok=True)
    for key, canonical_name in CANONICAL_BRONZE_FILENAMES.items():
        target = RAW_STAGING_DIR / canonical_name
        if key in bundle.raw_bytes:
            target.write_bytes(bundle.raw_bytes[key])
        elif target.exists():
            target.unlink()
    return RAW_STAGING_DIR


def _normalize_sales_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_candidates = {
        "SalesOrderID": "OrderID",
        "ProductVariantID": "SKU_ID",
        "SKU": "SKU_ID",
        "OrderQty": "Quantity",
        "WeeklyQuantity": "Quantity",
        "WeekStart": "OrderDate",
        "LineTotal": "Revenue",
    }
    out = df.copy()
    for src, dst in rename_candidates.items():
        if src in out.columns and dst not in out.columns:
            out = out.rename(columns={src: dst})
    return out


def _normalize_inventory_balances(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None
    out = df.copy()
    rename_candidates = {
        "ProductVariantID": "SKU_ID",
        "SKU": "SKU_ID",
        "InventoryOnHand": "AvailableQuantity",
        "OnHandQty": "AvailableQuantity",
        "SalesLocationID": "LocationID",
    }
    for src, dst in rename_candidates.items():
        if src in out.columns and dst not in out.columns:
            out = out.rename(columns={src: dst})
    if "SKU_ID" not in out.columns or "AvailableQuantity" not in out.columns:
        return None
    if "LocationID" not in out.columns:
        out["LocationID"] = "__UNKNOWN__"
    for col in ["AvailableQuantity", "WeightedAvgUnitCost", "ReorderPointQty", "SafetyStockQty"]:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    out["SKU_ID"] = out["SKU_ID"].astype(str).str.strip()
    out["LocationID"] = out["LocationID"].fillna("__UNKNOWN__").astype(str).str.strip().replace("", "__UNKNOWN__")
    return out


def _build_joined_sales_from_bronze(bundle: BronzeSourceBundle) -> pd.DataFrame:
    """Join SalesOrderLines (many) -> SalesOrders (one) with deduplication."""
    if "sales_orders" in bundle.tables and "sales_order_lines" in bundle.tables:
        orders = bundle.tables["sales_orders"].drop_duplicates().copy()
        lines = bundle.tables["sales_order_lines"].drop_duplicates().copy()

        orders["SalesOrderID"] = orders["SalesOrderID"].astype(str).str.strip()
        orders = orders.drop_duplicates(subset=["SalesOrderID"], keep="first")

        lines["SalesOrderID"] = lines["SalesOrderID"].astype(str).str.strip()
        order_cols = [
            c
            for c in ["SalesOrderID", "OrderDate", "SalesChannelID", "SalesLocationID", "OrderStatus"]
            if c in orders.columns
        ]
        return lines.merge(orders[order_cols], on="SalesOrderID", how="inner")

    if "prejoined_sales" in bundle.tables:
        return bundle.tables["prejoined_sales"].copy()

    raise ValueError("Thiếu tệp bắt buộc: cần có SalesOrders.csv và SalesOrderLines.csv.")


def _build_catalog_lookup(bundle: BronzeSourceBundle) -> pd.DataFrame:
    """Join ProductVariants -> Products -> Subcategories for product_name & subcategory_name."""
    pv = bundle.tables.get("product_variants")
    prod = bundle.tables.get("products")
    sub = bundle.tables.get("subcategories")

    if pv is None or pv.empty or "SKU_ID" not in pv.columns:
        return pd.DataFrame(columns=["SKU_ID", "product_name", "subcategory_name"])

    cat = pv.drop_duplicates(subset=["SKU_ID"], keep="first").copy()
    cat["SKU_ID"] = cat["SKU_ID"].astype(str).str.strip()

    if prod is not None and not prod.empty and "ProductID" in cat.columns and "ProductID" in prod.columns:
        prod_clean = prod.drop_duplicates(subset=["ProductID"], keep="first").copy()
        prod_clean["ProductID"] = prod_clean["ProductID"].astype(str).str.strip()
        cat["ProductID"] = cat["ProductID"].astype(str).str.strip()
        keep_p = [c for c in ["ProductID", "ModelName", "SubcategoryID"] if c in prod_clean.columns]
        cat = cat.merge(prod_clean[keep_p], on="ProductID", how="left")

    if sub is not None and not sub.empty and "SubcategoryID" in cat.columns and "SubcategoryID" in sub.columns:
        sub_clean = sub.drop_duplicates(subset=["SubcategoryID"], keep="first").copy()
        sub_clean["SubcategoryID"] = sub_clean["SubcategoryID"].astype(str).str.strip()
        cat["SubcategoryID"] = cat["SubcategoryID"].astype(str).str.strip()
        keep_s = [c for c in ["SubcategoryID", "SubcategoryName"] if c in sub_clean.columns]
        cat = cat.merge(sub_clean[keep_s], on="SubcategoryID", how="left")

    base_name = (
        cat["ModelName"].fillna("").astype(str).str.strip()
        if "ModelName" in cat.columns
        else pd.Series("", index=cat.index)
    )
    color = (
        cat["ColorName"].fillna("").astype(str).str.strip()
        if "ColorName" in cat.columns
        else pd.Series("", index=cat.index)
    )
    full_name = np.where(
        (base_name != "") & (color != ""),
        base_name + " (" + color + ")",
        np.where(base_name != "", base_name, cat["SKU_ID"]),
    )
    sub_name = (
        cat["SubcategoryName"].fillna("Chưa phân loại").astype(str).str.strip().replace("", "Chưa phân loại")
        if "SubcategoryName" in cat.columns
        else "Chưa phân loại"
    )
    return pd.DataFrame({"SKU_ID": cat["SKU_ID"], "product_name": full_name, "subcategory_name": sub_name})


def _clean_sales_staging(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Silent DQ Gate (UC-06.1): deduplicate, filter non-completed orders, validate dates & quantities."""
    df = _normalize_sales_columns(raw_df)
    raw_rows = len(df)

    df = df.drop_duplicates().copy()
    dedup_removed = raw_rows - len(df)

    cancelled_removed = 0
    if "OrderStatus" in df.columns:
        before_st = len(df)
        status_norm = df["OrderStatus"].astype(str).str.strip().str.lower()
        if status_norm.isin(COMPLETED_STATUSES).any():
            df = df[status_norm.isin(COMPLETED_STATUSES)].copy()
        else:
            df = df[~status_norm.isin({"cancelled", "canceled", "cancel"})].copy()
        cancelled_removed = before_st - len(df)

    if "label_status" in df.columns:
        df = df[df["label_status"].astype(str).str.lower() != "unverified_no_sale"].copy()

    before_date = len(df)
    df["OrderDate"] = pd.to_datetime(df["OrderDate"], errors="coerce")
    df = df[df["OrderDate"].notna()].copy()

    # Guard against stray future/invalid dates in B-Tech 2023-2025 snapshot
    in_btech_scope = (df["OrderDate"] >= pd.Timestamp("2023-01-01")) & (
        df["OrderDate"] <= pd.Timestamp("2025-12-31")
    )
    if len(df) > 0 and (in_btech_scope.mean() >= 0.90):
        df = df[in_btech_scope].copy()
    invalid_date_removed = before_date - len(df)

    before_qty = len(df)
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df = df[df["Quantity"].notna() & np.isfinite(df["Quantity"]) & (df["Quantity"] > 0) & df["SKU_ID"].notna()].copy()
    df["SKU_ID"] = df["SKU_ID"].astype(str).str.strip()
    df = df[df["SKU_ID"] != ""].copy()
    invalid_qty_removed = before_qty - len(df)

    if "OrderID" not in df.columns:
        df["OrderID"] = [f"ORD_{i + 1:07d}" for i in range(len(df))]
    df["OrderID"] = df["OrderID"].astype(str).str.strip()

    # Online orders without physical store map to __UNKNOWN__ (matching src/serving/serving.py)
    if "SalesLocationID" not in df.columns:
        df["SalesLocationID"] = "__UNKNOWN__"
    df["SalesLocationID"] = (
        df["SalesLocationID"]
        .fillna("__UNKNOWN__")
        .astype(str)
        .str.strip()
        .replace({"": "__UNKNOWN__", "nan": "__UNKNOWN__", "None": "__UNKNOWN__"})
    )

    if "SalesChannelID" not in df.columns:
        df["SalesChannelID"] = "CHN_DIRECT"
    df["SalesChannelID"] = (
        df["SalesChannelID"].fillna("CHN_DIRECT").astype(str).str.strip().replace({"": "CHN_DIRECT", "nan": "CHN_DIRECT"})
    )

    if "PromotionID" not in df.columns:
        df["PromotionID"] = "NO_PROMO"
    df["PromotionID"] = (
        df["PromotionID"].fillna("NO_PROMO").astype(str).str.strip().replace({"": "NO_PROMO", "nan": "NO_PROMO"})
    )

    for num_col in ["RegularUnitPrice", "ActualSellingPrice", "UnitCostAtSale", "Revenue"]:
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
        else:
            df[num_col] = np.nan

    if df["ActualSellingPrice"].isna().all() and df["Revenue"].notna().any():
        df["ActualSellingPrice"] = (df["Revenue"] / df["Quantity"]).fillna(0.0)
    df["ActualSellingPrice"] = df["ActualSellingPrice"].fillna(0.0).clip(lower=0.0)
    df["RegularUnitPrice"] = df["RegularUnitPrice"].fillna(df["ActualSellingPrice"]).clip(lower=0.0)
    df["UnitCostAtSale"] = df["UnitCostAtSale"].fillna(0.0).clip(lower=0.0)

    df["Revenue"] = (df["Quantity"] * df["ActualSellingPrice"]).round(2)
    df["GrossProfit"] = (df["Revenue"] - df["Quantity"] * df["UnitCostAtSale"]).round(2)
    df["DiscountAmount"] = (
        (df["RegularUnitPrice"] - df["ActualSellingPrice"]).clip(lower=0.0) * df["Quantity"]
    ).round(2)

    # Canonical date and Monday-Sunday week start
    order_day = df["OrderDate"].dt.normalize()
    df["OrderDay"] = order_day
    df["WeekStart"] = order_day - pd.to_timedelta(order_day.dt.dayofweek, unit="D")
    dq_summary = {
        "raw_rows": int(raw_rows),
        "clean_rows": int(len(df)),
        "dedup_removed": int(dedup_removed),
        "cancelled_removed": int(cancelled_removed),
        "invalid_date_removed": int(invalid_date_removed),
        "invalid_qty_removed": int(invalid_qty_removed),
    }
    return df.reset_index(drop=True), dq_summary


def _format_location_name(loc_id: str) -> str:
    if loc_id == "__UNKNOWN__":
        return "Đơn online / Không gắn kho"
    digits = "".join(ch for ch in loc_id if ch.isdigit())
    if digits:
        return f"Điểm bán {int(digits):02d}"
    return loc_id


def _format_promo_name(promo_id: str) -> str:
    if promo_id == "NO_PROMO":
        return "Giá niêm yết (Không KM)"
    digits = "".join(ch for ch in promo_id if ch.isdigit())
    if digits:
        return f"Chiến dịch KM #{int(digits):02d}"
    return promo_id


def load_bronze_bundle_into_warehouse(bundle: BronzeSourceBundle, cfg: SQLServerConfig) -> Dict[str, int]:
    """
    Run silent ETL across the 7 Bronze source tables and load the clean
    1-Fact (`fact_weekly_sales`) + 5-Dimension Star Schema into SQL Server (`DW_RetailSales`).
    """
    stage_bronze_files_for_recovered_hgb(bundle)

    raw_sales = _build_joined_sales_from_bronze(bundle)
    cleaned, dq_summary = _clean_sales_staging(raw_sales)
    inv_df = _normalize_inventory_balances(bundle.tables.get("inventory_balances"))
    catalog_df = _build_catalog_lookup(bundle)

    ensure_database_and_schema(cfg)

    with get_connection(cfg, autocommit=False) as conn:
        cur = conn.cursor()
        cur.execute("TRUNCATE TABLE dbo.fact_sales")
        for tbl in ["dim_promotion", "dim_channel", "dim_location", "dim_sku", "dim_date"]:
            cur.execute(f"DELETE FROM dbo.{tbl}")

        if cleaned.empty:
            conn.commit()
            return {
                "fact_sales": 0,
                "dim_date": 0,
                "dim_sku": 0,
                "dim_location": 0,
                "dim_channel": 0,
                "dim_promotion": 0,
            }

        # 1. dbo.dim_date (6 cols — daily + week_start + month + quarter + year)
        unique_dates = pd.Series(sorted(cleaned["OrderDay"].unique()))
        week_starts = unique_dates - pd.to_timedelta(unique_dates.dt.dayofweek, unit="D")
        dim_date_df = pd.DataFrame(
            {
                "date_key": unique_dates.dt.strftime("%Y%m%d").astype(int),
                "full_date": unique_dates.dt.strftime("%Y-%m-%d"),
                "week_start": week_starts.dt.strftime("%Y-%m-%d"),
                "month": unique_dates.dt.month.astype(int),
                "quarter": "Q" + unique_dates.dt.quarter.astype(str) + "-" + unique_dates.dt.year.astype(str),
                "year": unique_dates.dt.year.astype(int),
            }
        )
        bulk_insert(conn, "dim_date", list(dim_date_df.columns), dim_date_df)

        # 2. dbo.dim_sku (9 cols — 100% source-grounded, no ABC/XYZ)
        sku_sales = (
            cleaned.groupby("SKU_ID", as_index=False)
            .agg(
                unit_price=("ActualSellingPrice", "mean"),
                unit_cost=("UnitCostAtSale", "mean"),
            )
            .sort_values("SKU_ID")
            .reset_index(drop=True)
        )
        if inv_df is not None:
            extra_skus = sorted(set(inv_df["SKU_ID"].unique()) - set(sku_sales["SKU_ID"].unique()))
            if extra_skus:
                extra_df = pd.DataFrame({"SKU_ID": extra_skus, "unit_price": 0.0, "unit_cost": 0.0})
                sku_sales = pd.concat([sku_sales, extra_df], ignore_index=True)

            inv_sku = (
                inv_df.groupby("SKU_ID", as_index=False)
                .agg(
                    available_stock=("AvailableQuantity", "sum"),
                    reorder_point=("ReorderPointQty", "sum"),
                    safety_stock=("SafetyStockQty", "sum"),
                    inv_unit_cost=("WeightedAvgUnitCost", "mean"),
                )
            )
            sku_sales = sku_sales.merge(inv_sku, on="SKU_ID", how="left")
            sku_sales["unit_cost"] = np.where(
                sku_sales["unit_cost"] > 0, sku_sales["unit_cost"], sku_sales["inv_unit_cost"].fillna(0.0)
            )
        else:
            sku_sales["available_stock"] = np.nan
            sku_sales["reorder_point"] = np.nan
            sku_sales["safety_stock"] = np.nan

        if not catalog_df.empty:
            sku_sales = sku_sales.merge(catalog_df, on="SKU_ID", how="left")
        else:
            sku_sales["product_name"] = sku_sales["SKU_ID"]
            sku_sales["subcategory_name"] = "Chưa phân loại"

        sku_sales["product_name"] = sku_sales["product_name"].fillna(sku_sales["SKU_ID"]).astype(str).str.slice(0, 200)
        sku_sales["subcategory_name"] = (
            sku_sales["subcategory_name"].fillna("Chưa phân loại").astype(str).str.slice(0, 128)
        )

        dim_sku_df = pd.DataFrame(
            {
                "sku_id": sku_sales["SKU_ID"],
                "product_name": sku_sales["product_name"],
                "subcategory_name": sku_sales["subcategory_name"],
                "unit_price": sku_sales["unit_price"].round(2),
                "unit_cost": sku_sales["unit_cost"].round(2),
                "available_stock": sku_sales["available_stock"].round(2),
                "reorder_point": sku_sales["reorder_point"].round(2),
                "safety_stock": sku_sales["safety_stock"].round(2),
            }
        )
        bulk_insert(conn, "dim_sku", list(dim_sku_df.columns), dim_sku_df)

        # 3. dbo.dim_location (5 cols)
        all_locs = set(cleaned["SalesLocationID"].unique())
        if inv_df is not None:
            all_locs.update(inv_df["LocationID"].unique())

        inv_by_loc = (
            inv_df.assign(inv_val=inv_df["AvailableQuantity"] * inv_df["WeightedAvgUnitCost"])
            .groupby("LocationID", as_index=False)
            .agg(
                total_stock_units=("AvailableQuantity", "sum"),
                inventory_value=("inv_val", "sum"),
            )
            .set_index("LocationID")
            if inv_df is not None
            else pd.DataFrame()
        )
        loc_rows = []
        for loc_id in sorted(all_locs):
            if not inv_by_loc.empty and loc_id in inv_by_loc.index:
                r = inv_by_loc.loc[loc_id]
                loc_rows.append(
                    {
                        "location_id": loc_id,
                        "location_name": _format_location_name(loc_id),
                        "total_stock_units": round(float(r["total_stock_units"]), 2),
                        "inventory_value": round(float(r["inventory_value"]), 2),
                    }
                )
            else:
                loc_rows.append(
                    {
                        "location_id": loc_id,
                        "location_name": _format_location_name(loc_id),
                        "total_stock_units": 0.0,
                        "inventory_value": 0.0,
                    }
                )
        dim_loc_df = pd.DataFrame(loc_rows)
        bulk_insert(conn, "dim_location", list(dim_loc_df.columns), dim_loc_df)

        # 4. dbo.dim_channel (3 cols)
        dim_chn_df = pd.DataFrame(
            [
                {"channel_id": cid, "channel_name": CHANNEL_LABELS.get(cid, f"Kênh {cid}")}
                for cid in sorted(cleaned["SalesChannelID"].unique())
            ]
        )
        bulk_insert(conn, "dim_channel", list(dim_chn_df.columns), dim_chn_df)

        # 5. dbo.dim_promotion (4 cols)
        dim_promo_df = pd.DataFrame(
            [
                {
                    "promotion_id": pid,
                    "promotion_name": _format_promo_name(pid),
                    "is_promoted": 0 if pid == "NO_PROMO" else 1,
                }
                for pid in sorted(cleaned["PromotionID"].unique())
            ]
        )
        bulk_insert(conn, "dim_promotion", list(dim_promo_df.columns), dim_promo_df)

        # Surrogate keys
        sku_key_map = dict(cur.execute("SELECT sku_id, sku_key FROM dbo.dim_sku").fetchall())
        loc_key_map = dict(cur.execute("SELECT location_id, location_key FROM dbo.dim_location").fetchall())
        chn_key_map = dict(cur.execute("SELECT channel_id, channel_key FROM dbo.dim_channel").fetchall())
        pro_key_map = dict(cur.execute("SELECT promotion_id, promotion_key FROM dbo.dim_promotion").fetchall())

        # 6. dbo.fact_sales (12 cols — daily grain linked to dim_date)
        daily_agg = (
            cleaned.groupby(
                ["OrderDay", "SKU_ID", "SalesLocationID", "SalesChannelID", "PromotionID"],
                as_index=False,
            )
            .agg(
                gross_units=("Quantity", "sum"),
                revenue=("Revenue", "sum"),
                gross_profit=("GrossProfit", "sum"),
                discount_amount=("DiscountAmount", "sum"),
                order_count=("OrderID", "nunique"),
                line_count=("Quantity", "size"),
            )
        )

        fact_sales_df = pd.DataFrame(
            {
                "date_key": daily_agg["OrderDay"].dt.strftime("%Y%m%d").astype(int),
                "sku_key": daily_agg["SKU_ID"].map(sku_key_map).astype(int),
                "location_key": daily_agg["SalesLocationID"].map(loc_key_map).astype(int),
                "channel_key": daily_agg["SalesChannelID"].map(chn_key_map).astype(int),
                "promotion_key": daily_agg["PromotionID"].map(pro_key_map).astype(int),
                "gross_units": daily_agg["gross_units"].astype(float).round(2),
                "revenue": daily_agg["revenue"].astype(float).round(2),
                "gross_profit": daily_agg["gross_profit"].astype(float).round(2),
                "discount_amount": daily_agg["discount_amount"].astype(float).round(2),
                "order_count": daily_agg["order_count"].astype(int),
                "line_count": daily_agg["line_count"].astype(int),
            }
        )
        bulk_insert(conn, "fact_sales", list(fact_sales_df.columns), fact_sales_df)

        conn.commit()
        counts: Dict[str, int] = dict(dq_summary)
        for tbl in ["dim_date", "dim_sku", "dim_location", "dim_channel", "dim_promotion", "fact_sales"]:
            counts[tbl] = int(cur.execute(f"SELECT COUNT(*) FROM dbo.{tbl}").fetchone()[0])
        return counts
