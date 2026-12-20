"""
7-Table Bronze ETL Pipeline — 100% Aligned with HGB Core Preprocessing
----------------------------------------------------------------------
Uses the EXACT same transaction-cleaning contract as `src/data/clean_transactions.py`
and `src/serving/serving.py`:
  - Drops exact duplicate rows BEFORE joining (SalesOrders & SalesOrderLines).
  - Quarantines conflicting duplicate IDs (duplicated(keep=False)) on SalesOrderID & SalesOrderLineID.
  - Parses OrderDate with format='mixed'; normalizes OrderStatus (complete/completed only).
  - Excludes missing keys, invalid dates, Quantity <= 0; retains valid lines with zero price or missing cost.
  - Preserves pure original English data values in SQL Server DW_RetailSales (no Vietnamese text injected).
  - Stages untouched raw CSV bytes into `_staged_bronze/` so `predict_research` runs bit-for-bit identically.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import APP_DIR, SQLServerConfig
from db.connection import bulk_insert, ensure_database_and_schema, get_connection

PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.clean_transactions import clean_transactions as core_clean_transactions
from src.data.clean_transactions import duplicate_drop, normalize_id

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

# Authentic English channel names from SalesChannels.csv (fallback when SalesChannels.csv not uploaded)
DEFAULT_CHANNEL_NAMES = {
    "CHN0000001": "Physical Store",
    "CHN0000002": "Website",
    "CHN0000003": "Mobile App",
    "CHN_DIRECT": "Direct",
}


def _load_training_week_window() -> Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    """
    Read the official training snapshot week window (`start_week`, `end_week`) from
    `configs/end_to_end.json` so ETL matches `src/data/sku_lifecycle.py:make_audit`
    and `src/serving/serving.py:history_from_transactions` 100% identically.
    """
    cfg_path = PROJECT_ROOT / "configs" / "end_to_end.json"
    if not cfg_path.is_file():
        return None, None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        start_w = cfg.get("start_week")
        end_w = cfg.get("end_week")
        if start_w and end_w:
            return pd.Timestamp(start_w), pd.Timestamp(end_w)
    except Exception:
        pass
    return None, None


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


def _read_csv_bytes(raw_bytes: bytes, headers_only: bool) -> pd.DataFrame:
    """Match `src/data/clean_transactions.py` utf-8-sig / cp1252 string-preserving CSV reader."""
    read_kwargs = {"nrows": 1} if headers_only else {"dtype": "string", "low_memory": False}
    for enc in ("utf-8-sig", "cp1252", "latin1"):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc, **read_kwargs)
            df.columns = df.columns.str.strip()
            return df
        except UnicodeDecodeError:
            continue
    df = pd.read_csv(io.BytesIO(raw_bytes), **read_kwargs)
    df.columns = df.columns.str.strip()
    return df


def _identify_bronze_table(filename: str, columns: List[str]) -> Optional[str]:
    """Identify which of the 7 Bronze templates (or optional lookup tables) a CSV represents."""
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
    if {"SalesChannelID", "ChannelName"}.issubset(cols):
        return "sales_channels"
    if {"LocationID", "LocationName"}.issubset(cols):
        return "locations"
    if {"PromotionID", "PromotionName"}.issubset(cols):
        return "promotions"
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
        "saleschannels.csv": "sales_channels",
        "locations.csv": "locations",
        "promotions.csv": "promotions",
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
                            member_name = info.filename.split("/")[-1]
                            if headers_only:
                                with zf.open(info.filename) as member:
                                    csv_blobs.append((member_name, member.read(65536)))
                            else:
                                csv_blobs.append((member_name, zf.read(info.filename)))
            except Exception as exc:
                bundle.warnings.append(f"Không thể giải nén `{fname}`: {exc}")
        elif low.endswith(".csv"):
            csv_blobs.append((fname, raw_bytes))

    for cname, cbytes in csv_blobs:
        try:
            df = _read_csv_bytes(cbytes, headers_only=headers_only)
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
    Save untouched raw CSV bytes into `app/upload_ready/_staged_bronze/` so
    `src.workflow.research_serving.predict_research` runs on exact source inputs.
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
    try:
        from services.forecasting import clear_recovered_parity_cache

        clear_recovered_parity_cache(clear_disk=False)
    except Exception:
        pass
    return RAW_STAGING_DIR


def _load_optional_english_lookup(
    bundle: BronzeSourceBundle, bundle_key: str, filename_stem: str, id_col: str, name_col: str
) -> Dict[str, str]:
    """
    Resolve authentic English dimension names (Channels, Locations, Promotions):
      1. Uploaded CSV if included in the bundle.
      2. Local repo reference table (`data/raw/<stem>.csv` or `data/silver/legacy_lab/<stem>_cleaned.csv`).
    """
    df = bundle.tables.get(bundle_key)
    if df is None:
        candidates = [
            PROJECT_ROOT / "data" / "raw" / f"{filename_stem}.csv",
            PROJECT_ROOT / "data" / "silver" / "legacy_lab" / f"{filename_stem}_cleaned.csv",
        ]
        for path in candidates:
            if path.is_file():
                try:
                    df = pd.read_csv(path, dtype="string", encoding="utf-8-sig", low_memory=False)
                    df.columns = df.columns.str.strip()
                    break
                except Exception:
                    df = None
    if df is None or df.empty or not {id_col, name_col}.issubset(df.columns):
        return {}
    clean = df[[id_col, name_col]].drop_duplicates(subset=[id_col], keep="first").dropna(subset=[id_col])
    return {
        str(k).strip(): str(v).strip()
        for k, v in zip(clean[id_col], clean[name_col])
        if pd.notna(v) and str(v).strip()
    }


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
    out["LocationID"] = (
        out["LocationID"].fillna("__UNKNOWN__").astype(str).str.strip().replace({"": "__UNKNOWN__", "nan": "__UNKNOWN__"})
    )
    return out


def _build_catalog_lookup(bundle: BronzeSourceBundle) -> pd.DataFrame:
    """
    Exact catalog join mirroring `src/enrich/research_features.py`:
    ProductVariants (SKU_ID) -> Products (ProductID) -> Subcategories (SubcategoryID).
    Preserves pure English ModelName, ColorName, and SubcategoryName (fallback: 'Unknown').
    """
    pv = bundle.tables.get("product_variants")
    prod = bundle.tables.get("products")
    sub = bundle.tables.get("subcategories")

    if pv is None or pv.empty or "SKU_ID" not in pv.columns:
        return pd.DataFrame(columns=["SKU_ID", "product_name", "subcategory_name"])

    cat = pv.drop_duplicates().copy()
    cat["SKU_ID"] = normalize_id(cat["SKU_ID"])
    cat = cat[cat["SKU_ID"].notna()].drop_duplicates(subset=["SKU_ID"], keep="first")

    if prod is not None and not prod.empty and "ProductID" in cat.columns and "ProductID" in prod.columns:
        prod_clean = prod.drop_duplicates().copy()
        prod_clean["ProductID"] = normalize_id(prod_clean["ProductID"])
        prod_clean = prod_clean[prod_clean["ProductID"].notna()].drop_duplicates(subset=["ProductID"], keep="first")
        cat["ProductID"] = normalize_id(cat["ProductID"])
        keep_p = [c for c in ["ProductID", "ModelName", "SubcategoryID"] if c in prod_clean.columns]
        cat = cat.merge(prod_clean[keep_p], on="ProductID", how="left", validate="many_to_one")

    if sub is not None and not sub.empty and "SubcategoryID" in cat.columns and "SubcategoryID" in sub.columns:
        sub_clean = sub.drop_duplicates().copy()
        sub_clean["SubcategoryID"] = normalize_id(sub_clean["SubcategoryID"])
        sub_clean = sub_clean[sub_clean["SubcategoryID"].notna()].drop_duplicates(subset=["SubcategoryID"], keep="first")
        cat["SubcategoryID"] = normalize_id(cat["SubcategoryID"])
        keep_s = [c for c in ["SubcategoryID", "SubcategoryName"] if c in sub_clean.columns]
        cat = cat.merge(sub_clean[keep_s], on="SubcategoryID", how="left", validate="many_to_one")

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
        np.where(base_name != "", base_name, cat["SKU_ID"].astype(str)),
    )
    sub_name = (
        cat["SubcategoryName"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
        if "SubcategoryName" in cat.columns
        else "Unknown"
    )
    return pd.DataFrame(
        {"SKU_ID": cat["SKU_ID"].astype(str), "product_name": full_name, "subcategory_name": sub_name}
    )


def _clean_with_core_hgb_contract(bundle: BronzeSourceBundle) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Clean sales transactions using the EXACT `src.data.clean_transactions.clean_transactions`
    implementation so gross units, order counts, duplicate removal, and conflicting-key
    quarantine match the externally trained HGB pipeline 100% identically.
    """
    if "sales_orders" in bundle.tables and "sales_order_lines" in bundle.tables:
        orders_raw = bundle.tables["sales_orders"].copy()
        lines_raw = bundle.tables["sales_order_lines"].copy()
        for tbl in (orders_raw, lines_raw):
            if "_SourceRow" not in tbl.columns:
                tbl.insert(0, "_SourceRow", np.arange(2, len(tbl) + 2))

        valid, excluded, _report = core_clean_transactions(orders_raw, lines_raw)

        # Attach SalesChannelID & SalesLocationID from conflict-free orders (exact match to src/serving/serving.py)
        orders_dedup, _ = duplicate_drop(orders_raw)
        orders_dedup["SalesOrderID"] = normalize_id(orders_dedup["SalesOrderID"])
        conflict_mask = orders_dedup["SalesOrderID"].notna() & orders_dedup["SalesOrderID"].duplicated(keep=False)
        orders_clean = orders_dedup.loc[~conflict_mask & orders_dedup["SalesOrderID"].notna()].copy()

        meta_cols = ["SalesOrderID"] + [
            c for c in ("SalesChannelID", "SalesLocationID") if c in orders_clean.columns
        ]
        df = valid.merge(orders_clean[meta_cols], on="SalesOrderID", how="left", validate="many_to_one")

        reason_counts = excluded["_ExcludeReason"].value_counts().to_dict() if not excluded.empty else {}
        dq_summary = {
            "raw_rows": int(len(lines_raw)),
            "clean_rows": int(len(df)),
            "dedup_removed": int(reason_counts.get("exact_duplicate_sales_line", 0)),
            "cancelled_removed": int(
                reason_counts.get("cancelled_order", 0) + reason_counts.get("unknown_order_status", 0)
            ),
            "invalid_date_removed": int(
                reason_counts.get("invalid_order_date", 0)
                + reason_counts.get("missing_parent_sales_order", 0)
                + reason_counts.get("conflicting_sales_order_id", 0)
                + reason_counts.get("conflicting_sales_order_line_id", 0)
            ),
            "invalid_qty_removed": int(
                reason_counts.get("invalid_quantity", 0)
                + reason_counts.get("missing_sku_id", 0)
                + reason_counts.get("missing_sales_order_id", 0)
                + reason_counts.get("missing_sales_order_line_id", 0)
            ),
        }
    elif "prejoined_sales" in bundle.tables:
        df = bundle.tables["prejoined_sales"].copy()
        rename_map = {
            "OrderID": "SalesOrderID",
            "ProductVariantID": "SKU_ID",
            "SKU": "SKU_ID",
            "OrderQty": "Quantity",
            "WeeklyQuantity": "Quantity",
            "WeekStart": "OrderDate",
            "LineTotal": "Revenue",
        }
        for src, dst in rename_map.items():
            if src in df.columns and dst not in df.columns:
                df = df.rename(columns={src: dst})
        raw_rows = len(df)
        df = df.drop_duplicates().copy()
        dedup_removed = raw_rows - len(df)
        cancelled_removed = 0
        if "OrderStatus" in df.columns:
            b4 = len(df)
            st = df["OrderStatus"].astype(str).str.strip().str.lower()
            df = df[st.isin({"complete", "completed"})].copy()
            cancelled_removed = b4 - len(df)
        b4_d = len(df)
        df["OrderDate"] = pd.to_datetime(df["OrderDate"], errors="coerce", format="mixed")
        df = df[df["OrderDate"].notna()].copy()
        inv_d = b4_d - len(df)
        b4_q = len(df)
        df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
        df = df[df["Quantity"].notna() & np.isfinite(df["Quantity"]) & (df["Quantity"] > 0)].copy()
        df["SKU_ID"] = normalize_id(df["SKU_ID"])
        df = df[df["SKU_ID"].notna()].copy()
        inv_q = b4_q - len(df)
        if "SalesOrderID" not in df.columns:
            df["SalesOrderID"] = [f"ORD_{i + 1:07d}" for i in range(len(df))]
        dq_summary = {
            "raw_rows": int(raw_rows),
            "clean_rows": int(len(df)),
            "dedup_removed": int(dedup_removed),
            "cancelled_removed": int(cancelled_removed),
            "invalid_date_removed": int(inv_d),
            "invalid_qty_removed": int(inv_q),
        }
    else:
        raise ValueError("Missing required files: SalesOrders.csv and SalesOrderLines.csv.")

    # Standardize keys & numeric financial fields (keeping zero-price / missing-cost lines intact)
    df["OrderID"] = df["SalesOrderID"].astype(str).str.strip()
    df["SKU_ID"] = df["SKU_ID"].astype(str).str.strip()
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce").astype(float)

    if "SalesLocationID" not in df.columns:
        df["SalesLocationID"] = "__UNKNOWN__"
    df["SalesLocationID"] = (
        df["SalesLocationID"]
        .fillna("__UNKNOWN__")
        .astype(str)
        .str.strip()
        .replace({"": "__UNKNOWN__", "nan": "__UNKNOWN__", "None": "__UNKNOWN__", "<NA>": "__UNKNOWN__"})
    )

    if "SalesChannelID" not in df.columns:
        df["SalesChannelID"] = "CHN_DIRECT"
    df["SalesChannelID"] = (
        df["SalesChannelID"]
        .fillna("CHN_DIRECT")
        .astype(str)
        .str.strip()
        .replace({"": "CHN_DIRECT", "nan": "CHN_DIRECT", "<NA>": "CHN_DIRECT"})
    )

    if "PromotionID" not in df.columns:
        df["PromotionID"] = "NO_PROMO"
    df["PromotionID"] = (
        df["PromotionID"]
        .fillna("NO_PROMO")
        .astype(str)
        .str.strip()
        .replace({"": "NO_PROMO", "nan": "NO_PROMO", "<NA>": "NO_PROMO"})
    )

    for num_col in ["RegularUnitPrice", "ActualSellingPrice", "UnitCostAtSale", "Revenue"]:
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
        else:
            df[num_col] = np.nan

    if df["ActualSellingPrice"].isna().all() and df["Revenue"].notna().any():
        df["ActualSellingPrice"] = (df["Revenue"] / df["Quantity"]).fillna(0.0)
    # Match src/serving/serving.py: revenue counts valid nonnegative ActualSellingPrice
    valid_price = df["ActualSellingPrice"].where(df["ActualSellingPrice"].ge(0)).fillna(0.0)
    valid_reg = df["RegularUnitPrice"].where(df["RegularUnitPrice"].ge(0)).fillna(valid_price)
    valid_cost = df["UnitCostAtSale"].where(df["UnitCostAtSale"].ge(0)).fillna(0.0)

    df["ActualSellingPrice"] = valid_price
    df["RegularUnitPrice"] = valid_reg
    df["UnitCostAtSale"] = valid_cost
    df["Revenue"] = (df["Quantity"] * valid_price).round(2)
    df["GrossProfit"] = (df["Revenue"] - df["Quantity"] * valid_cost).round(2)
    df["DiscountAmount"] = ((valid_reg - valid_price).clip(lower=0.0) * df["Quantity"]).round(2)

    df["OrderDay"] = pd.to_datetime(df["OrderDate"]).dt.normalize()
    df["WeekStart"] = df["OrderDay"] - pd.to_timedelta(df["OrderDay"].dt.dayofweek, unit="D")

    # Apply the EXACT training snapshot week window from configs/end_to_end.json
    # (identical to src/data/sku_lifecycle.py:107 & src/serving/serving.py:203).
    start_week, end_week = _load_training_week_window()
    if start_week is not None and end_week is not None:
        scoped = df[df["WeekStart"].between(start_week, end_week)].copy()
        if not scoped.empty:
            before_n = len(df)
            df = scoped
            dq_summary["invalid_date_removed"] = int(dq_summary.get("invalid_date_removed", 0)) + (before_n - len(df))
            dq_summary["clean_rows"] = int(len(df))

    return df.reset_index(drop=True), dq_summary


def load_bronze_bundle_into_warehouse(bundle: BronzeSourceBundle, cfg: SQLServerConfig) -> Dict[str, int]:
    """
    Run HGB-aligned ETL across the 7 Bronze source tables and load the clean
    1-Fact (`fact_sales`) + 5-Dimension Star Schema into SQL Server (`DW_RetailSales`)
    with 100% authentic English source values.
    """
    stage_bronze_files_for_recovered_hgb(bundle)

    cleaned, dq_summary = _clean_with_core_hgb_contract(bundle)
    inv_df = _normalize_inventory_balances(bundle.tables.get("inventory_balances"))
    catalog_df = _build_catalog_lookup(bundle)

    # Authentic English dimension name lookups (from uploaded CSVs or local repo tables)
    channel_names = {
        **DEFAULT_CHANNEL_NAMES,
        **_load_optional_english_lookup(bundle, "sales_channels", "SalesChannels", "SalesChannelID", "ChannelName"),
    }
    location_names = _load_optional_english_lookup(bundle, "locations", "Locations", "LocationID", "LocationName")
    promo_names = _load_optional_english_lookup(bundle, "promotions", "Promotions", "PromotionID", "PromotionName")

    ensure_database_and_schema(cfg)

    with get_connection(cfg, autocommit=False) as conn:
        cur = conn.cursor()
        cur.execute("TRUNCATE TABLE dbo.fact_sales")
        for tbl in ["dim_promotion", "dim_channel", "dim_location", "dim_sku", "dim_date"]:
            cur.execute(f"DELETE FROM dbo.{tbl}")

        if cleaned.empty:
            conn.commit()
            return {
                **dq_summary,
                "fact_sales": 0,
                "dim_date": 0,
                "dim_sku": 0,
                "dim_location": 0,
                "dim_channel": 0,
                "dim_promotion": 0,
            }

        # 1. dbo.dim_date (6 cols)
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

        # 2. dbo.dim_sku (9 cols — 100% English source values)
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
            sku_sales["subcategory_name"] = "Unknown"

        sku_sales["product_name"] = sku_sales["product_name"].fillna(sku_sales["SKU_ID"]).astype(str).str.slice(0, 200)
        sku_sales["subcategory_name"] = (
            sku_sales["subcategory_name"].fillna("Unknown").astype(str).str.slice(0, 128)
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

        # 3. dbo.dim_location (5 cols — authentic English location names + __UNKNOWN__)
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
            loc_name = (
                "Unknown / no physical location"
                if loc_id == "__UNKNOWN__"
                else location_names.get(loc_id, loc_id)
            )
            if not inv_by_loc.empty and loc_id in inv_by_loc.index:
                r = inv_by_loc.loc[loc_id]
                loc_rows.append(
                    {
                        "location_id": loc_id,
                        "location_name": loc_name,
                        "total_stock_units": round(float(r["total_stock_units"]), 2),
                        "inventory_value": round(float(r["inventory_value"]), 2),
                    }
                )
            else:
                loc_rows.append(
                    {
                        "location_id": loc_id,
                        "location_name": loc_name,
                        "total_stock_units": 0.0,
                        "inventory_value": 0.0,
                    }
                )
        dim_loc_df = pd.DataFrame(loc_rows)
        bulk_insert(conn, "dim_location", list(dim_loc_df.columns), dim_loc_df)

        # 4. dbo.dim_channel (3 cols — authentic English channel names)
        dim_chn_df = pd.DataFrame(
            [
                {"channel_id": cid, "channel_name": channel_names.get(cid, cid)}
                for cid in sorted(cleaned["SalesChannelID"].unique())
            ]
        )
        bulk_insert(conn, "dim_channel", list(dim_chn_df.columns), dim_chn_df)

        # 5. dbo.dim_promotion (4 cols — authentic English promotion names)
        dim_promo_df = pd.DataFrame(
            [
                {
                    "promotion_id": pid,
                    "promotion_name": "No Promotion" if pid == "NO_PROMO" else promo_names.get(pid, pid),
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
