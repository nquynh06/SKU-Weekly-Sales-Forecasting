"""DemandOps — SKU Weekly Sales Forecasting & Data Quality Demo (Run A)."""

from __future__ import annotations

import html
import io
import json
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
PACKAGE_ROOT = ROOT / "demo/results/flow_demo"
PACKAGE_ARTIFACTS = PACKAGE_ROOT / "artifacts"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from config import SQLServerConfig
from db.connection import ensure_database_and_schema
from db.etl import load_bronze_bundle_into_warehouse, parse_uploaded_items
from db.queries import get_warehouse_status
from ui.styles import configure_altair, inject_styles

REQUIRED_SOURCE_TABLES = (
    "SalesOrders.csv",
    "SalesOrderLines.csv",
    "Products.csv",
    "ProductVariants.csv",
    "Subcategories.csv",
    "InventoryMovements.csv",
    "InventoryBalances.csv",
)
LIVE_DQ_CACHE_PATH = APP_DIR / "upload_ready" / ".live_dq_cache.joblib"
LIVE_ZIP_CACHE_PATH = APP_DIR / "upload_ready" / ".live_dw_zip.joblib"

SCENARIO_OPTIONS = {
    "balanced": "1:1 — Cân bằng thiếu / thừa",
    "shortage_4x": "4:1 — Ưu tiên tránh thiếu hàng (4x)",
    "shortage_9x": "9:1 — Mức dịch vụ cao (9x)",
}

st.set_page_config(
    page_title="DemandOps | Dự báo lượng bán SKU–tuần",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_styles()


# ---------------------------------------------------------------------------
# Cached Data Loaders (Run A sealed bundle)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_bundle_metadata() -> dict[str, Any]:
    pkg_manifest = json.loads((PACKAGE_ROOT / "manifest.json").read_text(encoding="utf-8"))
    source_runs = pkg_manifest["source_runs"]
    e2e_dir = PACKAGE_ARTIFACTS / "end_to_end" / source_runs["end_to_end"]
    four_dir = PACKAGE_ARTIFACTS / "four_models" / source_runs["four_models"]
    comp_dir = PACKAGE_ARTIFACTS / "completed_project" / source_runs["completed_project"]
    demo_serve_dir = PACKAGE_ROOT / "data/serve/current"

    e2e_manifest = json.loads((e2e_dir / "manifest.json").read_text(encoding="utf-8"))
    comp_manifest = json.loads((comp_dir / "manifest.json").read_text(encoding="utf-8"))
    serve_manifest = (
        json.loads((demo_serve_dir / "manifest.json").read_text(encoding="utf-8"))
        if (demo_serve_dir / "manifest.json").is_file()
        else {}
    )
    model_selection = (
        json.loads((comp_dir / "reports/model_selection.json").read_text(encoding="utf-8"))
        if (comp_dir / "reports/model_selection.json").is_file()
        else {}
    )
    return {
        "package_manifest": pkg_manifest,
        "source_runs": source_runs,
        "e2e_dir": str(e2e_dir),
        "four_dir": str(four_dir),
        "comp_dir": str(comp_dir),
        "demo_serve_dir": str(demo_serve_dir),
        "e2e_manifest": e2e_manifest,
        "comp_manifest": comp_manifest,
        "serve_manifest": serve_manifest,
        "model_selection": model_selection,
    }


@st.cache_data(show_spinner=False)
def load_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str, dtype={"SKU_ID": "string", "sku_id": "string"})


@st.cache_data(show_spinner=False)
def load_sku_catalog(serve_dir_str: str) -> pd.DataFrame:
    dim_sku = load_csv(str(Path(serve_dir_str) / "tables/dim_sku.csv"))
    dim_sku["sku_id"] = dim_sku["sku_id"].astype(str)

    # Enrich any SKUs missing from dim_sku using local catalog tables when available
    raw_dir = ROOT / "data/raw"
    pv_path = raw_dir / "ProductVariants.csv"
    pr_path = raw_dir / "Products.csv"
    sc_path = raw_dir / "Subcategories.csv"
    if pv_path.is_file() and pr_path.is_file():
        pv = pd.read_csv(pv_path, dtype={"SKU_ID": "string", "ProductID": "string"})
        pr = pd.read_csv(pr_path, dtype={"ProductID": "string", "SubcategoryID": "string"})
        cat = pv.merge(pr[["ProductID", "ModelName", "SubcategoryID"]], on="ProductID", how="left")
        if sc_path.is_file():
            sc = pd.read_csv(sc_path, dtype={"SubcategoryID": "string"})
            cat = cat.merge(sc[["SubcategoryID", "SubcategoryName"]], on="SubcategoryID", how="left")
        else:
            cat["SubcategoryName"] = None
        color = cat["ColorName"].fillna("").astype(str).str.strip()
        model_name = cat["ModelName"].fillna("").astype(str).str.strip()
        cat["fallback_name"] = np.where(color != "", model_name + " (" + color + ")", model_name)
        cat["SKU_ID"] = cat["SKU_ID"].astype(str)

        existing_ids = set(dim_sku["sku_id"].dropna())
        missing = cat.loc[~cat["SKU_ID"].isin(existing_ids), ["SKU_ID", "fallback_name", "SubcategoryName"]].rename(
            columns={"SKU_ID": "sku_id", "fallback_name": "product_name", "SubcategoryName": "subcategory_name"}
        )
        if not missing.empty:
            dim_sku = pd.concat([dim_sku, missing], ignore_index=True, sort=False)

    dim_sku["unit_label"] = "sản phẩm"
    return dim_sku


@st.cache_data(show_spinner=False, ttl=10)
def load_sql_dw_status() -> dict[str, Any]:
    cfg = SQLServerConfig()
    try:
        import pyodbc
        from db.connection import _build_conn_str, query_df_with_conn

        conn_str, _ = _build_conn_str(cfg)
        with pyodbc.connect(conn_str, autocommit=True, timeout=2) as conn:
            row = query_df_with_conn(
                conn,
                """
                SELECT
                    (SELECT COUNT(*) FROM dbo.fact_sales) AS sales_rows,
                    (SELECT COUNT(*) FROM dbo.dim_sku) AS n_skus,
                    (SELECT COUNT(*) FROM dbo.dim_location) AS n_locations,
                    (SELECT COUNT(*) FROM dbo.dim_channel) AS n_channels,
                    (SELECT CONVERT(VARCHAR(10), MIN(full_date), 23) FROM dbo.dim_date) AS date_min,
                    (SELECT CONVERT(VARCHAR(10), MAX(full_date), 23) FROM dbo.dim_date) AS date_max
                """,
            ).iloc[0]
        sales_rows = int(row["sales_rows"])
        return {
            "connected": True,
            "has_data": sales_rows > 0,
            "fact_rows": sales_rows,
            "sku_count": int(row["n_skus"]),
            "location_count": int(row["n_locations"]),
            "channel_count": int(row["n_channels"]),
            "min_date": str(row["date_min"]) if pd.notna(row["date_min"]) else None,
            "max_date": str(row["date_max"]) if pd.notna(row["date_max"]) else None,
            "message": "OK",
            "database": cfg.database,
            "server": cfg.server,
        }
    except Exception as exc:
        return {
            "connected": False,
            "has_data": False,
            "fact_rows": 0,
            "sku_count": 0,
            "location_count": 0,
            "channel_count": 0,
            "min_date": None,
            "max_date": None,
            "message": str(exc),
            "database": cfg.database,
            "server": cfg.server,
        }


@st.cache_data(show_spinner=False)
def load_sql_kpi_filter_options(fact_rows_token: int) -> dict[str, Any]:
    _ = fact_rows_token
    from db.connection import get_connection, query_df_with_conn

    cfg = SQLServerConfig()
    with get_connection(cfg, autocommit=True) as conn:
        cats = query_df_with_conn(
            conn,
            "SELECT DISTINCT subcategory_name FROM dbo.dim_sku WHERE subcategory_name IS NOT NULL ORDER BY subcategory_name",
        )["subcategory_name"].tolist()
        chns = query_df_with_conn(
            conn,
            "SELECT DISTINCT channel_name FROM dbo.dim_channel WHERE channel_name IS NOT NULL ORDER BY channel_name",
        )["channel_name"].tolist()
        dr = query_df_with_conn(
            conn,
            "SELECT CONVERT(VARCHAR(10), MIN(full_date), 23) AS dmin, CONVERT(VARCHAR(10), MAX(full_date), 23) AS dmax FROM dbo.dim_date",
        ).iloc[0]
    return {
        "categories": cats,
        "channels": chns,
        "min_date": pd.Timestamp(dr["dmin"]).date(),
        "max_date": pd.Timestamp(dr["dmax"]).date(),
    }


@st.cache_data(show_spinner=False)
def load_kpi_agg_from_sql_dw(
    fact_rows_token: int,
    categories: tuple[str, ...],
    channels: tuple[str, ...],
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    _ = fact_rows_token
    from db.connection import get_connection, query_df_with_conn

    cfg = SQLServerConfig()
    clauses = ["f.date_key >= ?", "f.date_key <= ?"]
    params: list[Any] = [int(start_date.replace("-", "")), int(end_date.replace("-", ""))]
    if categories:
        clauses.append(f"s.subcategory_name IN ({','.join('?' for _ in categories)})")
        params.extend(categories)
    if channels:
        clauses.append(f"c.channel_name IN ({','.join('?' for _ in channels)})")
        params.extend(channels)
    where_sql = " AND ".join(clauses)
    p_tuple = tuple(params)

    base_from = (
        "FROM dbo.fact_sales f "
        "INNER JOIN dbo.dim_date d ON f.date_key = d.date_key "
        "INNER JOIN dbo.dim_sku s ON f.sku_key = s.sku_key "
        "INNER JOIN dbo.dim_channel c ON f.channel_key = c.channel_key "
        f"WHERE {where_sql}"
    )

    with get_connection(cfg, autocommit=True) as conn:
        tot = query_df_with_conn(
            conn,
            f"""
            SELECT
                COALESCE(SUM(f.gross_units), 0) AS total_units,
                COALESCE(SUM(f.revenue), 0) AS total_rev,
                COALESCE(SUM(f.discount_amount), 0) AS total_disc,
                COALESCE(SUM(f.line_count), 0) AS total_lines,
                COUNT(DISTINCT f.sku_key) AS active_skus
            {base_from}
            """,
            p_tuple,
        ).iloc[0].to_dict()

        weekly = query_df_with_conn(
            conn,
            f"""
            SELECT d.week_start, COALESCE(SUM(f.gross_units), 0) AS gross_units
            {base_from}
            GROUP BY d.week_start
            ORDER BY d.week_start
            """,
            p_tuple,
        )
        if not weekly.empty:
            weekly["week_start"] = pd.to_datetime(weekly["week_start"])

        by_cat = query_df_with_conn(
            conn,
            f"""
            SELECT
                s.subcategory_name,
                COALESCE(SUM(f.gross_units), 0) AS gross_units,
                COALESCE(SUM(f.revenue), 0) AS revenue,
                COUNT(DISTINCT f.sku_key) AS skus
            {base_from}
            GROUP BY s.subcategory_name
            ORDER BY gross_units DESC
            """,
            p_tuple,
        )

    return {"totals": tot, "weekly": weekly, "by_cat": by_cat}


def compute_live_pipeline_quality(
    bundle: Any,
    e2e_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Run the exact 6-dimension Bronze/Silver/Gold DQ pipeline on the uploaded data bundle."""
    from src.data.clean_transactions import clean_transactions
    from src.pipeline.pipeline import transaction_quality
    from src.workflow.features import KEYS, TARGET
    from src.workflow.quality import panel_quality, weekly_quality
    from src.workflow.serving import safe_dimension

    if "sales_orders" not in bundle.tables or "sales_order_lines" not in bundle.tables:
        raise ValueError("Thiếu SalesOrders.csv hoặc SalesOrderLines.csv để đo 6 chiều chất lượng dữ liệu")

    orders = bundle.tables["sales_orders"].copy()
    lines = bundle.tables["sales_order_lines"].copy()
    if "product_variants" in bundle.tables:
        variants = bundle.tables["product_variants"].copy()
    else:
        variants = pd.DataFrame({"SKU_ID": lines["SKU_ID"].dropna().astype(str).unique()})

    cfg = e2e_manifest.get("config", {})
    cfg_start = pd.Timestamp(cfg.get("start_week", "2023-07-03"))
    cfg_end = pd.Timestamp(cfg.get("end_week", "2025-12-22"))

    # Determine date window: match exact pipeline study window when data overlaps it, else dynamic window
    raw_dates = pd.to_datetime(orders.get("OrderDate"), errors="coerce", format="mixed").dropna()
    if not raw_dates.empty:
        in_study = raw_dates.between(cfg_start, cfg_end + pd.Timedelta(days=6))
        if in_study.any():
            start_week = cfg_start
            end_week = cfg_end
        else:
            start_week = (raw_dates.min() - pd.to_timedelta(raw_dates.min().weekday(), unit="D")).normalize()
            end_week = (raw_dates.max() - pd.to_timedelta(raw_dates.max().weekday(), unit="D")).normalize()
    else:
        start_week, end_week = cfg_start, cfg_end

    ref_end = end_week + pd.Timedelta(days=6)

    # 1. Exact Bronze measurement
    rules = transaction_quality(orders, lines, variants, "bronze", ref_end)

    # 2. Exact pipeline cleaning (same clean_transactions + safe_dimension as src/pipeline/pipeline.py)
    orders_in = orders.copy()
    lines_in = lines.copy()
    for frame in (orders_in, lines_in):
        if "_SourceRow" not in frame.columns:
            frame.insert(0, "_SourceRow", np.arange(2, len(frame) + 2))
    clean, excluded, cleaning = clean_transactions(orders_in, lines_in)
    clean_orders = safe_dimension(orders_in, "SalesOrderID")

    # 3. Exact Silver transaction measurement
    rules += transaction_quality(clean_orders, clean, variants, "silver", ref_end)

    # 4. Exact SKU x WeekStart panel (preserving unverified no-sale as NULL, never filling 0)
    sku_universe = sorted(variants["SKU_ID"].dropna().astype(str).str.strip().unique().tolist())
    weeks = pd.date_range(start_week, end_week, freq="7D")
    clean_scoped = clean.copy()
    clean_scoped["OrderDate"] = pd.to_datetime(clean_scoped["OrderDate"], errors="coerce")
    clean_scoped["WeekStart"] = (
        clean_scoped["OrderDate"] - pd.to_timedelta(clean_scoped["OrderDate"].dt.weekday, unit="D")
    ).dt.normalize()
    clean_scoped = clean_scoped.loc[
        clean_scoped["WeekStart"].between(start_week, end_week)
        & clean_scoped["SKU_ID"].astype(str).str.strip().isin(sku_universe)
    ].copy()
    clean_scoped["SKU_ID"] = clean_scoped["SKU_ID"].astype(str).str.strip()

    weekly_sales = (
        clean_scoped.groupby(["SKU_ID", "WeekStart"], as_index=False)["Quantity"]
        .sum()
        .rename(columns={"Quantity": TARGET})
    )
    grid = pd.MultiIndex.from_product([sku_universe, weeks], names=KEYS).to_frame(index=False)
    panel = grid.merge(weekly_sales, on=KEYS, how="left")
    panel[TARGET] = panel[TARGET].astype(float)
    panel["label_status"] = np.where(panel[TARGET].notna(), "observed_positive", "unverified_no_sale")

    # 5. Exact Silver & Gold panel measurements
    rules += panel_quality(panel, panel, "silver")
    rules += panel_quality(panel, panel, "gold")

    quality = pd.DataFrame(rules)
    before = quality.loc[quality["layer"].eq("bronze")]
    after = quality.loc[quality["layer"].eq("silver") & quality["table"].isin(["SalesOrders", "SalesOrderLines"])]
    before_after = before.merge(after, on=["table", "dimension", "rule"], suffixes=("_before", "_after"))
    before_after["score_delta"] = before_after["score_after"] - before_after["score_before"]

    weekly = weekly_quality(panel, "gold")
    weekly["label_coverage"] = weekly["known_targets"] / weekly["rows"]

    known_rows = int(panel[TARGET].notna().sum())
    unknown_rows = int(panel[TARGET].isna().sum())
    total_panel = int(len(panel))
    orders_dup_removed = int(len(orders) - len(clean_orders))

    return {
        "measurements": quality,
        "before_after": before_after,
        "by_week": weekly,
        "summary": {
            "n_skus": len(sku_universe),
            "n_weeks": len(weeks),
            "total_panel": total_panel,
            "known_rows": known_rows,
            "unknown_rows": unknown_rows,
            "start_week": str(start_week.date()),
            "end_week": str(end_week.date()),
            "orders_dup_removed": orders_dup_removed,
            "clean_lines": int(len(clean)),
            "excluded_lines": int(len(excluded)),
        },
    }


def _dw_signature(dw_status: dict[str, Any]) -> tuple[Any, ...]:
    return (
        int(dw_status.get("fact_rows", 0)),
        int(dw_status.get("sku_count", 0)),
        str(dw_status.get("min_date", "")),
        str(dw_status.get("max_date", "")),
    )


def save_live_dq_cache(dw_sig: tuple[Any, ...], dq_report: dict[str, Any], source_label: str) -> None:
    try:
        LIVE_DQ_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"sig": dw_sig, "report": dq_report, "source_label": source_label}, LIVE_DQ_CACHE_PATH)
    except Exception:
        pass


def load_live_dq_cache(dw_status: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    sig = _dw_signature(dw_status)
    cached = st.session_state.get("live_dq_cache")
    if cached and cached.get("sig") == sig:
        return cached["report"], str(cached.get("source_label", ""))
    if LIVE_DQ_CACHE_PATH.is_file():
        try:
            disk = joblib.load(LIVE_DQ_CACHE_PATH)
            if disk.get("sig") == sig:
                st.session_state["live_dq_cache"] = disk
                return disk["report"], str(disk.get("source_label", ""))
        except Exception:
            pass
    return None, ""


@st.cache_data(show_spinner=False)
def load_sql_dw_panel_quality_fallback(fact_rows_token: int, n_skus: int) -> dict[str, Any]:
    """Compute weekly coverage directly from SQL Server DW when loaded externally before UI upload."""
    _ = fact_rows_token
    from db.connection import query_df

    cfg = SQLServerConfig()
    weekly = query_df(
        cfg,
        """
        SELECT
            d.week_start AS WeekStart,
            COUNT(DISTINCT f.sku_key) AS known_targets,
            COALESCE(SUM(f.gross_units), 0) AS observed_units
        FROM dbo.fact_sales f
        INNER JOIN dbo.dim_date d ON f.date_key = d.date_key
        GROUP BY d.week_start
        ORDER BY d.week_start
        """,
    )
    if not weekly.empty:
        weekly["WeekStart"] = pd.to_datetime(weekly["WeekStart"])
        sku_den = max(int(n_skus), int(weekly["known_targets"].max()))
        weekly["rows"] = sku_den
        weekly["layer"] = "gold"
        weekly["label_coverage"] = weekly["known_targets"] / weekly["rows"]
        known_rows = int(weekly["known_targets"].sum())
        total_panel = int(len(weekly) * sku_den)
    else:
        sku_den, known_rows, total_panel = 0, 0, 0

    return {
        "by_week": weekly,
        "summary": {
            "n_skus": sku_den,
            "n_weeks": int(len(weekly)),
            "total_panel": total_panel,
            "known_rows": known_rows,
            "unknown_rows": max(0, total_panel - known_rows),
            "start_week": str(weekly["WeekStart"].min().date()) if not weekly.empty else "—",
            "end_week": str(weekly["WeekStart"].max().date()) if not weekly.empty else "—",
            "orders_dup_removed": 0,
        },
    }


@st.cache_data(show_spinner=False)
def detect_zip_date_bounds(zip_name: str, zip_bytes: bytes) -> dict[str, Any]:
    """Quickly inspect SalesOrders.csv inside uploaded ZIP to auto-detect min/max completed week."""
    _ = zip_name
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
            target_member = None
            for m in archive.infolist():
                if m.is_dir():
                    continue
                if m.filename.replace("\\", "/").split("/")[-1].lower() == "salesorders.csv":
                    target_member = m
                    break
            if target_member is None:
                return {"ok": False, "error": "Không tìm thấy SalesOrders.csv trong tệp ZIP"}
            with archive.open(target_member) as stream:
                orders = pd.read_csv(
                    stream,
                    usecols=lambda c: c in {"OrderDate", "OrderStatus"},
                    low_memory=False,
                )
        if "OrderDate" not in orders.columns:
            return {"ok": False, "error": "SalesOrders.csv thiếu cột OrderDate"}
        if "OrderStatus" in orders.columns:
            st_norm = orders["OrderStatus"].astype(str).str.strip().str.lower()
            orders = orders.loc[st_norm.isin({"complete", "completed"})]
        dt = pd.to_datetime(orders["OrderDate"], errors="coerce", format="mixed").dropna()
        if dt.empty:
            return {"ok": False, "error": "Không có đơn hàng hoàn tất có ngày hợp lệ trong SalesOrders.csv"}
        min_d = dt.min()
        wk_series = (dt - pd.to_timedelta(dt.dt.weekday, unit="D")).dt.normalize()
        wk_counts = wk_series.value_counts().sort_index()
        median_cnt = float(wk_counts.median()) if not wk_counts.empty else 0.0
        active_wks = wk_counts.loc[wk_counts >= max(5.0, median_cnt * 0.55)]
        max_wk_ts = active_wks.index.max() if not active_wks.empty else wk_counts.index.max()
        min_wk = (min_d - pd.Timedelta(days=int(min_d.weekday()))).date()
        max_wk = max_wk_ts.date()
        return {"ok": True, "min_week": min_wk, "max_week": max_wk, "rows": int(len(dt))}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def save_live_zip_cache(dw_sig: tuple[Any, ...], zip_name: str, zip_bytes: bytes, bounds: dict[str, Any]) -> None:
    try:
        LIVE_ZIP_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"sig": dw_sig, "name": zip_name, "bytes": zip_bytes, "bounds": bounds}, LIVE_ZIP_CACHE_PATH)
    except Exception:
        pass


def load_live_zip_cache(dw_status: dict[str, Any]) -> dict[str, Any] | None:
    if not (dw_status.get("connected") and dw_status.get("has_data")):
        return None
    sig = _dw_signature(dw_status)
    cached = st.session_state.get("live_zip_cache")
    if cached and cached.get("sig") == sig:
        return cached
    if LIVE_ZIP_CACHE_PATH.is_file():
        try:
            disk = joblib.load(LIVE_ZIP_CACHE_PATH)
            if disk.get("sig") == sig:
                st.session_state["live_zip_cache"] = disk
                return disk
        except Exception:
            pass
    return None


def run_dw_ingestion(source_zip: Any, e2e_manifest: dict[str, Any]) -> dict[str, Any]:
    if source_zip is None:
        raise ValueError("Vui lòng tải lên file ZIP chứa đủ 7 bảng CSV trước khi nạp Data Warehouse")
    started = time.perf_counter()
    cfg = SQLServerConfig()
    ensure_database_and_schema(cfg)

    source_label = source_zip.name
    zip_bytes = source_zip.getvalue()
    items: list[tuple[str, bytes]] = [(source_zip.name, zip_bytes)]

    bundle = parse_uploaded_items(items)
    counts = load_bronze_bundle_into_warehouse(bundle, cfg)
    dq_report = compute_live_pipeline_quality(bundle, e2e_manifest)
    elapsed = time.perf_counter() - started
    load_sql_dw_status.clear()
    load_sql_kpi_filter_options.clear()
    load_kpi_agg_from_sql_dw.clear()
    load_sql_dw_panel_quality_fallback.clear()

    new_dw_status = load_sql_dw_status()
    sig = _dw_signature(new_dw_status)
    cache_obj = {"sig": sig, "report": dq_report, "source_label": source_label}
    st.session_state["live_dq_cache"] = cache_obj
    save_live_dq_cache(sig, dq_report, source_label)

    bounds = detect_zip_date_bounds(source_label, zip_bytes)
    zip_cache_obj = {"sig": sig, "name": source_label, "bytes": zip_bytes, "bounds": bounds}
    st.session_state["live_zip_cache"] = zip_cache_obj
    save_live_zip_cache(sig, source_label, zip_bytes, bounds)

    return {
        "source_label": source_label,
        "elapsed_sec": elapsed,
        "counts": counts,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "database": cfg.database,
    }


@st.cache_data(show_spinner=False)
def load_kpi_fact_joined(serve_dir_str: str) -> pd.DataFrame:
    tables = Path(serve_dir_str) / "tables"
    fact = load_csv(str(tables / "fact_sales.csv"))
    sku = load_csv(str(tables / "dim_sku.csv"))
    channels = load_csv(str(tables / "dim_channel.csv"))
    dates = load_csv(str(tables / "dim_date.csv"))

    df = fact.merge(
        sku[["sku_key", "sku_id", "product_name", "subcategory_name"]],
        on="sku_key",
        validate="many_to_one",
    )
    df = df.merge(
        channels[["channel_key", "channel_name"]],
        on="channel_key",
        validate="many_to_one",
    )
    df = df.merge(
        dates[["date_key", "full_date", "week_start"]],
        on="date_key",
        validate="many_to_one",
    )
    df["full_date"] = pd.to_datetime(df["full_date"])
    df["week_start"] = pd.to_datetime(df["week_start"])
    return df


@st.cache_data(show_spinner=False)
def load_report_benchmarks(four_dir_str: str, comp_dir_str: str) -> dict[str, Any]:
    four_comp = load_csv(str(Path(four_dir_str) / "RESEARCH_RECOVERED/comparison.csv"))
    stability = load_csv(str(PACKAGE_ROOT / "stability/family_stability_summary.csv"))
    cost_scenarios = load_csv(str(Path(comp_dir_str) / "reports/inventory_cost_scenarios.csv"))
    service_levels = load_csv(str(Path(comp_dir_str) / "reports/service_level_scenarios.csv"))

    test_common = four_comp.loc[
        four_comp["split"].eq("test") & four_comp["cohort"].eq("common_with_ma4")
    ].copy()
    val_common = four_comp.loc[
        four_comp["split"].eq("validation") & four_comp["cohort"].eq("common_learned")
    ].copy()

    def _row(df: pd.DataFrame, model_name: str) -> dict[str, Any]:
        sub = df.loc[df["model"].eq(model_name)]
        return sub.iloc[0].to_dict() if not sub.empty else {}

    hgb_test = _row(test_common, "HGB")
    ma4_test = _row(test_common, "MA4")
    hgb_val = _row(val_common, "HGB")
    stab_hgb_df = stability.loc[stability["family"].eq("HGB")]
    stab_hgb = stab_hgb_df.iloc[0].to_dict() if not stab_hgb_df.empty else {}

    return {
        "test_common": test_common,
        "val_common": val_common,
        "hgb_test": hgb_test,
        "ma4_test": ma4_test,
        "hgb_val": hgb_val,
        "stability": stability,
        "stab_hgb": stab_hgb,
        "cost_scenarios": cost_scenarios,
        "service_levels": service_levels,
    }


@st.cache_data(show_spinner=False)
def load_quality_tables(e2e_dir_str: str) -> dict[str, pd.DataFrame]:
    reports = Path(e2e_dir_str) / "reports"
    tables = {
        "measurements": load_csv(str(reports / "quality_measurements.csv")),
        "before_after": load_csv(str(reports / "quality_before_after.csv")),
        "by_week": load_csv(str(reports / "quality_by_week.csv")),
    }
    dim_week_path = reports / "quality_dimensions_by_week.csv"
    if dim_week_path.is_file():
        tables["dim_by_week"] = load_csv(str(dim_week_path))
    return tables


# ---------------------------------------------------------------------------
# UI Helpers (/unslop Slate-Paper Enterprise tokens)
# ---------------------------------------------------------------------------
def render_brand_sidebar() -> None:
    st.markdown(
        """
        <div class="brand-row">
            <div class="brand-mark">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M3 17l6-6 4 4 8-8"></path>
                    <path d="M17 7h4v4"></path>
                </svg>
            </div>
            <div>
                <div class="brand-name">DemandOps</div>
                <div class="brand-sub">Dự báo lượng bán SKU–tuần</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta: str,
    *,
    accent_value: bool = False,
    delta_tone: str = "",
) -> None:
    val_cls = "kpi-value accent" if accent_value else "kpi-value"
    delta_cls = f"kpi-delta {delta_tone}".strip()
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="{val_cls}">{html.escape(value)}</div>
            <div class="{delta_cls}">{html.escape(delta)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_compact_vn(value: float) -> str:
    abs_val = abs(value)
    if abs_val >= 1e9:
        return f"{value / 1e9:,.2f}B"
    if abs_val >= 1e6:
        return f"{value / 1e6:,.2f}M"
    if abs_val >= 1e3:
        return f"{value / 1e3:,.1f}K"
    return f"{value:,.0f}"


# ---------------------------------------------------------------------------
# Live Inference Runner (uses sealed RECOVERED.joblib, never retrains)
# ---------------------------------------------------------------------------
def run_sealed_inference(
    comp_dir: Path,
    source_zip: Any,
    closed_week: Any,
    cached_zip: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if source_zip is not None:
        source_label = source_zip.name
        zip_bytes = source_zip.getvalue()
    elif cached_zip is not None:
        source_label = str(cached_zip["name"])
        zip_bytes = cached_zip["bytes"]
    else:
        raise ValueError("Vui lòng tải lên file ZIP chứa đủ 7 bảng CSV trước khi chạy mô hình HGB")

    from src.data.clean_transactions import load_csv as load_raw_csv
    from src.workflow.research_serving import predict_research
    from src.workflow.serving import history_from_transactions

    started = time.perf_counter()
    req_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    request_dir = ROOT / "artifacts/research_requests" / req_id
    staged = request_dir / "source"
    staged.mkdir(parents=True, exist_ok=True)

    allowed = set(REQUIRED_SOURCE_TABLES)
    zip_overrides: dict[str, bytes] = {}
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                normalized = member.filename.replace("\\", "/")
                parts = normalized.split("/")
                if normalized.startswith("/") or any(part == ".." for part in parts):
                    raise ValueError("ZIP chứa đường dẫn không hợp lệ")
                name = parts[-1]
                if not name.lower().endswith(".csv"):
                    continue
                if name not in allowed:
                    raise ValueError(f"CSV không nằm trong 7 bảng chuẩn: {name}")
                if name in zip_overrides:
                    raise ValueError(f"ZIP bị trùng tên bảng: {name}")
                zip_overrides[name] = archive.read(member)
    except zipfile.BadZipFile as exc:
        raise ValueError("Tệp tải lên không phải định dạng ZIP hợp lệ") from exc

    missing = allowed - set(zip_overrides)
    if missing:
        raise ValueError("ZIP thiếu bảng nguồn: " + ", ".join(sorted(missing)))
    for name, content in zip_overrides.items():
        (staged / name).write_bytes(content)

    # Normalize closed_week to Monday (required by sealed merge_history)
    closed_ts = pd.Timestamp(closed_week)
    closed_mon = (closed_ts - pd.Timedelta(days=int(closed_ts.weekday()))).strftime("%Y-%m-%d")

    # If uploaded ZIP contains ONLY new post-training weeks (e.g. 2026-2027), build history strictly
    # from the post-fitted period so merge_history preserves the sealed fitted training prefix intact.
    history_arg = None
    bundle_meta = joblib.load(comp_dir / "models/RECOVERED.joblib")
    fit_through = pd.Timestamp(bundle_meta["fit_through"])
    bounds = detect_zip_date_bounds(source_label, zip_bytes)
    if bounds.get("ok") and pd.Timestamp(bounds["min_week"]) > fit_through:
        post_start = max(
            pd.Timestamp(bounds["min_week"]),
            fit_through + pd.Timedelta(days=7),
        ).strftime("%Y-%m-%d")
        hist_df, _, _ = history_from_transactions(
            load_raw_csv(staged / "SalesOrders.csv"),
            load_raw_csv(staged / "SalesOrderLines.csv"),
            start_week=post_start,
            end_week=closed_mon,
            sku_universe=bundle_meta["sku_universe"],
        )
        history_arg = hist_df

    output_dir = request_dir / "output"
    with threadpool_limits(limits=2):
        result = predict_research(comp_dir, staged, closed_mon, output_dir, history_arg)

    elapsed = time.perf_counter() - started
    cleaning_summary: dict[str, Any] = {}
    cleaning_path = output_dir / "cleaning.csv"
    if cleaning_path.is_file():
        clean_df = pd.read_csv(cleaning_path)
        if not clean_df.empty:
            cleaning_summary = clean_df.iloc[0].to_dict()

    meta = {
        "source_label": source_label,
        "closed_week": str(closed_week),
        "elapsed_sec": elapsed,
        "predicted_rows": int(result["prediction"].notna().sum()),
        "total_skus": int(len(result)),
        "cleaning": cleaning_summary,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }
    return result, meta


# ---------------------------------------------------------------------------
# Business Priority & Explanation Builder (grounded in real data)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def build_priority_dataframe(
    forecast_df: pd.DataFrame,
    dim_sku: pd.DataFrame,
    biz_ref: pd.DataFrame,
    pct_threshold: float,
    min_units_threshold: float,
    buffer_adj: float,
    scenario_label: str,
    round_to_int: bool = False,
) -> pd.DataFrame:
    df = forecast_df.copy()
    df["SKU_ID"] = df["SKU_ID"].astype(str)

    sku_cols = [c for c in ["sku_id", "product_name", "subcategory_name", "unit_price", "unit_label"] if c in dim_sku.columns]
    sku_meta = dim_sku[sku_cols].rename(columns={"sku_id": "SKU_ID"})
    sku_meta["SKU_ID"] = sku_meta["SKU_ID"].astype(str)
    if "unit_label" not in sku_meta.columns:
        sku_meta["unit_label"] = "sản phẩm"

    ref_cols = [
        "SKU_ID",
        "ABC",
        "XYZ",
        "reference_segment",
        "mean_observed",
        "coverage",
        "cv_observed",
        "action",
    ]
    ref_meta = biz_ref[[c for c in ref_cols if c in biz_ref.columns]].copy()
    ref_meta["SKU_ID"] = ref_meta["SKU_ID"].astype(str)

    merged = df.merge(sku_meta, on="SKU_ID", how="left").merge(ref_meta, on="SKU_ID", how="left")
    merged["unit_label"] = merged["unit_label"].fillna("sản phẩm")
    merged["prediction_raw"] = pd.to_numeric(merged["prediction"], errors="coerce")
    merged["ma4_raw"] = pd.to_numeric(merged["MA4"], errors="coerce")
    merged["recommended_raw"] = np.where(
        merged["prediction_raw"].notna(),
        np.maximum(0.0, merged["prediction_raw"] + buffer_adj),
        np.nan,
    )

    if round_to_int:
        merged["prediction"] = merged["prediction_raw"].round(0)
        merged["MA4"] = merged["ma4_raw"].round(0)
        merged["recommended_qty"] = merged["recommended_raw"].round(0)
    else:
        merged["prediction"] = merged["prediction_raw"]
        merged["MA4"] = merged["ma4_raw"]
        merged["recommended_qty"] = merged["recommended_raw"]

    # Compute % change from the active displayed quantities (recalculated on rounded ints when enabled)
    merged["delta_vs_ma4"] = merged["prediction"] - merged["MA4"]
    merged["pct_vs_ma4"] = np.where(
        merged["MA4"].notna() & (merged["MA4"] > 0),
        (merged["prediction"] - merged["MA4"]) / merged["MA4"] * 100.0,
        np.nan,
    )

    def _fmt_qty(val: float) -> str:
        return f"{int(round(val)):,}" if round_to_int else f"{val:.1f}"

    short_ratio = scenario_label.split("—")[0].strip()
    priorities: list[str] = []
    reasons: list[str] = []
    scores: list[float] = []

    for row in merged.itertuples(index=False):
        pred_raw = row.prediction_raw
        pred = row.prediction
        ma4 = row.MA4
        pct = row.pct_vs_ma4
        abc = str(getattr(row, "ABC", "") or "")
        seg = str(getattr(row, "reference_segment", "") or "Chưa phân nhóm")
        cov = getattr(row, "coverage", np.nan)
        reason_flag = str(getattr(row, "reason", "predicted") or "")

        if pd.isna(pred_raw) or (reason_flag and reason_flag != "predicted"):
            priorities.append("Thiếu lịch sử")
            reasons.append("Chưa đủ lịch sử bán gần đây — cần kiểm tra tồn kho thực tế trước khi nhập hàng")
            scores.append(-1.0)
            continue

        abs_pct = abs(pct) if pd.notna(pct) else 0.0
        is_surge = pd.notna(pct) and pct >= pct_threshold
        is_drop = pd.notna(pct) and pct <= -pct_threshold
        is_high_vol = pred_raw >= min_units_threshold

        if (is_surge and is_high_vol) or (abc == "A" and is_surge) or (pred_raw >= max(min_units_threshold * 1.8, 18.0)):
            prio = "Ưu tiên cao"
            score = 300.0 + pred_raw * 2.0 + abs_pct
        elif is_surge or is_drop or is_high_vol:
            prio = "Theo dõi"
            score = 150.0 + pred_raw + abs_pct * 0.6
        else:
            prio = "Ổn định"
            score = pred_raw

        plan_qty = row.recommended_qty
        if pd.isna(ma4):
            if is_high_vol:
                reason = f"Sản phẩm mới bán tăng trở lại (dự kiến {_fmt_qty(pred)} sp) — rà soát kho để chuẩn bị hàng"
            else:
                reason = f"Sản phẩm bán gián đoạn 4 tuần qua (dự kiến {_fmt_qty(pred)} sp) — kiểm tra tồn kho trước khi đặt"
        elif is_surge:
            if abc == "A":
                reason = (
                    f"Sức bán dự kiến tăng {abs_pct:.0f}% so với 4 tuần qua (từ {_fmt_qty(ma4)} lên {_fmt_qty(pred)} sp), "
                    "mặt hàng chủ lực — ưu tiên nhập sớm tránh hết hàng"
                )
            else:
                reason = (
                    f"Sức bán dự kiến tăng {abs_pct:.0f}% so với 4 tuần qua (từ {_fmt_qty(ma4)} lên {_fmt_qty(pred)} sp) "
                    "— ưu tiên kiểm tra kho và nhập bổ sung"
                )
        elif is_drop:
            reason = (
                f"Sức bán dự kiến giảm {abs_pct:.0f}% so với 4 tuần qua (từ {_fmt_qty(ma4)} xuống {_fmt_qty(pred)} sp) "
                "— kiểm tra tồn kho, giá bán hoặc khuyến mãi"
            )
        elif is_high_vol:
            if buffer_adj > 0.05 and pd.notna(plan_qty):
                reason = (
                    f"Mặt hàng bán chạy ({_fmt_qty(pred)} sp/tuần) — nên chuẩn bị {_fmt_qty(plan_qty)} sp (kèm dự phòng tránh thiếu hàng)"
                )
            else:
                reason = f"Mặt hàng bán chạy ổn định ({_fmt_qty(pred)} sp/tuần) — duy trì kế hoạch nhập đều hàng tuần"
        elif pd.notna(cov) and cov == 0:
            reason = (
                f"Sản phẩm mới phát sinh bán gần đây (dự kiến {_fmt_qty(pred)} sp) — theo dõi thêm nhu cầu và tồn kho thực tế"
            )
        elif pd.notna(cov) and 0 < cov < 0.5:
            reason = (
                f"Bán rải rác theo tuần (có giao dịch {cov * 100:.0f}% số tuần) — đối chiếu tồn kho trước khi nhập thêm"
            )
        else:
            reason = f"Nhu cầu bán ổn định quanh mức {_fmt_qty(ma4)} sp/tuần — giữ nguyên lịch nhập hàng định kỳ"

        priorities.append(prio)
        reasons.append(reason)
        scores.append(score)

    merged["priority"] = priorities
    merged["business_reason"] = reasons
    merged["priority_score"] = scores
    merged = merged.sort_values(["priority_score", "prediction_raw"], ascending=[False, False]).reset_index(drop=True)
    return merged


@st.cache_data(show_spinner=False)
def build_export_csv_bytes(priority_df: pd.DataFrame, round_to_int: bool) -> bytes:
    export_digits = 0 if round_to_int else 4
    export_df = pd.DataFrame(
        {
            "SKU_ID": priority_df["SKU_ID"],
            "WeekStart": priority_df["WeekStart"],
            "ProductName": priority_df["product_name"],
            "Subcategory": priority_df["subcategory_name"],
            "Unit": priority_df["unit_label"],
            "Group": priority_df["reference_segment"],
            "HGB_Forecast_Units": priority_df["prediction"].round(export_digits),
            "MA4_Units": priority_df["MA4"].round(export_digits),
            "Delta_vs_MA4_Pct": priority_df["pct_vs_ma4"].round(1),
            "Recommended_Import_Units": priority_df["recommended_qty"].round(0 if round_to_int else 1),
            "Priority": priority_df["priority"],
            "Business_Reason": priority_df["business_reason"],
        }
    )
    return export_df.to_csv(index=False).encode("utf-8-sig")


@st.fragment
def _render_top_sku_chart_fragment(priority_df: pd.DataFrame, round_to_int: bool) -> None:
    with st.container(border=True):
        h_left, h_right = st.columns([1.4, 1.0])
        with h_left:
            st.markdown(
                """
                <div class="card-head">
                    <div class="card-title">Biểu đồ dự báo SKU ưu tiên so với TB 4 tuần</div>
                    <div class="card-sub">Thanh màu xanh đánh dấu SKU vượt ngưỡng ưu tiên hiện tại trên thanh trượt</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with h_right:
            chart_mode = st.radio(
                "Góc nhìn biểu đồ",
                options=["Top sản lượng dự báo", "Top biến động vs MA4"],
                horizontal=True,
                label_visibility="collapsed",
            )

        chart_pool = priority_df.loc[priority_df["prediction"].notna()].copy()
        if chart_mode == "Top biến động vs MA4":
            chart_pool = chart_pool.loc[chart_pool["pct_vs_ma4"].notna()].copy()
            chart_pool["abs_pct"] = chart_pool["pct_vs_ma4"].abs()
            top_df = chart_pool.sort_values(["abs_pct", "prediction"], ascending=False).head(12)
        else:
            top_df = chart_pool.sort_values("prediction", ascending=False).head(12)

        if not top_df.empty:
            pname_short = top_df["product_name"].fillna(top_df["SKU_ID"]).astype(str).apply(
                lambda s: (s[:28] + "…") if len(s) > 29 else s
            )
            top_df["sku_label"] = pname_short + " (" + top_df["SKU_ID"].str.slice(-4) + ")"
            top_df["highlight"] = np.where(
                top_df["priority"] == "Ưu tiên cao",
                "Ưu tiên cao",
                np.where(top_df["priority"] == "Theo dõi", "Theo dõi", "Ổn định"),
            )
            qty_fmt = ",.0f" if round_to_int else ".2f"
            sort_col = "abs_pct" if chart_mode == "Top biến động vs MA4" else "prediction"
            top_df = top_df.sort_values([sort_col, "prediction_raw"], ascending=False)
            ordered_labels = top_df["sku_label"].tolist()

            bars = (
                alt.Chart(top_df)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=18)
                .encode(
                    y=alt.Y(
                        "sku_label:N",
                        sort=ordered_labels,
                        title=None,
                        axis=alt.Axis(labelLimit=240, labelOverlap=False),
                    ),
                    x=alt.X("prediction:Q", title="Số lượng bán dự kiến tuần tới (sản phẩm)"),
                    color=alt.Color(
                        "highlight:N",
                        scale=alt.Scale(
                            domain=["Ưu tiên cao", "Theo dõi", "Ổn định"],
                            range=["#1D4ED8", "#64748B", "#CBD5E1"],
                        ),
                        legend=alt.Legend(title=None, orient="top"),
                    ),
                    tooltip=[
                        alt.Tooltip("SKU_ID:N", title="Mã SKU"),
                        alt.Tooltip("product_name:N", title="Tên sản phẩm"),
                        alt.Tooltip("unit_label:N", title="Đơn vị"),
                        alt.Tooltip("prediction:Q", title="Dự báo HGB (sp)", format=qty_fmt),
                        alt.Tooltip("MA4:Q", title="TB 4 tuần MA4 (sp)", format=qty_fmt),
                        alt.Tooltip("pct_vs_ma4:Q", title="Biến động vs MA4 (%)", format="+.1f"),
                        alt.Tooltip("priority:N", title="Mức ưu tiên"),
                    ],
                )
            )

            ma4_dots = (
                alt.Chart(top_df.loc[top_df["MA4"].notna()])
                .mark_point(filled=True, size=62, color="#0F172A", stroke="#FFFFFF", strokeWidth=1.2)
                .encode(
                    y=alt.Y(
                        "sku_label:N",
                        sort=ordered_labels,
                        title=None,
                        axis=alt.Axis(labelLimit=240, labelOverlap=False),
                    ),
                    x=alt.X("MA4:Q"),
                    tooltip=[
                        alt.Tooltip("SKU_ID:N", title="Mã SKU"),
                        alt.Tooltip("product_name:N", title="Tên sản phẩm"),
                        alt.Tooltip("MA4:Q", title="TB 4 tuần MA4 (sp)", format=qty_fmt),
                    ],
                )
            )

            chart = configure_altair((bars + ma4_dots).properties(height=360))
            st.altair_chart(chart, width="stretch")
            st.caption("Chấm tròn đậm là mức trung bình 4 tuần gần nhất (MA4 · đơn vị: sản phẩm) để so sánh trực tiếp độ lệch dự báo")


@st.fragment
def _render_priority_table_fragment(
    priority_df: pd.DataFrame,
    pct_threshold: float,
    min_units_threshold: float,
    round_to_int: bool,
) -> None:
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="card-head">
                <div class="card-title">Danh sách SKU ưu tiên và diễn giải nghiệp vụ</div>
                <div class="card-sub">
                    Lọc tự động theo ngưỡng biến động ≥ {pct_threshold:.0f}% và sản lượng ≥ {min_units_threshold:.0f} sp/tuần · Kết hợp tồn kho và lead time trước khi đặt hàng
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        f1, f2, f3 = st.columns([1.2, 1.2, 1.4])
        with f1:
            prio_filter = st.multiselect(
                "Lọc theo mức ưu tiên",
                options=["Ưu tiên cao", "Theo dõi", "Ổn định", "Thiếu lịch sử"],
                default=["Ưu tiên cao", "Theo dõi"],
            )
        with f2:
            subcats = sorted(priority_df["subcategory_name"].dropna().unique().tolist())
            subcat_filter = st.multiselect("Lọc theo ngành hàng", options=subcats, default=[])
        with f3:
            search_q = st.text_input("Tìm mã SKU hoặc tên sản phẩm", value="", placeholder="Ví dụ: SKU0000002 hoặc Smartphones")

        view = priority_df
        if prio_filter:
            view = view.loc[view["priority"].isin(prio_filter)]
        if subcat_filter:
            view = view.loc[view["subcategory_name"].isin(subcat_filter)]
        if search_q.strip():
            q = search_q.strip().lower()
            mask = (
                view["SKU_ID"].str.lower().str.contains(q, na=False)
                | view["product_name"].fillna("").str.lower().str.contains(q, na=False)
                | view["subcategory_name"].fillna("").str.lower().str.contains(q, na=False)
            )
            view = view.loc[mask]

        pred_col_fmt = "%d sp" if round_to_int else "%.2f sp"
        plan_col_fmt = "%d sp" if round_to_int else "%.1f sp"

        display_cols = pd.DataFrame(
            {
                "Mã SKU": view["SKU_ID"],
                "Tên sản phẩm": view["product_name"].fillna("—"),
                "Ngành hàng": view["subcategory_name"].fillna("—"),
                "Đơn vị": view["unit_label"].fillna("sản phẩm"),
                "Nhóm": view["reference_segment"].fillna("—"),
                "Dự báo HGB": view["prediction"].round(0 if round_to_int else 2),
                "TB 4 tuần (MA4)": view["MA4"].round(0 if round_to_int else 2),
                "Biến động (%)": view["pct_vs_ma4"].round(1),
                "Đề xuất nhập hàng": view["recommended_qty"].round(0 if round_to_int else 1),
                "Mức ưu tiên": view["priority"],
                "Lý do chính": view["business_reason"],
            }
        )

        st.dataframe(
            display_cols,
            width="stretch",
            height=380,
            hide_index=True,
            column_config={
                "Mã SKU": st.column_config.TextColumn(width="small"),
                "Tên sản phẩm": st.column_config.TextColumn(width="medium"),
                "Đơn vị": st.column_config.TextColumn(width="small"),
                "Nhóm": st.column_config.TextColumn(width="small"),
                "Dự báo HGB": st.column_config.NumberColumn(format=pred_col_fmt),
                "TB 4 tuần (MA4)": st.column_config.NumberColumn(format=pred_col_fmt),
                "Biến động (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "Đề xuất nhập hàng": st.column_config.NumberColumn(format=plan_col_fmt),
                "Lý do chính": st.column_config.TextColumn(width="large"),
            },
        )
        st.caption(
            f"Hiển thị {len(display_cols):,} / {len(priority_df):,} SKU · Dữ liệu mới chưa có actual nên chưa tính được sai số thực tế cho kỳ dự báo"
        )


# ---------------------------------------------------------------------------
# Tab 1: Prediction, Verified Test Metrics & Business Priorities
# ---------------------------------------------------------------------------
def render_prediction_tab(
    priority_df: pd.DataFrame | None,
    benchmarks: dict[str, Any],
    scenario_key: str,
    pct_threshold: float,
    min_units_threshold: float,
    live_meta: dict[str, Any] | None,
    round_to_int: bool = False,
    dw_has_data: bool = False,
    dw_fact_rows: int = 0,
) -> None:
    if priority_df is None or priority_df.empty:
        if dw_has_data:
            st.markdown(
                f"""
                <div class="empty-state">
                    <div class="empty-title">Data Warehouse đã sẵn sàng — Chưa chạy mô hình dự báo</div>
                    <div class="empty-desc">
                        Đã nạp <strong>{dw_fact_rows:,}</strong> bản ghi vào <strong>SQL Server DW_RetailSales</strong>
                        (bạn có thể xem ngay ở tab <strong>KPI kinh doanh</strong> và <strong>Chất lượng dữ liệu</strong>).<br><br>
                        Để thực hiện tiền xử lý giống lúc huấn luyện và xuất dự báo tuần mới, hãy bấm nút
                        <strong>Chạy mô hình HGB</strong> ở cột bên trái.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="empty-state">
                    <div class="empty-title">Chưa có dữ liệu dự báo trong phiên làm việc</div>
                    <div class="empty-desc">
                        Data Warehouse <strong>DW_RetailSales</strong> hiện đang trống và bạn chưa chạy suy luận mô hình HGB.
                        Hãy thực hiện theo thứ tự ở cột bên trái:<br><br>
                        <strong>Bước 1:</strong> Tải lên file ZIP chứa đủ 7 bảng CSV ở khung tải tệp bên trái.<br>
                        <strong>Bước 2:</strong> Bấm <strong>Nạp vào Data Warehouse (SQL Server)</strong> để chạy DQ Gate 6 chiều và nạp Star Schema.<br>
                        <strong>Bước 3:</strong> Bấm <strong>Chạy mô hình HGB</strong> để tiền xử lý giống lúc huấn luyện và xuất bảng dự báo tuần mới cùng độ đo kiểm thử.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        return

    hgb_test = benchmarks["hgb_test"]
    ma4_test = benchmarks["ma4_test"]
    stab_hgb = benchmarks["stab_hgb"]

    mae_hgb = float(hgb_test.get("mae", 2.6627))
    mae_ma4 = float(ma4_test.get("mae", 3.0982))
    mae_gain = (mae_ma4 - mae_hgb) / mae_ma4 * 100.0 if mae_ma4 else 0.0
    rmse_hgb = float(hgb_test.get("rmse", 3.5939))
    wape_hgb = float(hgb_test.get("wape_pct", 27.34))
    n_test = int(hgb_test.get("n", 10662))
    wins = int(stab_hgb.get("best_origin_wins", 5))
    origins = int(stab_hgb.get("scored_origins", 6))
    mean_origin_mae = float(stab_hgb.get("mean_origin_mae", 2.505))
    sd_origin_mae = float(stab_hgb.get("sd_origin_mae", 0.056))

    # Row 1: 4 Verified Test Metric Cards for HGB Champion (Requirement #2)
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        render_kpi_card(
            "MAE kiểm thử (HGB)",
            f"{mae_hgb:.3f} sp",
            f"Sai số tuyệt đối trung bình · tập Test n={n_test:,}",
            accent_value=True,
        )
    with c2:
        render_kpi_card(
            "WAPE kiểm thử (HGB)",
            f"{wape_hgb:.2f}%",
            f"Giảm {mae_gain:.1f}% MAE so với mốc tham chiếu MA4",
            delta_tone="pos",
        )
    with c3:
        render_kpi_card(
            "RMSE kiểm thử (HGB)",
            f"{rmse_hgb:.3f} sp",
            "Kiểm soát sai số lớn · độ phủ dự báo 99.4%",
        )
    with c4:
        render_kpi_card(
            "Độ ổn định HGB (6 kỳ)",
            f"{mean_origin_mae:.3f} ± {sd_origin_mae:.3f}",
            f"Mean MAE qua {origins} cửa sổ rolling-origin (đạt {wins}/{origins})",
        )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    # Active inference summary strip
    valid_preds = priority_df.loc[priority_df["prediction"].notna()]
    high_cnt = int((priority_df["priority"] == "Ưu tiên cao").sum())
    watch_cnt = int((priority_df["priority"] == "Theo dõi").sum())
    total_pred_units = float(valid_preds["prediction"].sum())
    total_plan_units = float(valid_preds["recommended_qty"].sum())
    forecast_week = str(priority_df["WeekStart"].dropna().iloc[0]) if not priority_df.empty else "2025-12-29"
    tot_pred_str = f"{int(round(total_pred_units)):,} sản phẩm" if round_to_int else f"{total_pred_units:,.1f} sản phẩm"
    tot_plan_str = f"{int(round(total_plan_units)):,} sản phẩm" if round_to_int else f"{total_plan_units:,.1f} sản phẩm"
    round_tag = " · Đang làm tròn số nguyên" if round_to_int else ""

    if live_meta:
        st.markdown(
            f"""
            <div class="status-banner ok">
                <span class="dot dot-pos"></span>
                <span>
                    Đã chạy suy luận trực tiếp bằng mô hình <strong>HGB (RECOVERED.joblib)</strong> từ
                    <span class="mono">{html.escape(live_meta['source_label'])}</span> (tuần chốt
                    <span class="mono">{html.escape(live_meta['closed_week'])}</span>, mất
                    <span class="mono">{live_meta['elapsed_sec']:.1f}s</span>):
                    dự báo <strong>{tot_pred_str}</strong> cho <strong>{live_meta['predicted_rows']:,} SKU</strong>
                    tuần <span class="mono">{html.escape(forecast_week)}</span> ·
                    <strong>{high_cnt}</strong> SKU ưu tiên cao, <strong>{watch_cnt}</strong> SKU theo dõi{round_tag}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="status-banner ok">
                <span class="dot dot-accent"></span>
                <span>
                    Đang hiển thị kết quả suy luận gói niêm phong <strong>Run A (HGB)</strong> cho tuần
                    <span class="mono">{html.escape(forecast_week)}</span>:
                    tổng dự báo <strong>{tot_pred_str}</strong> trên <strong>{len(valid_preds):,} SKU</strong> ·
                    <strong>{high_cnt}</strong> SKU ưu tiên cao, <strong>{watch_cnt}</strong> SKU theo dõi{round_tag}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Row 2: Main Visual (left 62%) + Cost Trade-off Card (right 38%)
    left_col, right_col = st.columns([1.58, 1.0], gap="medium")

    with left_col:
        _render_top_sku_chart_fragment(priority_df, round_to_int)

    with right_col:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-head">
                    <div class="card-title">Đánh đổi chi phí thiếu / thừa hàng (HGB)</div>
                    <div class="card-sub">Mô phỏng chính sách dự trữ của mô hình HGB qua 3 tỷ lệ phạt thiếu hàng</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            cost_df = benchmarks["cost_scenarios"]
            hgb_scenarios = cost_df.loc[
                cost_df["case"].eq("RESEARCH_RECOVERED")
                & cost_df["decision"].eq("validation_quantile")
                & cost_df["model"].eq("HGB")
            ].copy()

            if not hgb_scenarios.empty:
                hgb_sc = hgb_scenarios.loc[hgb_scenarios["scenario"].eq(scenario_key)].iloc[0]
                adj_val = float(hgb_sc["validation_residual_adjustment"])
                cov_rate = float(hgb_sc["labeled_week_coverage_rate"]) * 100.0
                adj_sign = "+" if adj_val >= 0 else ""

                st.markdown(
                    f"""
                    <div class="tradeoff-grid">
                        <div class="tradeoff-cell">
                            <div class="tradeoff-k">Chi phí chuẩn hóa</div>
                            <div class="tradeoff-v accent">{float(hgb_sc['normalized_cost_per_labeled_week']):.2f}</div>
                        </div>
                        <div class="tradeoff-cell">
                            <div class="tradeoff-k">Đệm an toàn Val</div>
                            <div class="tradeoff-v">{adj_sign}{adj_val:.2f} sp</div>
                        </div>
                        <div class="tradeoff-cell">
                            <div class="tradeoff-k">Tỷ lệ đáp ứng đơn</div>
                            <div class="tradeoff-v pos">{cov_rate:.1f}%</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                scen_name_map = {
                    "balanced": "1:1 Cân bằng",
                    "shortage_4x": "4:1 Phạt thiếu 4x",
                    "shortage_9x": "9:1 Phạt thiếu 9x",
                }
                hgb_scenarios["scen_label"] = hgb_scenarios["scenario"].map(scen_name_map).fillna(hgb_scenarios["scenario"])
                hgb_scenarios["cov_pct"] = hgb_scenarios["labeled_week_coverage_rate"] * 100.0
                hgb_scenarios["is_active"] = np.where(
                    hgb_scenarios["scenario"].eq(scenario_key), "Kịch bản đang chọn", "Kịch bản khác"
                )

                cost_chart = configure_altair(
                    alt.Chart(hgb_scenarios)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=24)
                    .encode(
                        y=alt.Y(
                            "scen_label:N",
                            sort=["1:1 Cân bằng", "4:1 Phạt thiếu 4x", "9:1 Phạt thiếu 9x"],
                            title=None,
                        ),
                        x=alt.X("cov_pct:Q", title="Tỷ lệ đáp ứng nhu cầu trên tập kiểm thử (%)", scale=alt.Scale(domain=[0, 100])),
                        color=alt.Color(
                            "is_active:N",
                            scale=alt.Scale(domain=["Kịch bản đang chọn", "Kịch bản khác"], range=["#1D4ED8", "#CBD5E1"]),
                            legend=None,
                        ),
                        tooltip=[
                            alt.Tooltip("scen_label:N", title="Kịch bản HGB"),
                            alt.Tooltip("cov_pct:Q", title="Tỷ lệ đáp ứng (%)", format=".1f"),
                            alt.Tooltip("normalized_cost_per_labeled_week:Q", title="Chi phí chuẩn hóa", format=".2f"),
                            alt.Tooltip("shortfall_units:Q", title="Tổng thiếu hàng (sp)", format=",.0f"),
                            alt.Tooltip("surplus_units:Q", title="Tổng dư hàng (sp)", format=",.0f"),
                        ],
                    )
                    .properties(height=150)
                )
                st.altair_chart(cost_chart, width="stretch")

                st.markdown(
                    f"""
                    <div class="summary-kv"><span class="summary-k">Tổng đề xuất nhập hàng</span><span class="summary-v">{tot_plan_str}</span></div>
                    <div class="summary-kv"><span class="summary-k">Thiếu hàng (Test n=10.662)</span><span class="summary-v">{float(hgb_sc['shortfall_units']):,.0f} sp</span></div>
                    <div class="summary-kv"><span class="summary-k">Dư hàng (Test n=10.662)</span><span class="summary-v">{float(hgb_sc['surplus_units']):,.0f} sp</span></div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption("Chi phí quy đổi chuẩn hóa từ tỷ lệ giả định của HGB, không phải số tiền tiết kiệm thực tế")

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    # Row 3: Priority SKU Table with Business Reason (Requirement #3)
    _render_priority_table_fragment(priority_df, pct_threshold, min_units_threshold, round_to_int)

    st.markdown(
        """
        <div class="note-strip">
            <strong>Hợp đồng mô hình phục vụ:</strong> Hệ thống chỉ sử dụng duy nhất mô hình <strong>HistGradientBoosting (RECOVERED.joblib)</strong>
            đã niêm phong từ Run A (seed 317, 190 đặc trưng nhân quả) để suy luận; không huấn luyện lại và không tự động ghi đè mô hình trên giao diện.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Tab 2: Business KPI (SQL Server DW_RetailSales or sealed Star Schema fallback)
# ---------------------------------------------------------------------------
@st.fragment
def render_kpi_tab(serve_dir: Path, dw_status: dict[str, Any]) -> None:
    use_sql_dw = bool(dw_status.get("connected") and dw_status.get("has_data"))
    if not use_sql_dw:
        db_name = html.escape(str(dw_status.get("database", "DW_RetailSales")))
        status_msg = (
            f"Data Warehouse <strong>{db_name}</strong> trên SQL Server hiện đang trống (0 bản ghi <code>fact_sales</code>)."
            if dw_status.get("connected")
            else f"Chưa kết nối được tới <strong>{db_name}</strong> trên SQL Server (hoặc database vừa bị xóa)."
        )
        st.markdown(
            f"""
            <div class="empty-state">
                <div class="empty-title">Data Warehouse chưa có dữ liệu</div>
                <div class="empty-desc">
                    {status_msg}<br><br>
                    Để nạp dữ liệu vào Star Schema (<code>fact_sales</code> + 5 <code>dim_*</code>) và hiển thị KPI kinh doanh:<br>
                    <strong>1.</strong> Tải lên file ZIP chứa đủ 7 bảng CSV ở cột bên trái.<br>
                    <strong>2.</strong> Bấm nút <strong>Nạp vào Data Warehouse (SQL Server)</strong>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    fact_token = int(dw_status["fact_rows"])
    opts = load_sql_kpi_filter_options(fact_token)
    cat_opts = opts["categories"]
    chn_opts = opts["channels"]
    min_date = opts["min_date"]
    max_date = opts["max_date"]
    source_badge = (
        f"Nguồn trực tiếp: SQL Server {dw_status['database']} (Star Schema 1 Fact + 5 Dims · "
        f"{dw_status['fact_rows']:,} dòng fact_sales)"
    )

    st.markdown(
        f"""
        <div class="status-banner ok">
            <span class="dot dot-pos"></span>
            <span>{html.escape(source_badge)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        f1, f2, f3 = st.columns([1.2, 1.1, 1.1])
        with f1:
            categories = st.multiselect("Ngành hàng", options=cat_opts, default=[], key="kpi_categories")
        with f2:
            channels = st.multiselect("Kênh bán", options=chn_opts, default=[], key="kpi_channels")
        with f3:
            date_range = st.date_input(
                "Khoảng ngày bán",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                key="kpi_dates",
            )

    d_start = date_range[0] if isinstance(date_range, (tuple, list)) and len(date_range) == 2 else min_date
    d_end = date_range[1] if isinstance(date_range, (tuple, list)) and len(date_range) == 2 else max_date

    agg = load_kpi_agg_from_sql_dw(
        fact_token,
        tuple(sorted(categories)),
        tuple(sorted(channels)),
        d_start.strftime("%Y-%m-%d"),
        d_end.strftime("%Y-%m-%d"),
    )
    tot = agg["totals"]
    total_units = float(tot["total_units"])
    total_rev = float(tot["total_rev"])
    active_skus = int(tot["active_skus"])
    total_lines = int(tot["total_lines"])
    total_disc = float(tot["total_disc"])
    weekly = agg["weekly"]
    by_cat = agg["by_cat"]

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    disc_ratio = (total_disc / total_rev * 100.0) if total_rev > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card("Sản lượng bán (gross)", f"{total_units:,.0f} sp", f"{total_lines:,} dòng giao dịch hoàn tất", accent_value=True)
    with k2:
        render_kpi_card("Doanh thu quan sát", format_compact_vn(total_rev), "Tổng theo đơn giá thực bán hợp lệ")
    with k3:
        render_kpi_card("Số SKU phát sinh bán", f"{active_skus:,}", "Trên danh mục chuẩn 902 SKU")
    with k4:
        render_kpi_card("Giảm giá ghi nhận", format_compact_vn(total_disc), f"Tương đương {disc_ratio:.1f}% doanh thu quan sát")

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    c_left, c_right = st.columns([1.45, 1.0], gap="medium")
    with c_left:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-head">
                    <div class="card-title">Diễn biến sản lượng bán theo tuần</div>
                    <div class="card-sub">Tổng hợp từ Star Schema fact_sales + dim_date theo phạm vi lọc hiện tại</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if not weekly.empty:
                line_chart = configure_altair(
                    alt.Chart(weekly)
                    .mark_area(
                        line={"color": "#1D4ED8", "strokeWidth": 2},
                        color=alt.Gradient(
                            gradient="linear",
                            stops=[
                                alt.GradientStop(color="rgba(29, 78, 216, 0.14)", offset=0),
                                alt.GradientStop(color="rgba(29, 78, 216, 0.01)", offset=1),
                            ],
                            x1=1,
                            x2=1,
                            y1=0,
                            y2=1,
                        ),
                    )
                    .encode(
                        x=alt.X("week_start:T", title=None, axis=alt.Axis(format="%m/%Y")),
                        y=alt.Y("gross_units:Q", title="Sản lượng (sp)"),
                        tooltip=[
                            alt.Tooltip("week_start:T", title="Tuần", format="%Y-%m-%d"),
                            alt.Tooltip("gross_units:Q", title="Sản lượng (sp)", format=",.0f"),
                        ],
                    )
                    .properties(height=300)
                )
                st.altair_chart(line_chart, width="stretch")

    with c_right:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-head">
                    <div class="card-title">Top ngành hàng theo sản lượng</div>
                    <div class="card-sub">Đóng góp chính trong kỳ lọc</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            top_cat = by_cat.head(10).copy()
            if not top_cat.empty:
                top_cat["is_top"] = np.where(top_cat.index == top_cat.index[0], "Dẫn đầu", "Khác")
                cat_chart = configure_altair(
                    alt.Chart(top_cat)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=18)
                    .encode(
                        y=alt.Y("subcategory_name:N", sort="-x", title=None),
                        x=alt.X("gross_units:Q", title="Sản lượng (sp)"),
                        color=alt.Color(
                            "is_top:N",
                            scale=alt.Scale(domain=["Dẫn đầu", "Khác"], range=["#1D4ED8", "#CBD5E1"]),
                            legend=None,
                        ),
                        tooltip=[
                            alt.Tooltip("subcategory_name:N", title="Ngành hàng"),
                            alt.Tooltip("gross_units:Q", title="Sản lượng (sp)", format=",.0f"),
                            alt.Tooltip("revenue:Q", title="Doanh thu", format=",.0f"),
                            alt.Tooltip("skus:Q", title="Số SKU", format=","),
                        ],
                    )
                    .properties(height=300)
                )
                st.altair_chart(cat_chart, width="stretch")

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    with st.container(border=True):
        th_l, th_r = st.columns([3, 1])
        with th_l:
            st.markdown(
                """
                <div class="card-head">
                    <div class="card-title">Tổng hợp kinh doanh theo ngành hàng</div>
                    <div class="card-sub">Số liệu tuân thủ Star Schema SQL: không cộng gộp order_count qua nhiều SKU</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with th_r:
            st.download_button(
                "Tải bảng KPI (CSV)",
                data=by_cat.to_csv(index=False).encode("utf-8-sig"),
                file_name="sales_kpi_summary.csv",
                mime="text/csv",
                width="stretch",
            )
        cat_disp = by_cat.rename(
            columns={
                "subcategory_name": "Ngành hàng",
                "gross_units": "Sản lượng bán (sp)",
                "revenue": "Doanh thu quan sát",
                "skus": "Số SKU có bán",
            }
        )
        st.dataframe(
            cat_disp,
            width="stretch",
            height=280,
            hide_index=True,
            column_config={
                "Sản lượng bán (sp)": st.column_config.NumberColumn(format="%,.0f"),
                "Doanh thu quan sát": st.column_config.NumberColumn(format="%,.0f"),
            },
        )


# ---------------------------------------------------------------------------
# Tab 3: Data Quality (100% dynamic using exact pipeline functions)
# ---------------------------------------------------------------------------
def render_quality_tab(dw_status: dict[str, Any]) -> None:
    dw_has_data = bool(dw_status.get("connected") and dw_status.get("has_data"))
    if not dw_has_data:
        db_name = html.escape(str(dw_status.get("database", "DW_RetailSales")))
        st.markdown(
            f"""
            <div class="empty-state">
                <div class="empty-title">Chưa có dữ liệu để đo chất lượng</div>
                <div class="empty-desc">
                    Data Warehouse <strong>{db_name}</strong> hiện đang trống.<br><br>
                    Khi bạn tải lên file ZIP chứa đủ 7 bảng CSV và bấm
                    <strong>Nạp vào Data Warehouse (SQL Server)</strong> ở cột bên trái, hệ thống sẽ chạy đúng
                    bộ đo <strong>6 chiều chất lượng dữ liệu</strong> của pipeline (<code>transaction_quality</code>,
                    <code>clean_transactions</code>, <code>panel_quality</code>, <code>weekly_quality</code>) trực tiếp
                    trên bộ dữ liệu vừa nạp.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    live_dq, source_label = load_live_dq_cache(dw_status)
    if live_dq is not None:
        qm = live_dq["measurements"]
        before_after = live_dq["before_after"]
        weekly = live_dq["by_week"].copy()
        summary = live_dq["summary"]
        st.markdown(
            f"""
            <div class="status-banner ok">
                <span class="dot dot-pos"></span>
                <span>
                    Đo trực tiếp theo đúng công thức pipeline trên nguồn vừa nạp:
                    <strong>{html.escape(source_label or 'SQL Server DW')}</strong> ·
                    Cửa sổ <span class="mono">{html.escape(summary['start_week'])} → {html.escape(summary['end_week'])}</span>
                    ({summary['n_skus']:,} SKU × {summary['n_weeks']:,} tuần)
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        fb = load_sql_dw_panel_quality_fallback(int(dw_status["fact_rows"]), int(dw_status["sku_count"]))
        qm = pd.DataFrame()
        before_after = pd.DataFrame()
        weekly = fb["by_week"].copy()
        summary = fb["summary"]
        st.markdown(
            f"""
            <div class="status-banner warn">
                <span class="dot dot-warn"></span>
                <span>
                    Đang đo độ phủ nhãn trực tiếp từ <strong>SQL Server {html.escape(dw_status['database'])}</strong>.
                    Bấm <strong>Nạp vào Data Warehouse (SQL Server)</strong> ở cột trái để đo đầy đủ cả 6 chiều Bronze → Silver → Gold trên file nguồn gốc.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    weekly["WeekStart"] = pd.to_datetime(weekly["WeekStart"])
    total_panel = int(summary["total_panel"])
    known_rows = int(summary["known_rows"])
    unknown_rows = int(summary["unknown_rows"])
    known_pct = (known_rows / total_panel * 100.0) if total_panel > 0 else 0.0
    n_skus = int(summary["n_skus"])
    n_weeks = int(summary["n_weeks"])
    dup_removed = int(summary.get("orders_dup_removed", 0))

    consistency_pct = 100.0
    if not qm.empty:
        panel_silver = qm.loc[qm["layer"].eq("silver") & qm["table"].eq("sku_week")]
        c_val = panel_silver.loc[panel_silver["dimension"].eq("consistency"), "score"]
        if not c_val.empty:
            consistency_pct = float(c_val.iloc[0]) * 100.0

    q1, q2, q3, q4 = st.columns(4, gap="medium")
    with q1:
        render_kpi_card(
            "Khung chuẩn SKU–tuần",
            f"{total_panel:,}",
            f"{n_skus:,} SKU × {n_weeks:,} tuần ({summary['start_week']} – {summary['end_week']})",
        )
    with q2:
        render_kpi_card(
            "Nhãn dương xác thực",
            f"{known_rows:,}",
            f"Độ phủ nhãn toàn kỳ {known_pct:.1f}%",
            accent_value=True,
        )
    with q3:
        render_kpi_card(
            "Tuần chưa xác minh (NULL)",
            f"{unknown_rows:,}",
            "Giữ nguyên NA · 0 verified zero, không điền 0",
            delta_tone="warn",
        )
    with q4:
        dup_text = f"Loại {dup_removed:,} đơn trùng & chuẩn hóa trạng thái" if dup_removed > 0 else "Khóa & miền giá trị hợp lệ sau làm sạch"
        render_kpi_card("Độ nhất quán sau làm sạch", f"{consistency_pct:.1f}%", dup_text, delta_tone="pos")

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    c_left, c_right = st.columns([1.15, 1.0], gap="medium")
    with c_left:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-title">Độ phủ nhãn xác thực theo tuần</div>
                    <div class="card-sub">Theo dõi tỷ lệ SKU có giao dịch xác thực trên toàn bộ {n_weeks:,} tuần đã nạp</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if not weekly.empty:
                cov_df = weekly[["WeekStart", "label_coverage"]].copy()
                cov_df["coverage_pct"] = cov_df["label_coverage"] * 100.0
                cov_chart = configure_altair(
                    alt.Chart(cov_df)
                    .mark_line(color="#1D4ED8", strokeWidth=2)
                    .encode(
                        x=alt.X("WeekStart:T", title=None, axis=alt.Axis(format="%m/%Y")),
                        y=alt.Y("coverage_pct:Q", title="Độ phủ nhãn (%)", scale=alt.Scale(domain=[0, 100])),
                        tooltip=[
                            alt.Tooltip("WeekStart:T", title="Tuần", format="%Y-%m-%d"),
                            alt.Tooltip("coverage_pct:Q", title="Độ phủ nhãn (%)", format=".2f"),
                        ],
                    )
                    .properties(height=280)
                )
                st.altair_chart(cov_chart, width="stretch")

    with c_right:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-title">So sánh 6 chiều CLDL qua Bronze / Silver / Gold</div>
                    <div class="card-sub">Đo trực tiếp trên cùng quy tắc pipeline và {total_panel:,} khóa SKU–tuần</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if not qm.empty:
                measured = qm.loc[qm["score"].notna()].copy()
                dim_summary = (
                    measured.groupby(["dimension", "layer"], as_index=False)["score"]
                    .mean()
                    .assign(score_pct=lambda d: d["score"] * 100.0)
                )
                dim_chart = configure_altair(
                    alt.Chart(dim_summary)
                    .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X("dimension:N", title=None, axis=alt.Axis(labelAngle=-20)),
                        xOffset=alt.XOffset("layer:N", sort=["bronze", "silver", "gold"]),
                        y=alt.Y("score_pct:Q", title="Điểm trung bình (%)", scale=alt.Scale(domain=[0, 105])),
                        color=alt.Color(
                            "layer:N",
                            sort=["bronze", "silver", "gold"],
                            scale=alt.Scale(domain=["bronze", "silver", "gold"], range=["#CBD5E1", "#64748B", "#1D4ED8"]),
                            legend=alt.Legend(title=None, orient="top"),
                        ),
                        tooltip=[
                            alt.Tooltip("dimension:N", title="Chiều CLDL"),
                            alt.Tooltip("layer:N", title="Lớp dữ liệu"),
                            alt.Tooltip("score_pct:Q", title="Điểm (%)", format=".2f"),
                        ],
                    )
                    .properties(height=280)
                )
                st.altair_chart(dim_chart, width="stretch")
            else:
                st.info("Bấm 'Nạp vào Data Warehouse (SQL Server)' ở cột trái để chạy đầy đủ bảng đo Bronze → Silver → Gold.")

    if not before_after.empty:
        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-head">
                    <div class="card-title">Đối chiếu trước và sau làm sạch (Bronze → Silver)</div>
                    <div class="card-sub">Kết quả đo trực tiếp trên bộ dữ liệu vừa nạp bằng đúng quy tắc của pipeline</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(before_after, width="stretch", height=260, hide_index=True)

    if not qm.empty:
        with st.expander("Xem bảng chi tiết toàn bộ quy tắc đo 6 chiều CLDL của lần nạp này"):
            st.dataframe(qm, width="stretch", height=320, hide_index=True)


# ---------------------------------------------------------------------------
# Main Application Shell
# ---------------------------------------------------------------------------
def main() -> None:
    if not (PACKAGE_ROOT / "manifest.json").is_file():
        st.error("Không tìm thấy gói demo Run A tại demo/results/flow_demo/manifest.json")
        st.stop()

    meta = load_bundle_metadata()
    e2e_dir = Path(meta["e2e_dir"])
    four_dir = Path(meta["four_dir"])
    comp_dir = Path(meta["comp_dir"])
    serve_dir = Path(meta["demo_serve_dir"])
    release_id = meta["source_runs"]["completed_project"]

    benchmarks = load_report_benchmarks(str(four_dir), str(comp_dir))
    dim_sku = load_sku_catalog(str(serve_dir))
    biz_ref = load_csv(str(comp_dir / "reports/business_reference.csv"))
    dw_status = load_sql_dw_status()

    # -----------------------------------------------------------------------
    # LEFT CONTROL PANEL (Upload -> Load DW -> Run HGB -> Sliders -> Export)
    # -----------------------------------------------------------------------
    with st.sidebar:
        render_brand_sidebar()

        st.markdown('<div class="sidebar-section">1. Nạp dữ liệu & Data Warehouse</div>', unsafe_allow_html=True)
        source_zip = st.file_uploader(
            "Tải ZIP chứa đủ 7 bảng CSV",
            type=["zip"],
            help="Bắt buộc gồm đủ 7 bảng: SalesOrders, SalesOrderLines, Products, ProductVariants, Subcategories, InventoryMovements, InventoryBalances",
            key="demo_source_zip",
        )
        cached_zip = load_live_zip_cache(dw_status)
        has_zip = source_zip is not None
        has_run_source = has_zip or (cached_zip is not None)
        zip_bounds: dict[str, Any] | None = None
        if has_zip:
            z_bytes = source_zip.getvalue()
            z_sig = f"{source_zip.name}:{len(z_bytes)}"
            zip_bounds = detect_zip_date_bounds(source_zip.name, z_bytes)
            if st.session_state.get("_last_zip_sig") != z_sig:
                st.session_state["_last_zip_sig"] = z_sig
                if zip_bounds.get("ok"):
                    st.session_state["demo_closed_week"] = zip_bounds["max_week"]
        elif cached_zip is not None:
            zip_bounds = cached_zip.get("bounds")
            z_sig = f"cached:{cached_zip['name']}:{len(cached_zip['bytes'])}"
            if st.session_state.get("_last_zip_sig") != z_sig:
                st.session_state["_last_zip_sig"] = z_sig
                if zip_bounds and zip_bounds.get("ok"):
                    st.session_state["demo_closed_week"] = zip_bounds["max_week"]

        if "demo_closed_week" not in st.session_state:
            st.session_state["demo_closed_week"] = pd.Timestamp("2025-12-22").date()

        closed_week = st.date_input(
            "Tuần đã chốt dữ liệu",
            key="demo_closed_week",
        )
        if zip_bounds and zip_bounds.get("ok"):
            src_note = f" ({cached_zip['name']})" if (not has_zip and cached_zip) else ""
            st.caption(f"Kỳ dữ liệu{src_note}: {zip_bounds['min_week']} → {zip_bounds['max_week']} (tự chọn tuần cuối)")
        elif zip_bounds and not zip_bounds.get("ok"):
            st.warning(f"Kiểm tra ZIP: {zip_bounds.get('error')}")

        load_dw_clicked = st.button(
            "Nạp vào Data Warehouse (SQL Server)",
            type="secondary",
            width="stretch",
            disabled=not has_zip,
            help="Tạo Star Schema (1 Fact + 5 Dims), chạy DQ Gate làm sạch và nạp dữ liệu từ file ZIP vừa tải vào SQL Server DW_RetailSales",
        )
        if load_dw_clicked:
            with st.spinner("Đang làm sạch DQ Gate, đo 6 chiều CLDL và nạp Star Schema vào SQL Server..."):
                try:
                    dw_res = run_dw_ingestion(source_zip, meta["e2e_manifest"])
                    st.session_state["dw_ingest_meta"] = dw_res
                    dw_status = load_sql_dw_status()
                    cached_zip = load_live_zip_cache(dw_status)
                    has_run_source = True
                except Exception as exc:
                    st.error(f"Không thể nạp Data Warehouse: {exc}")

        dw_ingest_meta = st.session_state.get("dw_ingest_meta")
        if dw_ingest_meta:
            cnt = dw_ingest_meta["counts"]
            st.markdown(
                f"""
                <div class="dq-box">
                    <div class="dq-title">Đã nạp SQL Server ({html.escape(dw_ingest_meta['timestamp'])})</div>
                    <div>fact_sales: <span class="mono">{cnt.get('fact_sales', 0):,}</span> · dim_sku: <span class="mono">{cnt.get('dim_sku', 0):,}</span></div>
                    <div>Loại trùng: <span class="mono">{cnt.get('dedup_removed', 0):,}</span> · Đơn hủy: <span class="mono">{cnt.get('cancelled_removed', 0):,}</span></div>
                    <div>Thời gian ETL: <span class="mono">{dw_ingest_meta['elapsed_sec']:.1f}s</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        run_clicked = st.button(
            "Chạy mô hình HGB",
            type="primary",
            width="stretch",
            disabled=not has_run_source,
            help="Tiền xử lý giống lúc huấn luyện từ file ZIP và chạy mô hình HGB đã lưu (RECOVERED.joblib), không huấn luyện lại",
        )

        if run_clicked:
            with st.spinner("Đang tiền xử lý và suy luận bằng mô hình HGB đã lưu..."):
                try:
                    live_df, live_meta = run_sealed_inference(comp_dir, source_zip, closed_week, cached_zip=cached_zip)
                    st.session_state["live_forecast_df"] = live_df
                    st.session_state["live_forecast_meta"] = live_meta
                except Exception as exc:
                    msg = str(exc)
                    if "No valid completed transactions in the declared closed-week interval" in msg:
                        rng_hint = (
                            f" (kỳ dữ liệu trong ZIP là {zip_bounds['min_week']} → {zip_bounds['max_week']})"
                            if zip_bounds and zip_bounds.get("ok")
                            else ""
                        )
                        st.error(
                            f"Không có giao dịch hoàn tất hợp lệ đến tuần chốt {closed_week}{rng_hint}. "
                            "Hãy chọn lại 'Tuần đã chốt dữ liệu' nằm trong kỳ của tệp ZIP."
                        )
                    else:
                        st.error(f"Không thể chạy suy luận: {msg}")

        live_meta = st.session_state.get("live_forecast_meta")
        if live_meta:
            st.markdown(
                f"""
                <div class="run-summary-box">
                    <div class="run-summary-title">Suy luận hoàn tất ({html.escape(live_meta['timestamp'])})</div>
                    <div>Nguồn: <span class="mono">{html.escape(live_meta['source_label'])}</span></div>
                    <div>Kết quả: <span class="mono">{live_meta['predicted_rows']:,}/{live_meta['total_skus']:,} SKU</span> · <span class="mono">{live_meta['elapsed_sec']:.1f}s</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown('<div class="sidebar-section">2. Điều chỉnh ngưỡng ưu tiên</div>', unsafe_allow_html=True)
        pct_threshold = float(
            st.slider(
                "Ngưỡng biến động so với MA4 (%)",
                min_value=10,
                max_value=60,
                value=20,
                step=5,
                help="SKU có dự báo lệch quá ngưỡng này so với trung bình 4 tuần được đánh dấu ưu tiên",
            )
        )
        min_units_threshold = float(
            st.slider(
                "Ngưỡng sản lượng ưu tiên (sp/tuần)",
                min_value=2,
                max_value=30,
                value=10,
                step=2,
                help="SKU có sản lượng dự báo từ mức này trở lên được ưu tiên lập kế hoạch nhập hàng",
            )
        )
        scenario_key = st.selectbox(
            "Kịch bản chi phí thiếu / thừa hàng",
            options=list(SCENARIO_OPTIONS.keys()),
            index=1,
            format_func=lambda k: SCENARIO_OPTIONS[k],
            help="Chọn tỷ lệ phạt thiếu hàng để xem đánh đổi chi phí và biên đệm an toàn từ tập Validation",
        )
        round_to_int = st.toggle(
            "Làm tròn số lượng dự báo (số nguyên)",
            value=False,
            help="Bật để làm tròn sản lượng dự báo và kế hoạch nhập sang số nguyên sản phẩm; tắt để giữ số thập phân gốc từ mô hình",
        )

        # Look up exact HGB validation buffer adjustment for selected scenario
        cost_df = benchmarks["cost_scenarios"]
        scen_hgb = cost_df.loc[
            cost_df["case"].eq("RESEARCH_RECOVERED")
            & cost_df["decision"].eq("validation_quantile")
            & cost_df["scenario"].eq(scenario_key)
            & cost_df["model"].eq("HGB")
        ]
        buffer_adj = float(scen_hgb["validation_residual_adjustment"].iloc[0]) if not scen_hgb.empty else 0.0

        live_forecast_df = st.session_state.get("live_forecast_df")
        dw_has_data = bool(dw_status.get("connected") and dw_status.get("has_data"))
        active_forecast = live_forecast_df if live_forecast_df is not None else None

        priority_df = (
            build_priority_dataframe(
                active_forecast,
                dim_sku,
                biz_ref,
                pct_threshold=pct_threshold,
                min_units_threshold=min_units_threshold,
                buffer_adj=buffer_adj,
                scenario_label=SCENARIO_OPTIONS[scenario_key],
                round_to_int=round_to_int,
            )
            if active_forecast is not None
            else None
        )

        st.markdown('<div class="sidebar-section">3. Xuất báo cáo</div>', unsafe_allow_html=True)
        if priority_df is not None:
            st.download_button(
                "Xuất báo cáo ưu tiên (CSV)",
                data=build_export_csv_bytes(priority_df, round_to_int),
                file_name=f"sku_forecast_priority_{scenario_key}.csv",
                mime="text/csv",
                width="stretch",
            )
        else:
            st.button(
                "Xuất báo cáo ưu tiên (CSV)",
                disabled=True,
                width="stretch",
                help="Hãy nạp Data Warehouse hoặc chạy mô hình HGB trước khi xuất báo cáo",
            )

        # Quiet verification signature card
        dw_state_text = (
            f"{dw_status['database']} · {dw_status['fact_rows']:,} dòng"
            if dw_has_data
            else (f"{dw_status['database']} · Đang trống (chưa nạp)" if dw_status.get("connected") else f"{dw_status['database']} · Chưa tạo / trống")
        )
        st.markdown(
            f"""
            <div class="sidebar-meta-card">
                <div class="sidebar-meta-item">
                    <div class="sidebar-meta-label">Data Warehouse (SQL Server)</div>
                    <div class="sidebar-meta-val">{html.escape(dw_state_text)}</div>
                </div>
                <div class="sidebar-meta-item">
                    <div class="sidebar-meta-label">Mô hình phục vụ duy nhất</div>
                    <div class="sidebar-meta-val">HGB · RECOVERED.joblib</div>
                </div>
                <div class="sidebar-meta-item">
                    <div class="sidebar-meta-label">Phiên bản & tái lập</div>
                    <div class="sidebar-meta-val">Seed 317 · {html.escape(release_id[:15])}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # TOP BAR (Quiet Z-Pattern header)
    # -----------------------------------------------------------------------
    forecast_week = (
        str(priority_df["WeekStart"].dropna().iloc[0])
        if priority_df is not None and not priority_df.empty
        else "Chưa chạy dự báo"
    )
    dw_tag = (
        f'<span class="meta-tag"><span class="dot dot-pos"></span>SQL DW · {dw_status["fact_rows"]:,} dòng</span>'
        if dw_has_data
        else '<span class="meta-tag"><span class="dot dot-warn"></span>SQL DW · Chưa nạp dữ liệu</span>'
    )
    st.markdown(
        f"""
        <div class="z-topbar">
            <div>
                <h1 class="z-page-title">Dự báo lượng bán SKU–tuần & Hỗ trợ kế hoạch nhập hàng</h1>
                <div class="z-page-sub">
                    Dùng chính mô hình HGB đã huấn luyện (Run A, seed 317) · Không huấn luyện lại trên giao diện
                </div>
            </div>
            <div class="z-meta-strip">
                {dw_tag}
                <span class="meta-tag"><span class="dot dot-accent"></span>Tuần dự báo: {html.escape(forecast_week)}</span>
                <span class="meta-tag">902 SKU · H=1</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # 3 CORE TABS: Dự đoán | KPI kinh doanh | Chất lượng dữ liệu
    # -----------------------------------------------------------------------
    tab_pred, tab_kpi, tab_dq = st.tabs(["Dự đoán & Ưu tiên", "KPI kinh doanh", "Chất lượng dữ liệu"])

    with tab_pred:
        render_prediction_tab(
            priority_df=priority_df,
            benchmarks=benchmarks,
            scenario_key=scenario_key,
            pct_threshold=pct_threshold,
            min_units_threshold=min_units_threshold,
            live_meta=live_meta,
            round_to_int=round_to_int,
            dw_has_data=dw_has_data,
            dw_fact_rows=int(dw_status.get("fact_rows", 0)),
        )

    with tab_kpi:
        render_kpi_tab(serve_dir, dw_status)

    with tab_dq:
        render_quality_tab(dw_status)


if __name__ == "__main__":
    main()
