"""
Read-only SQL Server repository queries for the 1-Fact + 5-Dimension Star Schema
(`fact_sales`, `dim_date`, `dim_sku`, `dim_location`, `dim_channel`, `dim_promotion`).
Supports multidimensional filtering by Date Range, Subcategory, Brand, and Channel (UC-02.1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd

from config import SQLServerConfig
from db.connection import get_connection, query_df, query_df_with_conn

BRAND_SQL_EXPR = (
    "CASE WHEN CHARINDEX(N' ', LTRIM(s.product_name)) > 1 "
    "THEN LEFT(LTRIM(s.product_name), CHARINDEX(N' ', LTRIM(s.product_name)) - 1) "
    "ELSE N'Other' END"
)


@dataclass
class WarehouseStatus:
    database: str
    server: str
    has_data: bool
    has_inventory: bool
    sales_rows: int
    n_skus: int
    n_locations: int
    n_channels: int
    n_promotions: int
    n_weeks: int
    date_min: str
    date_max: str


def _extract_brand_name(product_name: str, sku_id: str) -> str:
    txt = str(product_name or "").strip()
    if not txt or txt == str(sku_id).strip():
        return "Other"
    first = txt.split()[0]
    if first.upper().startswith("SKU"):
        return "Other"
    return first


def get_warehouse_status(cfg: SQLServerConfig) -> WarehouseStatus:
    """Inspect current persistent state of DW_RetailSales without modifying any data."""
    counts_df = query_df(
        cfg,
        """
        SELECT
            (SELECT COUNT(*) FROM dbo.fact_sales)    AS sales_rows,
            (SELECT COUNT(*) FROM dbo.dim_sku)       AS n_skus,
            (SELECT COUNT(*) FROM dbo.dim_location)  AS n_locations,
            (SELECT COUNT(*) FROM dbo.dim_channel)   AS n_channels,
            (SELECT COUNT(*) FROM dbo.dim_promotion) AS n_promotions,
            (SELECT COUNT(*) FROM dbo.dim_sku WHERE available_stock IS NOT NULL) AS inv_skus,
            (SELECT COUNT(DISTINCT week_start) FROM dbo.dim_date) AS n_weeks,
            (SELECT CONVERT(VARCHAR(10), MIN(full_date), 23) FROM dbo.dim_date) AS date_min,
            (SELECT CONVERT(VARCHAR(10), MAX(full_date), 23) FROM dbo.dim_date) AS date_max
        """,
    )
    r = counts_df.iloc[0]
    sales_rows = int(r["sales_rows"])
    return WarehouseStatus(
        database=cfg.database,
        server=cfg.server,
        has_data=sales_rows > 0,
        has_inventory=int(r["inv_skus"]) > 0,
        sales_rows=sales_rows,
        n_skus=int(r["n_skus"]),
        n_locations=int(r["n_locations"]),
        n_channels=int(r["n_channels"]),
        n_promotions=int(r["n_promotions"]),
        n_weeks=int(r["n_weeks"]),
        date_min=str(r["date_min"] or ""),
        date_max=str(r["date_max"] or ""),
    )


def get_weekly_sales_from_dw(cfg: SQLServerConfig) -> pd.DataFrame:
    df = query_df(
        cfg,
        """
        SELECT
            s.sku_id AS SKU_ID,
            CONVERT(VARCHAR(10), d.week_start, 23) AS WeekStart,
            SUM(f.gross_units) AS Actual_Quantity,
            SUM(f.revenue) AS Actual_Revenue
        FROM dbo.fact_sales f
        JOIN dbo.dim_date d ON f.date_key = d.date_key
        JOIN dbo.dim_sku s  ON f.sku_key  = s.sku_key
        GROUP BY s.sku_id, d.week_start
        ORDER BY s.sku_id, d.week_start
        """,
    )
    if not df.empty:
        df["WeekStart"] = pd.to_datetime(df["WeekStart"])
    return df


def get_filter_options(cfg: SQLServerConfig) -> Dict[str, List[str]]:
    with get_connection(cfg, autocommit=True) as conn:
        chn = query_df_with_conn(conn, "SELECT channel_name FROM dbo.dim_channel ORDER BY channel_id")["channel_name"].tolist()
        cats = query_df_with_conn(
            conn,
            """
            SELECT s.subcategory_name
            FROM dbo.dim_sku s
            LEFT JOIN dbo.fact_sales f ON s.sku_key = f.sku_key
            GROUP BY s.subcategory_name
            ORDER BY COALESCE(SUM(f.revenue), 0) DESC, s.subcategory_name ASC
            """,
        )["subcategory_name"].tolist()
        brands_df = query_df_with_conn(
            conn,
            f"""
            SELECT {BRAND_SQL_EXPR} AS brand_name
            FROM dbo.dim_sku s
            LEFT JOIN dbo.fact_sales f ON s.sku_key = f.sku_key
            GROUP BY {BRAND_SQL_EXPR}
            ORDER BY COALESCE(SUM(f.revenue), 0) DESC, {BRAND_SQL_EXPR} ASC
            """,
        )
    brands = brands_df["brand_name"].tolist() if not brands_df.empty else []
    return {"channels": chn, "subcategories": cats, "brands": brands}


def get_sku_master(cfg: SQLServerConfig) -> pd.DataFrame:
    df = query_df(
        cfg,
        """
        SELECT
            sku_id AS SKU_ID,
            COALESCE(NULLIF(product_name, N''), sku_id) AS product_name,
            COALESCE(NULLIF(subcategory_name, N''), N'Unknown') AS subcategory_name,
            unit_price AS avg_selling_price,
            unit_cost AS avg_unit_cost,
            CASE WHEN unit_price > 0
                 THEN ROUND((unit_price - unit_cost) * 100.0 / unit_price, 1)
                 ELSE 0 END AS gross_margin_pct
        FROM dbo.dim_sku
        ORDER BY sku_id ASC
        """,
    )
    if not df.empty:
        df["brand_name"] = [
            _extract_brand_name(pn, sid) for pn, sid in zip(df["product_name"], df["SKU_ID"])
        ]
    else:
        df["brand_name"] = pd.Series(dtype="object")
    return df


def get_inventory_by_sku(cfg: SQLServerConfig) -> pd.DataFrame:
    return query_df(
        cfg,
        """
        SELECT
            sku_id AS SKU_ID,
            available_stock AS Available_Stock,
            reorder_point AS Reorder_Point,
            safety_stock AS Safety_Stock,
            unit_cost AS Weighted_Unit_Cost
        FROM dbo.dim_sku
        WHERE available_stock IS NOT NULL
        """,
    )


def _date_str_to_key(date_str: Optional[str]) -> Optional[int]:
    """Convert 'YYYY-MM-DD' to integer YYYYMMDD matching `dim_date.date_key`."""
    if not date_str:
        return None
    cleaned = str(date_str).strip()[:10].replace("-", "")
    if len(cleaned) == 8 and cleaned.isdigit():
        return int(cleaned)
    return None


def _build_fact_joins_and_where(
    channels: Optional[List[str]] = None,
    subcategories: Optional[List[str]] = None,
    brands: Optional[List[str]] = None,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
    require_joins: tuple[str, ...] = (),
) -> tuple[str, str, List[Any]]:
    """
    Build minimal SQL JOINs + WHERE clause for `dbo.fact_sales f`:
      - Filters dates on integer `f.date_key` directly (avoids unnecessary `dim_date` join).
      - Only joins dimension tables that are actually needed by active filters or SELECT/GROUP BY.
    """
    needed = set(require_joins)
    clauses = ["1=1"]
    params: List[Any] = []

    if channels:
        needed.add("channel")
        clauses.append(f"c.channel_name IN ({','.join('?' for _ in channels)})")
        params.extend(channels)
    if subcategories:
        needed.add("sku")
        clauses.append(f"s.subcategory_name IN ({','.join('?' for _ in subcategories)})")
        params.extend(subcategories)
    if brands:
        needed.add("sku")
        clauses.append(f"{BRAND_SQL_EXPR} IN ({','.join('?' for _ in brands)})")
        params.extend(brands)

    if date_start:
        dk_start = _date_str_to_key(date_start)
        if dk_start is not None:
            clauses.append("f.date_key >= ?")
            params.append(dk_start)
        else:
            needed.add("date")
            clauses.append("d.full_date >= ?")
            params.append(date_start)
    if date_end:
        dk_end = _date_str_to_key(date_end)
        if dk_end is not None:
            clauses.append("f.date_key <= ?")
            params.append(dk_end)
        else:
            needed.add("date")
            clauses.append("d.full_date <= ?")
            params.append(date_end)

    join_sql_map = {
        "date": "JOIN dbo.dim_date d      ON f.date_key      = d.date_key",
        "sku": "JOIN dbo.dim_sku s       ON f.sku_key       = s.sku_key",
        "location": "JOIN dbo.dim_location l  ON f.location_key  = l.location_key",
        "channel": "JOIN dbo.dim_channel c   ON f.channel_key   = c.channel_key",
        "promotion": "JOIN dbo.dim_promotion p ON f.promotion_key = p.promotion_key",
    }
    join_order = ("date", "sku", "location", "channel", "promotion")
    joins_sql = "\n        ".join(join_sql_map[k] for k in join_order if k in needed)
    return joins_sql, " AND ".join(clauses), params


def _build_where_clause(
    channels: Optional[List[str]] = None,
    subcategories: Optional[List[str]] = None,
    brands: Optional[List[str]] = None,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
) -> tuple[str, List[Any]]:
    _, where_sql, params = _build_fact_joins_and_where(
        channels=channels,
        subcategories=subcategories,
        brands=brands,
        date_start=date_start,
        date_end=date_end,
    )
    return where_sql, params


def get_business_kpis(
    cfg: SQLServerConfig,
    channels: Optional[List[str]] = None,
    subcategories: Optional[List[str]] = None,
    brands: Optional[List[str]] = None,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
) -> Dict[str, float]:
    joins_sql, where_sql, params = _build_fact_joins_and_where(
        channels=channels,
        subcategories=subcategories,
        brands=brands,
        date_start=date_start,
        date_end=date_end,
        require_joins=("promotion",),
    )

    sql = f"""
        SELECT
            COALESCE(SUM(f.gross_units), 0) AS total_units,
            COALESCE(SUM(f.revenue), 0) AS total_revenue,
            COALESCE(SUM(f.gross_profit), 0) AS total_profit,
            COALESCE(SUM(CASE WHEN p.is_promoted = 1 THEN f.revenue ELSE 0 END), 0) AS promo_revenue,
            COALESCE(SUM(f.discount_amount), 0) AS total_discount,
            COALESCE(SUM(f.order_count), 0) AS total_orders,
            COALESCE(SUM(f.line_count), 0) AS total_lines
        FROM dbo.fact_sales f
        {joins_sql}
        WHERE {where_sql}
    """
    with get_connection(cfg, autocommit=True) as conn:
        row = query_df_with_conn(conn, sql, tuple(params)).iloc[0]

        inv_clauses = ["1=1"]
        inv_params: List[Any] = []
        if subcategories:
            inv_clauses.append(f"s.subcategory_name IN ({','.join('?' for _ in subcategories)})")
            inv_params.extend(subcategories)
        if brands:
            inv_clauses.append(f"{BRAND_SQL_EXPR} IN ({','.join('?' for _ in brands)})")
            inv_params.extend(brands)
        inv_row = query_df_with_conn(
            conn,
            f"""
            SELECT
                COALESCE(SUM(s.available_stock), 0) AS total_stock_units,
                COALESCE(SUM(COALESCE(s.available_stock, 0) * s.unit_cost), 0) AS total_inventory_value
            FROM dbo.dim_sku s
            WHERE {' AND '.join(inv_clauses)}
            """,
            tuple(inv_params),
        ).iloc[0]

    rev = float(row["total_revenue"])
    profit = float(row["total_profit"])
    promo_rev = float(row["promo_revenue"])

    return {
        "total_units": float(row["total_units"]),
        "total_revenue": rev,
        "total_profit": profit,
        "gross_margin_pct": (profit / rev * 100.0) if rev > 0 else 0.0,
        "promo_share_pct": (promo_rev / rev * 100.0) if rev > 0 else 0.0,
        "total_discount": float(row["total_discount"]),
        "total_orders": int(row["total_orders"]),
        "total_lines": int(row["total_lines"]),
        "total_stock_units": float(inv_row["total_stock_units"]),
        "total_inventory_value": float(inv_row["total_inventory_value"]),
    }


def _finalize_olap_slice(
    grouped: pd.DataFrame,
    label_title: str,
    top_n: Optional[int] = None,
    sort_by_label: bool = False,
) -> pd.DataFrame:
    cols = ["label", "units", "revenue", "gross_profit", "margin_pct", "orders"]
    if grouped.empty:
        out = pd.DataFrame(columns=cols)
        out.attrs["label_title"] = label_title
        return out

    agg = (
        grouped.groupby("label", as_index=False, sort=False)
        .agg(
            units=("units", "sum"),
            revenue=("revenue", "sum"),
            gross_profit=("gross_profit", "sum"),
            orders=("orders", "sum"),
        )
    )
    agg["units"] = pd.to_numeric(agg["units"], errors="coerce").fillna(0.0).round(1)
    agg["revenue"] = pd.to_numeric(agg["revenue"], errors="coerce").fillna(0.0).round(2)
    agg["gross_profit"] = pd.to_numeric(agg["gross_profit"], errors="coerce").fillna(0.0).round(2)
    rev_vals = agg["revenue"].to_numpy(dtype=float)
    gp_vals = agg["gross_profit"].to_numpy(dtype=float)
    agg["margin_pct"] = [
        round(g * 100.0 / r, 1) if r > 0.0 else 0.0 for g, r in zip(gp_vals, rev_vals)
    ]
    agg["orders"] = pd.to_numeric(agg["orders"], errors="coerce").fillna(0).astype(int)

    if sort_by_label:
        agg = agg.sort_values("label", ascending=True)
    else:
        agg = agg.sort_values(["revenue", "label"], ascending=[False, True])
        if top_n is not None:
            agg = agg.head(top_n)

    out = agg[cols].reset_index(drop=True)
    out.attrs["label_title"] = label_title
    return out


def get_all_business_slices(
    cfg: SQLServerConfig,
    channels: Optional[List[str]] = None,
    subcategories: Optional[List[str]] = None,
    brands: Optional[List[str]] = None,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Compute all 6 OLAP breakdowns (`subcategory`, `brand`, `channel`, `location`,
    `promotion`, `week`) in ONE single `GROUPING SETS` scan over `dbo.fact_sales`
    with integer surrogate keys + pruned JOINs, then map tiny dimension lookups in memory.
    Eliminates 5-table hash joins over 500K+ rows and makes dropdown switching instantaneous.
    """
    joins_sql, where_sql, params = _build_fact_joins_and_where(
        channels=channels,
        subcategories=subcategories,
        brands=brands,
        date_start=date_start,
        date_end=date_end,
    )

    sql = f"""
        SELECT
            f.sku_key,
            f.channel_key,
            f.location_key,
            f.promotion_key,
            f.date_key,
            SUM(f.gross_units) AS units,
            SUM(f.revenue) AS revenue,
            SUM(f.gross_profit) AS gross_profit,
            SUM(f.order_count) AS orders
        FROM dbo.fact_sales f
        {joins_sql}
        WHERE {where_sql}
        GROUP BY GROUPING SETS (
            (f.sku_key),
            (f.channel_key),
            (f.location_key),
            (f.promotion_key),
            (f.date_key)
        )
    """

    with get_connection(cfg, autocommit=True) as conn:
        raw = query_df_with_conn(conn, sql, tuple(params))
        if raw.empty:
            empty_specs = {
                "subcategory": ("Danh mục sản phẩm", 12, False),
                "brand": ("Thương hiệu", 12, False),
                "channel": ("Kênh bán hàng", None, False),
                "location": ("Cửa hàng / Kho", 12, False),
                "promotion": ("Chương trình khuyến mãi", None, False),
                "week": ("Tuần bán hàng", None, True),
            }
            return {
                k: _finalize_olap_slice(pd.DataFrame(), title, top_n=top_n, sort_by_label=by_lbl)
                for k, (title, top_n, by_lbl) in empty_specs.items()
            }

        dim_sku = query_df_with_conn(
            conn,
            f"SELECT sku_key, subcategory_name, {BRAND_SQL_EXPR} AS brand_name FROM dbo.dim_sku s",
        )
        dim_channel = query_df_with_conn(conn, "SELECT channel_key, channel_name FROM dbo.dim_channel")
        dim_location = query_df_with_conn(conn, "SELECT location_key, location_name FROM dbo.dim_location")
        dim_promotion = query_df_with_conn(conn, "SELECT promotion_key, promotion_name FROM dbo.dim_promotion")
        dim_date = query_df_with_conn(
            conn, "SELECT date_key, CONVERT(VARCHAR(10), week_start, 23) AS week_start FROM dbo.dim_date"
        )

    sub_map = dict(zip(dim_sku["sku_key"], dim_sku["subcategory_name"]))
    brand_map = dict(zip(dim_sku["sku_key"], dim_sku["brand_name"]))
    chn_map = dict(zip(dim_channel["channel_key"], dim_channel["channel_name"]))
    loc_map = dict(zip(dim_location["location_key"], dim_location["location_name"]))
    promo_map = dict(zip(dim_promotion["promotion_key"], dim_promotion["promotion_name"]))
    wk_map = dict(zip(dim_date["date_key"], dim_date["week_start"]))

    val_cols = ["units", "revenue", "gross_profit", "orders"]

    sku_rows = raw.loc[raw["sku_key"].notna(), ["sku_key"] + val_cols].copy()
    sku_keys = sku_rows["sku_key"].astype(int)
    sub_df = sku_rows[val_cols].assign(label=sku_keys.map(sub_map))
    brand_df = sku_rows[val_cols].assign(label=sku_keys.map(brand_map))

    chn_rows = raw.loc[raw["channel_key"].notna(), ["channel_key"] + val_cols].copy()
    chn_df = chn_rows[val_cols].assign(label=chn_rows["channel_key"].astype(int).map(chn_map))

    loc_rows = raw.loc[raw["location_key"].notna(), ["location_key"] + val_cols].copy()
    loc_df = loc_rows[val_cols].assign(label=loc_rows["location_key"].astype(int).map(loc_map))

    promo_rows = raw.loc[raw["promotion_key"].notna(), ["promotion_key"] + val_cols].copy()
    promo_df = promo_rows[val_cols].assign(label=promo_rows["promotion_key"].astype(int).map(promo_map))

    date_rows = raw.loc[raw["date_key"].notna(), ["date_key"] + val_cols].copy()
    wk_df = date_rows[val_cols].assign(label=date_rows["date_key"].astype(int).map(wk_map))

    return {
        "subcategory": _finalize_olap_slice(sub_df, "Danh mục sản phẩm", top_n=12, sort_by_label=False),
        "brand": _finalize_olap_slice(brand_df, "Thương hiệu", top_n=12, sort_by_label=False),
        "channel": _finalize_olap_slice(chn_df, "Kênh bán hàng", top_n=None, sort_by_label=False),
        "location": _finalize_olap_slice(loc_df, "Cửa hàng / Kho", top_n=12, sort_by_label=False),
        "promotion": _finalize_olap_slice(promo_df, "Chương trình khuyến mãi", top_n=None, sort_by_label=False),
        "week": _finalize_olap_slice(wk_df, "Tuần bán hàng", top_n=None, sort_by_label=True),
    }


def get_business_slice(
    cfg: SQLServerConfig,
    dimension: str,
    channels: Optional[List[str]] = None,
    subcategories: Optional[List[str]] = None,
    brands: Optional[List[str]] = None,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
) -> pd.DataFrame:
    dim_specs = {
        "subcategory": ("TOP 12", "s.subcategory_name", "Danh mục sản phẩm", "ORDER BY revenue DESC", "sku"),
        "brand": ("TOP 12", BRAND_SQL_EXPR, "Thương hiệu", "ORDER BY revenue DESC", "sku"),
        "channel": ("", "c.channel_name", "Kênh bán hàng", "ORDER BY revenue DESC", "channel"),
        "location": ("TOP 12", "l.location_name", "Cửa hàng / Kho", "ORDER BY revenue DESC", "location"),
        "promotion": ("", "p.promotion_name", "Chương trình khuyến mãi", "ORDER BY revenue DESC", "promotion"),
        "week": ("", "CONVERT(VARCHAR(10), d.week_start, 23)", "Tuần bán hàng", "ORDER BY label ASC", "date"),
    }
    top_sql, col_expr, label_title, order_sql, req_join = dim_specs.get(dimension, dim_specs["subcategory"])
    joins_sql, where_sql, params = _build_fact_joins_and_where(
        channels=channels,
        subcategories=subcategories,
        brands=brands,
        date_start=date_start,
        date_end=date_end,
        require_joins=(req_join,),
    )

    sql = f"""
        SELECT {top_sql}
            {col_expr} AS label,
            ROUND(SUM(f.gross_units), 1) AS units,
            ROUND(SUM(f.revenue), 2) AS revenue,
            ROUND(SUM(f.gross_profit), 2) AS gross_profit,
            CASE WHEN SUM(f.revenue) > 0
                 THEN ROUND(SUM(f.gross_profit) * 100.0 / SUM(f.revenue), 1)
                 ELSE 0 END AS margin_pct,
            SUM(f.order_count) AS orders
        FROM dbo.fact_sales f
        {joins_sql}
        WHERE {where_sql}
        GROUP BY {col_expr}
        {order_sql}
    """
    df = query_df(cfg, sql, tuple(params))
    df.attrs["label_title"] = label_title
    return df


def get_location_stock_posture(cfg: SQLServerConfig) -> pd.DataFrame:
    return query_df(
        cfg,
        """
        SELECT TOP 12
            l.location_name AS [Cửa hàng / Kho],
            ROUND(l.total_stock_units, 0) AS [Tổng tồn kho],
            ROUND(l.inventory_value, 0) AS [Giá trị tồn kho],
            COALESCE(ROUND(sales.units, 0), 0) AS [Sản lượng đã bán],
            COALESCE(ROUND(sales.rev, 0), 0) AS [Tổng doanh thu]
        FROM dbo.dim_location l
        LEFT JOIN (
            SELECT location_key, SUM(gross_units) AS units, SUM(revenue) AS rev
            FROM dbo.fact_sales
            GROUP BY location_key
        ) sales ON l.location_key = sales.location_key
        ORDER BY l.inventory_value DESC, COALESCE(sales.rev, 0) DESC
        """,
    )
