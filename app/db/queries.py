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


def _build_where_clause(
    channels: Optional[List[str]] = None,
    subcategories: Optional[List[str]] = None,
    brands: Optional[List[str]] = None,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
) -> tuple[str, List[Any]]:
    clauses = ["1=1"]
    params: List[Any] = []
    if channels:
        clauses.append(f"c.channel_name IN ({','.join('?' for _ in channels)})")
        params.extend(channels)
    if subcategories:
        clauses.append(f"s.subcategory_name IN ({','.join('?' for _ in subcategories)})")
        params.extend(subcategories)
    if brands:
        clauses.append(f"{BRAND_SQL_EXPR} IN ({','.join('?' for _ in brands)})")
        params.extend(brands)
    if date_start:
        clauses.append("d.full_date >= ?")
        params.append(date_start)
    if date_end:
        clauses.append("d.full_date <= ?")
        params.append(date_end)
    return " AND ".join(clauses), params


def get_business_kpis(
    cfg: SQLServerConfig,
    channels: Optional[List[str]] = None,
    subcategories: Optional[List[str]] = None,
    brands: Optional[List[str]] = None,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
) -> Dict[str, float]:
    where_sql, params = _build_where_clause(channels, subcategories, brands, date_start, date_end)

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
        JOIN dbo.dim_date d      ON f.date_key      = d.date_key
        JOIN dbo.dim_channel c   ON f.channel_key   = c.channel_key
        JOIN dbo.dim_sku s       ON f.sku_key       = s.sku_key
        JOIN dbo.dim_promotion p ON f.promotion_key = p.promotion_key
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


def get_business_slice(
    cfg: SQLServerConfig,
    dimension: str,
    channels: Optional[List[str]] = None,
    subcategories: Optional[List[str]] = None,
    brands: Optional[List[str]] = None,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
) -> pd.DataFrame:
    where_sql, params = _build_where_clause(channels, subcategories, brands, date_start, date_end)

    dim_specs = {
        "subcategory": ("TOP 12", "s.subcategory_name", "Danh mục sản phẩm", "ORDER BY revenue DESC"),
        "brand": ("TOP 12", BRAND_SQL_EXPR, "Thương hiệu", "ORDER BY revenue DESC"),
        "channel": ("", "c.channel_name", "Kênh bán hàng", "ORDER BY revenue DESC"),
        "location": ("TOP 12", "l.location_name", "Cửa hàng / Kho", "ORDER BY revenue DESC"),
        "promotion": ("", "p.promotion_name", "Chương trình khuyến mãi", "ORDER BY revenue DESC"),
        "week": ("", "CONVERT(VARCHAR(10), d.week_start, 23)", "Tuần bán hàng", "ORDER BY label ASC"),
    }
    top_sql, col_expr, label_title, order_sql = dim_specs.get(dimension, dim_specs["subcategory"])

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
        JOIN dbo.dim_date d      ON f.date_key      = d.date_key
        JOIN dbo.dim_sku s       ON f.sku_key       = s.sku_key
        JOIN dbo.dim_location l  ON f.location_key  = l.location_key
        JOIN dbo.dim_channel c   ON f.channel_key   = c.channel_key
        JOIN dbo.dim_promotion p ON f.promotion_key = p.promotion_key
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
