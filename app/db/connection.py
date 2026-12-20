"""
Microsoft SQL Server connection management, ODBC driver detection,
schema initialization, and low-level query / bulk-insert utilities.
"""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyodbc

from config import SQL_DDL_PATH, SQLServerConfig


@lru_cache(maxsize=1)
def get_schema_ddl() -> str:
    if SQL_DDL_PATH.exists():
        return SQL_DDL_PATH.read_text(encoding="utf-8")
    return ""


@lru_cache(maxsize=1)
def detect_sqlserver_driver() -> str:
    installed = pyodbc.drivers()
    preferred = [
        "ODBC Driver 18 for SQL Server",
        "ODBC Driver 17 for SQL Server",
        "ODBC Driver 13 for SQL Server",
        "SQL Server Native Client 11.0",
        "SQL Server",
    ]
    for drv in preferred:
        if drv in installed:
            return drv
    for drv in installed:
        if "SQL Server" in drv:
            return drv
    raise RuntimeError(
        "Không tìm thấy ODBC Driver cho Microsoft SQL Server trên máy. "
        "Vui lòng cài ODBC Driver 17 hoặc 18 for SQL Server."
    )


def _build_conn_str(cfg: SQLServerConfig, database_override: Optional[str] = None) -> Tuple[str, str]:
    drv = cfg.driver or detect_sqlserver_driver()
    db_name = database_override or cfg.database
    parts = [
        f"DRIVER={{{drv}}}",
        f"SERVER={cfg.server}",
        f"DATABASE={db_name}",
    ]
    if cfg.trusted_connection:
        parts.append("Trusted_Connection=yes")
    else:
        parts.append(f"UID={cfg.username}")
        parts.append(f"PWD={cfg.password}")
    if "18" in drv or "17" in drv:
        parts.append("Encrypt=yes")
        parts.append("TrustServerCertificate=yes")
    return ";".join(parts) + ";", drv


def get_connection(
    cfg: SQLServerConfig, database_override: Optional[str] = None, autocommit: bool = False
) -> pyodbc.Connection:
    conn_str, _ = _build_conn_str(cfg, database_override=database_override)
    return pyodbc.connect(conn_str, autocommit=autocommit, timeout=15)


def test_connection(cfg: SQLServerConfig) -> Tuple[bool, str]:
    try:
        conn_str, drv = _build_conn_str(cfg, database_override="master")
        with pyodbc.connect(conn_str, autocommit=True, timeout=8) as conn:
            row = conn.execute("SELECT @@SERVERNAME, SUSER_SNAME()").fetchone()
            return True, f"Kết nối thành công tới {row[0]} ({row[1]}) · {drv}"
    except Exception as exc:
        return False, f"Không thể kết nối SQL Server ({cfg.server}): {exc}"


def _sanitize_db_identifier(name: str) -> str:
    clean = "".join(ch for ch in name.strip() if ch.isalnum() or ch == "_")
    if not clean:
        raise ValueError("Tên cơ sở dữ liệu SQL Server không hợp lệ.")
    return clean


def ensure_database_and_schema(cfg: SQLServerConfig) -> str:
    """
    Idempotently ensure target database and 1-Fact + 5-Dimension Star Schema exist.
    Does NOT delete or modify existing loaded data.
    """
    db_safe = _sanitize_db_identifier(cfg.database)
    _, drv = _build_conn_str(cfg, database_override="master")

    with get_connection(cfg, database_override="master", autocommit=True) as master_conn:
        master_conn.execute(
            f"IF DB_ID(N'{db_safe}') IS NULL BEGIN CREATE DATABASE [{db_safe}]; END"
        )

    with get_connection(cfg, database_override=db_safe, autocommit=True) as conn:
        cur = conn.cursor()
        # Cleanly migrate if prior schema used fact_weekly_sales/dim_week or legacy abc_tier
        has_weekly = cur.execute("SELECT OBJECT_ID(N'dbo.fact_weekly_sales', N'U')").fetchone()[0] is not None
        has_legacy_abc = (
            cur.execute(
                "SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS "
                "WHERE TABLE_SCHEMA = 'dbo' AND TABLE_NAME = 'dim_sku' AND COLUMN_NAME = 'abc_tier'"
            ).fetchone()[0]
            > 0
        )
        if has_weekly or has_legacy_abc:
            for obj_sql in [
                "IF OBJECT_ID(N'dbo.vw_sales_olap', N'V') IS NOT NULL DROP VIEW dbo.vw_sales_olap;",
                "IF OBJECT_ID(N'dbo.fact_weekly_sales', N'U') IS NOT NULL DROP TABLE dbo.fact_weekly_sales;",
                "IF OBJECT_ID(N'dbo.fact_sales', N'U') IS NOT NULL DROP TABLE dbo.fact_sales;",
                "IF OBJECT_ID(N'dbo.dim_week', N'U') IS NOT NULL DROP TABLE dbo.dim_week;",
                "IF OBJECT_ID(N'dbo.dim_date', N'U') IS NOT NULL DROP TABLE dbo.dim_date;",
                "IF OBJECT_ID(N'dbo.dim_sku', N'U') IS NOT NULL DROP TABLE dbo.dim_sku;",
                "IF OBJECT_ID(N'dbo.dim_location', N'U') IS NOT NULL DROP TABLE dbo.dim_location;",
                "IF OBJECT_ID(N'dbo.dim_channel', N'U') IS NOT NULL DROP TABLE dbo.dim_channel;",
                "IF OBJECT_ID(N'dbo.dim_promotion', N'U') IS NOT NULL DROP TABLE dbo.dim_promotion;",
            ]:
                cur.execute(obj_sql)

        ddl_text = get_schema_ddl()
        batches: List[str] = []
        cur_lines: List[str] = []
        for line in ddl_text.splitlines():
            if line.strip().upper() == "GO":
                batch = "\n".join(cur_lines).strip()
                if batch:
                    batches.append(batch)
                cur_lines = []
            else:
                cur_lines.append(line)
        tail = "\n".join(cur_lines).strip()
        if tail:
            batches.append(tail)

        for batch in batches:
            upper = batch.upper()
            if "CREATE DATABASE" in upper or upper.startswith("USE ["):
                continue
            cur.execute(batch)

    return drv


def query_df_with_conn(conn: pyodbc.Connection, sql: str, params: Tuple[Any, ...] = ()) -> pd.DataFrame:
    """Execute a read T-SQL query on an existing connection and return a DataFrame."""
    cur = conn.cursor()
    cur.execute(sql, params)
    if cur.description is None:
        return pd.DataFrame()
    cols = [desc[0] for desc in cur.description]
    rows = cur.fetchall()
    if not rows:
        return pd.DataFrame(columns=cols)
    clean_rows = [
        tuple(float(v) if isinstance(v, Decimal) else v for v in row)
        for row in rows
    ]
    return pd.DataFrame.from_records(clean_rows, columns=cols)


def query_df(cfg: SQLServerConfig, sql: str, params: Tuple[Any, ...] = ()) -> pd.DataFrame:
    """Execute a read T-SQL query and return a DataFrame with Decimal cast to float."""
    with get_connection(cfg, autocommit=True) as conn:
        return query_df_with_conn(conn, sql, params)


def _py_val(v: Any) -> Any:
    if v is None or pd.isna(v):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def bulk_insert(
    conn: pyodbc.Connection, table: str, cols: List[str], df: pd.DataFrame, chunk_size: int = 20000
) -> None:
    if df.empty:
        return
    col_sql = ", ".join(f"[{c}]" for c in cols)
    placeholders = ", ".join("?" for _ in cols)
    sql = f"INSERT INTO dbo.{table} ({col_sql}) VALUES ({placeholders})"
    cur = conn.cursor()
    cur.fast_executemany = True
    n = len(df)
    for start in range(0, n, chunk_size):
        chunk = df.iloc[start : start + chunk_size]
        records = [tuple(_py_val(v) for v in row) for row in chunk[cols].itertuples(index=False, name=None)]
        cur.executemany(sql, records)
