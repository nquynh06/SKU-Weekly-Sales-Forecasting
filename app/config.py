"""
Central application configuration for DemandOps (paths, SQL Server, active model, theme).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
SQL_DDL_PATH = APP_DIR / "sql" / "create_dw_sqlserver.sql"

# ---------------------------------------------------------------------------
# SINGLE ACTIVE PRODUCTION MODEL (Edit these 2 lines to swap model later)
# ---------------------------------------------------------------------------
ACTIVE_MODEL_FILENAME = "hist_gradient_boosting_d0.joblib"
ACTIVE_MODEL_DISPLAY_NAME = "Bộ dự báo HGB"

# ---------------------------------------------------------------------------
# MICROSOFT SQL SERVER CONNECTION (Reads from env vars with local defaults)
# ---------------------------------------------------------------------------
DEFAULT_SQL_SERVER = os.getenv("SQLSERVER_HOST", "localhost")
DEFAULT_SQL_DATABASE = os.getenv("SQLSERVER_DB", "DW_RetailSales")
DEFAULT_SQL_TRUSTED = os.getenv("SQLSERVER_TRUSTED", "true").strip().lower() not in ("0", "false", "no")
DEFAULT_SQL_USER = os.getenv("SQLSERVER_USER", "")
DEFAULT_SQL_PASSWORD = os.getenv("SQLSERVER_PASSWORD", "")


@dataclass(frozen=True)
class SQLServerConfig:
    server: str = DEFAULT_SQL_SERVER
    database: str = DEFAULT_SQL_DATABASE
    trusted_connection: bool = DEFAULT_SQL_TRUSTED
    username: str = DEFAULT_SQL_USER
    password: str = DEFAULT_SQL_PASSWORD
    driver: str = ""


# ---------------------------------------------------------------------------
# DESIGN TOKENS (Graphite Light · 4px Grid · Single Accent)
# ---------------------------------------------------------------------------
ACCENT = "#1D4ED8"
TEXT_PRIMARY = "#171717"
TEXT_SECONDARY = "#525252"
TEXT_MUTED = "#737373"
SEMANTIC_POS = "#15803D"
SEMANTIC_WARN = "#B45309"
SEMANTIC_NEG = "#B91C1C"
