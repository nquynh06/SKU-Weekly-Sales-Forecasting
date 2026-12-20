"""
Centralized Streamlit caching and compatibility helpers for DemandOps (`app/app.py`).
Keeps `db/*` and `services/forecasting.py` free of hard Streamlit coupling while
eliminating redundant SQL queries, DDL calls, model re-inference, and eager Excel builds.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import streamlit as st

from config import MODELS_DIR, SQLServerConfig
from db.connection import ensure_database_and_schema, test_connection
from db.queries import (
    WarehouseStatus,
    get_all_business_slices,
    get_business_kpis,
    get_business_slice,
    get_filter_options,
    get_inventory_by_sku,
    get_location_stock_posture,
    get_sku_master,
    get_warehouse_status,
    get_weekly_sales_from_dw,
)
from services.forecasting import (
    LoadedProductionModel,
    build_feature_panel_from_weekly,
    clear_recovered_parity_cache,
    compute_forecast_horizon,
    compute_model_performance,
    get_official_benchmark_key,
    load_active_model,
    load_official_report_benchmark,
    run_enterprise_forecast,
)


def _identity_decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
    return fn


# Use `@st.fragment` when supported (Streamlit >= 1.37); fall back safely on older versions.
fragment_compat = getattr(st, "fragment", _identity_decorator)


@lru_cache(maxsize=1)
def supports_deferred_download() -> bool:
    """Return True if the installed Streamlit `download_button` supports callable `data=`."""
    try:
        import streamlit.elements.widgets.button as _btn_mod

        return "Callable" in str(getattr(_btn_mod, "DownloadButtonDataType", ""))
    except Exception:
        return False


def _norm_tuple(items: Optional[Sequence[str]]) -> Optional[Tuple[str, ...]]:
    if not items:
        return None
    return tuple(items)


def warehouse_data_version(dw_status: WarehouseStatus) -> Tuple[Any, ...]:
    """Compact hashable version key reflecting current SQL Server DW contents."""
    return (
        dw_status.sales_rows,
        dw_status.n_skus,
        dw_status.n_locations,
        dw_status.n_channels,
        dw_status.n_promotions,
        dw_status.n_weeks,
        dw_status.has_inventory,
        dw_status.date_min,
        dw_status.date_max,
    )


@st.cache_resource(show_spinner="Đang nạp mô hình dự báo...")
def get_production_model(override_filename: Optional[str] = None) -> LoadedProductionModel:
    return load_active_model(MODELS_DIR, override_filename=override_filename)


@st.cache_resource(show_spinner="Đang kết nối kho dữ liệu SQL Server...")
def bootstrap_warehouse_once(sql_cfg: SQLServerConfig) -> str:
    """
    Verify SQL Server connectivity and ensure database/schema exist ONCE per server process.
    Raises ConnectionError on failure so connection errors are never cached.
    """
    conn_ok, conn_msg = test_connection(sql_cfg)
    if not conn_ok:
        raise ConnectionError(conn_msg)
    ensure_database_and_schema(sql_cfg)
    return conn_msg


@st.cache_data(ttl=60, show_spinner=False)
def cached_warehouse_status(sql_cfg: SQLServerConfig) -> WarehouseStatus:
    return get_warehouse_status(sql_cfg)


@st.cache_data(show_spinner=False)
def cached_filter_options(
    sql_cfg: SQLServerConfig, data_version: Tuple[Any, ...]
) -> Dict[str, List[str]]:
    _ = data_version
    return get_filter_options(sql_cfg)


@st.cache_data(show_spinner="Đang tải dữ liệu bán hàng và đặc trưng từ kho...")
def cached_dw_forecast_inputs(
    sql_cfg: SQLServerConfig,
    data_version: Tuple[Any, ...],
    max_date_str: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read persistent weekly sales, SKU master, and inventory from SQL Server (version-keyed, no TTL expiry)."""
    _ = data_version
    weekly_df = get_weekly_sales_from_dw(sql_cfg)
    panel_df = build_feature_panel_from_weekly(weekly_df, max_date_str=max_date_str)
    sku_master = get_sku_master(sql_cfg)
    inv_sku = get_inventory_by_sku(sql_cfg)
    return panel_df, sku_master, inv_sku


@st.cache_data(show_spinner=False)
def _cached_business_kpis_impl(
    sql_cfg: SQLServerConfig,
    data_version: Tuple[Any, ...],
    channels: Optional[Tuple[str, ...]],
    subcategories: Optional[Tuple[str, ...]],
    brands: Optional[Tuple[str, ...]],
    date_start: Optional[str],
    date_end: Optional[str],
) -> Dict[str, float]:
    _ = data_version
    return get_business_kpis(
        cfg=sql_cfg,
        channels=list(channels) if channels is not None else None,
        subcategories=list(subcategories) if subcategories is not None else None,
        brands=list(brands) if brands is not None else None,
        date_start=date_start,
        date_end=date_end,
    )


def cached_business_kpis(
    sql_cfg: SQLServerConfig,
    data_version: Tuple[Any, ...],
    channels: Optional[Sequence[str]] = None,
    subcategories: Optional[Sequence[str]] = None,
    brands: Optional[Sequence[str]] = None,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
) -> Dict[str, float]:
    return _cached_business_kpis_impl(
        sql_cfg=sql_cfg,
        data_version=data_version,
        channels=_norm_tuple(channels),
        subcategories=_norm_tuple(subcategories),
        brands=_norm_tuple(brands),
        date_start=date_start,
        date_end=date_end,
    )


@st.cache_data(show_spinner=False)
def _cached_all_business_slices_impl(
    sql_cfg: SQLServerConfig,
    data_version: Tuple[Any, ...],
    channels: Optional[Tuple[str, ...]],
    subcategories: Optional[Tuple[str, ...]],
    brands: Optional[Tuple[str, ...]],
    date_start: Optional[str],
    date_end: Optional[str],
) -> Dict[str, pd.DataFrame]:
    _ = data_version
    return get_all_business_slices(
        cfg=sql_cfg,
        channels=list(channels) if channels is not None else None,
        subcategories=list(subcategories) if subcategories is not None else None,
        brands=list(brands) if brands is not None else None,
        date_start=date_start,
        date_end=date_end,
    )


def cached_business_slice(
    sql_cfg: SQLServerConfig,
    data_version: Tuple[Any, ...],
    dimension: str,
    channels: Optional[Sequence[str]] = None,
    subcategories: Optional[Sequence[str]] = None,
    brands: Optional[Sequence[str]] = None,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
) -> pd.DataFrame:
    slices = _cached_all_business_slices_impl(
        sql_cfg=sql_cfg,
        data_version=data_version,
        channels=_norm_tuple(channels),
        subcategories=_norm_tuple(subcategories),
        brands=_norm_tuple(brands),
        date_start=date_start,
        date_end=date_end,
    )
    df = slices.get(dimension)
    if df is None:
        return get_business_slice(
            cfg=sql_cfg,
            dimension=dimension,
            channels=list(channels) if channels is not None else None,
            subcategories=list(subcategories) if subcategories is not None else None,
            brands=list(brands) if brands is not None else None,
            date_start=date_start,
            date_end=date_end,
        )
    out = df.copy()
    out.attrs = dict(df.attrs)
    return out


@st.cache_data(show_spinner=False)
def cached_location_stock_posture(
    sql_cfg: SQLServerConfig, data_version: Tuple[Any, ...]
) -> pd.DataFrame:
    _ = data_version
    return get_location_stock_posture(sql_cfg)


@st.cache_data(show_spinner="Đang chạy mô hình dự báo...")
def cached_forecast_horizon(
    data_version: Tuple[Any, ...],
    model_key: Tuple[Any, ...],
    horizon_weeks: int,
    max_date_str: Optional[str],
    _panel: pd.DataFrame,
    _prod_model: LoadedProductionModel,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    _ = (data_version, model_key)
    return compute_forecast_horizon(
        panel=_panel,
        prod_model=_prod_model,
        horizon_weeks=horizon_weeks,
        max_date_str=max_date_str,
    )


@st.cache_data(show_spinner=False)
def cached_enterprise_forecast(
    data_version: Tuple[Any, ...],
    model_key: Tuple[Any, ...],
    horizon_weeks: int,
    target_cover_weeks: float,
    anomaly_threshold_pct: float,
    max_date_str: Optional[str],
    has_inventory: bool,
    _panel: pd.DataFrame,
    _prod_model: LoadedProductionModel,
    _sku_master_df: pd.DataFrame,
    _inv_sku_df: Optional[pd.DataFrame],
    _horizon_weekly: pd.DataFrame,
    _parity_meta: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    _ = (data_version, model_key)
    return run_enterprise_forecast(
        panel=_panel,
        prod_model=_prod_model,
        sku_master_df=_sku_master_df,
        inventory_sku_df=_inv_sku_df if has_inventory else None,
        target_cover_weeks=target_cover_weeks,
        horizon_weeks=horizon_weeks,
        anomaly_threshold_pct=anomaly_threshold_pct,
        max_date_str=max_date_str,
        precomputed_horizon_weekly=_horizon_weekly,
        precomputed_parity_meta=_parity_meta,
    )


@st.cache_data(show_spinner=False)
def cached_model_performance(
    data_version: Tuple[Any, ...],
    model_key: Tuple[Any, ...],
    eval_weeks: int,
    _panel: pd.DataFrame,
    _prod_model: LoadedProductionModel,
    _sku_master_df: pd.DataFrame,
) -> Dict[str, Any]:
    _ = (data_version, model_key)
    return compute_model_performance(
        panel=_panel,
        prod_model=_prod_model,
        sku_master_df=_sku_master_df,
        eval_weeks=eval_weeks,
    )


@st.cache_data(show_spinner=False)
def _cached_official_benchmark_impl(
    benchmark_key: Tuple[Any, ...],
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    _ = benchmark_key
    return load_official_report_benchmark()


def cached_official_report_benchmark() -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    return _cached_official_benchmark_impl(get_official_benchmark_key())


@st.cache_data(max_entries=32, show_spinner=False)
def _cached_export_bytes(cache_key: Tuple[Any, ...], _builder: Callable[[], bytes]) -> bytes:
    _ = cache_key
    return _builder()


def render_cached_download_button(
    *,
    label: str,
    cache_key: Tuple[Any, ...],
    build_fn: Callable[[], bytes],
    file_name: str,
    mime: str,
    button_type: str = "secondary",
    use_container_width: bool = True,
) -> None:
    """
    Render `st.download_button` using deferred generation when supported (Streamlit >= 1.50),
    or cached bytes on older Streamlit versions (1.38..1.49), preventing eager Excel builds on every rerun.
    """
    if supports_deferred_download():
        data_arg: Any = lambda: _cached_export_bytes(cache_key, build_fn)
    else:
        data_arg = _cached_export_bytes(cache_key, build_fn)

    st.download_button(
        label=label,
        data=data_arg,
        file_name=file_name,
        mime=mime,
        type=button_type,
        use_container_width=use_container_width,
    )


def clear_model_caches(clear_recovered_disk: bool = False) -> None:
    """Invalidate model, forecast, performance, and export caches (e.g. after uploading a new .joblib)."""
    clear_recovered_parity_cache(clear_disk=clear_recovered_disk)
    get_production_model.clear()
    cached_forecast_horizon.clear()
    cached_enterprise_forecast.clear()
    cached_model_performance.clear()
    _cached_official_benchmark_impl.clear()
    _cached_export_bytes.clear()


def clear_all_data_caches(clear_recovered_disk: bool = False) -> None:
    """Invalidate all DW query, feature panel, model, forecast, and export caches."""
    clear_model_caches(clear_recovered_disk=clear_recovered_disk)
    cached_warehouse_status.clear()
    cached_filter_options.clear()
    cached_dw_forecast_inputs.clear()
    _cached_business_kpis_impl.clear()
    _cached_all_business_slices_impl.clear()
    cached_location_stock_posture.clear()
