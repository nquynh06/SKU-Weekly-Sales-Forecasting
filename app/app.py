"""
DemandOps — Enterprise Demand Forecasting & Retail BI Workbench
---------------------------------------------------------------
Backed by persistent Microsoft SQL Server Data Warehouse (`DW_RetailSales`:
1 Central Fact `fact_sales` + 5 Dimensions: `dim_date`, `dim_sku`,
`dim_location`, `dim_channel`, `dim_promotion`).

Use Cases:
  - UC-02: Enterprise KPI Dashboard, Time-Series & Multidimensional Filtering (UC-02.1, UC-02.2)
  - UC-03: Embedded Pre-Trained HGB Forecasting (1-week / 4-week horizon, no retraining)
  - UC-04: Abnormal Demand Surge/Drop Alerting (vs Rolling 4-Week Average)
  - UC-05: Excel (.xlsx) & CSV Reporting matching active filters
  - UC-06: 7-Table Bronze CSV/.zip Ingestion with automatic DQ Gate (UC-06.1)
  - UC-07: HGB Model Performance Monitoring (MAE, RMSE, WAPE%, R²) & .joblib update (UC-07.1)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from config import SQLServerConfig
from db.etl import (
    BronzeSourceBundle,
    inspect_uploaded_items,
    load_bronze_bundle_into_warehouse,
    parse_uploaded_items,
)
from services.cache import (
    bootstrap_warehouse_once,
    cached_business_kpis,
    cached_dw_forecast_inputs,
    cached_enterprise_forecast,
    cached_filter_options,
    cached_forecast_horizon,
    cached_model_performance,
    cached_warehouse_status,
    clear_all_data_caches,
    clear_model_caches,
    get_production_model,
    warehouse_data_version,
)
from services.forecasting import get_model_cache_key
from ui.components import (
    render_brand,
    render_bronze_checklist,
    render_dq_gate_summary,
    render_empty_warehouse_state,
    render_sidebar_meta,
    render_topbar,
)
from ui.styles import inject_styles
from ui.tab_analytics import render_analytics_tab
from ui.tab_monitoring import render_monitoring_tab
from ui.tab_overview import render_overview_tab
from workflow_dashboard import render_workflow_pipeline_view

st.set_page_config(
    page_title="DemandOps | Kế hoạch bán hàng & Tồn kho",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_styles()

FLOW2_LABEL = "Luồng 2 · Mô hình đã huấn luyện sẵn"
FLOW1_LABEL = "Luồng 1 · Pipeline huấn luyện & Kiểm chứng"


def render_flow2_workbench() -> None:
    model_override = st.session_state.get("active_model_override")
    try:
        prod_model = get_production_model(override_filename=model_override)
    except Exception as exc:
        st.error(f"Không thể nạp mô hình HGB chính: {exc}")
        st.stop()

    sql_cfg = SQLServerConfig()
    try:
        bootstrap_warehouse_once(sql_cfg)
    except Exception as exc:
        st.error(str(exc))
        st.info(
            "Kiểm tra dịch vụ SQL Server đang chạy hoặc cấu hình biến môi trường "
            "SQLSERVER_HOST / SQLSERVER_DB (mặc định: localhost / DW_RetailSales)."
        )
        st.stop()

    try:
        dw_status = cached_warehouse_status(sql_cfg)
    except Exception:
        # Self-heal once if SQL Server was restarted or schema changed externally
        bootstrap_warehouse_once.clear()
        cached_warehouse_status.clear()
        try:
            bootstrap_warehouse_once(sql_cfg)
            dw_status = cached_warehouse_status(sql_cfg)
        except Exception as exc:
            st.error(f"Không thể truy vấn kho dữ liệu SQL Server: {exc}")
            st.stop()

    data_version = warehouse_data_version(dw_status)

    # -----------------------------------------------------------------------
    # SIDEBAR: FORECAST HORIZON + MULTIDIMENSIONAL FILTERS + UC-06 INGESTION
    # -----------------------------------------------------------------------
    with st.sidebar:
        if dw_status.has_data:
            st.markdown('<div class="sidebar-section">Kỳ dự báo bán hàng</div>', unsafe_allow_html=True)
            horizon_label = st.radio(
                "Khoảng thời gian dự báo",
                options=["1 tuần tới (7 ngày)", "4 tuần tới (28 ngày)"],
                index=0,
            )
            horizon_weeks = 1 if horizon_label.startswith("1") else 4

            target_cover_weeks = st.slider(
                "Số tuần dự trữ hàng mục tiêu",
                min_value=1.0,
                max_value=4.0,
                value=2.0,
                step=0.5,
                help="Điều chỉnh mức dự trữ để xem ngay sự đánh đổi giữa chi phí nhập hàng và doanh thu bảo vệ",
            )
            anomaly_threshold_pct = st.slider(
                "Ngưỡng cảnh báo biến động (%)",
                min_value=15,
                max_value=50,
                value=25,
                step=5,
                help="Mức tăng hoặc giảm so với trung bình 4 tuần gần nhất để gắn cờ bất thường",
            )
            if st.button("Chạy mô hình dự báo", type="primary", use_container_width=True):
                clear_all_data_caches(clear_recovered_disk=True)
                st.session_state["last_run_notice"] = "Đã chạy lại mô hình HGB đã huấn luyện sẵn trên dữ liệu kho hiện tại."
                st.rerun()

            filter_opts = cached_filter_options(sql_cfg, data_version)
            st.markdown('<div class="sidebar-section">Bộ lọc dữ liệu</div>', unsafe_allow_html=True)

            min_d = pd.to_datetime(dw_status.date_min).date() if dw_status.date_min else None
            max_d = pd.to_datetime(dw_status.date_max).date() if dw_status.date_max else None
            date_start_str: Optional[str] = dw_status.date_min or None
            date_end_str: Optional[str] = dw_status.date_max or None
            if min_d and max_d:
                sel_dates = st.date_input(
                    "Khoảng thời gian",
                    value=(min_d, max_d),
                    min_value=min_d,
                    max_value=max_d,
                )
                if isinstance(sel_dates, (tuple, list)) and len(sel_dates) == 2:
                    date_start_str = sel_dates[0].strftime("%Y-%m-%d")
                    date_end_str = sel_dates[1].strftime("%Y-%m-%d")

            sel_subcategories = st.multiselect(
                "Ngành hàng / Danh mục",
                options=filter_opts["subcategories"],
                default=[],
                placeholder="Tất cả danh mục",
            )
            sel_brands = st.multiselect(
                "Thương hiệu",
                options=filter_opts["brands"],
                default=[],
                placeholder="Tất cả thương hiệu",
            )
            sel_channels = st.multiselect(
                "Kênh bán hàng",
                options=filter_opts["channels"],
                default=filter_opts["channels"],
            )
        else:
            horizon_weeks = 1
            target_cover_weeks = 2.0
            anomaly_threshold_pct = 25
            filter_opts = {"subcategories": [], "brands": [], "channels": []}
            sel_subcategories = []
            sel_brands = []
            sel_channels = []
            date_start_str = None
            date_end_str = None

        st.markdown('<div class="sidebar-section">Cập nhật dữ liệu mới</div>', unsafe_allow_html=True)
        with st.expander("Tải tệp bán hàng & tồn kho (.csv / .zip)", expanded=not dw_status.has_data):
            uploaded_files = st.file_uploader(
                "Chọn các tệp dữ liệu (.csv hoặc .zip)",
                type=["csv", "zip"],
                accept_multiple_files=True,
                help=(
                    "Hỗ trợ tải cùng lúc các tệp đơn hàng, chi tiết bán hàng (bắt buộc) "
                    "cùng danh mục sản phẩm và số liệu tồn kho."
                ),
            )

            if uploaded_files:
                upload_sig = tuple(
                    (getattr(f, "file_id", None), f.name, getattr(f, "size", None))
                    for f in uploaded_files
                )
                if (
                    st.session_state.get("_upload_preview_sig") == upload_sig
                    and "_upload_preview_bundle" in st.session_state
                ):
                    preview_bundle = st.session_state["_upload_preview_bundle"]
                else:
                    preview_items = [(f.name, f.getvalue()) for f in uploaded_files]
                    preview_bundle = inspect_uploaded_items(preview_items)
                    st.session_state["_upload_preview_sig"] = upload_sig
                    st.session_state["_upload_preview_bundle"] = preview_bundle
            else:
                preview_bundle = BronzeSourceBundle()
                st.session_state.pop("_upload_preview_sig", None)
                st.session_state.pop("_upload_preview_bundle", None)
            render_bronze_checklist(preview_bundle)

            if uploaded_files and not preview_bundle.has_required_sales:
                st.caption("Cần bổ sung: " + ", ".join(preview_bundle.missing_required_labels()))

            load_btn = st.button(
                "Kiểm tra và lưu dữ liệu",
                type="primary" if not dw_status.has_data else "secondary",
                use_container_width=True,
                disabled=not preview_bundle.has_required_sales,
            )

            if load_btn and uploaded_files:
                with st.spinner("Đang kiểm tra, làm sạch và lưu dữ liệu vào hệ thống..."):
                    uploaded_items = [(f.name, f.getvalue()) for f in uploaded_files]
                    full_bundle = parse_uploaded_items(uploaded_items)
                    if not full_bundle.has_required_sales:
                        if full_bundle.warnings:
                            st.error(" · ".join(full_bundle.warnings[:3]))
                        else:
                            st.error("Thiếu tệp bán hàng bắt buộc: " + ", ".join(full_bundle.missing_required_labels()))
                    else:
                        dq_counts = load_bronze_bundle_into_warehouse(full_bundle, sql_cfg)
                        st.session_state["last_dq_summary"] = dq_counts
                        clear_all_data_caches(clear_recovered_disk=True)
                        st.rerun()

            if st.session_state.get("last_dq_summary"):
                render_dq_gate_summary(st.session_state["last_dq_summary"])

        render_sidebar_meta(prod_model.display_name, prod_model.filename, dw_status)

    # -----------------------------------------------------------------------
    # MAIN AREA: EMPTY STATE OR 3-TAB ENTERPRISE WORKBENCH
    # -----------------------------------------------------------------------
    if not dw_status.has_data:
        render_empty_warehouse_state(prod_model.display_name, dw_status.database)
        st.stop()

    panel_df, sku_master_df, inv_sku_df = cached_dw_forecast_inputs(
        sql_cfg=sql_cfg,
        data_version=data_version,
        max_date_str=dw_status.date_max or None,
    )
    if panel_df.empty:
        render_empty_warehouse_state(prod_model.display_name, dw_status.database)
        st.stop()

    model_key = get_model_cache_key(prod_model)
    horizon_raw_df, parity_meta = cached_forecast_horizon(
        data_version=data_version,
        model_key=model_key,
        horizon_weeks=horizon_weeks,
        max_date_str=dw_status.date_max or None,
        _panel=panel_df,
        _prod_model=prod_model,
    )
    forecast_df, horizon_weekly_df = cached_enterprise_forecast(
        data_version=data_version,
        model_key=model_key,
        horizon_weeks=horizon_weeks,
        target_cover_weeks=target_cover_weeks,
        anomaly_threshold_pct=float(anomaly_threshold_pct),
        max_date_str=dw_status.date_max or None,
        has_inventory=dw_status.has_inventory,
        _panel=panel_df,
        _prod_model=prod_model,
        _sku_master_df=sku_master_df,
        _inv_sku_df=inv_sku_df,
        _horizon_weekly=horizon_raw_df,
        _parity_meta=parity_meta,
    )
    perf = cached_model_performance(
        data_version=data_version,
        model_key=model_key,
        eval_weeks=12,
        _panel=panel_df,
        _prod_model=prod_model,
        _sku_master_df=sku_master_df,
    )

    active_subcategories = sel_subcategories if sel_subcategories else None
    active_brands = sel_brands if sel_brands else None
    active_channels = sel_channels if sel_channels else filter_opts["channels"]

    fc_view = forecast_df
    if active_subcategories or active_brands:
        mask = pd.Series(True, index=forecast_df.index)
        if active_subcategories:
            mask &= forecast_df["subcategory_name"].isin(active_subcategories)
        if active_brands:
            mask &= forecast_df["brand_name"].isin(active_brands)
        fc_view = forecast_df.loc[mask]

    period_kpis = cached_business_kpis(
        sql_cfg=sql_cfg,
        data_version=data_version,
        channels=active_channels,
        subcategories=active_subcategories,
        brands=active_brands,
        date_start=date_start_str,
        date_end=date_end_str,
    )

    forecast_week_str = forecast_df["Forecast_Week"].iloc[0] if not forecast_df.empty else "N/A"
    export_cache_key = (
        data_version,
        model_key,
        horizon_weeks,
        target_cover_weeks,
        float(anomaly_threshold_pct),
        tuple(active_subcategories or ()),
        tuple(active_brands or ()),
        tuple(active_channels or ()),
        date_start_str,
        date_end_str,
    )

    render_topbar(
        forecast_week=forecast_week_str,
        horizon_weeks=horizon_weeks,
        dw_status=dw_status,
        model_name=prod_model.display_name,
        wape_pct=perf["overall"]["wape_pct"],
    )

    tab_overview, tab_analytics, tab_monitoring = st.tabs(
        [
            "Tổng quan & Dự báo",
            "Phân tích kinh doanh",
            "Độ chính xác dự báo",
        ]
    )

    with tab_overview:
        render_overview_tab(
            fc_view=fc_view,
            horizon_weekly_df=horizon_weekly_df,
            panel_df=panel_df,
            period_kpis=period_kpis,
            dw_status=dw_status,
            forecast_week_str=forecast_week_str,
            horizon_weeks=horizon_weeks,
            target_cover_weeks=target_cover_weeks,
            anomaly_threshold_pct=float(anomaly_threshold_pct),
            export_cache_key=export_cache_key,
        )

    with tab_analytics:
        render_analytics_tab(
            sql_cfg=sql_cfg,
            dw_status=dw_status,
            active_channels=active_channels,
            active_subcategories=active_subcategories,
            active_brands=active_brands,
            date_start=date_start_str,
            date_end=date_end_str,
            period_kpis=period_kpis,
            data_version=data_version,
        )

    with tab_monitoring:
        render_monitoring_tab(
            perf=perf,
            prod_model=prod_model,
            on_model_updated=clear_model_caches,
        )


def main() -> None:
    """Single unified DemandOps entry point combining Flow 2 (pre-trained HGB) and Flow 1 (pipeline)."""
    with st.sidebar:
        render_brand()
        st.markdown('<div class="sidebar-section">Chế độ làm việc</div>', unsafe_allow_html=True)
        active_flow = st.radio(
            "Chế độ làm việc",
            options=[FLOW2_LABEL, FLOW1_LABEL],
            index=0,
            label_visibility="collapsed",
            key="demandops_active_flow",
        )

    if active_flow == FLOW2_LABEL:
        render_flow2_workbench()
    else:
        render_workflow_pipeline_view()


if __name__ == "__main__":
    main()
