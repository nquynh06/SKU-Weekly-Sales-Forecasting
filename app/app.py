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
from typing import Optional, Tuple

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from config import MODELS_DIR, SQLServerConfig
from db.connection import ensure_database_and_schema, test_connection
from db.etl import (
    BronzeSourceBundle,
    inspect_uploaded_items,
    load_bronze_bundle_into_warehouse,
    parse_uploaded_items,
)
from db.queries import (
    get_business_kpis,
    get_filter_options,
    get_inventory_by_sku,
    get_sku_master,
    get_warehouse_status,
    get_weekly_sales_from_dw,
)
from services.forecasting import (
    LoadedProductionModel,
    build_feature_panel_from_weekly,
    compute_model_performance,
    load_active_model,
    run_enterprise_forecast,
)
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

st.set_page_config(
    page_title="DemandOps | Kế hoạch bán hàng & Tồn kho",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_styles()


@st.cache_resource
def get_production_model(override_filename: Optional[str] = None) -> LoadedProductionModel:
    return load_active_model(MODELS_DIR, override_filename=override_filename)


@st.cache_data(ttl=300)
def load_dw_forecast_inputs(
    server: str, database: str, sales_rows_key: int, max_date_str: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read persistent weekly sales, SKU master, and inventory directly from SQL Server."""
    cfg = SQLServerConfig(server=server, database=database)
    weekly_df = get_weekly_sales_from_dw(cfg)
    panel_df = build_feature_panel_from_weekly(weekly_df, max_date_str=max_date_str)
    sku_master = get_sku_master(cfg)
    inv_sku = get_inventory_by_sku(cfg)
    return panel_df, sku_master, inv_sku


def main() -> None:
    model_override = st.session_state.get("active_model_override")
    try:
        prod_model = get_production_model(override_filename=model_override)
    except Exception as exc:
        st.error(f"Không thể nạp mô hình HGB chính: {exc}")
        st.stop()

    sql_cfg = SQLServerConfig()
    conn_ok, conn_msg = test_connection(sql_cfg)
    if not conn_ok:
        st.error(conn_msg)
        st.info(
            "Kiểm tra dịch vụ SQL Server đang chạy hoặc cấu hình biến môi trường "
            "SQLSERVER_HOST / SQLSERVER_DB (mặc định: localhost / DW_RetailSales)."
        )
        st.stop()

    ensure_database_and_schema(sql_cfg)
    dw_status = get_warehouse_status(sql_cfg)

    # -----------------------------------------------------------------------
    # SIDEBAR: FORECAST HORIZON + MULTIDIMENSIONAL FILTERS + UC-06 INGESTION
    # -----------------------------------------------------------------------
    with st.sidebar:
        render_brand()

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
                load_dw_forecast_inputs.clear()
                st.session_state["last_run_notice"] = "Đã chạy lại mô hình HGB đã huấn luyện sẵn trên dữ liệu kho hiện tại."
                st.rerun()

            filter_opts = get_filter_options(sql_cfg)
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

            uploaded_items = [(f.name, f.getvalue()) for f in uploaded_files] if uploaded_files else []
            preview_bundle = inspect_uploaded_items(uploaded_items) if uploaded_items else BronzeSourceBundle()
            render_bronze_checklist(preview_bundle)

            if uploaded_items and not preview_bundle.has_required_sales:
                st.caption("Cần bổ sung: " + ", ".join(preview_bundle.missing_required_labels()))

            load_btn = st.button(
                "Kiểm tra và lưu dữ liệu",
                type="primary" if not dw_status.has_data else "secondary",
                use_container_width=True,
                disabled=not preview_bundle.has_required_sales,
            )

            if load_btn and uploaded_items:
                with st.spinner("Đang kiểm tra, làm sạch và lưu dữ liệu vào hệ thống..."):
                    full_bundle = parse_uploaded_items(uploaded_items)
                    if not full_bundle.has_required_sales:
                        if full_bundle.warnings:
                            st.error(" · ".join(full_bundle.warnings[:3]))
                        else:
                            st.error("Thiếu tệp bán hàng bắt buộc: " + ", ".join(full_bundle.missing_required_labels()))
                    else:
                        dq_counts = load_bronze_bundle_into_warehouse(full_bundle, sql_cfg)
                        st.session_state["last_dq_summary"] = dq_counts
                        load_dw_forecast_inputs.clear()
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

    panel_df, sku_master_df, inv_sku_df = load_dw_forecast_inputs(
        server=sql_cfg.server,
        database=sql_cfg.database,
        sales_rows_key=dw_status.sales_rows,
        max_date_str=dw_status.date_max or None,
    )
    if panel_df.empty:
        render_empty_warehouse_state(prod_model.display_name, dw_status.database)
        st.stop()

    forecast_df, horizon_weekly_df = run_enterprise_forecast(
        panel=panel_df,
        prod_model=prod_model,
        sku_master_df=sku_master_df,
        inventory_sku_df=inv_sku_df if dw_status.has_inventory else None,
        target_cover_weeks=target_cover_weeks,
        horizon_weeks=horizon_weeks,
        anomaly_threshold_pct=float(anomaly_threshold_pct),
        max_date_str=dw_status.date_max or None,
    )
    perf = compute_model_performance(
        panel=panel_df,
        prod_model=prod_model,
        sku_master_df=sku_master_df,
        eval_weeks=12,
    )

    active_subcategories = sel_subcategories if sel_subcategories else None
    active_brands = sel_brands if sel_brands else None
    active_channels = sel_channels if sel_channels else filter_opts["channels"]

    fc_view = forecast_df.copy()
    if active_subcategories:
        fc_view = fc_view[fc_view["subcategory_name"].isin(active_subcategories)]
    if active_brands:
        fc_view = fc_view[fc_view["brand_name"].isin(active_brands)]

    period_kpis = get_business_kpis(
        cfg=sql_cfg,
        channels=active_channels,
        subcategories=active_subcategories,
        brands=active_brands,
        date_start=date_start_str,
        date_end=date_end_str,
    )

    forecast_week_str = forecast_df["Forecast_Week"].iloc[0] if not forecast_df.empty else "N/A"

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
        )

    with tab_monitoring:
        render_monitoring_tab(
            perf=perf,
            prod_model=prod_model,
        )


if __name__ == "__main__":
    main()
