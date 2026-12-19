"""Tab 2: Phân tích kinh doanh (Multidimensional BI queried from SQL Server — UC-02 & UC-05)."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import pandas as pd
import streamlit as st

from config import ACCENT, SQLServerConfig
from db.queries import WarehouseStatus
from services.cache import (
    cached_business_kpis,
    cached_business_slice,
    cached_location_stock_posture,
    fragment_compat,
    render_cached_download_button,
    warehouse_data_version,
)
from services.exporter import build_excel_workbook
from ui.components import fmt_int, fmt_money_compact, render_card_head, render_kpi_card
from ui.styles import configure_altair


@fragment_compat
def _render_analytics_breakdown_and_export(
    sql_cfg: SQLServerConfig,
    dw_status: WarehouseStatus,
    data_version: Tuple[Any, ...],
    active_channels: List[str],
    active_subcategories: Optional[List[str]],
    active_brands: Optional[List[str]],
    date_start: Optional[str],
    date_end: Optional[str],
) -> None:
    # [Z-ROW 2]: Asymmetric 2:1 Multidimensional Business Breakdown
    olap_l, olap_r = st.columns([1.95, 1.05], gap="medium")
    dim_map = {
        "Theo danh mục sản phẩm": "subcategory",
        "Theo thương hiệu": "brand",
        "Theo kênh bán hàng": "channel",
        "Theo cửa hàng / kho": "location",
        "Theo chương trình khuyến mãi": "promotion",
        "Theo từng tuần": "week",
    }

    with olap_l:
        with st.container(border=True):
            ol_h1, ol_h2 = st.columns([1.4, 1.0])
            with ol_h1:
                render_card_head(
                    "Doanh thu theo từng góc nhìn kinh doanh",
                    "So sánh hiệu quả bán hàng giữa danh mục, thương hiệu, kênh, cửa hàng và khuyến mãi",
                )
            with ol_h2:
                chosen_dim_label = st.selectbox(
                    "Góc nhìn thống kê",
                    options=list(dim_map.keys()),
                    index=0,
                    label_visibility="collapsed",
                )

            dim_key = dim_map[chosen_dim_label]
            slice_df = cached_business_slice(
                sql_cfg=sql_cfg,
                data_version=data_version,
                dimension=dim_key,
                channels=active_channels,
                subcategories=active_subcategories,
                brands=active_brands,
                date_start=date_start,
                date_end=date_end,
            )

            if not slice_df.empty:
                if dim_key == "week":
                    slice_df["week_dt"] = pd.to_datetime(slice_df["label"])
                    ch = (
                        alt.Chart(slice_df)
                        .mark_line(color=ACCENT, strokeWidth=2, point=alt.OverlayMarkDef(color=ACCENT, size=40))
                        .encode(
                            x=alt.X("week_dt:T", title=None, axis=alt.Axis(format="%d/%m")),
                            y=alt.Y("revenue:Q", title="Doanh thu"),
                            tooltip=[
                                alt.Tooltip("label:N", title="Tuần"),
                                alt.Tooltip("revenue:Q", title="Doanh thu", format=",.0f"),
                                alt.Tooltip("units:Q", title="Số lượng bán", format=",.0f"),
                                alt.Tooltip("margin_pct:Q", title="Tỷ suất lợi nhuận (%)", format=".1f"),
                            ],
                        )
                        .properties(height=304)
                    )
                else:
                    top_label = slice_df.iloc[0]["label"]
                    slice_df["is_top"] = slice_df["label"] == top_label
                    ch = (
                        alt.Chart(slice_df)
                        .mark_bar(cornerRadiusEnd=4, size=22)
                        .encode(
                            y=alt.Y("label:N", sort="-x", title=None),
                            x=alt.X("revenue:Q", title="Doanh thu"),
                            color=alt.condition(
                                alt.datum.is_top,
                                alt.value(ACCENT),
                                alt.value("#CBD5E1"),
                            ),
                            tooltip=[
                                alt.Tooltip("label:N", title=slice_df.attrs.get("label_title", "Phân loại")),
                                alt.Tooltip("revenue:Q", title="Doanh thu", format=",.0f"),
                                alt.Tooltip("units:Q", title="Số lượng bán", format=",.0f"),
                                alt.Tooltip("margin_pct:Q", title="Tỷ suất lợi nhuận (%)", format=".1f"),
                            ],
                        )
                        .properties(height=304)
                    )
                st.altair_chart(configure_altair(ch), use_container_width=True)
            else:
                st.info("Không có dữ liệu khớp bộ lọc hiện tại.")

    with olap_r:
        with st.container(border=True):
            render_card_head(
                "Đóng góp doanh thu và lợi nhuận",
                "Tỷ trọng doanh thu và tỷ suất lợi nhuận gộp của từng nhóm",
            )
            if not slice_df.empty:
                tot_r = float(slice_df["revenue"].sum()) or 1.0
                show_slice = pd.DataFrame(
                    {
                        "Phân loại": slice_df["label"],
                        "Doanh thu": slice_df["revenue"],
                        "Tỷ trọng": (slice_df["revenue"] / tot_r * 100.0).round(1),
                        "Lợi nhuận gộp": slice_df["margin_pct"],
                    }
                )
                st.dataframe(
                    show_slice,
                    use_container_width=True,
                    hide_index=True,
                    height=304,
                    column_config={
                        "Doanh thu": st.column_config.NumberColumn(format="%,.0f"),
                        "Tỷ trọng": st.column_config.NumberColumn(format="%.1f%%"),
                        "Lợi nhuận gộp": st.column_config.NumberColumn(format="%.1f%%"),
                    },
                )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    # [Z-ROW 3]: Location Stock Posture & UC-05 Exports
    ob_l, ob_r = st.columns([2.05, 1.0], gap="medium")
    loc_posture = cached_location_stock_posture(sql_cfg, data_version)
    with ob_l:
        with st.container(border=True):
            render_card_head(
                "Tồn kho và doanh thu theo từng cửa hàng / kho",
                "So sánh tổng lượng hàng tồn kho và doanh thu bán hàng tại từng điểm bán",
            )
            st.dataframe(
                loc_posture,
                use_container_width=True,
                hide_index=True,
                height=260,
                column_config={
                    "Tổng tồn kho": st.column_config.NumberColumn(format="%,.0f"),
                    "Giá trị tồn kho": st.column_config.NumberColumn(format="%,.0f"),
                    "Sản lượng đã bán": st.column_config.NumberColumn(format="%,.0f"),
                    "Tổng doanh thu": st.column_config.NumberColumn(format="%,.0f"),
                },
            )

    with ob_r:
        with st.container(border=True):
            render_card_head(
                "Xuất báo cáo kinh doanh",
                "Xuất số liệu đang xem sang tệp Excel (.xlsx) hoặc CSV",
            )
            period_txt = f"{date_start or dw_status.date_min} – {date_end or dw_status.date_max}"
            summary_html = (
                f'<div class="summary-kv"><span class="summary-k">Góc nhìn thống kê</span><span class="summary-v">{html.escape(chosen_dim_label)}</span></div>'
                f'<div class="summary-kv"><span class="summary-k">Giai đoạn lọc</span><span class="summary-v">{html.escape(period_txt)}</span></div>'
                f'<div class="summary-kv"><span class="summary-k">Số nhóm thống kê</span><span class="summary-v">{len(slice_df)}</span></div>'
            )
            st.markdown(summary_html, unsafe_allow_html=True)

            export_key = (
                data_version,
                dim_key,
                tuple(active_channels or ()),
                tuple(active_subcategories or ()),
                tuple(active_brands or ()),
                date_start,
                date_end,
            )

            def _make_olap_df() -> pd.DataFrame:
                return pd.DataFrame(
                    {
                        "Phan_Loai": slice_df["label"],
                        "So_Luong_Ban": slice_df["units"],
                        "Doanh_Thu": slice_df["revenue"],
                        "Loi_Nhuan_Gop": slice_df["gross_profit"],
                        "Ty_Suat_Loi_Nhuan_Pct": slice_df["margin_pct"],
                        "So_Don_Hang": slice_df["orders"],
                    }
                )

            render_cached_download_button(
                label="Tải báo cáo kinh doanh (Excel)",
                cache_key=("analytics_xlsx", export_key),
                build_fn=lambda: build_excel_workbook(
                    {
                        "Thong_Ke_Kinh_Doanh": _make_olap_df(),
                        "Ton_Kho_Theo_Diem_Ban": loc_posture,
                    }
                ),
                file_name=f"bao_cao_kinh_doanh_{dim_key}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                button_type="primary",
                use_container_width=True,
            )
            st.markdown('<div class="sub-gap"></div>', unsafe_allow_html=True)
            render_cached_download_button(
                label="Tải bảng thống kê (CSV)",
                cache_key=("analytics_csv", export_key),
                build_fn=lambda: _make_olap_df().to_csv(index=False).encode("utf-8-sig"),
                file_name=f"thong_ke_{dim_key}.csv",
                mime="text/csv",
                button_type="secondary",
                use_container_width=True,
            )


def render_analytics_tab(
    sql_cfg: SQLServerConfig,
    dw_status: WarehouseStatus,
    active_channels: List[str],
    active_subcategories: Optional[List[str]] = None,
    active_brands: Optional[List[str]] = None,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
    period_kpis: Optional[Dict[str, float]] = None,
    data_version: Optional[Tuple[Any, ...]] = None,
) -> None:
    eff_version = data_version if data_version is not None else warehouse_data_version(dw_status)
    kpis = (
        period_kpis
        if period_kpis is not None
        else cached_business_kpis(
            sql_cfg=sql_cfg,
            data_version=eff_version,
            channels=active_channels,
            subcategories=active_subcategories,
            brands=active_brands,
            date_start=date_start,
            date_end=date_end,
        )
    )

    # [Z-ROW 1]: 4 Business KPIs
    ok1, ok2, ok3, ok4 = st.columns(4, gap="medium")
    with ok1:
        render_kpi_card(
            label="Tổng doanh thu",
            value=fmt_money_compact(kpis["total_revenue"]),
            delta=f"{fmt_int(kpis['total_units'])} sp đã bán · {kpis['total_orders']:,} đơn hàng",
            value_accent=True,
        )
    with ok2:
        render_kpi_card(
            label="Tỷ suất lợi nhuận gộp",
            value=f"{kpis['gross_margin_pct']:.1f}%",
            delta=f"Lợi nhuận gộp: {fmt_money_compact(kpis['total_profit'])}",
            delta_tone="pos" if kpis["gross_margin_pct"] >= 20 else "",
        )
    with ok3:
        render_kpi_card(
            label="Doanh thu từ khuyến mãi",
            value=f"{kpis['promo_share_pct']:.1f}%",
            delta=f"Tổng tiền giảm giá: {fmt_money_compact(kpis['total_discount'])}",
        )
    with ok4:
        render_kpi_card(
            label="Giá trị hàng tồn kho",
            value=fmt_money_compact(kpis["total_inventory_value"]),
            delta=f"{fmt_int(kpis['total_stock_units'])} sp đang sẵn bán",
        )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    _render_analytics_breakdown_and_export(
        sql_cfg=sql_cfg,
        dw_status=dw_status,
        data_version=eff_version,
        active_channels=active_channels,
        active_subcategories=active_subcategories,
        active_brands=active_brands,
        date_start=date_start,
        date_end=date_end,
    )
