"""Tab 1: Tổng quan & Dự báo (UC-02, UC-02.2, UC-03, UC-04, UC-05 — Strict Z-Pattern)."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import pandas as pd
import streamlit as st

from config import ACCENT, SEMANTIC_NEG, SEMANTIC_POS, SEMANTIC_WARN
from db.queries import WarehouseStatus
from services.cache import fragment_compat, render_cached_download_button
from services.exporter import build_excel_workbook
from services.forecasting import build_policy_tradeoff_table
from ui.components import (
    fmt_int,
    fmt_money_compact,
    fmt_qty,
    render_business_interpretation_grid,
    render_card_head,
    render_kpi_card,
)
from ui.styles import configure_altair


@fragment_compat
def _render_hero_chart_card(
    fc_view: pd.DataFrame,
    horizon_weekly_df: pd.DataFrame,
    hist_panel_slim: pd.DataFrame,
    forecast_week_str: str,
    horizon_weeks: int,
) -> None:
    with st.container(border=True):
        h_l, h_r = st.columns([1.45, 1.0])
        horizon_sub = "1 tuần tới (7 ngày)" if horizon_weeks == 1 else "4 tuần tới (28 ngày)"
        with h_l:
            render_card_head(
                "Xu hướng bán hàng và dự báo theo tuần",
                f"Số lượng bán thực tế từng tuần và mức dự kiến trong {horizon_sub} từ tuần {forecast_week_str}",
            )

        sku_label_to_id: Dict[str, str] = {"Toàn bộ sản phẩm đang xem": "__ALL__"}
        sku_choices: List[str] = ["Toàn bộ sản phẩm đang xem"]
        for r in fc_view.itertuples(index=False):
            sid = str(r.SKU_ID)
            pname = str(getattr(r, "product_name", sid))
            disp = f"{sid} — {pname}" if pname and pname != sid else sid
            sku_label_to_id[disp] = sid
            sku_choices.append(disp)
        with h_r:
            selected_label = st.selectbox(
                "Xem chi tiết từng sản phẩm",
                options=sku_choices,
                index=0,
                label_visibility="collapsed",
            )
        selected_scope = sku_label_to_id[selected_label]

        if selected_scope == "__ALL__":
            visible_skus = set(fc_view["SKU_ID"].astype(str))
            hist_filtered = hist_panel_slim[hist_panel_slim["SKU_ID"].isin(visible_skus)]
            hw_filtered = horizon_weekly_df[horizon_weekly_df["SKU_ID"].isin(visible_skus)]
            series_df = (
                hist_filtered.groupby("WeekStart", as_index=False)["Actual_Quantity"]
                .sum()
                .rename(columns={"Actual_Quantity": "Quantity"})
                .sort_values("WeekStart")
                .tail(20)
            )
            fc_series_df = (
                hw_filtered.groupby("WeekStart", as_index=False)["Predicted_Quantity"]
                .sum()
                .rename(columns={"Predicted_Quantity": "Quantity"})
                .sort_values("WeekStart")
            )
            avail_line_val = None
            rop_line_val = None
        else:
            series_df = (
                hist_panel_slim[
                    (hist_panel_slim["SKU_ID"] == selected_scope) & hist_panel_slim["Actual_Quantity"].notna()
                ][["WeekStart", "Actual_Quantity"]]
                .rename(columns={"Actual_Quantity": "Quantity"})
                .sort_values("WeekStart")
                .tail(20)
            )
            fc_series_df = (
                horizon_weekly_df[horizon_weekly_df["SKU_ID"] == selected_scope][["WeekStart", "Predicted_Quantity"]]
                .rename(columns={"Predicted_Quantity": "Quantity"})
                .sort_values("WeekStart")
            )
            sku_row = fc_view[fc_view["SKU_ID"].astype(str) == selected_scope].iloc[0]
            avail_line_val = None if pd.isna(sku_row["Available_Stock"]) else float(sku_row["Available_Stock"])
            rop_line_val = None if pd.isna(sku_row["Reorder_Point"]) else float(sku_row["Reorder_Point"])

        base_hist = alt.Chart(series_df).encode(
            x=alt.X("WeekStart:T", title=None, axis=alt.Axis(format="%d/%m")),
            y=alt.Y("Quantity:Q", title="Sản lượng (sp / tuần)", scale=alt.Scale(zero=True)),
        )

        layers = [
            base_hist.mark_area(color="#E2E8F0", opacity=0.45, interpolate="monotone"),
            base_hist.mark_line(color="#334155", strokeWidth=2, interpolate="monotone"),
            base_hist.mark_circle(color="#334155", size=38).encode(
                tooltip=[
                    alt.Tooltip("WeekStart:T", title="Tuần thực tế", format="%Y-%m-%d"),
                    alt.Tooltip("Quantity:Q", title="Sản lượng bán", format=",.1f"),
                ]
            ),
        ]

        if not series_df.empty and not fc_series_df.empty:
            bridge_df = pd.concat(
                [
                    series_df.iloc[[-1]][["WeekStart", "Quantity"]],
                    fc_series_df[["WeekStart", "Quantity"]],
                ],
                ignore_index=True,
            )
            layers.append(
                alt.Chart(bridge_df)
                .mark_line(color=ACCENT, strokeWidth=2.2, strokeDash=[5, 4])
                .encode(x="WeekStart:T", y="Quantity:Q")
            )

            fc_pts = fc_series_df.copy()
            fc_pts["Label"] = fc_pts["Quantity"].map(lambda v: fmt_qty(float(v)))
            layers.append(
                alt.Chart(fc_pts)
                .mark_circle(color=ACCENT, size=95)
                .encode(
                    x="WeekStart:T",
                    y="Quantity:Q",
                    tooltip=[
                        alt.Tooltip("WeekStart:T", title="Tuần dự kiến", format="%Y-%m-%d"),
                        alt.Tooltip("Quantity:Q", title="Số lượng dự kiến", format=",.1f"),
                    ],
                )
            )
            layers.append(
                alt.Chart(fc_pts)
                .mark_text(
                    align="center",
                    dy=-12,
                    font="IBM Plex Mono",
                    fontSize=11,
                    fontWeight=500,
                    color=ACCENT,
                )
                .encode(x="WeekStart:T", y="Quantity:Q", text="Label:N")
            )

        if selected_scope != "__ALL__" and rop_line_val is not None and rop_line_val > 0:
            rop_df = pd.DataFrame({"y": [rop_line_val], "txt": [f"Ngưỡng cần nhập ({fmt_qty(rop_line_val)} sp)"]})
            layers.append(
                alt.Chart(rop_df)
                .mark_rule(color=SEMANTIC_WARN, strokeDash=[4, 4], strokeWidth=1.2)
                .encode(y="y:Q")
            )
            layers.append(
                alt.Chart(rop_df)
                .mark_text(align="left", dx=6, dy=-6, font="IBM Plex Mono", fontSize=10, color=SEMANTIC_WARN)
                .encode(x=alt.value(4), y="y:Q", text="txt:N")
            )

        if selected_scope != "__ALL__" and avail_line_val is not None:
            fc_w1_val = float(fc_series_df["Quantity"].iloc[0]) if not fc_series_df.empty else 0.0
            av_df = pd.DataFrame({"y": [avail_line_val], "txt": [f"Tồn kho hiện tại ({fmt_qty(avail_line_val)} sp)"]})
            av_color = SEMANTIC_NEG if avail_line_val < fc_w1_val else SEMANTIC_POS
            layers.append(
                alt.Chart(av_df)
                .mark_rule(color=av_color, strokeDash=[2, 2], strokeWidth=1.3)
                .encode(y="y:Q")
            )
            layers.append(
                alt.Chart(av_df)
                .mark_text(align="left", dx=6, dy=11, font="IBM Plex Mono", fontSize=10, color=av_color)
                .encode(x=alt.value(4), y="y:Q", text="txt:N")
            )

        hero_chart = configure_altair(alt.layer(*layers).properties(height=344))
        st.altair_chart(hero_chart, use_container_width=True)


@fragment_compat
def _render_anomaly_card(fc_view: pd.DataFrame, anomaly_threshold_pct: float) -> None:
    with st.container(border=True):
        render_card_head(
            "Cảnh báo biến động bất thường",
            f"So sánh dự báo tuần tới với trung bình 4 tuần gần nhất (ngưỡng ±{anomaly_threshold_pct:.0f}%)",
        )
        anom_mode = st.selectbox(
            "Nhóm biến động",
            ["Tất cả bất thường", "Tăng đột biến", "Sụt giảm mạnh"],
            index=0,
            label_visibility="collapsed",
        )
        anom_df = fc_view[fc_view["Anomaly_Status"] != "Ổn định"].copy()
        if anom_mode != "Tất cả bất thường":
            anom_df = anom_df[anom_df["Anomaly_Status"] == anom_mode]
        anom_df["_abs_delta"] = anom_df["Anomaly_Delta_Pct"].abs()
        anom_top = anom_df.sort_values("_abs_delta", ascending=False).head(5)

        if anom_top.empty:
            st.markdown(
                f'<div class="prio-meta" style="padding:16px 0;">Không có mã sản phẩm nào biến động bất thường vượt ngưỡng ±{anomaly_threshold_pct:.0f}% trong phạm vi lọc.</div>',
                unsafe_allow_html=True,
            )
        else:
            rows_html: List[str] = []
            for r in anom_top.itertuples(index=False):
                is_surge = str(r.Anomaly_Status) == "Tăng đột biến"
                dot_cls = "dot-warn" if is_surge else "dot-neg"
                po_cls = "warn" if is_surge else "neg"
                bar_col = SEMANTIC_WARN if is_surge else SEMANTIC_NEG
                pct_bar = min(100.0, max(12.0, abs(float(r.Anomaly_Delta_Pct))))
                pname = str(getattr(r, "product_name", r.SKU_ID))
                reason_txt = str(getattr(r, "Main_Reason", ""))
                name_line = (
                    f'<div class="prio-name">{html.escape(pname)}</div>'
                    if pname and pname != str(r.SKU_ID)
                    else ""
                )
                rows_html.append(
                    '<div class="prio-row">'
                    '<div>'
                    f'<div class="prio-sku"><span class="dot {dot_cls}"></span>'
                    f'<span>{html.escape(str(r.SKU_ID))}</span></div>'
                    f'{name_line}'
                    f'<div class="prio-meta">{html.escape(reason_txt)}</div>'
                    '</div>'
                    f'<div class="prio-po {po_cls}">{float(r.Anomaly_Delta_Pct):+.1f}%</div>'
                    '<div class="prio-bar-track">'
                    f'<div class="prio-bar-fill" style="width:{pct_bar:.0f}%; background-color:{bar_col};"></div>'
                    '</div>'
                    '</div>'
                )
            st.markdown(f'<div class="prio-list">{"".join(rows_html)}</div>', unsafe_allow_html=True)


@fragment_compat
def _render_detail_table_card(fc_view: pd.DataFrame, horizon_weeks: int) -> None:
    with st.container(border=True):
        th_l, th_r = st.columns([1.4, 1.0])
        with th_l:
            render_card_head(
                "Chi tiết dự báo, biến động & đề xuất nhập hàng",
                "Sắp xếp ưu tiên các mặt hàng sắp hết hàng và có nhu cầu dự báo cao nhất",
            )
        with th_r:
            table_filter = st.selectbox(
                "Lọc nhanh bảng chi tiết",
                [
                    "Tất cả sản phẩm",
                    "Tăng đột biến",
                    "Sụt giảm mạnh",
                    "Sắp hết hàng",
                    "Nên nhập thêm",
                ],
                index=0,
                label_visibility="collapsed",
            )

        tbl = fc_view
        if table_filter in ("Tăng đột biến", "Sụt giảm mạnh"):
            tbl = tbl[tbl["Anomaly_Status"] == table_filter]
        elif table_filter in ("Sắp hết hàng", "Nên nhập thêm"):
            tbl = tbl[tbl["Risk_Status"] == table_filter]

        tbl_dict = {
            "Mã sản phẩm": tbl["SKU_ID"],
            "Tên sản phẩm": tbl["product_name"],
            "Ngành hàng": tbl["subcategory_name"],
            "Thương hiệu": tbl["brand_name"],
            "Bán tuần trước": tbl["Last_Week_Actual"],
            "TB 4 tuần qua": tbl["Rolling_4W_Avg"],
            "Dự kiến tuần tới": tbl["Predicted_Quantity"],
        }
        if horizon_weeks > 1:
            tbl_dict["Dự kiến 4 tuần tới"] = tbl["Predicted_Horizon_Total"]
        tbl_dict.update(
            {
                "So với TB 4 tuần": tbl["Anomaly_Delta_Pct"],
                "Tồn kho hiện tại": tbl["Available_Stock"],
                "Gợi ý nhập thêm": tbl["Suggested_PO_Qty"],
                "Lý do chính": tbl["Main_Reason"],
                "Đề xuất hành động": tbl["Action_Note"],
            }
        )
        display_tbl = pd.DataFrame(tbl_dict)

        col_cfg = {
            "Bán tuần trước": st.column_config.NumberColumn(format="%.0f"),
            "TB 4 tuần qua": st.column_config.NumberColumn(format="%.1f"),
            "Dự kiến tuần tới": st.column_config.NumberColumn(format="%.1f"),
            "Dự kiến 4 tuần tới": st.column_config.NumberColumn(format="%.1f"),
            "So với TB 4 tuần": st.column_config.NumberColumn(format="%+.1f%%"),
            "Tồn kho hiện tại": st.column_config.NumberColumn(format="%.0f"),
            "Gợi ý nhập thêm": st.column_config.NumberColumn(format="%.0f"),
        }
        st.dataframe(
            display_tbl,
            use_container_width=True,
            hide_index=True,
            height=340,
            column_config=col_cfg,
        )


def _build_overview_export_frames(
    fc_view: pd.DataFrame,
    period_kpis: Dict[str, float],
    horizon_weeks: int,
    total_pred_horizon: float,
    surge_cnt: int,
    drop_cnt: int,
    total_po_qty: float,
    total_po_cost: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    export_forecast = pd.DataFrame(
        {
            "Ma_SKU": fc_view["SKU_ID"],
            "Ten_San_Pham": fc_view["product_name"],
            "Danh_Muc": fc_view["subcategory_name"],
            "Thuong_Hieu": fc_view["brand_name"],
            "Tuan_Bat_Dau_Du_Bao": fc_view["Forecast_Week"],
            "Ban_Tuan_Truoc": fc_view["Last_Week_Actual"],
            "Trung_Binh_4_Tuan": fc_view["Rolling_4W_Avg"],
            "Du_Bao_1_Tuan": fc_view["Predicted_Quantity"],
            f"Tong_Du_Bao_{horizon_weeks}_Tuan": fc_view["Predicted_Horizon_Total"],
            "Bien_Dong_vs_TB4W_Pct": fc_view["Anomaly_Delta_Pct"],
            "Canh_Bao_Bien_Dong": fc_view["Anomaly_Status"],
            "Ton_Kho_Hien_Tai": fc_view["Available_Stock"],
            "Goi_Y_Nhap_Them": fc_view["Suggested_PO_Qty"],
            "Tinh_Trang_Kho": fc_view["Risk_Status"],
            "Ly_Do_Chinh": fc_view["Main_Reason"],
            "De_Xuat_Hanh_Dong": fc_view["Action_Note"],
        }
    )
    export_anomalies = export_forecast[export_forecast["Canh_Bao_Bien_Dong"] != "Ổn định"].copy()
    export_summary = pd.DataFrame(
        [
            {"Chi_So": "San luong thuc te (ky loc)", "Gia_Tri": round(period_kpis["total_units"], 1)},
            {"Chi_So": "Tong doanh thu (ky loc)", "Gia_Tri": round(period_kpis["total_revenue"], 2)},
            {"Chi_So": "Ty suat loi nhuan gop (%)", "Gia_Tri": round(period_kpis["gross_margin_pct"], 1)},
            {"Chi_So": f"Tong du bao {horizon_weeks} tuan (sp)", "Gia_Tri": round(total_pred_horizon, 1)},
            {"Chi_So": "So SKU tang dot bien (>=+25%)", "Gia_Tri": surge_cnt},
            {"Chi_So": "So SKU sut giam manh (<=-25%)", "Gia_Tri": drop_cnt},
            {"Chi_So": "Tong so luong nen nhap them (sp)", "Gia_Tri": round(total_po_qty, 0)},
            {"Chi_So": "Chi phi nhap hang uoc tinh", "Gia_Tri": round(total_po_cost, 2)},
        ]
    )
    return export_forecast, export_anomalies, export_summary


@fragment_compat
def _render_export_card(
    fc_view: pd.DataFrame,
    period_kpis: Dict[str, float],
    forecast_week_str: str,
    horizon_weeks: int,
    total_pred_horizon: float,
    surge_cnt: int,
    drop_cnt: int,
    reorder_cnt: int,
    total_po_qty: float,
    total_po_cost: float,
    rev_at_risk: float,
    export_cache_key: Tuple[Any, ...],
) -> None:
    with st.container(border=True):
        render_card_head(
            "Xuất báo cáo & Kế hoạch nhập",
            "Xuất tệp Excel (.xlsx) hoặc CSV theo đúng bộ lọc đang xem",
        )

        summary_html = (
            f'<div class="summary-kv"><span class="summary-k">Kỳ dự báo đang xem</span><span class="summary-v">{horizon_weeks} tuần ({horizon_weeks * 7} ngày)</span></div>'
            f'<div class="summary-kv"><span class="summary-k">Mặt hàng cần nhập thêm</span><span class="summary-v">{reorder_cnt} / {len(fc_view)}</span></div>'
            f'<div class="summary-kv"><span class="summary-k">Tổng số lượng nên nhập</span><span class="summary-v">{fmt_int(total_po_qty)} sp</span></div>'
            f'<div class="summary-kv"><span class="summary-k">Chi phí nhập ước tính</span><span class="summary-v">{fmt_money_compact(total_po_cost)}</span></div>'
            f'<div class="summary-kv"><span class="summary-k">Doanh thu có nguy cơ mất</span><span class="summary-v">{fmt_money_compact(rev_at_risk)}</span></div>'
        )
        st.markdown(summary_html, unsafe_allow_html=True)

        def _make_xlsx() -> bytes:
            export_forecast, export_anomalies, export_summary = _build_overview_export_frames(
                fc_view,
                period_kpis,
                horizon_weeks,
                total_pred_horizon,
                surge_cnt,
                drop_cnt,
                total_po_qty,
                total_po_cost,
            )
            return build_excel_workbook(
                {
                    "Du_Bao_HGB": export_forecast,
                    "Canh_Bao_Bien_Dong": export_anomalies,
                    "Tong_Hop_KPI": export_summary,
                }
            )

        def _make_csv() -> bytes:
            export_forecast, _, _ = _build_overview_export_frames(
                fc_view,
                period_kpis,
                horizon_weeks,
                total_pred_horizon,
                surge_cnt,
                drop_cnt,
                total_po_qty,
                total_po_cost,
            )
            return export_forecast.to_csv(index=False).encode("utf-8-sig")

        render_cached_download_button(
            label="Tải báo cáo tổng hợp (Excel)",
            cache_key=("overview_xlsx", export_cache_key),
            build_fn=_make_xlsx,
            file_name=f"bao_cao_du_bao_{forecast_week_str}_{horizon_weeks}tuan.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            button_type="primary",
            use_container_width=True,
        )
        st.markdown('<div class="sub-gap"></div>', unsafe_allow_html=True)
        render_cached_download_button(
            label="Tải bảng dự báo chi tiết (CSV)",
            cache_key=("overview_csv", export_cache_key),
            build_fn=_make_csv,
            file_name=f"du_bao_ban_hang_{forecast_week_str}_{horizon_weeks}tuan.csv",
            mime="text/csv",
            button_type="secondary",
            use_container_width=True,
        )


def render_overview_tab(
    fc_view: pd.DataFrame,
    horizon_weekly_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    period_kpis: Dict[str, float],
    dw_status: WarehouseStatus,
    forecast_week_str: str,
    horizon_weeks: int,
    target_cover_weeks: float,
    anomaly_threshold_pct: float = 25.0,
    export_cache_key: Optional[Tuple[Any, ...]] = None,
) -> None:
    if fc_view.empty:
        st.info("Không có sản phẩm nào khớp với bộ lọc hiện tại. Hãy nới lỏng bộ lọc ở thanh bên trái.")
        return

    total_pred_w1 = float(fc_view["Predicted_Quantity"].sum())
    total_pred_horizon = float(fc_view["Predicted_Horizon_Total"].sum())
    total_last = float(fc_view["Last_Week_Actual"].sum())
    wow_total = ((total_pred_w1 - total_last) / total_last * 100.0) if total_last > 0 else 0.0

    surge_cnt = int((fc_view["Anomaly_Status"] == "Tăng đột biến").sum())
    drop_cnt = int((fc_view["Anomaly_Status"] == "Sụt giảm mạnh").sum())
    anom_cnt = surge_cnt + drop_cnt
    crit_cnt = int((fc_view["Risk_Status"] == "Sắp hết hàng").sum())
    reorder_cnt = int((fc_view["Suggested_PO_Qty"] > 0).sum())
    total_po_qty = float(fc_view["Suggested_PO_Qty"].sum())
    total_po_cost = float(fc_view["Estimated_PO_Cost"].sum())
    rev_at_risk = float(fc_view["Revenue_At_Risk"].sum())

    # [Z-ROW 1]: 4 Equal-Height Compact KPI Stat Cards (UC-02 + UC-03 + UC-04)
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            label="Sản lượng đã bán",
            value=f"{fmt_int(period_kpis['total_units'])} sp",
            delta=f"{period_kpis['total_orders']:,} đơn hàng · Tuần vừa qua {fmt_qty(total_last)} sp",
        )
    with k2:
        render_kpi_card(
            label="Tổng doanh thu",
            value=fmt_money_compact(period_kpis["total_revenue"]),
            delta=f"Tỷ suất lợi nhuận gộp {period_kpis['gross_margin_pct']:.1f}%",
            delta_tone="pos" if period_kpis["gross_margin_pct"] >= 20 else "",
        )
    with k3:
        fc_label = "Dự kiến bán tuần tới" if horizon_weeks == 1 else "Dự kiến bán 4 tuần tới"
        fc_main_val = total_pred_w1 if horizon_weeks == 1 else total_pred_horizon
        fc_delta = (
            f"{wow_total:+.1f}% so với tuần trước ({fmt_qty(total_last)} sp)"
            if horizon_weeks == 1
            else f"Riêng tuần tới: {fmt_qty(total_pred_w1)} sp ({wow_total:+.1f}% so với tuần trước)"
        )
        render_kpi_card(
            label=fc_label,
            value=f"{fmt_qty(fc_main_val)} sp",
            delta=fc_delta,
            delta_tone="pos" if wow_total >= 0 else "neg",
            value_accent=True,
        )
    with k4:
        render_kpi_card(
            label="Mặt hàng biến động bất thường",
            value=f"{anom_cnt} / {len(fc_view)}",
            delta=f"{surge_cnt} tăng đột biến · {drop_cnt} sụt giảm mạnh · {crit_cnt} sắp hết hàng",
            delta_tone="neg" if (crit_cnt > 0 or drop_cnt > 0) else ("warn" if surge_cnt > 0 else "pos"),
        )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    # [Z-ROW 2]: Asymmetric 2:1 Split — Hero Time-Series Chart (Left) + UC-04 Anomaly Alerts (Right)
    center_l, center_r = st.columns([2.05, 1.0], gap="medium")

    hist_panel_slim = panel_df.loc[
        panel_df["Row_Type"] == "HISTORICAL", ["SKU_ID", "WeekStart", "Actual_Quantity"]
    ]
    if not hist_panel_slim.empty and not pd.api.types.is_string_dtype(hist_panel_slim["SKU_ID"]):
        hist_panel_slim = hist_panel_slim.assign(SKU_ID=hist_panel_slim["SKU_ID"].astype(str))
    hw_slim = horizon_weekly_df
    if not hw_slim.empty and not pd.api.types.is_string_dtype(hw_slim["SKU_ID"]):
        hw_slim = hw_slim.assign(SKU_ID=hw_slim["SKU_ID"].astype(str))

    with center_l:
        _render_hero_chart_card(
            fc_view=fc_view,
            horizon_weekly_df=hw_slim,
            hist_panel_slim=hist_panel_slim,
            forecast_week_str=forecast_week_str,
            horizon_weeks=horizon_weeks,
        )

    with center_r:
        _render_anomaly_card(fc_view=fc_view, anomaly_threshold_pct=anomaly_threshold_pct)

    # [BUSINESS INTERPRETATION]: Plain-language executive synthesis tied to active forecast
    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    top_cat_series = fc_view.groupby("subcategory_name")["Predicted_Quantity"].sum().sort_values(ascending=False)
    top_cat_name = str(top_cat_series.index[0]) if not top_cat_series.empty else "Không xác định"
    top_cat_qty = float(top_cat_series.iloc[0]) if not top_cat_series.empty else 0.0
    horizon_desc = "tuần tới" if horizon_weeks == 1 else f"{horizon_weeks} tuần tới"
    main_fc_qty = total_pred_w1 if horizon_weeks == 1 else total_pred_horizon
    trend_word = "tăng" if wow_total >= 0 else "giảm"

    if crit_cnt > 0:
        inv_tone = "neg"
        inv_text = (
            f"Có {crit_cnt} mặt hàng sắp hết hàng (doanh thu nguy cơ hụt {fmt_money_compact(rev_at_risk)}), "
            f"tổng cộng {reorder_cnt}/{len(fc_view)} SKU cần lên đơn bổ sung {fmt_int(total_po_qty)} sp "
            f"(vốn nhập ước tính {fmt_money_compact(total_po_cost)} theo mục tiêu dự trữ {target_cover_weeks:.1f} tuần)."
        )
    elif reorder_cnt > 0:
        inv_tone = "warn"
        inv_text = (
            f"Chưa có mã nào nguy cơ đứt hàng ngay trong tuần, nhưng có {reorder_cnt}/{len(fc_view)} SKU "
            f"nên nhập bổ sung {fmt_int(total_po_qty)} sp (ước tính {fmt_money_compact(total_po_cost)}) "
            f"để duy trì mức dự trữ {target_cover_weeks:.1f} tuần."
        )
    else:
        inv_tone = "pos"
        inv_text = (
            f"Tồn kho hiện tại đáp ứng đủ mức dự trữ {target_cover_weeks:.1f} tuần cho nhóm sản phẩm đang lọc. "
            f"Tiếp tục theo dõi {anom_cnt} mã biến động vượt ngưỡng ±{anomaly_threshold_pct:.0f}%."
        )

    with st.container(border=True):
        render_card_head(
            "Diễn giải nghiệp vụ kỳ dự báo",
            f"Tóm tắt hành động cho bộ phận lập kế hoạch bán hàng & tồn kho từ mô hình HGB đã huấn luyện sẵn (tuần {forecast_week_str})",
        )
        render_business_interpretation_grid(
            [
                (
                    "accent",
                    "Nhận định sức bán danh mục",
                    (
                        f"Tổng sản lượng ghi nhận dự kiến {horizon_desc} đạt {fmt_qty(main_fc_qty)} sp "
                        f"({trend_word} {abs(wow_total):.1f}% so với tuần trước {fmt_qty(total_last)} sp). "
                        f"Ngành hàng dẫn đầu là {top_cat_name} với {fmt_qty(top_cat_qty)} sp/tuần; "
                        f"ghi nhận {surge_cnt} mã tăng đột biến và {drop_cnt} mã sụt giảm mạnh."
                    ),
                ),
                (
                    inv_tone,
                    "Ưu tiên nhập hàng & quản trị rủi ro",
                    inv_text,
                ),
                (
                    "muted",
                    "Phạm vi diễn giải theo chuẩn dữ liệu",
                    (
                        "Con số dự báo là lượng bán hoàn tất ghi nhận (gross units) từ mô hình HGB đã niêm phong "
                        "(không huấn luyện lại khi chạy web), không đồng nghĩa với doanh thu hay nhu cầu bị mất do hết hàng. "
                        "Các tuần không phát sinh giao dịch giữ nguyên NA, cần kết hợp tồn kho và thời gian giao hàng khi duyệt đơn."
                    ),
                ),
            ]
        )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    # [Z-ROW 3]: Detailed Forecast & Anomaly Table (Left) + Replenishment Summary & UC-05 Exports (Right)
    bot_l, bot_r = st.columns([2.05, 1.0], gap="medium")

    with bot_l:
        _render_detail_table_card(fc_view=fc_view, horizon_weeks=horizon_weeks)

    effective_export_key = (
        export_cache_key
        if export_cache_key is not None
        else (
            forecast_week_str,
            horizon_weeks,
            target_cover_weeks,
            anomaly_threshold_pct,
            len(fc_view),
            round(total_pred_horizon, 2),
            round(total_po_qty, 2),
        )
    )
    with bot_r:
        _render_export_card(
            fc_view=fc_view,
            period_kpis=period_kpis,
            forecast_week_str=forecast_week_str,
            horizon_weeks=horizon_weeks,
            total_pred_horizon=total_pred_horizon,
            surge_cnt=surge_cnt,
            drop_cnt=drop_cnt,
            reorder_cnt=reorder_cnt,
            total_po_qty=total_po_qty,
            total_po_cost=total_po_cost,
            rev_at_risk=rev_at_risk,
            export_cache_key=effective_export_key,
        )

    if dw_status.has_inventory:
        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            render_card_head(
                "Bảng đánh đổi giá trị nghiệp vụ theo mức dự trữ mục tiêu (1 – 4 tuần)",
                "So sánh trực tiếp chi phí vốn nhập hàng với doanh thu bảo vệ và lợi nhuận gộp kỳ vọng khi thay đổi chính sách tồn kho",
            )
            tradeoff_df = build_policy_tradeoff_table(fc_view)
            st.dataframe(
                tradeoff_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Mặt hàng cần nhập": st.column_config.NumberColumn(format="%d"),
                    "Tổng SL nhập (sp)": st.column_config.NumberColumn(format="%,.0f"),
                    "Chi phí vốn nhập": st.column_config.NumberColumn(format="%,.0f"),
                    "Doanh thu bảo vệ": st.column_config.NumberColumn(format="%,.0f"),
                    "Lợi nhuận gộp kỳ vọng": st.column_config.NumberColumn(format="%,.0f"),
                },
            )
