"""Tab 3: Độ chính xác dự báo & Cập nhật tệp dự báo (UC-07 & UC-07.1 — Enterprise Vietnamese)."""

from __future__ import annotations

import html
from typing import Any, Callable, Dict, Optional

import altair as alt
import pandas as pd
import streamlit as st

from config import ACCENT, MODELS_DIR, SEMANTIC_WARN
from services.cache import (
    cached_official_report_benchmark,
    clear_model_caches,
    fragment_compat,
    render_cached_download_button,
)
from services.forecasting import (
    LoadedProductionModel,
    install_uploaded_hgb_model,
)
from ui.components import (
    render_business_interpretation_grid,
    render_card_head,
    render_kpi_card,
    render_status_banner,
)
from ui.styles import configure_altair


@fragment_compat
def _render_weekly_accuracy_card(by_week: pd.DataFrame, overall: Dict[str, Any]) -> None:
    with st.container(border=True):
        mh1, mh2 = st.columns([1.45, 1.0])
        with mh1:
            render_card_head(
                "Diễn biến sai lệch dự báo qua từng tuần",
                "Theo dõi độ ổn định của kết quả dự báo so với thực tế bán hàng từng tuần",
            )
        with mh2:
            metric_choice = st.selectbox(
                "Chỉ số theo dõi",
                ["Sai số trung bình (sp)", "Tỷ lệ sai số (%)", "Độ lệch cao điểm (sp)"],
                index=0,
                label_visibility="collapsed",
            )

        if not by_week.empty:
            col_map = {
                "Sai số trung bình (sp)": "MAE",
                "Tỷ lệ sai số (%)": "WAPE (%)",
                "Độ lệch cao điểm (sp)": "RMSE",
            }
            y_col = col_map[metric_choice]
            chart_df = by_week.copy()
            line_ch = (
                alt.Chart(chart_df)
                .mark_line(color=ACCENT, strokeWidth=2.2, point=alt.OverlayMarkDef(color=ACCENT, size=48))
                .encode(
                    x=alt.X("WeekStart:T", title=None, axis=alt.Axis(format="%d/%m")),
                    y=alt.Y(f"{y_col}:Q", title=metric_choice, scale=alt.Scale(zero=True)),
                    tooltip=[
                        alt.Tooltip("Tuần:N", title="Tuần"),
                        alt.Tooltip("MAE:Q", title="Sai số TB (sp)", format=".2f"),
                        alt.Tooltip("RMSE:Q", title="Độ lệch cao điểm", format=".2f"),
                        alt.Tooltip("WAPE (%):Q", title="Tỷ lệ sai số (%)", format=".1f"),
                        alt.Tooltip("R2:Q", title="Mức độ khớp (R²)", format=".3f"),
                        alt.Tooltip("Số mẫu:Q", title="Lượt đánh giá", format=","),
                    ],
                )
            )
            layers = [line_ch]
            if y_col == "MAE" and overall["mae"] > 0:
                thresh = round(1.25 * overall["mae"], 2)
                t_df = pd.DataFrame({"y": [thresh], "txt": [f"Ngưỡng cảnh báo ({thresh:.2f} sp)"]})
                layers.append(
                    alt.Chart(t_df).mark_rule(color=SEMANTIC_WARN, strokeDash=[4, 4], strokeWidth=1.3).encode(y="y:Q")
                )
                layers.append(
                    alt.Chart(t_df)
                    .mark_text(align="left", dx=6, dy=-6, font="IBM Plex Mono", fontSize=10, color=SEMANTIC_WARN)
                    .encode(x=alt.value(4), y="y:Q", text="txt:N")
                )
            elif y_col == "WAPE (%)":
                t_df = pd.DataFrame({"y": [40.0], "txt": ["Ngưỡng cho phép (40%)"]})
                layers.append(
                    alt.Chart(t_df).mark_rule(color=SEMANTIC_WARN, strokeDash=[4, 4], strokeWidth=1.3).encode(y="y:Q")
                )
                layers.append(
                    alt.Chart(t_df)
                    .mark_text(align="left", dx=6, dy=-6, font="IBM Plex Mono", fontSize=10, color=SEMANTIC_WARN)
                    .encode(x=alt.value(4), y="y:Q", text="txt:N")
                )
            st.altair_chart(configure_altair(alt.layer(*layers).properties(height=300)), use_container_width=True)
        else:
            st.info("Chưa đủ số tuần lịch sử để vẽ biểu đồ theo dõi.")


def render_monitoring_tab(
    perf: Dict[str, Any],
    prod_model: LoadedProductionModel,
    on_model_updated: Optional[Callable[[], None]] = None,
) -> None:
    overall = perf["overall"]
    by_week: pd.DataFrame = perf["by_week"]
    by_subcat: pd.DataFrame = perf["by_subcategory"]

    render_status_banner(perf["is_degraded"], perf["alert_message"])

    # [ROW 1]: 4 Business-Friendly Accuracy Cards (with standard metric names in parentheses)
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        render_kpi_card(
            label="Sai số trung bình mỗi tuần (MAE)",
            value=f"{overall['mae']:.2f} sp",
            delta=f"Kiểm tra trên {overall['n']:,} lượt bán theo tuần",
            value_accent=True,
        )
    with m2:
        render_kpi_card(
            label="Độ lệch các tuần cao điểm (RMSE)",
            value=f"{overall['rmse']:.2f} sp",
            delta="Cho thấy mức chênh lệch ở những tuần bán mạnh",
        )
    with m3:
        wape = float(overall["wape_pct"])
        render_kpi_card(
            label="Tỷ lệ sai số tổng (WAPE)",
            value=f"{wape:.1f}%",
            delta="Đang đạt mức tin cậy (dưới 40%)" if wape <= 40.0 else "Vượt ngưỡng 40% — nên cập nhật tệp dự báo mới",
            delta_tone="pos" if wape <= 40.0 else "neg",
        )
    with m4:
        r2 = float(overall["r2"])
        render_kpi_card(
            label="Mức độ khớp thực tế (R²)",
            value=f"{r2:.3f}",
            delta=perf["source_note"],
            delta_tone="pos" if r2 >= 0.5 else ("warn" if r2 >= 0 else "neg"),
        )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    # [ROW 2]: Weekly Accuracy Trend (Left) + UC-07.1 Model File Update (Right)
    mon_l, mon_r = st.columns([2.0, 1.0], gap="medium")

    with mon_l:
        _render_weekly_accuracy_card(by_week=by_week, overall=overall)

    with mon_r:
        with st.container(border=True):
            render_card_head(
                "Cập nhật tệp dự báo mới",
                "Nạp trực tiếp tệp dự báo đã chuẩn bị sẵn từ bộ phận kỹ thuật",
            )
            mode_txt = (
                "Phiên bản đầy đủ (chính thức)"
                if prod_model.recovered_release_dir is not None
                else "Phiên bản tích hợp sẵn"
            )
            info_html = (
                f'<div class="summary-kv"><span class="summary-k">Bộ dự báo đang dùng</span><span class="summary-v">{html.escape(prod_model.display_name)}</span></div>'
                f'<div class="summary-kv"><span class="summary-k">Tệp đang áp dụng</span><span class="summary-v">{html.escape(prod_model.filename)}</span></div>'
                f'<div class="summary-kv"><span class="summary-k">Trạng thái</span><span class="summary-v">{html.escape(mode_txt)}</span></div>'
            )
            st.markdown(info_html, unsafe_allow_html=True)

            uploaded_model = st.file_uploader(
                "Chọn tệp dự báo mới (.joblib)",
                type=["joblib", "pkl"],
                key="hgb_model_upload",
                help="Chọn tệp mô hình HGB đã huấn luyện sẵn để hệ thống chạy trực tiếp ngay",
            )
            apply_btn = st.button(
                "Áp dụng tệp dự báo mới",
                type="primary",
                use_container_width=True,
                disabled=uploaded_model is None,
            )
            if apply_btn and uploaded_model is not None:
                try:
                    saved_name, msg = install_uploaded_hgb_model(
                        uploaded_model.name, uploaded_model.getvalue(), MODELS_DIR
                    )
                    st.session_state["active_model_override"] = saved_name
                    st.session_state["model_update_msg"] = msg
                    if on_model_updated is not None:
                        on_model_updated()
                    else:
                        clear_model_caches()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Không thể áp dụng tệp dự báo: {exc}")

            if st.session_state.get("model_update_msg"):
                st.success(st.session_state["model_update_msg"])

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    # [ROW 3]: Error Breakdown by Category
    with st.container(border=True):
        bh1, bh2 = st.columns([1.6, 1.0])
        with bh1:
            render_card_head(
                "Độ chính xác dự báo theo từng ngành hàng",
                "So sánh mức độ chính xác của kết quả dự báo trên từng nhóm sản phẩm đang kinh doanh",
            )
        with bh2:
            if not by_subcat.empty:
                render_cached_download_button(
                    label="Tải báo cáo độ chính xác (CSV)",
                    cache_key=(
                        "monitoring_subcat_csv",
                        prod_model.filename,
                        overall["n"],
                        overall["mae"],
                        len(by_subcat),
                    ),
                    build_fn=lambda: by_subcat.to_csv(index=False).encode("utf-8-sig"),
                    file_name="do_chinh_xac_du_bao_theo_nganh_hang.csv",
                    mime="text/csv",
                    button_type="secondary",
                    use_container_width=True,
                )

        if not by_subcat.empty:
            st.dataframe(
                by_subcat,
                use_container_width=True,
                hide_index=True,
                height=300,
                column_config={
                    "Lượt đánh giá": st.column_config.NumberColumn(format="%,d"),
                    "Sai số TB (sp)": st.column_config.NumberColumn(format="%.2f"),
                    "Độ lệch cao điểm": st.column_config.NumberColumn(format="%.2f"),
                    "Tỷ lệ sai số (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Mức độ khớp (R²)": st.column_config.NumberColumn(format="%.3f"),
                },
            )
        else:
            st.info("Chưa có dữ liệu đối chiếu theo ngành hàng.")

    bench_df, bench_meta = cached_official_report_benchmark()
    if not bench_df.empty:
        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            cohort_str = bench_meta.get("cohort_label", "Tập kiểm thử chung 190 đặc trưng") if bench_meta else ""
            rel_str = bench_meta.get("release_id", "") if bench_meta else ""
            sub_txt = (
                f"{cohort_str} · Phiên bản niêm phong {rel_str} — HGB đạt sai số thấp nhất trên tập kiểm thử chung và ổn định nhất qua 6 cửa sổ thời gian"
                if rel_str
                else f"{cohort_str} — HGB đạt sai số thấp nhất trên tập kiểm thử chung"
            )
            render_card_head(
                "Đối chiếu độ đo 4 mô hình khớp với báo cáo đồ án",
                sub_txt,
            )
            st.dataframe(
                bench_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Số mẫu kiểm thử": st.column_config.NumberColumn(format="%,d"),
                    "MAE (sp)": st.column_config.NumberColumn(format="%.3f"),
                    "RMSE (sp)": st.column_config.NumberColumn(format="%.3f"),
                    "WAPE (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "Độ lệch (Bias)": st.column_config.NumberColumn(format="%+.3f"),
                },
            )

            hgb_rows = bench_df[bench_df["Mô hình"] == "HGB"]
            ma4_rows = bench_df[bench_df["Mô hình"] == "MA4"]
            hgb_mae = float(hgb_rows["MAE (sp)"].iloc[0]) if not hgb_rows.empty else overall["mae"]
            hgb_wape = float(hgb_rows["WAPE (%)"].iloc[0]) if not hgb_rows.empty else overall["wape_pct"]
            ma4_mae = float(ma4_rows["MAE (sp)"].iloc[0]) if not ma4_rows.empty else 0.0
            gain_pct = ((ma4_mae - hgb_mae) / ma4_mae * 100.0) if ma4_mae > 0 else 0.0
            n_test = int(hgb_rows["Số mẫu kiểm thử"].iloc[0]) if not hgb_rows.empty else overall["n"]

            st.markdown('<div class="sub-gap"></div>', unsafe_allow_html=True)
            render_business_interpretation_grid(
                [
                    (
                        "accent",
                        "Ý nghĩa độ đo trong vận hành",
                        (
                            f"Sai số trung bình đạt {overall['mae']:.2f} sp/SKU/tuần trên tập kiểm định "
                            f"và {hgb_mae:.3f} sp (WAPE {hgb_wape:.2f}%) trên {n_test:,} mẫu kiểm thử chung. "
                            "Mức sai số dưới 3 sản phẩm/tuần phù hợp để lập kế hoạch nhập hàng và đặt tồn kho an toàn."
                        ),
                    ),
                    (
                        "pos",
                        "Cơ sở chọn mô hình HGB làm bản chính thức",
                        (
                            f"Trên cùng 190 đặc trưng, HGB giảm {gain_pct:.1f}% MAE so với baseline MA4 "
                            f"({ma4_mae:.3f} → {hgb_mae:.3f} sp) và thắng 5/6 cửa sổ rolling-origin "
                            "(mean MAE 2,505 ± 0,056), hạn chế hụt hàng tốt hơn ở nhóm SKU bán chạy."
                        ),
                    ),
                    (
                        "warn",
                        "Quy tắc giám sát và tái huấn luyện",
                        (
                            "Độ đo trên là kết quả kiểm chứng lịch sử; dự báo tuần mới chỉ tính sai số thực tế "
                            "sau khi phát sinh bán hàng. Kích hoạt rà soát khi PSI > 0,25, tỷ lệ thiếu > 20% "
                            "hoặc MAE tuần mới vượt 1,25 lần mức kiểm định."
                        ),
                    ),
                ],
                footnote="Mô hình đang phục vụ sử dụng bộ trọng số đã huấn luyện và khóa hợp đồng 190 đặc trưng từ pipeline; không tự động huấn luyện lại hoặc ghi đè bản chính thức trên giao diện.",
            )
