"""Reusable formatting helpers and zero-indentation HTML UI components (/unslop)."""

from __future__ import annotations

import html
from typing import Dict, List, Optional, Tuple

import streamlit as st

from db.etl import BRONZE_TABLE_SPECS, BronzeSourceBundle
from db.queries import WarehouseStatus


def fmt_int(v: float) -> str:
    return f"{int(round(v)):,}"


def fmt_qty(v: float) -> str:
    if abs(v - round(v)) < 0.05:
        return f"{int(round(v)):,}"
    return f"{v:,.1f}"


def fmt_money_compact(v: float) -> str:
    abs_v = abs(v)
    sign = "-" if v < 0 else ""
    if abs_v >= 1_000_000_000:
        return f"{sign}{abs_v / 1_000_000_000:.2f}B"
    if abs_v >= 1_000_000:
        return f"{sign}{abs_v / 1_000_000:.2f}M"
    if abs_v >= 10_000:
        return f"{sign}{abs_v / 1_000:.1f}K"
    return f"{sign}{abs_v:,.0f}"


def render_brand() -> None:
    brand_html = (
        '<div class="brand-row">'
        '<div class="brand-mark">'
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/>'
        '</svg>'
        '</div>'
        '<div>'
        '<div class="brand-name">DemandOps</div>'
        '<div class="brand-sub">Quản trị bán hàng & tồn kho</div>'
        '</div>'
        '</div>'
    )
    st.markdown(brand_html, unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str,
    delta: str,
    delta_tone: str = "",
    value_accent: bool = False,
) -> None:
    val_cls = "kpi-value accent" if value_accent else "kpi-value"
    delta_cls = f"kpi-delta {delta_tone}".strip()
    card_html = (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="{val_cls}">{html.escape(value)}</div>'
        f'<div class="{delta_cls}">{html.escape(delta)}</div>'
        f'</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_card_head(title: str, subtitle: str = "") -> None:
    sub_html = f'<div class="card-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="card-head"><div class="card-title">{html.escape(title)}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_status_banner(is_degraded: bool, message: str) -> None:
    cls = "warn" if is_degraded else "ok"
    dot_cls = "dot-warn" if is_degraded else "dot-pos"
    banner_html = (
        f'<div class="status-banner {cls}">'
        f'<span class="dot {dot_cls}"></span>'
        f'<span>{html.escape(message)}</span>'
        '</div>'
    )
    st.markdown(banner_html, unsafe_allow_html=True)


def render_dq_gate_summary(dq_counts: Dict[str, int]) -> None:
    """UC-06.1: Compact summary of automatic DQ Gate checks right after data ingestion."""
    raw_r = dq_counts.get("raw_rows", 0)
    clean_r = dq_counts.get("clean_rows", 0)
    dedup_r = dq_counts.get("dedup_removed", 0)
    cancel_r = dq_counts.get("cancelled_removed", 0)
    bad_r = dq_counts.get("invalid_date_removed", 0) + dq_counts.get("invalid_qty_removed", 0)
    dq_html = (
        '<div class="dq-box">'
        '<div class="dq-title">Đã kiểm tra và lưu dữ liệu</div>'
        f'<div>Đầu vào: <span class="mono">{raw_r:,}</span> dòng · Hợp lệ: <span class="mono">{clean_r:,}</span> dòng</div>'
        f'<div>Đã loại bỏ: <span class="mono">{dedup_r:,}</span> trùng · <span class="mono">{cancel_r:,}</span> đơn hủy · <span class="mono">{bad_r:,}</span> lỗi</div>'
        '</div>'
    )
    st.markdown(dq_html, unsafe_allow_html=True)


def render_sidebar_meta(model_name: str, model_file: str, dw_status: WarehouseStatus) -> None:
    status_txt = (
        f"{dw_status.database} (Đã kết nối)" if dw_status.has_data else f"{dw_status.database} (Chưa có dữ liệu)"
    )
    hist_txt = (
        f"{dw_status.n_weeks} tuần · {dw_status.sales_rows:,} bản ghi"
        if dw_status.has_data
        else "Chờ nạp tệp CSV"
    )
    meta_html = (
        '<div class="sidebar-meta-card">'
        '<div class="sidebar-meta-item">'
        '<div class="sidebar-meta-label">Bộ dự báo đang dùng</div>'
        f'<div class="sidebar-meta-val">{html.escape(model_name)}</div>'
        '</div>'
        '<div class="sidebar-meta-item">'
        '<div class="sidebar-meta-label">Tệp cấu hình dự báo</div>'
        f'<div class="sidebar-meta-val">{html.escape(model_file)}</div>'
        '</div>'
        '<div class="sidebar-meta-item">'
        '<div class="sidebar-meta-label">Cơ sở dữ liệu</div>'
        f'<div class="sidebar-meta-val">{html.escape(status_txt)}</div>'
        '</div>'
        '<div class="sidebar-meta-item">'
        '<div class="sidebar-meta-label">Lịch sử bán hàng</div>'
        f'<div class="sidebar-meta-val">{html.escape(hist_txt)}</div>'
        '</div>'
        '</div>'
    )
    st.markdown(meta_html, unsafe_allow_html=True)


def render_topbar(
    forecast_week: str,
    horizon_weeks: int,
    dw_status: WarehouseStatus,
    model_name: str,
    wape_pct: float,
) -> None:
    horizon_label = "1 tuần tới (7 ngày)" if horizon_weeks == 1 else "4 tuần tới (28 ngày)"
    topbar_html = (
        '<div class="z-topbar">'
        '<div>'
        f'<h1 class="z-page-title">Kế hoạch bán hàng & dự báo tuần {html.escape(forecast_week)}</h1>'
        f'<div class="z-page-sub">{dw_status.n_skus:,} mặt hàng · {dw_status.n_locations} điểm bán / kho · {dw_status.n_channels} kênh bán · Kỳ dữ liệu {html.escape(dw_status.date_min)} – {html.escape(dw_status.date_max)}</div>'
        '</div>'
        '<div class="z-meta-strip">'
        f'<span class="meta-tag"><span class="dot dot-accent"></span>{html.escape(model_name)} · {html.escape(horizon_label)}</span>'
        f'<span class="meta-tag"><span class="dot {"dot-pos" if wape_pct <= 40 else "dot-warn"}"></span>Tỷ lệ sai số: {wape_pct:.1f}%</span>'
        f'<span class="meta-tag"><span class="dot dot-muted"></span>Dữ liệu: {dw_status.sales_rows:,} bản ghi</span>'
        '</div>'
        '</div>'
    )
    st.markdown(topbar_html, unsafe_allow_html=True)


FRIENDLY_SOURCE_LABELS = {
    "sales_orders": "Đơn hàng (SalesOrders)",
    "sales_order_lines": "Chi tiết bán (SalesOrderLines)",
    "products": "Sản phẩm (Products)",
    "product_variants": "Biến thể (ProductVariants)",
    "subcategories": "Ngành hàng (Subcategories)",
    "inventory_balances": "Tồn kho (InventoryBalances)",
    "inventory_movements": "Xuất nhập kho (Movements)",
}


def render_bronze_checklist(bundle: BronzeSourceBundle) -> None:
    """Render compact 7-file detection status in the sidebar (zero leading spaces)."""
    rows = []
    has_prejoined = "prejoined_sales" in bundle.tables
    for key, label, required in BRONZE_TABLE_SPECS:
        matched = key in bundle.tables or (required and has_prejoined)
        disp_label = FRIENDLY_SOURCE_LABELS.get(key, label)
        if matched:
            dot_cls = "dot-pos"
            tag_cls = "ingest-tag ok"
            tag_txt = "Đã nhận"
        elif required:
            dot_cls = "dot-warn"
            tag_cls = "ingest-tag req"
            tag_txt = "Bắt buộc"
        else:
            dot_cls = "dot-muted"
            tag_cls = "ingest-tag"
            tag_txt = "Tùy chọn"
        rows.append(
            '<div class="ingest-row">'
            f'<span class="ingest-name"><span class="dot {dot_cls}"></span>{html.escape(disp_label)}</span>'
            f'<span class="{tag_cls}">{tag_txt}</span>'
            '</div>'
        )
    st.markdown(f'<div class="ingest-list">{"".join(rows)}</div>', unsafe_allow_html=True)


def render_empty_warehouse_state(model_name: str, database_name: str) -> None:
    header_html = (
        '<div class="z-topbar">'
        '<div>'
        '<h1 class="z-page-title">Kế hoạch bán hàng & dự báo nhu cầu</h1>'
        '<div class="z-page-sub">Kết nối trực tiếp với kho dữ liệu SQL Server doanh nghiệp</div>'
        '</div>'
        '<div class="z-meta-strip">'
        f'<span class="meta-tag"><span class="dot dot-muted"></span>Kho {html.escape(database_name)}: Chưa có dữ liệu</span>'
        f'<span class="meta-tag"><span class="dot dot-accent"></span>Mô hình: {html.escape(model_name)}</span>'
        '</div>'
        '</div>'
    )
    st.markdown(header_html, unsafe_allow_html=True)

    empty_html = (
        '<div class="empty-state">'
        '<div class="empty-title">Chưa có dữ liệu kinh doanh trong hệ thống</div>'
        '<div class="empty-desc">'
        'Để bắt đầu xem báo cáo và dự báo bán hàng, hãy chọn các tệp dữ liệu bán hàng và tồn kho (.csv hoặc tệp nén .zip) ở thanh bên trái, '
        'sau đó nhấn <strong>Kiểm tra và lưu dữ liệu</strong>. Từ các lần mở sau, hệ thống sẽ tự hiển thị dữ liệu đã lưu.'
        '</div>'
        '</div>'
    )
    st.markdown(empty_html, unsafe_allow_html=True)


def render_business_interpretation_grid(
    items: List[Tuple[str, str, str]],
    footnote: Optional[str] = None,
    columns: int = 3,
) -> None:
    """
    Render a quiet 2- or 3-column business interpretation block using the 6px status-dot signature.
    Each item is (dot_tone, heading, body_text) where dot_tone in {'accent','pos','warn','neg','muted'}.
    """
    cls = "insight-grid cols-2" if columns == 2 else "insight-grid"
    blocks: List[str] = []
    for tone, title, body in items:
        dot_cls = f"dot-{tone}" if tone in ("accent", "pos", "warn", "neg", "muted") else "dot-muted"
        blocks.append(
            '<div class="insight-item">'
            f'<div class="insight-head"><span class="dot {dot_cls}"></span><span>{html.escape(title)}</span></div>'
            f'<div class="insight-body">{html.escape(body)}</div>'
            '</div>'
        )
    foot_html = f'<div class="insight-foot">{html.escape(footnote)}</div>' if footnote else ""
    st.markdown(f'<div class="{cls}">{"".join(blocks)}</div>{foot_html}', unsafe_allow_html=True)


def render_workflow_topbar(
    run_id: str,
    mode: str,
    champion: str,
    unknown_rows: int,
    release_label: Optional[str] = None,
    official_family: Optional[str] = None,
) -> None:
    """Shared Slate-Paper topbar for Flow 1 (Pipeline training & verification view)."""
    if official_family:
        primary_tag = (
            f'<span class="meta-tag"><span class="dot dot-accent"></span>'
            f'Champion chính thức: {html.escape(official_family)}</span>'
        )
        secondary_tag = (
            f'<span class="meta-tag"><span class="dot dot-pos"></span>{html.escape(release_label)}</span>'
            if release_label
            else f'<span class="meta-tag"><span class="dot dot-muted"></span>Validation 1 kỳ (Chặng 1): {html.escape(champion)}</span>'
        )
    else:
        primary_tag = (
            f'<span class="meta-tag"><span class="dot dot-accent"></span>'
            f'Validation 1 kỳ: {html.escape(champion)}</span>'
        )
        secondary_tag = (
            f'<span class="meta-tag"><span class="dot dot-pos"></span>{html.escape(release_label)}</span>'
            if release_label
            else ""
        )
    topbar_html = (
        '<div class="z-topbar">'
        '<div>'
        '<h1 class="z-page-title">Pipeline huấn luyện, chất lượng dữ liệu & kiểm chứng</h1>'
        f'<div class="z-page-sub">Lần chạy {html.escape(run_id)} · Chế độ {html.escape(mode)} · {unknown_rows:,} SKU–tuần chưa xác minh được giữ nguyên NA</div>'
        '</div>'
        '<div class="z-meta-strip">'
        f'{primary_tag}'
        f'{secondary_tag}'
        '</div>'
        '</div>'
    )
    st.markdown(topbar_html, unsafe_allow_html=True)
