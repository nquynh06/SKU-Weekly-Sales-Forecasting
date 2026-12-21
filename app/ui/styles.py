"""Global Slate-Paper Enterprise CSS tokens and Altair chart styling (/unslop)."""

from __future__ import annotations

import altair as alt
import streamlit as st

CUSTOM_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
    --bg: #F8FAFC;
    --card: #FFFFFF;
    --raised: #F1F5F9;
    --hairline: rgba(15, 23, 42, 0.08);
    --hairline-strong: rgba(15, 23, 42, 0.14);
    --text-1: #0F172A;
    --text-2: #475569;
    --text-3: #64748B;
    --accent: #1D4ED8;
    --accent-hover: #1E40AF;
    --accent-soft: #EFF6FF;
    --pos: #15803D;
    --pos-soft: #F0FDF4;
    --warn: #B45309;
    --warn-soft: #FFFBEB;
    --neg: #B91C1C;
    --neg-soft: #FEF2F2;
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
}

html, body, [class*="css"], .stApp {
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-1);
    background-color: var(--bg);
    -webkit-font-smoothing: antialiased;
}

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
div[data-testid="stDeployButton"] { display: none; }
header[data-testid="stHeader"] { background: transparent; height: 1.5rem; }

.block-container {
    padding-top: 20px;
    padding-bottom: 48px;
    padding-left: 32px;
    padding-right: 32px;
    max-width: 1480px;
}

section[data-testid="stSidebar"] {
    background-color: var(--card);
    border-right: 1px solid var(--hairline);
    min-width: 296px !important;
    width: 296px !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 20px;
    padding-left: 16px;
    padding-right: 16px;
}

/* Override Streamlit 1.67 default red widget chrome -> Cobalt accent */
div[data-testid="stRadio"] [aria-checked="true"] > div:first-child,
div[data-testid="stRadio"] div[style*="rgb(255, 75, 75)"],
div[data-testid="stSlider"] div[role="slider"],
div[data-testid="stSlider"] div[style*="rgb(255, 75, 75)"],
div[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div:nth-child(2) {
    background-color: var(--accent) !important;
    border-color: var(--accent) !important;
}
div[data-testid="stSlider"] div[data-testid="stSliderThumbValue"] {
    color: var(--accent) !important;
    font-family: 'IBM Plex Mono', monospace !important;
}
label[data-baseweb="checkbox"] input:checked + div,
div[data-testid="stCheckbox"] [aria-checked="true"],
div[data-testid="stToggle"] [aria-checked="true"] {
    background-color: var(--accent) !important;
    border-color: var(--accent) !important;
}
[data-baseweb="tag"],
span[data-baseweb="tag"],
section[data-testid="stSidebar"] [data-baseweb="tag"] {
    background-color: var(--raised) !important;
    color: var(--text-1) !important;
    border: 1px solid var(--hairline-strong) !important;
    border-radius: 6px !important;
    font-size: 12px !important;
}
[data-baseweb="tag"] span,
span[data-baseweb="tag"] span { color: var(--text-1) !important; }
[data-baseweb="tag"] svg,
span[data-baseweb="tag"] svg { fill: var(--text-3) !important; color: var(--text-3) !important; }

/* Brand header */
.brand-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding-bottom: 16px;
    margin-bottom: 16px;
    border-bottom: 1px solid var(--hairline);
}
.brand-mark {
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background-color: var(--text-1);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.brand-name { font-size: 16px; font-weight: 600; line-height: 1.1; color: var(--text-1); }
.brand-sub { font-size: 12px; font-weight: 400; color: var(--text-3); margin-top: 2px; }

.sidebar-section {
    font-size: 12px;
    font-weight: 500;
    color: var(--text-3);
    margin-top: 20px;
    margin-bottom: 8px;
}

.sidebar-meta-card {
    margin-top: 20px;
    padding: 12px;
    background-color: var(--raised);
    border: 1px solid var(--hairline);
    border-radius: 10px;
    font-size: 12px;
    color: var(--text-2);
}
.sidebar-meta-item {
    padding: 5px 0;
    border-bottom: 1px solid rgba(15, 23, 42, 0.06);
}
.sidebar-meta-item:last-child { border-bottom: none; padding-bottom: 0; }
.sidebar-meta-label { font-size: 11px; color: var(--text-3); line-height: 1.3; }
.sidebar-meta-val {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 12px;
    font-weight: 500;
    color: var(--text-1);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    margin-top: 2px;
}
.mono { font-family: 'IBM Plex Mono', monospace; font-variant-numeric: tabular-nums; }

/* Z-Pattern Top Bar */
.z-topbar {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 16px;
    padding-bottom: 16px;
    margin-bottom: 16px;
    border-bottom: 1px solid var(--hairline);
}
.z-page-title {
    font-size: 26px;
    font-weight: 500;
    line-height: 1.18;
    letter-spacing: -0.015em;
    color: var(--text-1);
    margin: 0;
}
.z-page-sub { font-size: 13px; font-weight: 400; color: var(--text-2); margin-top: 6px; }
.z-meta-strip { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }
.meta-tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 10px;
    border-radius: 8px;
    background-color: var(--card);
    border: 1px solid var(--hairline);
    font-size: 12px;
    font-weight: 400;
    color: var(--text-2);
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
}

.dot { width: 6px; height: 6px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
.dot-accent { background-color: var(--accent); }
.dot-pos    { background-color: var(--pos); }
.dot-warn   { background-color: var(--warn); }
.dot-neg    { background-color: var(--neg); }
.dot-muted  { background-color: var(--text-3); }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background-color: transparent;
    border-bottom: 1px solid var(--hairline);
    padding: 0 0 8px 0;
    margin-bottom: 20px;
}
.stTabs [data-baseweb="tab"] {
    height: 36px;
    padding: 0 16px;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 500;
    color: var(--text-2);
    background-color: transparent;
    border: 1px solid transparent;
    transition: background-color 150ms var(--ease), color 150ms var(--ease), border-color 150ms var(--ease);
}
.stTabs [data-baseweb="tab"]:hover { background-color: var(--raised); color: var(--text-1); }
.stTabs [aria-selected="true"] {
    background-color: var(--card) !important;
    color: var(--text-1) !important;
    border: 1px solid var(--hairline-strong) !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { display: none; }

/* KPI Stat Cards */
.kpi-card {
    background-color: var(--card);
    border: 1px solid var(--hairline);
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.kpi-label { font-size: 13px; font-weight: 400; color: var(--text-2); line-height: 1.4; margin-bottom: 12px; }
.kpi-value {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 28px;
    font-weight: 500;
    line-height: 1.08;
    color: var(--text-1);
    margin-bottom: 10px;
}
.kpi-value.accent { color: var(--accent); }
.kpi-delta { font-size: 12px; font-weight: 400; color: var(--text-3); line-height: 1.4; font-variant-numeric: tabular-nums; }
.kpi-delta.pos  { color: var(--pos); }
.kpi-delta.warn { color: var(--warn); }
.kpi-delta.neg  { color: var(--neg); }

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--card);
    border: 1px solid var(--hairline) !important;
    border-radius: 12px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    padding: 20px;
}

.card-head { margin-bottom: 16px; }
.card-title { font-size: 15px; font-weight: 600; color: var(--text-1); line-height: 1.35; margin: 0; }
.card-sub { font-size: 13px; font-weight: 400; color: var(--text-3); margin-top: 4px; line-height: 1.45; }

/* Ranked Anomaly & Priority List */
.prio-list { display: flex; flex-direction: column; gap: 8px; }
.prio-row {
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 6px;
    padding: 10px 12px;
    border-radius: 8px;
    background-color: var(--bg);
    border: 1px solid var(--hairline);
}
.prio-sku {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12.5px;
    font-weight: 500;
    color: var(--text-1);
    display: flex;
    align-items: center;
    gap: 6px;
}
.prio-name {
    font-size: 12px;
    color: var(--text-2);
    margin-top: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 240px;
}
.prio-meta { font-size: 11.5px; color: var(--text-3); margin-top: 3px; font-variant-numeric: tabular-nums; }
.prio-po {
    text-align: right;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12.5px;
    font-weight: 500;
    color: var(--text-1);
    font-variant-numeric: tabular-nums;
}
.prio-po.pos { color: var(--pos); }
.prio-po.warn { color: var(--warn); }
.prio-po.neg { color: var(--neg); }
.prio-bar-track {
    grid-column: 1 / -1;
    height: 4px;
    border-radius: 4px;
    background-color: rgba(15, 23, 42, 0.08);
    overflow: hidden;
    margin-top: 2px;
}
.prio-bar-fill { height: 100%; border-radius: 4px; }

/* Ingestion Checklist & DQ Gate Summary */
.ingest-list { display: flex; flex-direction: column; gap: 4px; margin: 8px 0 12px 0; }
.ingest-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 5px 8px;
    border-radius: 6px;
    background-color: var(--bg);
    border: 1px solid var(--hairline);
    font-size: 11.5px;
    color: var(--text-2);
}
.ingest-name { display: inline-flex; align-items: center; gap: 6px; font-family: 'IBM Plex Mono', monospace; font-size: 11px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ingest-tag { font-size: 10.5px; color: var(--text-3); flex-shrink: 0; }
.ingest-tag.ok { color: var(--pos); font-weight: 500; }
.ingest-tag.req { color: var(--warn); }

.dq-box {
    margin-top: 10px;
    padding: 10px 12px;
    border-radius: 8px;
    background-color: var(--pos-soft);
    border: 1px solid rgba(21, 128, 61, 0.18);
    font-size: 11.5px;
    color: var(--text-2);
    line-height: 1.5;
}
.dq-title { font-weight: 600; color: var(--pos); margin-bottom: 4px; font-size: 12px; }

/* Status Banner (UC-07 Monitoring) */
.status-banner {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 12px 16px;
    border-radius: 10px;
    font-size: 13px;
    line-height: 1.45;
    margin-bottom: 16px;
}
.status-banner.ok {
    background-color: var(--pos-soft);
    border: 1px solid rgba(21, 128, 61, 0.2);
    color: var(--text-1);
}
.status-banner.warn {
    background-color: var(--warn-soft);
    border: 1px solid rgba(180, 83, 9, 0.25);
    color: var(--text-1);
}

.summary-kv {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding: 10px 0;
    border-bottom: 1px solid var(--hairline);
    font-size: 13px;
}
.summary-kv:last-of-type { border-bottom: none; margin-bottom: 12px; }
.summary-k { color: var(--text-2); }
.summary-v { font-family: 'IBM Plex Mono', monospace; font-variant-numeric: tabular-nums; font-weight: 500; color: var(--text-1); }

/* Empty state */
.empty-state {
    background-color: var(--card);
    border: 1px solid var(--hairline);
    border-radius: 12px;
    padding: 36px 28px;
    max-width: 680px;
    margin-top: 20px;
}
.empty-title { font-size: 17px; font-weight: 600; color: var(--text-1); margin-bottom: 8px; }
.empty-desc { font-size: 14px; color: var(--text-2); line-height: 1.6; }

/* Buttons & Inputs */
.stDownloadButton > button, .stButton > button {
    border-radius: 8px !important;
    height: 38px;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 0 16px !important;
    transition: background-color 150ms var(--ease), border-color 150ms var(--ease), color 150ms var(--ease);
}
.stDownloadButton > button[kind="primary"],
.stButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
    background-color: var(--accent) !important;
    border-color: var(--accent) !important;
    color: #FFFFFF !important;
}
.stDownloadButton > button[kind="primary"]:hover,
.stButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
    background-color: var(--accent-hover) !important;
    border-color: var(--accent-hover) !important;
}
.stDownloadButton > button[kind="secondary"],
.stButton > button[kind="secondary"],
button[data-testid="stBaseButton-secondary"] {
    background-color: var(--raised) !important;
    border: 1px solid var(--hairline-strong) !important;
    color: var(--text-1) !important;
}
.stDownloadButton > button[kind="secondary"]:hover,
.stButton > button[kind="secondary"]:hover,
button[data-testid="stBaseButton-secondary"]:hover {
    background-color: #E2E8F0 !important;
}

div[data-baseweb="select"] > div,
.stTextInput > div > div > input {
    border-radius: 8px !important;
    border-color: var(--hairline-strong) !important;
    background-color: var(--card) !important;
    font-size: 13px !important;
}
div[data-testid="stDataFrame"] { border: 1px solid var(--hairline); border-radius: 8px; overflow: hidden; }

.section-gap { height: 20px; }
.sub-gap { height: 10px; }

/* Quiet priority table & trade-off strip */
.run-summary-box {
    margin-top: 12px;
    padding: 12px;
    border-radius: 8px;
    background-color: var(--pos-soft);
    border: 1px solid rgba(21, 128, 61, 0.2);
    font-size: 12px;
    color: var(--text-1);
    line-height: 1.5;
}
.run-summary-title {
    font-weight: 600;
    color: var(--pos);
    margin-bottom: 4px;
}
.note-strip {
    padding: 12px 16px;
    border-radius: 10px;
    background-color: var(--raised);
    border: 1px solid var(--hairline);
    font-size: 12.5px;
    color: var(--text-2);
    line-height: 1.5;
    margin-top: 12px;
}
.tradeoff-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin: 12px 0 14px 0;
}
.tradeoff-cell {
    background-color: var(--bg);
    border: 1px solid var(--hairline);
    border-radius: 8px;
    padding: 10px 12px;
}
.tradeoff-k {
    font-size: 11px;
    color: var(--text-3);
    margin-bottom: 4px;
}
.tradeoff-v {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 15px;
    font-weight: 500;
    color: var(--text-1);
}
.tradeoff-v.accent { color: var(--accent); }
.tradeoff-v.pos { color: var(--pos); }
</style>"""


def inject_styles() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def configure_altair(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(strokeOpacity=0)
        .configure_axis(
            labelFont="IBM Plex Mono",
            labelFontSize=11,
            labelColor="#64748B",
            titleFont="IBM Plex Sans",
            titleFontSize=12,
            titleFontWeight=400,
            titleColor="#475569",
            gridColor="rgba(15, 23, 42, 0.06)",
            domainColor="rgba(15, 23, 42, 0.12)",
            tickColor="rgba(15, 23, 42, 0.12)",
        )
        .configure_legend(
            labelFont="IBM Plex Sans",
            labelFontSize=12,
            labelColor="#475569",
            title=None,
            orient="top",
        )
    )
