"""
Flow 1 — Pipeline huấn luyện, chất lượng dữ liệu & kiểm chứng (Unslopped Slate-Paper View).
Rendered inside `app/app.py` via `render_workflow_pipeline_view()` or standalone.
"""

from __future__ import annotations

import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import joblib
import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
PACKAGE_ROOT = ROOT / "demo/results/flow2"
PACKAGE_ARTIFACTS = PACKAGE_ROOT / "artifacts"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ACCENT
from services.cache import fragment_compat
from src.workflow.serving import history_from_transactions, predict_next
from ui.components import (
    fmt_int,
    fmt_money_compact,
    render_business_interpretation_grid,
    render_card_head,
    render_kpi_card,
    render_workflow_topbar,
)
from ui.styles import configure_altair, inject_styles


@st.cache_data(show_spinner=False)
def _read_csv_cached(run_path: str, name: str) -> pd.DataFrame:
    return pd.read_csv(Path(run_path) / name, dtype={"SKU_ID": "string", "sku_id": "string"})


@st.cache_data(show_spinner=False)
def _read_json_cached(path_str: str) -> Dict[str, Any]:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def _available_runs(local_base: Path, package_name: str) -> List[Path]:
    by_id = {
        p.name: p
        for p in local_base.glob("*")
        if p.is_dir() and (p / "verification.json").is_file()
    }
    package_base = PACKAGE_ARTIFACTS / package_name
    if package_base.is_dir():
        for p in package_base.glob("*"):
            if p.is_dir() and (p / "verification.json").is_file():
                by_id.setdefault(p.name, p)
    return [by_id[k] for k in sorted(by_id, reverse=True)]


def _bar_chart_mae(df: pd.DataFrame, x_col: str = "model", y_col: str = "mae", height: int = 260) -> alt.Chart:
    plot_df = df[[x_col, y_col]].dropna().copy()
    best_val = float(plot_df[y_col].min()) if not plot_df.empty else 0.0
    plot_df["is_best"] = (plot_df[y_col] - best_val).abs() < 1e-9
    ch = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusEnd=4, size=28)
        .encode(
            x=alt.X(f"{x_col}:N", sort="y", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{y_col}:Q", title="MAE (sp / tuần)", scale=alt.Scale(zero=True)),
            color=alt.condition(alt.datum.is_best, alt.value(ACCENT), alt.value("#CBD5E1")),
            tooltip=[
                alt.Tooltip(f"{x_col}:N", title="Mô hình"),
                alt.Tooltip(f"{y_col}:Q", title="MAE (sp)", format=".3f"),
            ],
        )
        .properties(height=height)
    )
    return configure_altair(ch)


def _newest_dir_since(parent: Path, min_name: str = "") -> Optional[Path]:
    if not parent.is_dir():
        return None
    dirs = [
        p
        for p in parent.iterdir()
        if p.is_dir() and p.name != "logs" and (not min_name or p.name >= min_name)
    ]
    if not dirs:
        return None
    return sorted(dirs, key=lambda p: p.name, reverse=True)[0]


def _read_json_live(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _read_log_tail(log_path: Path, max_lines: int = 12) -> Tuple[List[str], int, str]:
    """Read recent lines from the live terminal log and extract fine-grained baseline stage progress."""
    if not log_path.is_file():
        return [], 0, ""
    try:
        raw_text = log_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return [], 0, ""

    lines = [ln.rstrip() for ln in raw_text.splitlines() if ln.strip()]
    bronze_cnt = sum(1 for ln in lines if ln.strip().startswith("bronze "))
    sub_pct = 4
    sub_label = "Đang khởi tạo pipeline từ terminal"
    for ln in lines:
        s = ln.strip()
        if "[1-3]" in s:
            sub_pct = max(sub_pct, 8)
            sub_label = f"Đang nạp 27 CSV vào Delta Bronze ({bronze_cnt}/27 bảng)"
        elif s.startswith("bronze "):
            sub_pct = max(sub_pct, 8 + int(round(min(1.0, bronze_cnt / 27.0) * 14)))
            sub_label = f"Đang nạp 27 CSV vào Delta Bronze ({bronze_cnt}/27 bảng)"
        elif "[4]" in s:
            sub_pct = max(sub_pct, 26)
            sub_label = "Đang làm sạch giao dịch, đối soát & chia Train/Validation/Test"
        elif "[5]" in s:
            sub_pct = max(sub_pct, 36)
            sub_label = "Đang tạo đặc trưng, tăng cường tập Train & huấn luyện baseline"
        elif "[6]" in s:
            sub_pct = max(sub_pct, 44)
            sub_label = "Đang dựng Star Schema, suy luận & tạo báo cáo baseline"
        elif "[7]" in s:
            sub_pct = max(sub_pct, 48)
            sub_label = "Đã hoàn tất giai đoạn baseline"
    return lines[-max_lines:], sub_pct, sub_label


def _inspect_terminal_training_state(root: Path) -> Dict[str, Any]:
    """
    Inspect `artifacts/` written by a terminal `python -X utf8 -m src.workflow run`
    to build a real-time progress percentage, 8-stage status list, and live log tail.
    """
    artifacts = root / "artifacts"
    e2e_dir = _newest_dir_since(artifacts / "end_to_end")
    if e2e_dir is None:
        return {
            "has_run": False,
            "is_running": False,
            "pct": 0,
            "run_id": "",
            "mode": "",
            "stage_text": "Sẵn sàng theo dõi — chạy `python -X utf8 -m src.workflow run` trên terminal để bắt đầu",
            "stages": [],
            "log_tail": [],
            "elapsed_txt": "",
        }

    e2e_id = e2e_dir.name
    e2e_manifest = _read_json_live(e2e_dir / "manifest.json")
    e2e_status = str(e2e_manifest.get("status", "unknown"))
    mode = str(e2e_manifest.get("mode", "full"))
    is_smoke = mode == "smoke"

    log_path = Path(e2e_manifest.get("execution_log", "")) if e2e_manifest.get("execution_log") else (
        artifacts / "end_to_end" / "logs" / f"{e2e_id}.log"
    )
    if not log_path.is_file():
        log_path = artifacts / "end_to_end" / "logs" / f"{e2e_id}.log"
    log_tail, base_sub_pct, base_sub_label = _read_log_tail(log_path)

    elapsed_txt = ""
    started_iso = e2e_manifest.get("started_utc")
    if started_iso and e2e_status == "running":
        try:
            started_dt = datetime.fromisoformat(str(started_iso))
            if started_dt.tzinfo is None:
                started_dt = started_dt.replace(tzinfo=timezone.utc)
            sec = max(0, int((datetime.now(timezone.utc) - started_dt).total_seconds()))
            mm, ss = divmod(sec, 60)
            elapsed_txt = f"{mm:02d}:{ss:02d}"
        except Exception:
            elapsed_txt = ""

    e2e_done = e2e_status == "completed" or (e2e_dir / "verification.json").is_file()

    if is_smoke:
        if e2e_done:
            pct, stage_text, is_running = 100, "Đã hoàn tất chạy nhanh kiểm thử (smoke)", False
            stages = [
                ("1. Nạp Bronze & làm sạch", "done"),
                ("2. Đặc trưng & huấn luyện nhanh", "done"),
                ("3. Dựng Star Schema & báo cáo", "done"),
                ("4. Kiểm chứng artifact", "done"),
            ]
        else:
            pct = min(95, max(5, int(round(base_sub_pct * 2.0))))
            stage_text = base_sub_label
            is_running = True
            stages = [
                ("1. Nạp Bronze & làm sạch", "done" if base_sub_pct >= 26 else "running"),
                ("2. Đặc trưng & huấn luyện nhanh", "done" if base_sub_pct >= 44 else ("running" if base_sub_pct >= 26 else "pending")),
                ("3. Dựng Star Schema & báo cáo", "done" if base_sub_pct >= 48 else ("running" if base_sub_pct >= 44 else "pending")),
                ("4. Kiểm chứng artifact", "running" if base_sub_pct >= 48 else "pending"),
            ]
        return {
            "has_run": True,
            "is_running": is_running,
            "pct": pct,
            "run_id": e2e_id,
            "mode": mode,
            "stage_text": stage_text,
            "stages": stages,
            "log_tail": log_tail,
            "elapsed_txt": elapsed_txt,
        }

    # Full 8-stage pipeline tracking from terminal artifacts
    mw_dir = _newest_dir_since(artifacts / "missing_weeks", e2e_id)
    fm_dir = _newest_dir_since(artifacts / "four_models", e2e_id)
    st_dir = _newest_dir_since(artifacts / "model_stability_selection", e2e_id)
    ch_dir = _newest_dir_since(artifacts / "stability_champions", e2e_id)
    cp_dir = _newest_dir_since(artifacts / "completed_project", e2e_id)
    lm_dir = _newest_dir_since(artifacts / "limitations_completed", e2e_id)
    qa_dir = _newest_dir_since(artifacts / "quality_assessment", e2e_id)

    mw_done = bool(mw_dir and (mw_dir / "verification.json").is_file())
    fm_done = bool(fm_dir and (fm_dir / "verification.json").is_file())
    st_done = bool(st_dir and (st_dir / "REPORT.md").is_file())
    ch_done = bool(ch_dir and (ch_dir / "champion.joblib").is_file())
    cp_done = bool(cp_dir and (cp_dir / "verification.json").is_file())
    lm_done = bool(lm_dir and (lm_dir / "verification.json").is_file())
    qa_done = bool(qa_dir and (qa_dir / "REPORT.md").is_file())

    def _state(started: bool, done: bool, prev_done: bool) -> str:
        if done:
            return "done"
        if started or prev_done:
            return "running"
        return "pending"

    if not e2e_done:
        pct = base_sub_pct
        stage_text = f"Chặng 1/8 · {base_sub_label}"
        is_running = e2e_status == "running"
    elif not mw_done:
        pct = 56 if mw_dir else 50
        stage_text = "Chặng 2/8 · Đang chạy thí nghiệm bù lịch sử tuần thiếu (missing_weeks)"
        is_running = True
    elif not fm_done:
        pct = 68 if fm_dir else 62
        stage_text = "Chặng 3/8 · Đang huấn luyện & so sánh 4 mô hình (MA4 · RF · HGB · TabM)"
        is_running = True
    elif not st_done:
        pct = 78 if st_dir else 74
        stage_text = "Chặng 4/8 · Đang kiểm tra ổn định 6 cửa sổ rolling-origin"
        is_running = True
    elif not ch_done:
        pct = 86 if ch_dir else 83
        stage_text = "Chặng 5/8 · Đang refit mô hình HGB chính thức trên 190 đặc trưng"
        is_running = True
    elif not cp_done:
        pct = 92 if cp_dir else 89
        stage_text = "Chặng 6/8 · Đang đóng gói & kiểm chứng release (completed_project)"
        is_running = True
    elif not lm_done:
        pct = 96 if lm_dir else 94
        stage_text = "Chặng 7/8 · Đang đối soát nguồn, kịch bản chi phí SKU & AccTEMPO phụ"
        is_running = True
    elif not qa_done:
        pct = 98
        stage_text = "Chặng 8/8 · Đang đo 6 chiều chất lượng dữ liệu & xuất bản gói BI"
        is_running = True
    else:
        pct = 100
        stage_text = f"Đã hoàn tất toàn bộ 8 chặng huấn luyện & kiểm chứng (Run {e2e_id})"
        is_running = False

    stages = [
        ("1. Ingest & Baseline", "done" if e2e_done else "running"),
        ("2. Thí nghiệm tuần thiếu", _state(mw_dir is not None, mw_done, e2e_done)),
        ("3. So sánh 4 mô hình", _state(fm_dir is not None, fm_done, mw_done)),
        ("4. Ổn định 6 cửa sổ", _state(st_dir is not None, st_done, fm_done)),
        ("5. Refit Champion HGB", _state(ch_dir is not None, ch_done, st_done)),
        ("6. Đóng gói Release", _state(cp_dir is not None, cp_done, ch_done)),
        ("7. Đối soát & Chi phí", _state(lm_dir is not None, lm_done, cp_done)),
        ("8. Đo 6 chiều CLDL", _state(qa_dir is not None, qa_done, lm_done)),
    ]
    return {
        "has_run": True,
        "is_running": is_running,
        "pct": pct,
        "run_id": e2e_id,
        "mode": mode,
        "stage_text": stage_text,
        "stages": stages,
        "log_tail": log_tail,
        "elapsed_txt": elapsed_txt,
    }


def _render_stage_pills_html(stages: List[Tuple[str, str]]) -> str:
    if not stages:
        return ""
    cells: List[str] = []
    for label, st_val in stages:
        if st_val == "done":
            dot_cls, tag_txt, tag_cls = "dot-pos", "Xong", "ingest-tag ok"
        elif st_val == "running":
            dot_cls, tag_txt, tag_cls = "dot-accent", "Đang chạy", "ingest-tag req"
        else:
            dot_cls, tag_txt, tag_cls = "dot-muted", "Chờ", "ingest-tag"
        cells.append(
            '<div class="ingest-row">'
            f'<span class="ingest-name"><span class="dot {dot_cls}"></span>{html.escape(label)}</span>'
            f'<span class="{tag_cls}">{tag_txt}</span>'
            '</div>'
        )
    return (
        '<div style="display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:8px; margin-top:12px;">'
        + "".join(cells)
        + "</div>"
    )


def _trigger_full_app_rerun() -> None:
    try:
        st.rerun(scope="app")
    except TypeError:
        st.rerun()


def _render_terminal_monitor_body(root: Path) -> None:
    state = _inspect_terminal_training_state(root)

    if "wf_synced_run_id" not in st.session_state:
        st.session_state["wf_synced_run_id"] = (
            state["run_id"] if (state["has_run"] and not state["is_running"] and state["pct"] == 100) else ""
        )

    # Auto-load newly finished terminal training results into all 8 tabs once 100% completes
    if (
        state["has_run"]
        and not state["is_running"]
        and state["pct"] == 100
        and state["run_id"]
        and state["run_id"] != st.session_state.get("wf_synced_run_id")
    ):
        st.session_state["wf_synced_run_id"] = state["run_id"]
        st.session_state.pop("wf_run_dir", None)
        _read_csv_cached.clear()
        _read_json_cached.clear()
        try:
            from services.cache import clear_all_data_caches

            clear_all_data_caches(clear_recovered_disk=True)
        except Exception:
            pass
        _trigger_full_app_rerun()

    with st.container(border=True):
        mh1, mh2 = st.columns([1.8, 1.0])
        with mh1:
            sub = (
                f"Đang theo dõi tiến trình huấn luyện trực tiếp từ terminal · Run {state['run_id']}"
                if state["is_running"]
                else "Chạy lệnh `python -X utf8 -m src.workflow run` trên terminal — thanh tiến trình tự cập nhật và tự nạp kết quả vào các tab khi xong 100%"
            )
            render_card_head("Theo dõi tiến trình huấn luyện từ Terminal (Luồng 1)", sub)
        with mh2:
            b1, b2 = st.columns(2, gap="small")
            auto_watch = b1.toggle("Tự cập nhật", value=True, key="wf_auto_watch_terminal")
            if b2.button("Nạp dữ liệu mới", type="secondary", use_container_width=True, key="wf_reload_after_train"):
                st.session_state["wf_synced_run_id"] = state["run_id"]
                st.session_state.pop("wf_run_dir", None)
                _read_csv_cached.clear()
                _read_json_cached.clear()
                try:
                    from services.cache import clear_all_data_caches

                    clear_all_data_caches(clear_recovered_disk=True)
                except Exception:
                    pass
                _trigger_full_app_rerun()

        pct = int(state["pct"])
        elapsed_suffix = f" · Đã chạy {state['elapsed_txt']}" if state["elapsed_txt"] else ""
        st.progress(pct, text=f"{state['stage_text']} ({pct}%){elapsed_suffix}")
        st.markdown(_render_stage_pills_html(state["stages"]), unsafe_allow_html=True)

        if state["is_running"] and state["log_tail"]:
            st.markdown('<div class="sub-gap"></div>', unsafe_allow_html=True)
            st.code("\n".join(state["log_tail"]), language="text")
        elif state["log_tail"]:
            with st.expander("Xem nhật ký dòng cuối từ terminal"):
                st.code("\n".join(state["log_tail"]), language="text")

        _ = auto_watch


if hasattr(st, "fragment"):

    @st.fragment(run_every="3s")
    def _render_terminal_training_monitor_polling(root: Path) -> None:
        _render_terminal_monitor_body(root)

else:

    def _render_terminal_training_monitor_polling(root: Path) -> None:
        _render_terminal_monitor_body(root)


@fragment_compat
def _render_terminal_training_monitor_static(root: Path) -> None:
    _render_terminal_monitor_body(root)


def _render_terminal_training_monitor(root: Path) -> None:
    if st.session_state.get("wf_auto_watch_terminal", True):
        _render_terminal_training_monitor_polling(root)
    else:
        _render_terminal_training_monitor_static(root)


def render_workflow_pipeline_view() -> None:
    """Render the 8-tab Flow 1 training/verification pipeline workbench in the shared Slate-Paper UI."""
    base_default = ROOT / "artifacts/end_to_end"
    with st.sidebar:
        st.markdown('<div class="sidebar-section">Nguồn dữ liệu Pipeline (Luồng 1)</div>', unsafe_allow_html=True)
        base_text = st.text_input("Thư mục kết quả huấn luyện", str(base_default), key="wf_base_dir")
        base = Path(base_text)
        runs = _available_runs(base, "end_to_end")
        if not runs:
            st.caption("Chưa có lần chạy hoàn tất. Chạy `python -X utf8 -m src.workflow run` để khởi tạo.")
            st.stop()
        run_dir = st.selectbox(
            "Lần chạy kiểm chứng",
            runs,
            format_func=lambda p: p.name,
            key="wf_run_dir",
        )
        st.markdown(
            '<div class="sidebar-mode-hint">'
            'Đọc trực tiếp artifact từ lần chạy pipeline cục bộ hoặc gói đóng băng '
            '<span class="mono">demo/results/flow2/</span>.'
            '</div>',
            unsafe_allow_html=True,
        )

    manifest = _read_json_cached(str(run_dir / "manifest.json"))
    if run_dir.resolve().is_relative_to(PACKAGE_ROOT.resolve()):
        demo_root = PACKAGE_ROOT / "data/serve/current"
    else:
        demo_root = ROOT / "data/serve/current"
        if not (demo_root / "manifest.json").is_file():
            demo_root = PACKAGE_ROOT / "data/serve/current"

    demo_meta_path = demo_root / "manifest.json"
    demo_meta = _read_json_cached(str(demo_meta_path)) if demo_meta_path.is_file() else {}
    use_demo_package = demo_meta.get("status") == "ready" and demo_meta.get("baseline_run_id") == manifest["run_id"]

    release_badge = (
        f"Phiên bản niêm phong · {demo_meta['release_run_id']}"
        if use_demo_package
        else None
    )
    render_workflow_topbar(
        run_id=str(manifest["run_id"]),
        mode=str(manifest["mode"]),
        champion=str(manifest["champion"]),
        unknown_rows=int(manifest["unknown_rows"]),
        release_label=release_badge,
        official_family=str(demo_meta["selected_family"]) if use_demo_package else None,
    )

    if manifest["mode"] == "smoke":
        st.warning("Đây là lần chạy thử nhanh (smoke), không dùng làm kết quả báo cáo chính thức.")

    _render_terminal_training_monitor(ROOT)
    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    def load(name: str) -> pd.DataFrame:
        return _read_csv_cached(str(run_dir), name)

    def _served_path(name: str) -> Path:
        stable = demo_root / "tables" / name
        if use_demo_package and stable.is_file():
            return stable
        return run_dir / "serve" / name

    def load_served(name: str) -> pd.DataFrame:
        stable = demo_root / "tables" / name
        return _read_csv_cached(str(demo_root / "tables"), name) if use_demo_package and stable.is_file() else load(f"serve/{name}")

    tabs = st.tabs(
        [
            "KPI kinh doanh",
            "Chất lượng dữ liệu",
            "Thực nghiệm",
            "Phân cụm & ngoại lai",
            "Giám sát",
            "Dự báo H=1",
            "Minh chứng",
            "Thí nghiệm tuần thiếu",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 0: KPI KINH DOANH
    # ------------------------------------------------------------------
    with tabs[0]:
        if _served_path("fact_sales.csv").is_file():
            fact = load_served("fact_sales.csv")
            sku = load_served("dim_sku.csv")
            channels = load_served("dim_channel.csv")
            dates = load_served("dim_date.csv")
            fact = fact.merge(sku[["sku_key", "sku_id", "product_name", "subcategory_name"]], on="sku_key", validate="many_to_one")
            fact = fact.merge(channels[["channel_key", "channel_name"]], on="channel_key", validate="many_to_one")
            fact = fact.merge(dates[["date_key", "full_date", "week_start"]], on="date_key", validate="many_to_one")
            fact["full_date"] = pd.to_datetime(fact.full_date)
            fact["week_start"] = pd.to_datetime(fact.week_start)

            f1, f2, f3 = st.columns([1.1, 1.1, 1.0], gap="medium")
            categories = f1.multiselect("Ngành hàng", sorted(fact.subcategory_name.dropna().unique()), placeholder="Tất cả ngành hàng")
            selected_channels = f2.multiselect("Kênh bán", sorted(fact.channel_name.dropna().unique()), placeholder="Tất cả kênh bán")
            date_range = f3.date_input("Khoảng ngày bán", (fact.full_date.min().date(), fact.full_date.max().date()))

            filtered = fact
            if categories:
                filtered = filtered.loc[filtered.subcategory_name.isin(categories)]
            if selected_channels:
                filtered = filtered.loc[filtered.channel_name.isin(selected_channels)]
            if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                filtered = filtered.loc[filtered.full_date.between(pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]))]

            k1, k2, k3, k4 = st.columns(4, gap="medium")
            with k1:
                render_kpi_card("Sản phẩm bán (gross)", f"{fmt_int(filtered.gross_units.sum())} sp", f"{int(filtered.line_count.sum()):,} dòng giao dịch sạch", value_accent=True)
            with k2:
                render_kpi_card("Doanh thu quan sát", fmt_money_compact(float(filtered.revenue.sum())), "Theo đơn giá hợp lệ trong kho")
            with k3:
                render_kpi_card("Số SKU phát sinh bán", f"{filtered.sku_id.nunique():,}", "Độ rộng danh mục theo bộ lọc")
            with k4:
                render_kpi_card("Giảm giá ghi nhận", fmt_money_compact(float(filtered.discount_amount.sum())), "Tổng mức chiết khấu ghi nhận")

            week_col, cat_col = "week_start", "subcategory_name"
            kpi_note = "KPI tổng hợp từ bảng fact_sales theo đúng Star Schema SQL (1 Fact + 5 Dim); bộ lọc ngày, ngành hàng và kênh áp dụng trước khi cộng tổng."
        else:
            fact = load_served("fact_weekly_sales.csv")
            sku = load_served("dim_sku.csv")
            channels = load_served("dim_channel.csv")
            fact = fact.merge(sku[["SKU_ID", "BrandName", "CategoryName"]], on="SKU_ID", validate="many_to_one")
            fact = fact.merge(channels, on="SalesChannelID", validate="many_to_one")
            fact["WeekStart"] = pd.to_datetime(fact.WeekStart)

            f1, f2, f3 = st.columns([1.1, 1.1, 1.0], gap="medium")
            categories = f1.multiselect("Ngành hàng", sorted(fact.CategoryName.dropna().unique()), placeholder="Tất cả ngành hàng")
            selected_channels = f2.multiselect("Kênh bán", sorted(fact.ChannelName.dropna().unique()), placeholder="Tất cả kênh bán")
            dates = f3.date_input("Khoảng tuần", (fact.WeekStart.min().date(), fact.WeekStart.max().date()))

            filtered = fact
            if categories:
                filtered = filtered.loc[filtered.CategoryName.isin(categories)]
            if selected_channels:
                filtered = filtered.loc[filtered.ChannelName.isin(selected_channels)]
            if isinstance(dates, (tuple, list)) and len(dates) == 2:
                filtered = filtered.loc[filtered.WeekStart.between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))]

            revenue = filtered.observed_revenue.sum(min_count=1)
            total_lines = int(filtered.lines.sum())
            price_coverage = 1.0 - float(filtered.missing_revenue_lines.sum()) / total_lines if total_lines else None

            k1, k2, k3, k4 = st.columns(4, gap="medium")
            with k1:
                render_kpi_card("Sản phẩm bán (gross)", f"{fmt_int(filtered.gross_units.sum())} sp", f"{total_lines:,} dòng bán sạch", value_accent=True)
            with k2:
                render_kpi_card("Doanh thu quan sát", "N/A" if pd.isna(revenue) else fmt_money_compact(float(revenue)), "Tổng từ đơn giá bán hợp lệ")
            with k3:
                render_kpi_card("Số SKU phát sinh bán", f"{filtered.SKU_ID.nunique():,}", "Số mã có giao dịch trong kỳ lọc")
            with k4:
                cov_txt = f"{price_coverage:.1%}" if price_coverage is not None else "N/A"
                render_kpi_card("Độ phủ doanh thu", cov_txt, "Tỷ lệ dòng giao dịch có đơn giá đầy đủ", delta_tone="pos" if (price_coverage or 0) >= 0.95 else "warn")

            week_col, cat_col = "WeekStart", "CategoryName"
            kpi_note = "Sản lượng = ΣQuantity; doanh thu = Σ(Quantity × ActualSellingPrice) hợp lệ; cập nhật theo từng lần chạy pipeline."

        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        c_left, c_right = st.columns([1.85, 1.15], gap="medium")
        with c_left:
            with st.container(border=True):
                render_card_head("Diễn biến sản lượng bán theo tuần", "Tổng sản lượng ghi nhận qua các tuần trong phạm vi lọc")
                wk_df = filtered.groupby(week_col, as_index=False)["gross_units"].sum().sort_values(week_col)
                ch_wk = (
                    alt.Chart(wk_df)
                    .mark_line(color=ACCENT, strokeWidth=2)
                    .encode(
                        x=alt.X(f"{week_col}:T", title=None, axis=alt.Axis(format="%m/%Y")),
                        y=alt.Y("gross_units:Q", title="Sản lượng (sp)", scale=alt.Scale(zero=True)),
                        tooltip=[
                            alt.Tooltip(f"{week_col}:T", title="Tuần", format="%Y-%m-%d"),
                            alt.Tooltip("gross_units:Q", title="Sản lượng", format=",.0f"),
                        ],
                    )
                    .properties(height=280)
                )
                st.altair_chart(configure_altair(ch_wk), use_container_width=True)

        with c_right:
            with st.container(border=True):
                render_card_head("Sản lượng theo ngành hàng", "Xếp hạng các nhóm sản phẩm đóng góp chính")
                cat_df = filtered.groupby(cat_col, as_index=False)["gross_units"].sum().sort_values("gross_units", ascending=False).head(12)
                if not cat_df.empty:
                    top_c = cat_df.iloc[0][cat_col]
                    cat_df["is_top"] = cat_df[cat_col] == top_c
                    ch_cat = (
                        alt.Chart(cat_df)
                        .mark_bar(cornerRadiusEnd=4, size=20)
                        .encode(
                            y=alt.Y(f"{cat_col}:N", sort="-x", title=None),
                            x=alt.X("gross_units:Q", title="Sản lượng (sp)"),
                            color=alt.condition(alt.datum.is_top, alt.value(ACCENT), alt.value("#CBD5E1")),
                            tooltip=[
                                alt.Tooltip(f"{cat_col}:N", title="Ngành hàng"),
                                alt.Tooltip("gross_units:Q", title="Sản lượng", format=",.0f"),
                            ],
                        )
                        .properties(height=280)
                    )
                    st.altair_chart(configure_altair(ch_cat), use_container_width=True)

        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            h1, h2 = st.columns([1.8, 1.0])
            with h1:
                render_card_head("Bảng dữ liệu giao dịch đã lọc", kpi_note)
            with h2:
                st.download_button(
                    "Tải dữ liệu đã lọc (CSV)",
                    filtered.head(50000).to_csv(index=False).encode("utf-8-sig"),
                    "sales_kpi.csv",
                    "text/csv",
                    use_container_width=True,
                )
            st.dataframe(filtered.head(2000), use_container_width=True, hide_index=True, height=300)

    # ------------------------------------------------------------------
    # TAB 1: CHẤT LƯỢNG DỮ LIỆU
    # ------------------------------------------------------------------
    with tabs[1]:
        quality = load("reports/quality_measurements.csv")
        before_after = load("reports/quality_before_after.csv")
        weekly_q = load("reports/quality_by_week.csv")
        weekly_q["WeekStart"] = pd.to_datetime(weekly_q.WeekStart)

        with st.container(border=True):
            render_card_head(
                "Đo lường 6 chiều chất lượng dữ liệu qua Bronze · Silver · Gold",
                "Đo trên cùng bộ quy tắc; chiều thiếu bằng chứng độc lập được ghi nhận trạng thái chưa khả dụng thay vì điền mặc định 100%",
            )
            st.dataframe(quality, use_container_width=True, hide_index=True, height=280)

        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        q_l, q_r = st.columns([1.15, 1.0], gap="medium")
        with q_l:
            with st.container(border=True):
                render_card_head("So sánh cùng quy tắc trước và sau làm sạch", "Đọc tỷ lệ cải thiện cùng số dòng bị loại ở từng bước")
                st.dataframe(before_after, use_container_width=True, hide_index=True, height=260)
        with q_r:
            with st.container(border=True):
                render_card_head("Độ phủ nhãn theo tuần", "Tỷ lệ SKU–tuần có nhãn bán dương qua các lớp dữ liệu")
                ch_cov = (
                    alt.Chart(weekly_q)
                    .mark_line(strokeWidth=2)
                    .encode(
                        x=alt.X("WeekStart:T", title=None, axis=alt.Axis(format="%m/%Y")),
                        y=alt.Y("label_coverage:Q", title="Độ phủ nhãn", scale=alt.Scale(domain=[0, 1])),
                        color=alt.Color("layer:N", title=None, scale=alt.Scale(range=[ACCENT, "#64748B", "#94A3B8"])),
                    )
                    .properties(height=260)
                )
                st.altair_chart(configure_altair(ch_cov), use_container_width=True)

        if (run_dir / "reports/quality_dimensions_by_week.csv").exists():
            st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
            with st.container(border=True):
                dimensions = load("reports/quality_dimensions_by_week.csv")
                dimensions["WeekStart"] = pd.to_datetime(dimensions.WeekStart)
                dh1, dh2 = st.columns([1.5, 1.0])
                with dh1:
                    render_card_head("Diễn biến 6 chiều chất lượng theo tuần", "Chọn một chiều để so sánh giữa Bronze, Silver và Gold")
                with dh2:
                    selected_dimension = st.selectbox(
                        "Chiều chất lượng",
                        sorted(dimensions.dimension.unique()),
                        label_visibility="collapsed",
                    )
                selected_quality = dimensions.loc[dimensions.dimension.eq(selected_dimension)]
                ch_dim = (
                    alt.Chart(selected_quality)
                    .mark_line(strokeWidth=2)
                    .encode(
                        x=alt.X("WeekStart:T", title=None, axis=alt.Axis(format="%m/%Y")),
                        y=alt.Y("score:Q", title="Điểm chất lượng", scale=alt.Scale(zero=False)),
                        color=alt.Color("layer:N", title=None, scale=alt.Scale(range=[ACCENT, "#475569", "#94A3B8"])),
                    )
                    .properties(height=240)
                )
                st.altair_chart(configure_altair(ch_dim), use_container_width=True)
                st.dataframe(selected_quality, use_container_width=True, hide_index=True, height=220)

        history_path = base / "quality_history.csv"
        if history_path.exists():
            history = pd.read_csv(history_path)
            history["check"] = history.table + " / " + history.dimension + " / " + history.rule
            with st.expander("Theo dõi cùng quy tắc qua các lần chạy"):
                history_check = st.selectbox("Quy tắc kiểm tra", sorted(history.check.unique()))
                series = history.loc[history.check.eq(history_check)].pivot_table(index="run_id", columns="layer", values="score")
                if not series.empty:
                    st.line_chart(series)

        acctempo_status = _read_json_cached(str(run_dir / "reports/acctempo_status.json"))
        matching_acctempo = []
        lim_dir = ROOT / "artifacts/limitations_completed"
        if lim_dir.is_dir():
            for extension in sorted(lim_dir.glob("*"), reverse=True):
                manifest_path = extension / "manifest.json"
                summary_path = extension / "reports/acctempo_assessment.json"
                if not manifest_path.exists() or not summary_path.exists():
                    continue
                ext_m = _read_json_cached(str(manifest_path))
                if ext_m.get("status") == "completed" and Path(ext_m.get("baseline_run", "")).resolve() == run_dir.resolve():
                    matching_acctempo.append(extension)
        with st.expander("Phép đo AccTEMPO bổ sung (tác vụ phân loại 3 mức — không dùng chấm hồi quy H=1)"):
            if matching_acctempo:
                assessment = matching_acctempo[0]
                st.dataframe(pd.read_csv(assessment / "auxiliary/validation_AccTEMPO_M1.csv"), use_container_width=True, hide_index=True)
                st.dataframe(pd.read_csv(assessment / "auxiliary/test_AccTEMPO_M1.csv"), use_container_width=True, hide_index=True)
                layer_file = assessment / "auxiliary/layers/layer_acctempo_m1.csv"
                if layer_file.exists():
                    st.dataframe(pd.read_csv(layer_file), use_container_width=True, hide_index=True)
                st.json(_read_json_cached(str(assessment / "reports/acctempo_assessment.json")))
            st.json(acctempo_status)

    # ------------------------------------------------------------------
    # TAB 2: THỰC NGHIỆM & SO SÁNH 4 MÔ HÌNH
    # ------------------------------------------------------------------
    with tabs[2]:
        four_base = ROOT / "artifacts/four_models"
        four_runs = _available_runs(four_base, "four_models")
        if four_runs:
            with st.container(border=True):
                render_card_head(
                    "So sánh 4 họ mô hình trên hợp đồng đầu vào chung (MA4 · RF · HGB · TabM)",
                    "3 mô hình học sử dụng cùng ma trận đặc trưng 190 cột và cùng tập mẫu chung; MA4 dùng 4 độ trễ lịch sử",
                )
                fc1, fc2, fc3 = st.columns([1.2, 1.0, 1.0], gap="medium")
                four_run = fc1.selectbox("Lần chạy 4 mô hình", four_runs, format_func=lambda p: p.name)
                four_manifest = _read_json_cached(str(four_run / "manifest.json"))
                case = fc2.selectbox("Bộ đặc trưng", four_manifest["cases"], index=len(four_manifest["cases"]) - 1)
                four_cohort = fc3.selectbox("Tập mẫu đối chiếu", ["common_with_ma4", "common_learned", "own"])

                four_table = _read_csv_cached(str(four_run / case), "comparison.csv")
                four_view = four_table.loc[four_table.split.eq("test") & four_table.cohort.eq(four_cohort)].sort_values("mae")

                tbl_col, ch_col = st.columns([1.35, 1.0], gap="medium")
                with tbl_col:
                    st.dataframe(four_view, use_container_width=True, hide_index=True, height=260)
                with ch_col:
                    if not four_view.empty:
                        st.altair_chart(_bar_chart_mae(four_view, height=260), use_container_width=True)

                with st.expander("Hợp đồng đầu vào thống nhất & dự báo tuần kế tiếp của cả 4 mô hình"):
                    st.json(_read_json_cached(str(four_run / case / "shared_input_contract.json")))
                    st.dataframe(_read_csv_cached(str(four_run / case), "next_week_forecast.csv"), use_container_width=True, hide_index=True)

                st.download_button(
                    "Tải bảng so sánh 4 mô hình (CSV)",
                    (four_run / "comparison_all_cases.csv").read_bytes(),
                    "four_model_comparison.csv",
                    "text/csv",
                )

            st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

        comparison = load("models/comparison.csv")
        with st.container(border=True):
            render_card_head("Kết quả mô hình baseline trong run chính", "MAE là chỉ số chính; RMSE và WAPE bổ sung trên tập giao chung")
            rc1, rc2 = st.columns(2)
            split = rc1.radio("Tập đánh giá", ["test", "validation"], horizontal=True)
            cohort = rc2.radio("Tập chấm", ["common", "own"], horizontal=True)
            selected = comparison.loc[comparison.split.eq(split) & comparison.cohort.eq(cohort)].sort_values("mae")
            s1, s2 = st.columns([1.35, 1.0], gap="medium")
            with s1:
                st.dataframe(selected, use_container_width=True, hide_index=True, height=240)
            with s2:
                if not selected.empty:
                    st.altair_chart(_bar_chart_mae(selected, height=240), use_container_width=True)

        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        e_l, e_r = st.columns(2, gap="medium")
        with e_l:
            with st.container(border=True):
                render_card_head("Tác động làm giàu dữ liệu trên cùng mẫu", "Delta MAE âm cho thấy đặc trưng làm giàu giúp giảm sai số")
                st.dataframe(load("models/enrichment_effect.csv"), use_container_width=True, hide_index=True, height=240)
        with e_r:
            with st.container(border=True):
                render_card_head("Các trường hợp sai số lớn cần rà soát", "Top SKU–tuần lệch cao nhất trên tập kiểm thử")
                st.dataframe(load("models/largest_errors.csv"), use_container_width=True, hide_index=True, height=240)

        with st.expander("Chi tiết tiêu chí nghiệm thu (acceptance.json)"):
            st.json(_read_json_cached(str(run_dir / "reports/acceptance.json")))

    # ------------------------------------------------------------------
    # TAB 3: PHÂN CỤM & NGOẠI LAI
    # ------------------------------------------------------------------
    with tabs[3]:
        cl_l, cl_r = st.columns([1.15, 1.0], gap="medium")
        with cl_l:
            with st.container(border=True):
                render_card_head("Chọn số cụm MiniBatchKMeans và hồ sơ cụm", "Silhouette chọn K trên tập Train; không dùng nhãn tương lai")
                st.dataframe(load("reports/clustering_search.csv"), use_container_width=True, hide_index=True)
                st.dataframe(load("reports/cluster_profiles.csv"), use_container_width=True, hide_index=True)
        with cl_r:
            with st.container(border=True):
                render_card_head("Biểu đồ phân cụm SKU", "Phân bố cụm theo quy mô và biến động bán hàng")
                st.image(str(run_dir / "figures/09_clusters.png"), use_container_width=True)

        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            oh1, oh2 = st.columns([1.8, 1.0])
            outliers = load("reports/outliers.csv")
            with oh1:
                render_card_head("Tín hiệu ngoại lai (IsolationForest)", "Gắn cờ làm đặc trưng rà soát, không tự xóa tuần bán cao điểm")
            with oh2:
                st.download_button(
                    "Tải danh sách ngoại lai (CSV)",
                    (run_dir / "reports/outliers.csv").read_bytes(),
                    "outliers.csv",
                    "text/csv",
                    use_container_width=True,
                )
            st.dataframe(outliers.head(1000), use_container_width=True, hide_index=True, height=300)

    # ------------------------------------------------------------------
    # TAB 4: GIÁM SÁT
    # ------------------------------------------------------------------
    with tabs[4]:
        thresholds = manifest["config"]["monitoring"]
        render_business_interpretation_grid(
            [
                ("accent", "Ngưỡng trôi phân phối (PSI)", f"Kích hoạt rà soát khi PSI > {thresholds['psi']}; đo dịch chuyển phân phối đặc trưng so với mốc huấn luyện."),
                ("warn", "Ngưỡng thiếu dữ liệu", f"Kích hoạt rà soát khi tỷ lệ thiếu vượt {thresholds['missing_rate']:.0%} trên tập tuần mới."),
                ("neg", "Ngưỡng suy giảm độ chính xác", f"Kích hoạt rà soát khi MAE tuần mới vượt {thresholds['mae_ratio']} lần MAE tập kiểm định; không tự động thay mô hình."),
            ]
        )
        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        m_l, m_r = st.columns(2, gap="medium")
        with m_l:
            with st.container(border=True):
                render_card_head("Chỉ số trôi dữ liệu theo tuần (Drift)", "PSI và độ thiếu qua từng tuần kiểm tra")
                st.dataframe(load("reports/drift_by_week.csv"), use_container_width=True, hide_index=True, height=320)
        with m_r:
            with st.container(border=True):
                render_card_head("Hiệu năng dự báo theo thời gian", "Đối chiếu MAE, RMSE và WAPE qua từng tuần")
                st.dataframe(load("reports/performance_monitoring.csv"), use_container_width=True, hide_index=True, height=320)

    # ------------------------------------------------------------------
    # TAB 5: DỰ BÁO H=1 (Suy luận từ mô hình đã lưu)
    # ------------------------------------------------------------------
    with tabs[5]:
        next_forecast = load_served("next_week_forecast.csv")
        with st.container(border=True):
            render_card_head(
                f"Suy luận dự báo tuần kế tiếp ({next_forecast.WeekStart.iloc[0]}) bằng mô hình đã lưu",
                "Áp dụng đúng bộ tiền xử lý và biến đổi đặc trưng lúc huấn luyện; không huấn luyện lại mô hình",
            )
            input_mode = st.radio("Nguồn dữ liệu đầu vào", ["Lịch sử SKU–tuần", "Giao dịch gốc"], horizontal=True)
            uploaded = None
            raw_orders = raw_lines = None
            closed_week = pd.Timestamp(manifest["config"]["end_week"]).date()

            if input_mode == "Lịch sử SKU–tuần":
                uploaded = st.file_uploader("Tải tệp lịch sử SKU–tuần (SKU_ID, WeekStart, WeeklyQuantity)", type="csv")
            else:
                up1, up2, up3 = st.columns([1.0, 1.0, 0.9], gap="medium")
                raw_orders = up1.file_uploader("SalesOrders.csv", type="csv", key="wf_orders")
                raw_lines = up2.file_uploader("SalesOrderLines.csv", type="csv", key="wf_lines")
                closed_week = up3.date_input("Thứ Hai tuần cuối đã chốt", value=closed_week)

                orders_template = ROOT / "demo/input_templates/SalesOrders.csv"
                lines_template = ROOT / "demo/input_templates/SalesOrderLines.csv"
                if orders_template.is_file() and lines_template.is_file():
                    t1, t2, _ = st.columns([1.0, 1.0, 1.5])
                    t1.download_button("Tải mẫu SalesOrders.csv", orders_template.read_bytes(), "SalesOrders.csv", "text/csv", use_container_width=True)
                    t2.download_button("Tải mẫu SalesOrderLines.csv", lines_template.read_bytes(), "SalesOrderLines.csv", "text/csv", use_container_width=True)

            if st.button("Chạy dự báo từ mô hình đã lưu", type="primary"):
                try:
                    model_dir = demo_root / "model" if use_demo_package else run_dir / "models"
                    locked = _read_json_cached(str(model_dir / "champion.json"))
                    bundle = joblib.load(model_dir / locked["path"])
                    if input_mode == "Giao dịch gốc":
                        if raw_orders is None or raw_lines is None:
                            raise ValueError("Cần tải lên cả hai tệp SalesOrders.csv và SalesOrderLines.csv")
                        history, rejected, cleaning = history_from_transactions(
                            pd.read_csv(raw_orders, dtype="string"),
                            pd.read_csv(raw_lines, dtype="string"),
                            start_week=bundle["config"]["start_week"],
                            end_week=closed_week,
                            sku_universe=bundle.get("sku_universe", ()),
                        )
                        st.dataframe(cleaning, use_container_width=True, hide_index=True)
                        st.info(f"Đã cách ly {len(rejected):,} dòng giao dịch lỗi theo đúng quy tắc tiền xử lý lúc huấn luyện.")
                    else:
                        default_history = ROOT / "data/silver/current/sku_week.csv"
                        if not default_history.is_file():
                            default_history = run_dir / "splits/ground_truth.csv"
                        history = pd.read_csv(uploaded if uploaded else default_history, dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
                    with threadpool_limits(limits=bundle["config"]["threads"]):
                        st.session_state["forecast_result"] = (str(run_dir), predict_next(history, bundle))
                except (ValueError, KeyError, pd.errors.ParserError) as exc:
                    st.error(str(exc))

            stored = st.session_state.get("forecast_result")
            result = stored[1] if stored and stored[0] == str(run_dir) else next_forecast
            st.markdown('<div class="sub-gap"></div>', unsafe_allow_html=True)
            st.dataframe(result, use_container_width=True, hide_index=True, height=320)
            st.download_button(
                "Tải kết quả dự báo (CSV)",
                result.to_csv(index=False).encode("utf-8-sig"),
                "forecast.csv",
                "text/csv",
            )

    # ------------------------------------------------------------------
    # TAB 6: MINH CHỨNG & DELTA LAKE
    # ------------------------------------------------------------------
    with tabs[6]:
        p1, p2 = st.columns(2, gap="medium")
        with p1:
            with st.container(border=True):
                render_card_head("Danh mục bảng Delta Lake", "Các bảng Bronze, Silver, Gold có kiểm tra phiên bản")
                st.dataframe(load("reports/delta_tables.csv"), use_container_width=True, hide_index=True, height=260)
        with p2:
            with st.container(border=True):
                render_card_head("Phân chia tập theo thời gian", "Chống rò rỉ dữ liệu tương lai giữa Train, Validation và Test")
                st.dataframe(load("reports/split_summary.csv"), use_container_width=True, hide_index=True, height=260)

        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            render_card_head("Biểu đồ EDA và diễn giải dữ liệu", "7 biểu đồ khảo sát dữ liệu đầu vào sinh tự động từ pipeline")
            st.dataframe(load("figures/interpretations.csv"), use_container_width=True, hide_index=True)
            figs = sorted((run_dir / "figures").glob("0[1-7]*.png"))
            for idx in range(0, len(figs), 2):
                cols = st.columns(2, gap="medium")
                for col_i, img_p in enumerate(figs[idx : idx + 2]):
                    cols[col_i].image(str(img_p), use_container_width=True)

        with st.expander("Manifest đầy đủ của lần chạy"):
            st.json(manifest)
            st.download_button("Tải manifest.json", (run_dir / "manifest.json").read_bytes(), "manifest.json", "application/json")

    # ------------------------------------------------------------------
    # TAB 7: THÍ NGHIỆM TUẦN THIẾU & RECOVERED
    # ------------------------------------------------------------------
    with tabs[7]:
        research_base = ROOT / "artifacts/missing_weeks"
        research_runs = _available_runs(research_base, "missing_weeks")
        if not research_runs:
            st.info("Chưa có dữ liệu thí nghiệm tuần thiếu. Chạy `python -m src.workflow experiment`.")
        else:
            with st.container(border=True):
                render_card_head("Thí nghiệm bù lịch sử tuần thiếu (RECOVERED)", "Dự đoán bù chỉ tạo lịch sử đặc trưng đầu vào, không thay thế ground truth")
                rc1, rc2 = st.columns(2, gap="medium")
                research = rc1.selectbox("Lần chạy nghiên cứu", research_runs, format_func=lambda p: p.name)
                cohort = rc2.selectbox("Tập chấm nghiên cứu", ["common_learned", "common_with_ma4", "own"])
                research_manifest = _read_json_cached(str(research / "manifest.json"))
                st.caption(
                    f"Phương pháp bù chọn trên Validation: {research_manifest['selected_recovery']} · "
                    f"Ứng viên chọn: {research_manifest['validation_selected_challenger']}"
                )
                research_comparison = _read_csv_cached(str(research / "main"), "comparison.csv")
                table = research_comparison.loc[research_comparison.split.eq("test") & research_comparison.cohort.eq(cohort)].sort_values("mae")
                st.dataframe(table, use_container_width=True, hide_index=True)
                if not table.empty:
                    st.altair_chart(_bar_chart_mae(table, height=240), use_container_width=True)

                with st.expander("Tác động ghép cặp, sai số theo khoảng trống và độ ổn định seed"):
                    st.dataframe(_read_csv_cached(str(research / "main"), "paired_effects.csv"), use_container_width=True, hide_index=True)
                    st.dataframe(_read_csv_cached(str(research / "main"), "metrics_by_gap.csv"), use_container_width=True, hide_index=True)
                    st.dataframe(_read_csv_cached(str(research / "main"), "seed_stability.csv"), use_container_width=True, hide_index=True)
                with st.expander("Kịch bản nhạy cảm zero giả định (Croston/SBA/TSB)"):
                    st.dataframe(_read_csv_cached(str(research / "zero_sensitivity"), "comparison_ASSUMPTION_ONLY.csv"), use_container_width=True, hide_index=True)
                report_md = research / "REPORT.md"
                if report_md.is_file():
                    st.download_button("Tải báo cáo nghiên cứu (Markdown)", report_md.read_bytes(), "missing_weeks_report.md", "text/markdown")

        completed_base = ROOT / "artifacts/completed_project"
        completed_runs = _available_runs(completed_base, "completed_project")
        if completed_runs:
            st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
            with st.container(border=True):
                render_card_head(
                    "Dự báo RECOVERED từ 7 bảng nguồn & kịch bản nghiệp vụ",
                    "Chạy đúng hợp đồng 190 đặc trưng đã niêm phong từ 7 bảng CSV nguồn, không huấn luyện lại",
                )
                completed = st.selectbox("Phiên bản phục vụ RECOVERED", completed_runs, format_func=lambda p: p.name)
                release = _read_json_cached(str(completed / "manifest.json"))
                selection = (
                    _read_json_cached(str(completed / "reports/model_selection.json"))
                    if (completed / "reports/model_selection.json").exists()
                    else {}
                )
                st.caption(
                    f"Mô hình chính thức: {release['selected_family']} · "
                    f"Tiêu chí chọn: {selection.get('selection_rule', 'Validation của 4 mô hình niêm phong')}"
                )

                template_zip = ROOT / "demo/input_templates/RECOVERED_HGB_7_source_templates.zip"
                if template_zip.is_file():
                    st.download_button(
                        "Tải bộ mẫu 7 bảng nguồn (ZIP)",
                        template_zip.read_bytes(),
                        "RECOVERED_HGB_7_source_templates.zip",
                        "application/zip",
                    )

                with st.expander("Kịch bản chi phí dư/thiếu hàng và mức dịch vụ"):
                    costs = _read_csv_cached(str(completed / "reports"), "inventory_cost_scenarios.csv")
                    scenario = st.selectbox("Kịch bản tỷ lệ chi phí", costs.scenario.unique().tolist())
                    st.dataframe(costs.loc[costs.scenario.eq(scenario)], use_container_width=True, hide_index=True)
                    st.dataframe(_read_csv_cached(str(completed / "reports"), "service_level_scenarios.csv"), use_container_width=True, hide_index=True)

                with st.expander("Phân nhóm ABC/XYZ và giám sát theo nhóm"):
                    st.dataframe(_read_csv_cached(str(completed / "reports"), "business_reference.csv"), use_container_width=True, hide_index=True)
                    st.dataframe(_read_csv_cached(str(completed / "reports"), "group_monitoring.csv"), use_container_width=True, hide_index=True)
                    st.dataframe(_read_csv_cached(str(completed / "reports"), "retraining_decisions.csv"), use_container_width=True, hide_index=True)

                st.markdown('<div class="sub-gap"></div>', unsafe_allow_html=True)
                r1, r2 = st.columns([1.4, 1.0], gap="medium")
                research_raw = r1.text_input("Thư mục 7 bảng CSV nguồn", str(ROOT / "data/raw"), key="wf_research_raw")
                research_closed = r2.date_input("Tuần chốt dữ liệu", value=pd.Timestamp("2025-12-22").date(), key="wf_research_closed")
                u1, u2 = st.columns(2, gap="medium")
                new_sources = u1.file_uploader("Thay thế các CSV nguồn (tùy chọn)", type="csv", accept_multiple_files=True, key="wf_research_sources")
                source_zip = u2.file_uploader("Hoặc tải 1 tệp ZIP chứa đủ 7 CSV", type="zip", key="wf_research_source_zip")

                if st.button("Chạy dự báo RECOVERED từ nguồn mới", type="primary"):
                    try:
                        import io
                        import shutil
                        import zipfile
                        from src.workflow.research_serving import predict_research

                        request = ROOT / "artifacts/research_requests" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                        staged = request / "source"
                        staged.mkdir(parents=True)
                        allowed = {
                            f"{name}.csv"
                            for name in [
                                "SalesOrders",
                                "SalesOrderLines",
                                "Products",
                                "ProductVariants",
                                "Subcategories",
                                "InventoryMovements",
                                "InventoryBalances",
                            ]
                        }
                        if source_zip and new_sources:
                            raise ValueError("Chỉ chọn một tệp ZIP hoặc các tệp CSV riêng lẻ")
                        zip_overrides: Dict[str, bytes] = {}
                        if source_zip:
                            try:
                                with zipfile.ZipFile(io.BytesIO(source_zip.getvalue())) as archive:
                                    for member in archive.infolist():
                                        if member.is_dir():
                                            continue
                                        normalized = member.filename.replace("\\", "/")
                                        parts = normalized.split("/")
                                        if normalized.startswith("/") or any(part == ".." for part in parts):
                                            raise ValueError("Tệp ZIP chứa đường dẫn không hợp lệ")
                                        name = parts[-1]
                                        if not name.lower().endswith(".csv"):
                                            continue
                                        if name not in allowed:
                                            raise ValueError(f"Bảng CSV không nằm trong 7 bảng hỗ trợ: {name}")
                                        if name in zip_overrides:
                                            raise ValueError(f"Trùng tên bảng trong ZIP: {name}")
                                        zip_overrides[name] = archive.read(member)
                            except zipfile.BadZipFile as exc:
                                raise ValueError("Tệp tải lên không phải định dạng ZIP hợp lệ") from exc
                            missing = allowed - set(zip_overrides)
                            if missing:
                                raise ValueError("Thiếu bảng trong ZIP: " + ", ".join(sorted(missing)))
                        overrides = {item.name: item for item in new_sources}
                        if set(overrides) - allowed:
                            raise ValueError("Chỉ tải lên các bảng nằm trong danh sách 7 bảng nguồn")
                        for name in allowed:
                            if name in zip_overrides:
                                (staged / name).write_bytes(zip_overrides[name])
                            elif name in overrides:
                                (staged / name).write_bytes(overrides[name].getvalue())
                            else:
                                shutil.copy2(Path(research_raw) / name, staged / name)
                        with threadpool_limits(limits=2):
                            result = predict_research(completed, staged, str(research_closed), request / "output", None)
                        st.session_state["research_live_result"] = (str(completed), result)
                    except (ValueError, KeyError, FileNotFoundError, pd.errors.ParserError) as exc:
                        st.error(str(exc))

                stored_r = st.session_state.get("research_live_result")
                forecast_r = (
                    stored_r[1]
                    if stored_r and stored_r[0] == str(completed)
                    else _read_csv_cached(str(completed / "serve"), "next_week_forecast.csv")
                )
                st.dataframe(forecast_r, use_container_width=True, hide_index=True, height=300)
                st.download_button(
                    "Tải dự báo RECOVERED (CSV)",
                    forecast_r.to_csv(index=False).encode("utf-8-sig"),
                    "recovered_forecast.csv",
                    "text/csv",
                )


if __name__ == "__main__":
    st.set_page_config(
        page_title="DemandOps | Pipeline huấn luyện & Kiểm chứng",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()
    render_workflow_pipeline_view()
