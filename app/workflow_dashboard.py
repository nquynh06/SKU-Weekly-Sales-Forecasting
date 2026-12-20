"""Pipeline dashboard page; launch through ``python -m streamlit run app/app.py``."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT / "demo/results/flow2"
PACKAGE_ARTIFACTS = PACKAGE_ROOT / "artifacts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.workflow.serving import history_from_transactions, predict_next

# Page configuration is owned by app/app.py so both demo flows share one
# Streamlit session and one navigation entry point.
st.title("Giám sát chất lượng và dự báo bán hàng SKU–tuần")
st.caption("Nếu chưa có artifact local, dashboard dùng gói demo đã đóng băng trong demo/results/flow2/.")
base = ROOT / "artifacts/end_to_end"
base_text = st.sidebar.text_input("Thư mục kết quả", str(base))
base = Path(base_text)
def available_runs(local_base: Path, package_name: str) -> list[Path]:
    by_id = {
        p.name: p
        for p in local_base.glob("*")
        if p.is_dir() and (p / "verification.json").is_file()
    }
    package_base = PACKAGE_ARTIFACTS / package_name
    for p in package_base.glob("*"):
        if p.is_dir() and (p / "verification.json").is_file():
            by_id.setdefault(p.name, p)
    return [by_id[k] for k in sorted(by_id, reverse=True)]

runs = available_runs(base, "end_to_end")
if not runs:
    st.info("Chưa có lần chạy hoàn tất. Chạy: python -m src.workflow run")
    st.stop()
run_dir = st.sidebar.selectbox("Lần chạy", runs, format_func=lambda p: p.name)
manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
demo_root = ROOT / "data/serve/current"
if not (demo_root / "manifest.json").is_file():
    demo_root = PACKAGE_ROOT / "data/serve/current"
demo_meta_path = demo_root / "manifest.json"
demo_meta = json.loads(demo_meta_path.read_text(encoding="utf-8")) if demo_meta_path.is_file() else {}
use_demo_package = demo_meta.get("status") == "ready" and demo_meta.get("baseline_run_id") == manifest["run_id"]
if use_demo_package:
    st.success(f"Demo package ready: {demo_meta['selected_family']} release {demo_meta['release_run_id']}.")
st.caption(f"Run {manifest['run_id']} · {manifest['mode']} · mô hình chọn trên Validation: {manifest['champion']}")
if manifest["mode"] == "smoke":
    st.warning("Đây là lần chạy smoke với ít cấu hình; dùng lần chạy full cho báo cáo.")
st.warning(f"{manifest['unknown_rows']:,} SKU–tuần chưa có nhãn xác minh. Sai số chỉ đo trên nhãn đã biết; dữ liệu là lượng bán quan sát, chưa phản ánh nhu cầu bị mất do hết hàng.")


@st.cache_data
def read_csv(run_path, name):
    return pd.read_csv(Path(run_path) / name, dtype={"SKU_ID": "string", "sku_id": "string"})


def load(name):
    return read_csv(str(run_dir), name)


def load_served(name):
    stable = demo_root / "tables" / name
    return pd.read_csv(stable, dtype={"SKU_ID": "string", "sku_id": "string"}) if use_demo_package and stable.is_file() else load(f"serve/{name}")


tabs = st.tabs(["KPI kinh doanh", "Chất lượng dữ liệu", "Thực nghiệm", "Phân cụm & ngoại lai", "Giám sát", "Dự báo H=1", "Minh chứng", "Thí nghiệm tuần thiếu"])
with tabs[0]:
    fact = load_served("fact_sales.csv")
    sku = load_served("dim_sku.csv")
    channels = load_served("dim_channel.csv")
    dates = load_served("dim_date.csv")
    fact = fact.merge(sku[["sku_key", "sku_id", "product_name", "subcategory_name"]], on="sku_key", validate="many_to_one")
    fact = fact.merge(channels[["channel_key", "channel_name"]], on="channel_key", validate="many_to_one")
    fact = fact.merge(dates[["date_key", "full_date", "week_start"]], on="date_key", validate="many_to_one")
    fact["full_date"] = pd.to_datetime(fact.full_date)
    fact["week_start"] = pd.to_datetime(fact.week_start)
    left, right = st.columns(2)
    categories = left.multiselect("Ngành hàng", sorted(fact.subcategory_name.dropna().unique()))
    selected_channels = right.multiselect("Kênh bán", sorted(fact.channel_name.dropna().unique()))
    date_range = st.date_input("Khoảng ngày bán", (fact.full_date.min().date(), fact.full_date.max().date()))
    filtered = fact.copy()
    if categories:
        filtered = filtered.loc[filtered.subcategory_name.isin(categories)]
    if selected_channels:
        filtered = filtered.loc[filtered.channel_name.isin(selected_channels)]
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        filtered = filtered.loc[filtered.full_date.between(pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]))]
    columns = st.columns(5)
    columns[0].metric("Sản phẩm bán (gross)", f"{filtered.gross_units.sum():,.0f}")
    columns[1].metric("Doanh thu", f"{filtered.revenue.sum():,.0f}")
    columns[2].metric("SKU có bán", f"{filtered.sku_id.nunique():,}")
    columns[3].metric("Dòng bán", f"{filtered.line_count.sum():,}")
    columns[4].metric("Giảm giá ghi nhận", f"{filtered.discount_amount.sum():,.0f}")
    st.line_chart(filtered.groupby("week_start")[["gross_units"]].sum())
    st.bar_chart(filtered.groupby("subcategory_name").gross_units.sum())
    st.dataframe(filtered, hide_index=True)
    st.download_button("Tải dữ liệu đã lọc", filtered.to_csv(index=False).encode("utf-8-sig"), "sales_kpi.csv", "text/csv")
    st.caption("KPI lấy từ fact_sales theo đúng schema SQL: gross units, revenue, SKU distinct, line_count và discount_amount; bộ lọc ngày/ngành hàng/kênh áp dụng trước khi tổng hợp. order_count được giữ ở grain fact và không cộng qua SKU vì có thể lặp một đơn ở nhiều SKU.")
with tabs[1]:
    quality = load("reports/quality_measurements.csv")
    st.dataframe(quality, hide_index=True)
    measured = quality.loc[quality.score.notna()]
    chart_quality = measured.assign(check=measured.table + " / " + measured.dimension + " / " + measured.rule)
    st.bar_chart(chart_quality.pivot_table(index="check", columns="layer", values="score"))
    st.subheader("Cùng quy tắc trước và sau làm sạch")
    st.dataframe(load("reports/quality_before_after.csv"), hide_index=True)
    st.caption("Tỷ lệ tốt hơn sau loại dữ liệu phải được đọc cùng số dòng bị loại. Timeliness SLA và accuracy ngoài thực tế chưa đo được từ snapshot này.")
    weekly = load("reports/quality_by_week.csv")
    weekly["WeekStart"] = pd.to_datetime(weekly.WeekStart)
    st.line_chart(weekly.pivot(index="WeekStart", columns="layer", values="label_coverage"))
    if (run_dir / "reports/quality_dimensions_by_week.csv").exists():
        dimensions = load("reports/quality_dimensions_by_week.csv")
        dimensions["WeekStart"] = pd.to_datetime(dimensions.WeekStart)
        selected_dimension = st.selectbox("Khía cạnh chất lượng theo tuần", sorted(dimensions.dimension.unique()))
        selected_quality = dimensions.loc[dimensions.dimension.eq(selected_dimension)]
        st.line_chart(selected_quality.pivot(index="WeekStart", columns="layer", values="score"))
        st.dataframe(selected_quality, hide_index=True)
    else:
        st.info("Run này chưa có báo cáo sáu chiều theo tuần; hãy chọn run mới hoặc chạy lại pipeline.")
    history_path = base / "quality_history.csv"
    if history_path.exists():
        history = pd.read_csv(history_path)
        history["check"] = history.table + " / " + history.dimension + " / " + history.rule
        history_check = st.selectbox("Theo dõi cùng quy tắc qua các lần chạy", sorted(history.check.unique()))
        series = history.loc[history.check.eq(history_check)].pivot_table(index="run_id", columns="layer", values="score")
        if not series.empty:
            st.line_chart(series)
    acctempo_status=json.loads((run_dir / "reports/acctempo_status.json").read_text(encoding="utf-8"))
    st.caption("AccTEMPO không áp trực tiếp cho hồi quy lượng bán. Kiểm tra artifact bổ sung đã đo trên tác vụ phân loại sớm cùng baseline để xem kết quả phù hợp với định nghĩa của phương pháp.")
    matching_acctempo=[]
    for extension in sorted((ROOT/'artifacts/limitations_completed').glob('*'),reverse=True):
        manifest_path=extension/'manifest.json'
        summary_path=extension/'reports/acctempo_assessment.json'
        if not manifest_path.exists() or not summary_path.exists():
            continue
        extension_manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        if extension_manifest.get('status')=='completed' and Path(extension_manifest.get('baseline_run','')).resolve()==run_dir.resolve():
            matching_acctempo.append(extension)
    if matching_acctempo:
        assessment=matching_acctempo[0]
        st.success(f"AccTEMPO đã đo cho tác vụ phân loại ba mức, gắn với release {json.loads((assessment/'reports/acctempo_assessment.json').read_text(encoding='utf-8'))['completed_project_release_run_id']}.")
        st.dataframe(pd.read_csv(assessment/'auxiliary/validation_AccTEMPO_M1.csv'),hide_index=True)
        st.dataframe(pd.read_csv(assessment/'auxiliary/test_AccTEMPO_M1.csv'),hide_index=True)
        layer_file=assessment/'auxiliary/layers/layer_acctempo_m1.csv'
        if layer_file.exists():
            st.dataframe(pd.read_csv(layer_file),hide_index=True)
        st.caption("M1/M2/M3 và các thành phần được ghi trong artifact bổ sung. Đây là adaptation ba lớp doanh số, không phải điểm AccTEMPO của hồi quy H=1; Test chỉ báo cáo, không chọn mô hình/layer.")
        with st.expander('Định nghĩa, công thức và provenance AccTEMPO'):
            st.json(json.loads((assessment/'reports/acctempo_assessment.json').read_text(encoding='utf-8')))
            st.json(acctempo_status)
    else:
        st.json(acctempo_status)
with tabs[2]:
    comparison = load("models/comparison.csv")
    st.caption("MAE chính; RMSE và WAPE bổ sung. Xếp hạng trên common: giao SKU–tuần có dự báo của tất cả cấu hình trong run. Own dùng để kiểm tra độ phủ.")
    split = st.radio("Tập đánh giá", ["test", "validation"], horizontal=True)
    cohort = st.radio("Tập chấm", ["common", "own"], horizontal=True)
    selected = comparison.loc[comparison.split.eq(split) & comparison.cohort.eq(cohort)]
    st.dataframe(selected, hide_index=True)
    st.bar_chart(selected.set_index("model").mae)
    st.subheader("Tác động làm giàu trên cùng mẫu")
    st.dataframe(load("models/enrichment_effect.csv"), hide_index=True)
    st.caption("Delta MAE = Enriched − Raw; âm nghĩa là cải thiện. CI lấy bootstrap theo tuần. Kết luận mô tả trên dữ liệu đã từng được khảo sát.")
    st.subheader("Sai số lớn cần điều tra")
    st.dataframe(load("models/largest_errors.csv"), hide_index=True)
    st.json(json.loads((run_dir / "reports/acceptance.json").read_text(encoding="utf-8")))
    four_base = ROOT / "artifacts/four_models"
    four_runs = available_runs(four_base, "four_models")
    if four_runs:
        st.subheader("So sánh đủ bốn mô hình: MA4 / RF / HGB / TabM")
        four_run = st.selectbox("Run bốn mô hình", four_runs, format_func=lambda p: p.name)
        four_manifest = json.loads((four_run / "manifest.json").read_text(encoding="utf-8"))
        if four_manifest["mode"] != "full":
            st.warning("So sánh bốn mô hình này là smoke run, chưa dùng làm kết quả cuối.")
        st.caption(f"Baseline của so sánh bốn mô hình: {Path(four_manifest['baseline_run']).name}")
        case = st.selectbox("Bộ đặc trưng dùng chung", four_manifest["cases"])
        four_cohort = st.selectbox("Mẫu chấm bốn mô hình", ["common_with_ma4", "common_learned", "own"])
        four_table = pd.read_csv(four_run / case / "comparison.csv")
        four_table = four_table.loc[four_table.split.eq("test") & four_table.cohort.eq(four_cohort)]
        st.dataframe(four_table, hide_index=True)
        st.bar_chart(four_table.set_index("model").mae)
        st.caption("Ba mô hình học dùng cùng cột và cùng giá trị đầu vào trước chuẩn hóa riêng. MA4 dùng bốn lag trên cùng lịch. Hợp đồng đầu vào chứa fingerprint khóa, nhãn và đặc trưng.")
        with st.expander("Bằng chứng thống nhất đầu vào"):
            st.json(json.loads((four_run / case / "shared_input_contract.json").read_text(encoding="utf-8")))
        with st.expander("Dự báo tuần sau snapshot của cả bốn mô hình"):
            st.dataframe(pd.read_csv(four_run / case / "next_week_forecast.csv"), hide_index=True)
        st.download_button("Tải bảng bốn mô hình", (four_run / "comparison_all_cases.csv").read_bytes(), "four_model_comparison.csv", "text/csv")
with tabs[3]:
    st.dataframe(load("reports/clustering_search.csv"), hide_index=True)
    st.dataframe(load("reports/cluster_profiles.csv"), hide_index=True)
    st.image(str(run_dir / "figures/09_clusters.png"))
    st.caption("Silhouette chọn K trên Train. Purity/Entropy/ARI dùng bin lượng bán Train làm tham chiếu proxy; chưa có nhãn phân khúc độc lập. Ngoại lai là tín hiệu rà soát, vẫn giữ trong huấn luyện/chấm điểm.")
    outliers = load("reports/outliers.csv")
    st.dataframe(outliers.head(1000), hide_index=True)
    st.download_button("Tải ngoại lai", (run_dir / "reports/outliers.csv").read_bytes(), "outliers.csv", "text/csv")
with tabs[4]:
    drift = load("reports/drift_by_week.csv")
    st.dataframe(drift, hide_index=True)
    st.dataframe(load("reports/performance_monitoring.csv"), hide_index=True)
    thresholds = manifest["config"]["monitoring"]
    st.caption(f"PSI > {thresholds['psi']}; tỷ lệ thiếu > {thresholds['missing_rate']:.0%}; MAE tuần > {thresholds['mae_ratio']}×MAE Validation: yêu cầu rà soát. Báo động không chứng minh nguyên nhân và không tự thay mô hình.")
with tabs[5]:
    st.write("Dự báo một tuần sau tuần cuối trong lịch sử, dùng mô hình đã lưu và cùng phép biến đổi lúc huấn luyện.")
    next_forecast = load_served("next_week_forecast.csv")
    st.caption(f"Dự báo mặc định cho tuần {next_forecast.WeekStart.iloc[0]}; đây là tuần kế tiếp của snapshot, không phải tuần hiện tại.")
    input_mode = st.radio("Nguồn dự báo", ["Lịch sử SKU–tuần", "Giao dịch gốc"], horizontal=True)
    uploaded = None
    raw_orders = raw_lines = None
    if input_mode == "Lịch sử SKU–tuần":
        uploaded = st.file_uploader("Lịch sử SKU–tuần: SKU_ID, WeekStart, WeeklyQuantity", type="csv")
    else:
        raw_orders = st.file_uploader("SalesOrders.csv", type="csv", key="orders")
        raw_lines = st.file_uploader("SalesOrderLines.csv", type="csv", key="lines")
        closed_week = st.date_input("Thứ Hai của tuần cuối đã chốt dữ liệu", value=pd.Timestamp(manifest["config"]["end_week"]).date())
        st.caption("Dùng cùng bộ làm sạch giao dịch lúc train, cách ly dòng lỗi, tổng hợp lịch SKU–tuần và giữ NA chưa xác minh.")
        orders_template = ROOT / "demo/input_templates/SalesOrders.csv"
        lines_template = ROOT / "demo/input_templates/SalesOrderLines.csv"
        st.download_button("Download SalesOrders.csv template", orders_template.read_bytes(), "SalesOrders.csv", "text/csv")
        st.download_button("Download SalesOrderLines.csv template", lines_template.read_bytes(), "SalesOrderLines.csv", "text/csv")
    st.caption("Nếu tuần thiếu trong CSV, lịch được bổ sung với nhãn thiếu. Không gửi dữ liệu cá nhân.")
    if st.button("Chạy dự báo từ mô hình đã lưu"):
        try:
            model_dir = demo_root / "model" if use_demo_package else run_dir / "models"
            locked = json.loads((model_dir / "champion.json").read_text(encoding="utf-8"))
            bundle = joblib.load(model_dir / locked["path"])
            if input_mode == "Giao dịch gốc":
                if raw_orders is None or raw_lines is None:
                    raise ValueError("Cần tải lên cả SalesOrders.csv và SalesOrderLines.csv")
                history, rejected, cleaning = history_from_transactions(
                    pd.read_csv(raw_orders, dtype="string"), pd.read_csv(raw_lines, dtype="string"),
                    start_week=bundle["config"]["start_week"], end_week=closed_week,
                    sku_universe=bundle.get("sku_universe", ()))
                st.dataframe(cleaning, hide_index=True)
                st.info(f"Đã cách ly {len(rejected):,} dòng giao dịch; xem quy tắc tiền xử lý trong tài liệu.")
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
    st.dataframe(result, hide_index=True)
    st.download_button("Tải dự báo", result.to_csv(index=False).encode("utf-8-sig"), "forecast.csv", "text/csv")
with tabs[6]:
    st.json(manifest)
    st.dataframe(load("reports/delta_tables.csv"), hide_index=True)
    st.dataframe(load("reports/split_summary.csv"), hide_index=True)
    for image in sorted((run_dir / "figures").glob("0[1-7]*.png")):
        st.image(str(image))
    st.dataframe(load("figures/interpretations.csv"), hide_index=True)
    st.download_button("Tải manifest", (run_dir / "manifest.json").read_bytes(), "manifest.json", "application/json")
with tabs[7]:
    research_base = ROOT / "artifacts/missing_weeks"
    research_runs = available_runs(research_base, "missing_weeks")
    if not research_runs:
        st.info("Chạy bộ thí nghiệm: python -m src.workflow experiment")
    else:
        research = st.selectbox("Lần chạy nghiên cứu", research_runs, format_func=lambda p: p.name)
        research_manifest = json.loads((research / "manifest.json").read_text(encoding="utf-8"))
        if research_manifest["mode"] != "full":
            st.warning("Smoke run: không dùng để kết luận kết quả cuối.")
        if Path(research_manifest["baseline_run"]).resolve() != run_dir.resolve():
            st.info(f"Thí nghiệm này dùng baseline {Path(research_manifest['baseline_run']).name}; các bảng dưới thuộc baseline đó.")
        st.write("Phương pháp bù chọn bằng Validation:", research_manifest["selected_recovery"])
        st.write("Challenger chọn bằng Validation:", research_manifest["validation_selected_challenger"])
        st.caption("Nhãn thật và các mốc thời gian giữ nguyên. Dự đoán bù chỉ tạo lịch sử đầu vào, không trở thành ground truth.")
        research_comparison = pd.read_csv(research / "main/comparison.csv")
        cohort = st.selectbox("Cohort nghiên cứu", ["common_learned", "common_with_ma4", "own"])
        table = research_comparison.loc[research_comparison.split.eq("test") & research_comparison.cohort.eq(cohort)]
        st.dataframe(table, hide_index=True)
        st.bar_chart(table.set_index("model").mae)
        st.dataframe(pd.read_csv(research / "main/paired_effects.csv"), hide_index=True)
        st.dataframe(pd.read_csv(research / "main/metrics_by_gap.csv"), hide_index=True)
        st.dataframe(pd.read_csv(research / "main/seed_stability.csv"), hide_index=True)
        with st.expander("Bù thiếu và cải thiện độ sẵn có của lịch sử"):
            st.dataframe(pd.read_csv(research / "recovery/availability_before_after.csv"), hide_index=True)
            st.dataframe(pd.read_csv(research / "recovery/summary.csv"), hide_index=True)
            st.caption("Các bài thử che điểm, che block và censoring dùng nhãn dương vốn đã biết. Không chứng minh giá trị thật của các tuần thiếu tự nhiên.")
        with st.expander("Đối soát tồn kho tái dựng"):
            st.json(json.loads((research / "audit/inventory_audit.json").read_text(encoding="utf-8")))
            st.caption("Tồn đầu bằng 0 trước movement đầu là giả định nếu không có Opening Balance. Tồn mạng lưới bằng 0 chưa phải nhãn hết hàng tại cửa hàng.")
        with st.expander("Kịch bản zero giả định: Croston/SBA/TSB và occurrence-size"):
            st.warning("Chỉ có giá trị nếu giả định log đủ và SKU tiếp tục hoạt động sau lần bán đầu. Không so trực tiếp điểm ở đây với điểm trên nhãn thật.")
            st.dataframe(pd.read_csv(research / "zero_sensitivity/comparison_ASSUMPTION_ONLY.csv"), hide_index=True)
            st.dataframe(pd.read_csv(research / "zero_sensitivity/occurrence_ASSUMPTION_ONLY.csv"), hide_index=True)
        with st.expander("Dự báo challenger cho tuần sau snapshot"):
            st.dataframe(pd.read_csv(research / "main/next_week_forecast.csv"), hide_index=True)
            st.caption("Challenger nghiên cứu được lưu riêng, chưa tự thay model trong tab demo gốc.")
        st.download_button("Tải báo cáo nghiên cứu", (research / "REPORT.md").read_bytes(), "missing_weeks_report.md", "text/markdown")
    completed_base=ROOT/'artifacts/completed_project'
    completed_runs=available_runs(completed_base, 'completed_project')
    if completed_runs:
        st.subheader('RECOVERED: dữ liệu mới và đánh giá nghiệp vụ')
        template_zip = ROOT / "demo/input_templates/RECOVERED_HGB_7_source_templates.zip"
        st.download_button("Download input templates for the current HGB champion (ZIP)", template_zip.read_bytes(), "RECOVERED_HGB_7_source_templates.zip", "application/zip")
        sample_zip = ROOT / "demo/input_data/RECOVERED_HGB_7_source_demo.zip"
        if sample_zip.is_file():
            st.download_button("Download populated raw-source demo ZIP (7 CSVs)", sample_zip.read_bytes(), sample_zip.name, "application/zip")
        completed=st.selectbox('Phiên bản phục vụ RECOVERED',completed_runs,format_func=lambda p:p.name)
        release=json.loads((completed/'manifest.json').read_text(encoding='utf-8'))
        selection=json.loads((completed/'reports/model_selection.json').read_text(encoding='utf-8')) if (completed/'reports/model_selection.json').exists() else {}
        criterion=selection.get('selection_rule','Validation của run bốn mô hình đã niêm phong')
        st.caption(f"Champion đang phục vụ: {release['selected_family']} · Tiêu chí chọn: {criterion}. Dự báo lượng bán quan sát H=1; tuần thiếu chưa xác minh vẫn giữ trống.")
        with st.expander('Chi phí dư/thiếu hàng theo kịch bản'):
            costs=pd.read_csv(completed/'reports/inventory_cost_scenarios.csv')
            scenario=st.selectbox('Tỷ lệ chi phí giả định',costs.scenario.unique().tolist())
            st.dataframe(costs.loc[costs.scenario.eq(scenario)],hide_index=True)
            st.caption('Chi phí chuẩn hóa với tỷ lệ giả định, chưa phải tiền tiết kiệm thực tế. Hiệu chỉnh lượng đề xuất chỉ dùng Validation; so sánh cùng nhãn Test được biết.')
            st.dataframe(pd.read_csv(completed/'reports/service_level_scenarios.csv'),hide_index=True)
        with st.expander('Phân nhóm hàng và hành động tham chiếu'):
            st.dataframe(pd.read_csv(completed/'reports/business_reference.csv'),hide_index=True)
            st.json(json.loads((completed/'reports/cluster_reference_metrics.json').read_text(encoding='utf-8')))
            st.caption('ABC theo đóng góp units; XYZ theo CV của Train. U là thiếu bằng chứng để phân loại. Đây là tham chiếu chính sách theo SAP, chưa phải nhãn chuyên gia độc lập.')
        with st.expander('Giám sát theo nhóm và yêu cầu tái huấn luyện'):
            st.dataframe(pd.read_csv(completed/'reports/group_monitoring.csv'),hide_index=True)
            st.dataframe(pd.read_csv(completed/'reports/retraining_decisions.csv'),hide_index=True)
        with st.expander('Chất lượng và bằng chứng độc lập'):
            st.dataframe(pd.read_csv(completed/'reports/recovered_quality_by_week.csv'),hide_index=True)
            st.json(json.loads((completed/'reports/evidence_status.json').read_text(encoding='utf-8')))
            st.caption('Thiếu evidence được ghi UNAVAILABLE. Timestamp lần xử lý hiện tại không chứng minh dữ liệu quá khứ đến đúng hạn.')
        st.markdown('[Quy ước ABC/XYZ – SAP](https://help.sap.com/docs/SAP_S4HANA_CLOUD/2bba750d1e124e1ea2a039bb1cd9b6c5/715c9c1479234351a27c9c01fce32cec.html) · [Khung chất lượng – GOV.UK](https://www.gov.uk/government/publications/the-government-data-quality-framework/the-government-data-quality-framework-guidance)')
        st.write('Dự báo RECOVERED từ nguồn mới')
        research_raw=st.text_input('Thư mục dữ liệu bán hàng, danh mục và tồn kho',str(ROOT/'data/raw'),key='research_raw')
        new_sources=st.file_uploader('Thay thế các CSV nguồn nếu có dữ liệu mới',type='csv',accept_multiple_files=True,key='research_sources')
        source_zip=st.file_uploader('Hoặc tải lên ZIP chứa đủ 7 CSV nguồn',type='zip',key='research_source_zip')
        research_history=st.file_uploader('Lịch sử SKU–tuần mới (tùy chọn)',type='csv',key='research_history')
        research_closed=st.date_input('Tuần đã chốt cho dự báo RECOVERED',value=pd.Timestamp('2025-12-22').date(),key='research_closed')
        st.caption('Cần SalesOrders, SalesOrderLines, Products, ProductVariants, Subcategories, InventoryMovements và InventoryBalances. Có thể đổi thư mục nguồn hoặc tải CSV thay thế; các phép biến đổi đã học được giữ cố định.')
        if st.button('Chạy dự báo RECOVERED từ nguồn mới'):
            try:
                from datetime import datetime,timezone
                import shutil
                from src.workflow.research_serving import predict_research
                request=ROOT/'artifacts/research_requests'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                staged=request/'source';staged.mkdir(parents=True)
                allowed={name+'.csv' for name in ['SalesOrders','SalesOrderLines','Products','ProductVariants','Subcategories','InventoryMovements','InventoryBalances']}
                if source_zip and new_sources:raise ValueError('Chọn một ZIP hoặc các CSV riêng, không tải cả hai kiểu cùng lúc')
                zip_overrides={}
                if source_zip:
                    import io,zipfile
                    try:
                        with zipfile.ZipFile(io.BytesIO(source_zip.getvalue())) as archive:
                            for member in archive.infolist():
                                if member.is_dir():continue
                                normalized=member.filename.replace('\\','/')
                                parts=normalized.split('/')
                                if normalized.startswith('/') or any(part=='..' for part in parts):
                                    raise ValueError('ZIP chứa đường dẫn không an toàn')
                                name=parts[-1]
                                if not name.lower().endswith('.csv'):continue
                                if name not in allowed:raise ValueError(f'CSV không được hỗ trợ trong ZIP: {name}')
                                if name in zip_overrides:raise ValueError(f'ZIP bị trùng tên bảng: {name}')
                                zip_overrides[name]=archive.read(member)
                    except zipfile.BadZipFile as exc:
                        raise ValueError('Tập tải lên không phải ZIP hợp lệ') from exc
                    missing=allowed-set(zip_overrides)
                    if missing:raise ValueError('ZIP thiếu bảng: '+', '.join(sorted(missing)))
                overrides={item.name:item for item in new_sources}
                if set(overrides)-allowed:raise ValueError('Chỉ tải lên các bảng nguồn được liệt kê')
                for name in allowed:
                    if name in zip_overrides:(staged/name).write_bytes(zip_overrides[name])
                    elif name in overrides:(staged/name).write_bytes(overrides[name].getvalue())
                    else:shutil.copy2(Path(research_raw)/name,staged/name)
                history=pd.read_csv(research_history,dtype={'SKU_ID':'string'},parse_dates=['WeekStart']) if research_history else None
                with threadpool_limits(limits=2):
                    result=predict_research(completed,staged,str(research_closed),request/'output',history)
                st.session_state['research_live_result']=(str(completed),result)
            except (ValueError,KeyError,FileNotFoundError,pd.errors.ParserError) as exc:
                st.error(str(exc))
        stored=st.session_state.get('research_live_result')
        forecast=stored[1] if stored and stored[0]==str(completed) else pd.read_csv(completed/'serve/next_week_forecast.csv')
        st.dataframe(forecast,hide_index=True)
        st.download_button('Tải dự báo RECOVERED',forecast.to_csv(index=False).encode('utf-8-sig'),'recovered_forecast.csv','text/csv')
        extensions=[]
        for path in sorted((ROOT/'artifacts/limitations_completed').glob('*'),reverse=True):
            if path.is_dir() and (path/'verification.json').exists():
                extension_manifest=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
                if extension_manifest.get('status')=='completed' and Path(extension_manifest['completed_run']).resolve()==completed.resolve():extensions.append(path)
        if extensions:
            st.subheader('Đối soát nguồn, cost theo SKU và AccTEMPO phụ')
            extension=st.selectbox('Phiên bản bằng chứng bổ sung',extensions,format_func=lambda p:p.name)
            with st.expander('Đối soát bán hàng – xuất kho – thanh toán và thời gian nghiệp vụ'):
                st.json(json.loads((extension/'audit/source_audit_summary.json').read_text(encoding='utf-8')))
                st.dataframe(pd.read_csv(extension/'audit/operational_delay_summary.csv'),hide_index=True)
                st.dataframe(pd.read_csv(extension/'audit/payment_review_queue.csv'),hide_index=True)
                st.dataframe(pd.read_csv(extension/'audit/negative_chronology_queue.csv').head(100),hide_index=True)
                st.caption('Đây là đối soát các kênh nội bộ và độ trễ sự kiện; không chứng nhận truth độc lập hay SLA nhận dữ liệu quá khứ.')
            with st.expander('Chi phí có giá/cost/lead time riêng từng SKU'):
                sku_costs=pd.read_csv(extension/'reports/sku_cost_scenarios.csv')
                sku_scenario=st.selectbox('Kịch bản carrying cost/markdown',sku_costs.scenario.unique().tolist(),key='sku_cost_scenario')
                st.dataframe(sku_costs.loc[sku_costs.scenario.eq(sku_scenario)],hide_index=True)
                st.caption('Giá, cost và receipt lead time chỉ dùng Train; quantile dùng Validation; lượng làm tròn nguyên. Đơn vị tiền của nguồn chưa xác minh tên tiền tệ; không phải tiết kiệm đã thực hiện.')
                st.download_button('Tải chi phí SKU',(extension/'reports/sku_cost_scenarios.csv').read_bytes(),'sku_cost_scenarios.csv','text/csv')
            with st.expander('AccTEMPO phụ: phân loại ba mức bán hàng'):
                st.dataframe(pd.read_csv(extension/'auxiliary/test_AccTEMPO_M1.csv'),hide_index=True)
                st.json(json.loads((extension/'auxiliary/selection.json').read_text(encoding='utf-8')))
                st.dataframe(pd.read_csv(extension/'auxiliary/measured_evidence.csv'),hide_index=True)
                st.caption('36 RNN/GRU/LSTM × các pha và RAW/MEDIAN/MEAN. Sáu sanity factors đo thực; chọn variant trên Validation. Điểm thuộc tác vụ phụ, không gán cho dự báo hồi quy H=1.')
            layer_summary=extension/'auxiliary/layers/layer_acctempo_m1.csv'
            if layer_summary.exists():
                with st.expander('AccTEMPO so sánh Bronze / Silver / Gold trên cùng cohort'):
                    layer_metrics=pd.read_csv(layer_summary)
                    st.dataframe(layer_metrics,hide_index=True)
                    st.json(json.loads((extension/'auxiliary/layers/layer_contract.json').read_text(encoding='utf-8')))
                    four_run=Path(release['four_model_run'])
                    forecast_validation=[]
                    for case in ['RAW','ENRICHED','RESEARCH_RECOVERED']:
                        score=pd.read_csv(four_run/case/'comparison.csv')
                        score=score.loc[score.split.eq('validation')&score.cohort.eq('common_learned')&score.model.eq('TabM')]
                        forecast_validation.append({'case':case,'TabM_validation_MAE':float(score.mae.iloc[0])})
                    st.dataframe(pd.DataFrame(forecast_validation),hide_index=True)
                    st.caption('Quyết định: Silver dẫn AccTEMPO phụ trên Validation; Gold/RECOVERED vẫn có ích cho hồi quy H=1 khi Validation MAE cải thiện. Giữ hai tiêu chí riêng: không bắt AccTEMPO thay MAE và không kết luận enrichment luôn tốt cho mọi tác vụ. Nhãn và cohort layer cố định từ Silver; Bronze giữ giao dịch thô, Gold dùng estimate RECOVERED.')
            st.markdown('[Phương pháp và nguồn TEMPO-DQ](https://doi.org/10.1016/j.ipm.2026.105175) · [Quy ước carrying cost – ISM](https://www.ismworld.org/supply-management-news-and-reports/news-publications/inside-supply-management-magazine/blog/2022/2022-01/the-monthly-metric-inventory-carrying-cost/)')
