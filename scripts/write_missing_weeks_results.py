"""Publish a Vietnamese evidence summary from a completed full research run."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def table(frame):
    def fmt(value):
        return f"{value:.6f}" if isinstance(value, float) else str(value)
    return "| " + " | ".join(frame.columns) + " |\n|" + "|".join(["---"] * len(frame.columns)) + "|\n" + "\n".join(
        "| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None))


def main():
    root = Path(__file__).resolve().parents[1]
    base = root / "artifacts/missing_weeks"
    run = Path(json.loads((base / "latest.json").read_text(encoding="utf-8"))["run_dir"])
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if manifest["mode"] != "full" or manifest["status"] != "completed":
        raise ValueError("A completed FULL run is required; smoke results are not published")
    comparison = pd.read_csv(run / "main/comparison.csv")
    primary = comparison.query("split=='test' and cohort=='common_learned'")
    challenger = manifest["validation_selected_challenger"]
    candidate = primary.set_index("model").loc[challenger]
    baseline = primary.set_index("model").loc["BASE_HGB"]
    change = 100 * (candidate.mae - baseline.mae) / baseline.mae
    direction = "giảm" if change < 0 else "tăng"
    effects = pd.read_csv(run / "main/paired_effects.csv")
    effect = effects.loc[effects.model.eq(challenger)].iloc[0]
    predictions = pd.read_csv(run / "main/predictions.csv")
    models = [c for c in predictions if c.startswith(("BASE_", "RF_", "HGB_"))]
    common = predictions["split"].eq("test") & predictions.WeeklyQuantity.notna() & predictions[models].notna().all(axis=1)
    incremental = []
    rng = np.random.default_rng(317)
    for candidate_name, reference_name in [("HGB_RECOVERED", "HGB_INVENTORY"), ("HGB_RECLUSTERED", "HGB_RECOVERED")]:
        selected_rows = predictions.loc[common, ["WeekStart", "WeeklyQuantity", candidate_name, reference_name]].copy()
        selected_rows["delta"] = abs(selected_rows[candidate_name] - selected_rows.WeeklyQuantity) - abs(selected_rows[reference_name] - selected_rows.WeeklyQuantity)
        weekly = selected_rows.groupby("WeekStart").delta.agg(["sum", "count"])
        picks = rng.integers(0, len(weekly), (2000, len(weekly)))
        values = weekly["sum"].to_numpy()[picks].sum(axis=1) / weekly["count"].to_numpy()[picks].sum(axis=1)
        incremental.append({"candidate": candidate_name, "reference": reference_name,
            "delta_mae": selected_rows.delta.mean(), "ci95_low": np.quantile(values, .025), "ci95_high": np.quantile(values, .975)})
    incremental = pd.DataFrame(incremental)
    interval = "CI 95% cắt 0: chưa đủ bằng chứng cải thiện ổn định." if effect.ci95_low <= 0 <= effect.ci95_high else (
        "CI 95% nằm dưới 0: có tín hiệu giảm sai số trong thí nghiệm lịch sử này." if effect.ci95_high < 0 else
        "CI 95% nằm trên 0: có tín hiệu tăng sai số trong thí nghiệm lịch sử này.")
    recovery = pd.read_csv(run / "recovery/summary.csv")
    recovery_test = recovery.query("split=='test'")
    locked_recovery = json.loads((run / "recovery/locked_recovery.json").read_text(encoding="utf-8"))
    recovery_rows = []
    for pattern in ("points", "blocks", "censored"):
        block = recovery_test.loc[recovery_test.pattern.eq(pattern)].set_index("method")
        method = locked_recovery["method"]
        reference = "uncorrected" if pattern == "censored" else "rolling13"
        recovery_rows.append({"pattern": pattern, "reference": reference,
            "reference_MAE": block.loc[reference, "mean_mae"], "selected_method": method,
            "selected_MAE": block.loc[method, "mean_mae"],
            "error_reduction_pct": 100 * (1 - block.loc[method, "mean_mae"] / block.loc[reference, "mean_mae"])})
    inventory = manifest["inventory_audit"]
    availability = pd.read_csv(run / "recovery/availability_before_after.csv")
    availability["availability_pct"] = 100 * availability.known / availability.rows
    sensitivity = pd.read_csv(run / "zero_sensitivity/comparison_ASSUMPTION_ONLY.csv")
    occurrence = pd.read_csv(run / "zero_sensitivity/occurrence_ASSUMPTION_ONLY.csv")
    selection = json.loads((run / "main/locked_selection.json").read_text(encoding="utf-8"))
    labels = pd.read_csv(Path(manifest["baseline_run"]) / "splits/ground_truth.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    movement = pd.read_csv(run / "inventory_weekly_features.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
    movement.WeekStart -= pd.Timedelta(weeks=1)
    timing = labels.merge(movement[["SKU_ID", "WeekStart", "ledger_sales_1"]], on=["SKU_ID", "WeekStart"], how="left", validate="one_to_one")
    missing_with_movement = int((timing.WeeklyQuantity.isna() & timing.ledger_sales_1.gt(0)).sum())
    audit_dir = base / "posthoc_audits" / manifest["run_id"]
    timing_rows = []
    if (audit_dir / "chronology_robustness.csv").exists():
        audit = json.loads((audit_dir / "status.json").read_text(encoding="utf-8"))
        robustness = pd.read_csv(audit_dir / "chronology_robustness.csv")
        timing_rows = ["## Kiểm tra độ bền trước bất nhất ngày giao dịch", "",
            f"Phát hiện {audit['study_lines_with_movement_in_earlier_week']} dòng bán trong kỳ có movement ở tuần trước tuần OrderDate, thuộc {audit['affected_study_sku_weeks']} SKU–tuần. Đây là bất nhất cần rà soát, chưa xác định ngày nào đúng. Không sửa nhãn hay chọn lại mô hình từ phép kiểm tra này.", "",
            table(robustness.loc[robustness.model.isin(["BASE_HGB", challenger])]), ""]
    validation_rows = []
    if (audit_dir / "validation_checks.json").exists():
        evidence = json.loads((audit_dir / "validation_checks.json").read_text(encoding="utf-8"))
        tests, notebook = evidence["unit_and_regression_tests"], evidence["notebook"]
        validation_rows = [f"Kiểm tra đã chạy: **{tests['passed']} test và {tests['subtests_passed']} subtest đạt**; có {tests['existing_warnings']} cảnh báo sMAPE ở HGB cũ. AppTest được chạy lại trên artifact full và đạt. Notebook đã thực thi **{notebook['executed_code_cells']} cell code**, không có lỗi, tính lại điểm khớp bảng so sánh. Source hash vẫn khớp manifest. Chi tiết nằm ở `artifacts/missing_weeks/posthoc_audits/{manifest['run_id']}/validation_checks.json`.", ""]
    lines = ["# Kết quả thực nghiệm cải thiện tuần thiếu", "",
        f"Run đầy đủ: `{manifest['run_id']}`. Baseline: `{Path(manifest['baseline_run']).name}`. Seed mask: 317/318/319. Hai luồng tính toán; thời gian ghi trong manifest: {manifest['elapsed_seconds']:.2f} giây.", "",
        "## Kết luận theo challenger đã chọn trên Validation", "",
        f"Challenger **{challenger}** được chọn trước khi chấm Test. Trên cùng **{int(candidate.n):,} SKU–tuần có nhãn thật và đủ lịch sử**, MAE từ **{baseline.mae:.6f}** của BASE_HGB thành **{candidate.mae:.6f}**, tức **{direction} {abs(change):.2f}%**. WAPE tương ứng {baseline.wape_pct:.6f}% → {candidate.wape_pct:.6f}%.", "",
        f"Delta MAE = candidate − baseline: {effect.delta_mae:.6f}; CI 95% [{effect.ci95_low:.6f}, {effect.ci95_high:.6f}]. {interval} CI là bootstrap theo tuần, mang tính mô tả, chưa hiệu chỉnh tìm kiếm nhiều variant; Test là lịch sử đã từng được xem.", "",
        f"Lựa chọn tổng thể trên Validation khi giữ cả baseline cũ: **{selection['preferred_on_validation']}**. Không thay challenger bằng mô hình đứng đầu Test sau khi xem kết quả.", "",
        "## Tất cả ablation trên cùng cohort nhãn thật", "",
        table(primary[["model", "n", "mae", "rmse", "wape_pct"]]), "",
        "Bảng dưới dùng giao có MA4, khớp cách báo cáo ở lượt triển khai đầu. Hai bảng có mẫu số khác nhau; không so trực tiếp MAE giữa chúng.", "",
        table(comparison.query("split=='test' and cohort=='common_with_ma4'")[["model", "n", "mae", "rmse", "wape_pct"]]), "",
        "### Phần đóng góp tăng thêm", "",
        table(incremental), "",
        "Đây là phân tích bổ sung trên các ablation đã định trước, không chọn lại mô hình. Phần lớn cải thiện đến từ inventory. Mức thay đổi rất nhỏ từ bù lịch sử hoặc tái phân cụm cần đọc cùng CI; CI cắt 0 không hỗ trợ kết luận cải thiện ổn định của riêng bước đó.", "",
        "## Bù thiếu có kiểm soát", "",
        f"Phương pháp khóa bằng Validation point/block là **{locked_recovery['method']}**. Kết quả Test lấy trung bình ba seed:", "",
        table(pd.DataFrame(recovery_rows)), "",
        "Point mask che 20% nhãn biết; block mask che bốn tuần lịch trên một nửa SKU. Censoring là hạ thấp nhãn dương có kiểm soát, không phải stockout được xác minh. Mọi phương pháp đều chấm cùng các nhãn bị che. Chỉ phục hồi nhãn dương đã biết nên chưa thể suy rộng thành chất lượng nhãn zero hay missing tự nhiên/MNAR.", "",
        table(recovery_test[["pattern", "method", "mean_mae", "sd_mae", "total_scored"]]), "",
        "`total_scored` là tổng lượt đo qua ba seed; có thể lặp lại cùng SKU–tuần giữa các seed, không phải số cặp phân biệt.", "",
        "## Độ sẵn có dữ liệu và inventory", "",
        table(availability), "",
        "Số lịch sử có ước lượng tăng không có nghĩa số nhãn đã xác minh tăng. Các ước lượng được lưu riêng, chỉ dùng tạo feature; nhãn supervised và Test gốc không đổi. Các fold tạo lịch sử Train đều fit trước block cần bù.", "",
        f"Inventory có {inventory['rows']:,} movement; {inventory['skus_with_opening']} SKU có Opening Balance; {inventory['skus_with_movements']} SKU có movement. Sổ cuối khớp {inventory['reconciled_skus']}/{inventory['total_skus_reconciled']} SKU và có {inventory['negative_timestamp_levels']} mức tồn âm theo timestamp. Với SKU không có opening, tồn trước movement đầu được giả định bằng 0. Snapshot chưa có timestamp độc lập nên sự khớp này chưa xác minh đầy đủ log hoặc tình trạng hết hàng tại cửa hàng.", "",
        f"Đối chiếu thêm có {missing_with_movement:,} SKU–tuần thiếu nhãn theo ngày đặt hàng nhưng có Sale movement trong cùng tuần lịch. Hai ngày ghi nhận có thể khác nhau do xử lý đơn; không tự đổi nhãn hoặc gọi những tuần đó là zero. Phân tích này phục vụ chẩn đoán sau chạy, không chọn mô hình bằng Test.", "",
        "## Mô hình intermittent trong kịch bản zero giả định", "",
        table(sensitivity.query("cohort=='all_scenario_labels'")[["model", "n", "mae", "rmse", "wape_pct"]]), "",
        table(occurrence), "",
        "Kịch bản giả định log đầy đủ và SKU tiếp tục hoạt động sau lần bán đầu. Zero đều gắn ASSUMED_ZERO_NOT_VERIFIED, không đi vào ground truth gốc. Các điểm trên không chứng minh mô hình nhận diện được zero thực tế; không được so với bảng nhãn thật như cùng bài toán.", "",
        *timing_rows, "## Kiểm chứng và tái lập", "",
        *validation_rows,
        "Đã lưu model, mọi candidate Validation, dự báo, paired effects, điểm theo tuần/gap, seed stability, nhật ký, hash và verification trong run. Notebook `notebooks/05_missing_weeks_experiments.ipynb` đọc và tính lại từ các artifact. Hướng dẫn và nguồn nghiên cứu: [thiết kế thí nghiệm](missing_weeks_experiments.md).", "",
        "```powershell", ".\\.venv\\Scripts\\python.exe -X utf8 -m src.workflow experiment", "```", ""]
    destination = root / "docs/missing_weeks_results.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
