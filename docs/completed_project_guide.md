> Cập nhật 16/12/2026: full pipeline mặc định chạy stability selection có augmentation train-only và refit champion. Lệnh `complete-project` không đối số cũng dùng các latest stability/champion artifacts.

# Chạy đồ án đã hoàn thiện

Champion hiện đang phục vụ là **HGB stability sau augmentation**, release `20261216T070814719691Z`. Sáu rolling origin cho HGB mean MAE 2,5048 (SD 0,0562), thắng 5/6; Validation một kỳ chọn TabM nhưng không quyết định champion. Xem [báo cáo stability](../artifacts/model_stability_selection/20261216T060441407830Z/REPORT.md), [model selection provenance](../artifacts/completed_project/20261216T070814719691Z/reports/model_selection.json), và [verification](../artifacts/completed_project/20261216T070814719691Z/verification.json). Test MAE 2,4893 là hồi cứu; giai đoạn này đã được xem ở phân tích trước.

Nguồn và giả định nghiệp vụ: [business_standards_sources.md](business_standards_sources.md).
Hợp đồng nguồn/evidence: [business_data_contract.md](business_data_contract.md).
Kết quả và đối chiếu giảng viên: [lecturer_requirements_completion.md](lecturer_requirements_completion.md).

## Đo cố định sáu chiều trên Bronze / Silver / Gold

Full end-to-end tự gọi bước đo này sau khi đã hoàn tất HGB release và source audit. Để đo lại mà không huấn luyện lại, chạy:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\measure_six_dimensions.py --snapshot-layers
$assessment = (Get-Content artifacts/quality_assessment/latest.json | ConvertFrom-Json).run_dir
Get-Content "$assessment\REPORT.md" -Encoding utf8
```

Nếu không truyền đường dẫn, script đọc `artifacts/end_to_end/latest.json` và `artifacts/completed_project/latest.json`; movement reconciliation lấy từ `artifacts/limitations_completed/latest.json`. Mỗi lần đo tạo report dưới `artifacts/quality_assessment/<run_id>/`; chỉ tạo snapshot version trong `data/{bronze,silver,enrich}/versions/<run_id>/` khi thêm `--snapshot-layers`. Current không bị ghi đè. Sáu rule SKU–tuần giữ nguyên giữa ba layer: Accuracy so target với InventoryMovements liên kết; Timeliness so tuần event mới nhất với cùng mốc chốt. Đây là phép đo so sánh snapshot; không đại diện audit độc lập hay SLA arrival lịch sử.

## Chạy từ các mô hình full đã có

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.workflow complete-project
$release = (Get-Content artifacts/completed_project/latest.json | ConvertFrom-Json).run_dir
.\.venv\Scripts\python.exe -m src.workflow verify-project --run-dir "$release"
.\.venv\Scripts\python.exe -m streamlit run app/workflow_dashboard.py
```

Lệnh không tune lại để tìm điểm Test tốt hơn. Nó kiểm chứng lineage, đóng gói mô hình và context, dựng RECOVERED từ giao dịch/danh mục/movement gốc, so đủ 190 cột và bốn forecast với artifact đã lưu. Sau đó xuất Delta Gold/Serve/monitoring, SQLite star schema, các kịch bản nghiệp vụ và kiểm tra hai origin.

Policy và evidence được snapshot vào run, kèm hash và đường dẫn nguồn gốc. Thay file cấu hình hoặc evidence đầu vào cho lần chạy mới không làm thay đổi bản đã niêm phong; verifier kiểm tra snapshot cũ. Model và context phục vụ cũng được kiểm tra checksum trước khi nạp.

Từ đầu với 27 CSV của một snapshot trong `data/raw/`:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.workflow run --with-experiments
```

Full pipeline luôn dùng stability selection sau augmentation để chọn family/config theo sáu rolling origin, sau đó refit artifact serving theo shared RECOVERED contract. Lệnh sau có thể dùng cho rõ ý:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.workflow run --with-stability-selection
```

Lệnh này chạy baseline → nghiên cứu tuần thiếu → so sánh bốn mô hình → stability selection trên sáu origin pre-Test với augmentation chỉ ở Train → refit champion → completion. Run hiện tại chọn HGB (5/6 origin wins). Stability evidence được kiểm tra dự đoán theo từng SKU-tuần, bootstrap theo tuần, cấu hình và feature contract trước khi nối vào completion. Completion xác nhận online/offline replay với champion refit theo shared 190-feature RECOVERED contract. Mỗi lần chạy tạo thư mục timestamp mới và cập nhật `latest.json`; các run và release cũ vẫn được giữ nguyên. `--quick` chỉ là smoke test, không phát hành champion.

Với baseline, missing-week và bốn mô hình đã có sẵn, chỉ cần chạy selector rồi tạo release mới như sau:

```powershell
$baseline = (Get-Content artifacts/end_to_end/latest.json | ConvertFrom-Json).run_dir
$research = (Get-Content artifacts/missing_weeks/latest.json | ConvertFrom-Json).run_dir
$four = (Get-Content artifacts/four_models/latest.json | ConvertFrom-Json).run_dir
.\.venv\Scripts\python.exe -X utf8 scripts\run_time_stable_model_selection.py --baseline-run "$baseline" --research-run "$research"
$stability = (Get-Content artifacts/model_stability_selection/latest.json | ConvertFrom-Json).run_dir
.\.venv\Scripts\python.exe -X utf8 -m src.workflow complete-project --four-model-run "$four" --stability-run "$stability"
```

Release mới ghi tiêu chí và hash của stability run; dashboard mặc định mở release mới nhất. Có thể chọn lại release TabM cũ trong danh sách để so sánh hoặc rollback. `--quick` chỉ dành smoke, không công bố completion full và không thể đi cùng `--with-stability-selection`.

## Demo từ nguồn mới

```powershell
$release = (Get-Content artifacts/completed_project/latest.json | ConvertFrom-Json).run_dir
.\.venv\Scripts\python.exe -X utf8 -m src.workflow predict-research --run-dir "$release" --raw-dir data/raw --closed-through-week 2025-12-22 --output-dir artifacts/live_recovered
```

Ngày trên là thứ Hai tuần cuối đã chốt của snapshot hiện tại, không phải tuần hiện tại ngoài thực tế. Forecast là 2025-12-29. Đổi `--raw-dir` và ngày chốt cho dữ liệu thật mới. Nguồn inventory cần đủ lịch sử movement/opening; prefix âm hoặc đầu vào lỗi bị từ chối. Các event sau origin bị cắt. Input, release và output phải tách biệt; không ghi vào nguồn hoặc release đã niêm phong.

Nếu cần dùng lịch SKU–tuần thay cho tổng hợp giao dịch, thêm `--history PATH`. Lịch sử mới được ghép với prefix đã đóng gói; không sửa nhãn đã fit và không tự tạo zero mới. Mọi override được snapshot và hash. Monitoring từ override chỉ phục vụ inference, **không được dùng kích hoạt retrain dựa trên raw khác**.

Dashboard: chọn phần **RECOVERED: dữ liệu mới và đánh giá nghiệp vụ** trong tab **Thí nghiệm tuần thiếu**. Chọn nguồn hoặc upload các CSV thay thế, khai báo tuần đã chốt, chạy dự báo. Transformer và model không fit lại. Bảng có MA4/RF/HGB/TabM cùng forecast của họ đã chọn bằng Validation; chi phí/kết quả Test không tự đổi champion.

## Monitoring và vòng retrain có điều kiện

Mỗi request tạo `monitoring/group_monitoring.csv`, `retraining_decisions.csv`, `historical_predictions.csv`, `status.json`, cùng `request.json` và snapshot lịch sử. Reference performance dùng **Validation predictions trước refit**, không dùng dự đoán in-sample sau refit.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.workflow retrain-project --run-dir "$release" --raw-dir data/raw --closed-through-week 2025-12-22 --monitoring-dir artifacts/live_recovered --if-triggered --plan-only
```

Snapshot không có tuần mới hoặc nhãn mới sẽ nhận `observe`, kể cả cảnh báo lịch sử cũ. Cần receipt mới đúng release/ngày chốt/hash raw; receipt từ lịch sử override bị từ chối. Với dữ liệu mới và trigger hợp lệ, bỏ `--plan-only` để train release ứng viên. Refresh định kỳ 30 ngày vẫn cần nhãn mới, không train lại snapshot cũ chỉ vì lịch đến hạn.

Ứng viên **không tự thay champion**. Gate so ứng viên với prior model trên cùng nhãn Validation mà prior chưa từng fit: ít nhất 4 tuần, 100 dòng, paired coverage≥80%, MAE giảm≥1%, WAPE≤40%. Đây là ngưỡng dự án. Thiếu window đủ mới hoặc không cải thiện thì giữ prior và lưu lý do. Không dùng Test để promote. Release cũ bất biến nên có thể rollback bằng cách chọn lại release; không sửa model bên trong.

Script một lần chạy cho công việc hàng tuần:

```powershell
.\scripts\run_weekly_review.ps1 -RawDirectory "C:\path\to\full_snapshot" -ClosedThroughWeek "YYYY-MM-DD"
```

Mặc định script chỉ forecast + kiểm tra kế hoạch. Thêm `-ExecuteRetraining` để cho phép thực thi khi trigger hợp lệ. Script có thể gọi từ lịch chạy của môi trường triển khai; repo không tự đăng ký một lịch nền trên máy người dùng.

## Nạp evidence thật khi có

`complete-project` nhận `--accuracy-evidence`, `--arrival-evidence`, `--annotation-evidence`. CSV mẫu trong mỗi release; schema và ý nghĩa ở hợp đồng dữ liệu. Ví dụ:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.workflow complete-project --accuracy-evidence evidence/accuracy.csv --arrival-evidence evidence/arrivals.csv --annotation-evidence evidence/annotations.csv
```

Đầu vào phải có khóa thuộc release, provenance và reviewer/log đúng schema. Evidence được snapshot nguyên file, hash và lưu bảng chuẩn hóa; không chỉ lưu điểm. Không truyền CSV mẫu trống để giả là evidence. Thiếu dữ liệu thì giữ UNAVAILABLE. AccTEMPO không có định nghĩa hồi quy; pipeline đo nó trên tác vụ phân loại ba mức riêng và nối kết quả với release trong artifact `limitations_completed/<run>/reports/acctempo_assessment.json`; không ghi score phân loại thành điểm HGB hồi quy. Phân loại ABC/XYZ hay một chuẩn nghiệp vụ không thể tự xác nhận hàng bán bằng zero hoặc timestamp arrival trong quá khứ.

## Notebook và kiểm thử

[Notebook 07](../notebooks/07_completed_business_workflow.ipynb) kiểm chứng Delta, tính lại chi phí, tham chiếu ABC/XYZ, cohort, các origin và trạng thái evidence. Notebook xuất kết quả bổ sung ra ngoài thư mục niêm phong.

```powershell
.\.venv\Scripts\python.exe -m pytest tests history/legacy_models/MA4/tests "history/legacy_models/random forest/tests" history/legacy_models/HGB/tests history/legacy_models/TabM/tests --import-mode=importlib -q
```

Kết quả chi phí chỉ mô tả **nhãn lượng bán đã biết**, với penalties chuẩn hóa và replenishment một kỳ. Không phải doanh thu tăng, nhu cầu mất do hết hàng hay lợi ích tài chính đã thực hiện.
