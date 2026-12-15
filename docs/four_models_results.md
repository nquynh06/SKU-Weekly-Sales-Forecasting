# Kết quả bốn mô hình trên cùng đầu vào

Run đầy đủ: `20261214T171503849882Z`. Thời gian huấn luyện và kiểm chứng: 6.5 phút. Dùng thư viện TabM chính thức 0.0.3, Torch 2.10.0 CPU, seed 317; ba cấu hình mỗi bộ đặc trưng, tối đa 40 epoch/cấu hình.

Baseline nguồn: `20261214T153827117411Z`; nghiên cứu nguồn: `20261214T161426850061Z`. RF/HGB được nạp lại từ run nguồn đã xác minh; dự báo Test được replay đối chiếu, không tune lại cây. TabM được huấn luyện đầy đủ, không dùng điểm smoke run.

**Tái lập full tích hợp mới nhất:** `20261214T200105032439Z`, nối baseline `20261214T193839853759Z` và nghiên cứu `20261214T194633599912Z`; verification passed cho RAW/ENRICHED/RESEARCH_RECOVERED, cùng input và tính lại metric. Bảng dưới đây được tái lập trong lượt mới.

## Cùng mẫu Test của cả bốn mô hình

| Bộ đặc trưng | Mô hình | n | MAE ↓ | RMSE ↓ | WAPE % ↓ |
|---|---|---:|---:|---:|---:|
| RAW | MA4 | 10,662 | 3.098199 | 4.288673 | 31.813892 |
| RAW | RF | 10,662 | 3.036430 | 4.156096 | 31.179619 |
| RAW | HGB | 10,662 | 2.962441 | 4.054814 | 30.419858 |
| RAW | TabM | 10,662 | 3.049470 | 4.232382 | 31.313516 |
| ENRICHED | MA4 | 10,662 | 3.098199 | 4.288673 | 31.813892 |
| ENRICHED | RF | 10,662 | 2.824308 | 3.890759 | 29.001435 |
| ENRICHED | HGB | 10,662 | 2.764490 | 3.789751 | 28.387191 |
| ENRICHED | TabM | 10,662 | 2.840926 | 3.950732 | 29.172075 |
| RESEARCH_RECOVERED | MA4 | 10,662 | 3.098199 | 4.288673 | 31.813892 |
| RESEARCH_RECOVERED | RF | 10,662 | 2.755085 | 3.744825 | 28.290616 |
| RESEARCH_RECOVERED | HGB | 10,662 | 2.664915 | 3.597366 | 27.364708 |
| RESEARCH_RECOVERED | TabM | 10,662 | 2.810776 | 3.942858 | 28.862483 |

TabM cải thiện 6.84% MAE khi thêm enrichment cơ bản so với RAW; bộ phục hồi tuần thiếu cải thiện 7.83% so với RAW và 1.06% so với ENRICHED.

Tuy nhiên TabM chưa vượt HGB trên cả ba trường hợp. Ở bộ RESEARCH_RECOVERED, MAE TabM là 2.810776, HGB là 2.664915; TabM có MAE cao hơn 5.47%. Việc hoàn thiện TabM làm đầy đủ đối chứng, không phải bằng chứng deep learning tốt hơn cây.

## Cùng mẫu ba mô hình học

MA4 không có dự báo khi thiếu một trong bốn lag. Trên cohort đủ điều kiện cho RF/HGB/TabM, điểm được ghi riêng:

| Bộ đặc trưng | Mô hình | n | MAE ↓ | WAPE % ↓ |
|---|---|---:|---:|---:|
| RAW | RF | 12,320 | 2.830613 | 32.033979 |
| RAW | HGB | 12,320 | 2.767036 | 31.314483 |
| RAW | TabM | 12,320 | 2.839965 | 32.139814 |
| ENRICHED | RF | 12,320 | 2.632113 | 29.787566 |
| ENRICHED | HGB | 12,320 | 2.580588 | 29.204449 |
| ENRICHED | TabM | 12,320 | 2.641092 | 29.889179 |
| RESEARCH_RECOVERED | RF | 12,320 | 2.561837 | 28.992247 |
| RESEARCH_RECOVERED | HGB | 12,320 | 2.483699 | 28.107968 |
| RESEARCH_RECOVERED | TabM | 12,320 | 2.602459 | 29.451969 |

## Lựa chọn bằng Validation

| Bộ đặc trưng | Candidate TabM | Epoch refit | Validation MAE TabM | Họ tốt nhất trên Validation |
|---|---:|---:|---:|---|
| RAW | 2 | 18 | 2.702611 | TabM |
| ENRICHED | 2 | 33 | 2.549504 | HGB |
| RESEARCH_RECOVERED | 0 | 20 | 2.442706 | TabM |

Cấu hình và epoch được khóa trước Test; refit Train+Validation với số epoch đã chọn. Không chọn mô hình bằng điểm Test. Đường học, số tham số và thời gian từng candidate nằm trong `validation_search.json` và `candidate_*_learning_curve.json`.

## Bằng chứng đầu vào và nhãn

- RF/HGB/TabM dùng cùng hàng, nhãn và ma trận đặc trưng có thứ tự: RAW 7 cột; ENRICHED 17 cột; RESEARCH_RECOVERED 190 cột. Hash khóa/nhãn/X theo split bằng nhau, đã tính lại từ parquet. Tiền xử lý riêng của từng mô hình chỉ fit trên tập được phép.
- Cùng lịch, H=1, điều kiện lịch sử và mốc Train/Validation/Test. MA4 dùng bốn lag trên cùng lịch; so sánh chính dùng giao dự báo cả bốn họ.
- 117.260 SKU–tuần, 68.317 nhãn dương quan sát được, 48.943 tuần chưa xác minh; không có verified zero. Giá trị phục hồi chỉ tạo đặc trưng lịch sử, không thay ground truth.
- Nạp lại TabM từ joblib rồi dự báo Test và tuần sau snapshot khớp kết quả đã lưu. Forecast là tuần 2025-12-29 của snapshot, không phải tuần hiện tại.

Verification lượt full tích hợp mới nhất: `{"status": "passed", "families": ["MA4", "RF", "HGB", "TabM"], "cases": {"RAW": 10662, "ENRICHED": 10662, "RESEARCH_RECOVERED": 10662}, "same_input_verified": true, "original_labels_unchanged": true, "test_metrics_recomputed": true, "hashed_outputs": 30}`.

Các điểm trên đo lượng bán ở tuần có nhãn quan sát. Chưa thể kết luận đã phục hồi chính xác tuần thiếu tự nhiên, nhu cầu bị censor bởi tồn kho, hoặc có khác biệt thống kê có ý nghĩa giữa các họ mô hình. Test đã được khảo sát qua các vòng trước; cần dữ liệu tương lai mới để xác nhận độc lập. Các thí nghiệm giả định zero vẫn tách riêng trong báo cáo tuần thiếu.

## Kiểm tra và tái lập

Lượt cũ đã chạy 58 tests và 5 subtests; có một warning sMAPE ở test HGB standalone. Lượt full tích hợp mới nhất đã chạy từ 27 CSV qua baseline, nghiên cứu tuần thiếu và TabM; các verification đều passed. Sau đó, RF/HGB/TabM được refit với seed 317/318/319 trên cùng Train+Validation/Test và cùng feature transforms, không dùng Test để chọn cấu hình. Bảng chi tiết và summary nằm trong `artifacts/four_models_stability/20261214T201334311913Z/`; MAE std lớn nhất: RF 0,00211, HGB 0, TabM 0,02089 (RECOVERED). [Error audit](../artifacts/four_models_error_audit/20261214T201451429929Z/) chứa 600 top errors và weekly metrics. Các kết quả này phản ánh Test lịch sử đã xem, không phải đánh giá prospective hay nhiều-origin.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.workflow complete-tabm
$tabmRun = (Get-Content artifacts/four_models/latest.json | ConvertFrom-Json).run_dir
.\.venv\Scripts\python.exe -m src.workflow verify-four-models --run-dir $tabmRun

# Đo độ ổn định seed trên run full đã kiểm chứng
.\.venv\Scripts\python.exe -X utf8 scripts\run_seed_stability.py --run-dir $tabmRun
```

[Hướng dẫn đầy đủ và lệnh từ dữ liệu thô](tabm_shared_pipeline.md). [Notebook tính lại metric, fingerprint và dự báo model đã lưu](../notebooks/06_four_models_shared_input.ipynb).

Notebook đã thực thi 7 cell code, không lỗi. Dashboard đã kiểm tra cả hai cohort; dự báo online TabM RAW/ENRICHED khớp offline trên đủ 902 SKU. Hồ sơ: `artifacts/four_models/posthoc_audits/20261214T171503849882Z/validation_checks.json`.
