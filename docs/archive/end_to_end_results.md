# Kết quả kiểm chứng workflow — 14/12/2026

> Báo cáo lịch sử, đã được thay thế cho trạng thái pipeline/champion hiện hành. Các run và metric bên dưới ghi nhận pipeline ngày 14/12/2026, trước augmentation train-only và stability selection sáu origin. Không dùng kết luận champion hoặc lệnh cũ trong báo cáo này để chạy hiện tại. Champion hiện hành là HGB Stability sau augmentation, release artifacts/completed_project/20261216T070814719691Z; xem completed_project_guide.md và README.md.

## Lượt full tích hợp mới nhất

Lệnh đã dùng cho lượt chạy lịch sử này là `python -m src.workflow run --with-experiments` từ 27 CSV nguồn. Đây chỉ là thông tin provenance của lần chạy ngày 14/12/2026; không dùng để chạy pipeline hiện hành.

- Baseline: `20261214T193839853759Z` — verification passed, 112 đầu ra checksum, 42 Delta tables.
- Nghiên cứu tuần thiếu: `20261214T194633599912Z` — verification passed, 49 đầu ra, nhãn gốc và forward cross-fit giữ nguyên.
- Bốn mô hình: `20261214T200105032439Z` — verification passed, 30 đầu ra; cùng input/labels, test metrics tính lại trên RAW, ENRICHED và RECOVERED.
- Độ ổn định: `artifacts/four_models_stability/20261214T201334311913Z/` — RF/HGB/TabM refit với seed 317/318/319 trên cùng 10.662 Test rows; không chọn lại mô hình bằng Test.
- Dictionary mới: 159 trường, không còn mô tả fallback chung. DQ theo tuần: 1.560 dòng cho 130 tuần × 2 layer × 6 chiều; accuracy là PROXY và timeliness là UNAVAILABLE.
- Kiểm tra sau thay đổi: `tests/test_workflow.py` và `tests/test_workflow_dashboard.py` — **13 passed**.

Run chi tiết dưới đây ban đầu được lập từ baseline cũ cùng snapshot; các metric chính được tái lập trong lượt tích hợp mới. Test lịch sử đã từng được xem, nên đây không phải đánh giá blind prospective.

Run đầy đủ: `20261214T153827117411Z`, thực hiện trên Windows, Python 3.10, seed 317 và hai luồng tính toán. Cấu hình tại `configs/end_to_end.json`; các phiên bản lõi đã chạy được ghi trong `requirements-workflow.lock.txt`. Thời gian xử lý ghi trong manifest: 153,29 giây, chưa tính toàn bộ thao tác kiểm tra sau run.

Không sử dụng kết quả smoke để lập bảng dưới đây. Đường dẫn của baseline lịch sử: `artifacts/end_to_end/20261214T153827117411Z/`. Con trỏ hiện hành `artifacts/end_to_end/latest.json` trỏ tới baseline full tích hợp `20261214T193839853759Z`.

## Dữ liệu và lưu trữ

- 27 CSV nguồn được snapshot, băm SHA256 và nạp vào Delta Bronze.
- 556.094 dòng bán thuộc đơn hoàn tất; 23.478 dòng bị loại có lý do.
- 117.260 SKU–tuần, 902 SKU, 130 tuần.
- 68.317 nhãn dương, 48.943 nhãn chưa xác minh, 0 nhãn zero đã xác minh.
- Train: 91 tuần / 44.927 nhãn; Validation: 19 tuần / 10.997 nhãn; Test: 20 tuần / 12.393 nhãn.
- 42 bảng Delta, star schema và SQLite được xuất; tổng Quantity của BI khớp giao dịch sạch.
- Baseline lịch sử có 102 tệp đầu ra checksum; baseline full tích hợp mới kiểm tra 112. Các bảng Delta được đọc lại theo version và đối soát số dòng.

## So sánh trên cùng 10.662 SKU–tuần Test

| Mô hình | MAE (sản phẩm) | RMSE | WAPE |
|---|---:|---:|---:|
| MA4 | 3,098199 | 4,288673 | 31,813892% |
| RF RAW | 3,036430 | 4,156096 | 31,179619% |
| HGB RAW | 2,962441 | 4,054814 | 30,419858% |
| TabM RAW | 3,049470 | 4,232382 | 31,313516% |
| RF RAW+Enriched | 2,824308 | 3,890759 | 29,001435% |
| HGB RAW+Enriched | 2,764490 | 3,789751 | 28,387191% |
| TabM RAW+Enriched | 2,840926 | 3,950732 | 29,172075% |

RAW là đặc trưng cơ sở trên dữ liệu đã làm sạch. MA4 được dùng chung như baseline; RF, HGB và TabM chạy ở cả hai nhóm đặc trưng. HGB_ENRICHED được chọn bằng Validation MAE trước khi chấm Test. Đây là dữ liệu lịch sử đã từng được khảo sát trong repo, không phải một holdout triển vọng hoàn toàn chưa xem.

Độ phủ trên nhãn Test: MA4 10.662/12.393 = 86,03%; mỗi RF/HGB 12.320/12.393 = 99,41%. Trên cohort riêng 12.320 nhãn, champion đạt MAE 2,580588 và WAPE 29,204449%. Không so trực tiếp điểm cohort riêng này với MA4 để xếp hạng.

Tác động làm giàu, delta MAE = Enriched − RAW trên cohort chung:

| Họ mô hình | Delta MAE | CI 95% bootstrap theo tuần |
|---|---:|---|
| RF | −0,212123 | [−0,247255; −0,178774] |
| HGB | −0,197952 | [−0,225899; −0,170738] |

Cả hai giảm sai số trong thí nghiệm lịch sử này. Khoảng tin cậy là ước lượng mô tả với 20 tuần Test, không chứng minh hiệu quả trên dữ liệu tương lai hoặc nhu cầu bị mất do hết hàng.

## Kiểm thử và demo

Lệnh kiểm thử đã chạy:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m pytest tests history/legacy_models/MA4/tests "history/legacy_models/random forest/tests" history/legacy_models/HGB/tests --import-mode=importlib -q
```

Kết quả của lệnh test lịch sử: **38 passed, 5 subtests passed**. Có một RuntimeWarning sMAPE trong module HGB độc lập cũ; không có test thất bại. Lệnh cũ không chạy TabM độc lập; TabM chính thức hiện đã nằm trong workflow và được huấn luyện/kiểm chứng riêng trong lượt full tích hợp mới nhất.

Các kiểm tra quan trọng gồm thay đổi nhãn tuần mục tiêu/tương lai không đổi đặc trưng quá khứ, giữ đúng khoảng trống lịch, không refit enrichment khi transform, đọc lại version Delta, chấm chung cohort, kiểm tra PSI cột hằng/ngoài miền và so sánh chính xác giá trị đặc trưng offline/online.

Dashboard đã được kiểm tra bằng Streamlit AppTest: tải đủ bảy tab, năm KPI và bấm dự báo từ model đã lưu. Notebook đã thực thi đủ **10 cell code**, tính lại điểm từ dự báo và đối chiếu với bảng comparison; bản đã chạy nằm tại `artifacts/notebook_checks/executed_measurement.ipynb`.

Demo CLI từ `SalesOrders.csv` và `SalesOrderLines.csv` qua cùng bộ làm sạch cho kết quả **trùng bảng dự báo đã lưu**: 902 SKU, 707 SKU có đủ lịch sử để dự báo, tuần mục tiêu **29/12/2025**. Các SKU còn lại giữ prediction trống kèm lý do. Đây là tuần sau snapshot, không phải tuần hiện tại 14/12/2026.

`pip check`: không phát hiện phụ thuộc bị hỏng. `git diff --check`: không phát hiện lỗi whitespace.

## Giới hạn phải nêu trong báo cáo

1. Những tuần chưa xác minh không được gán zero; độ chính xác dự báo chỉ đo trên nhãn đã biết.
2. Trạng thái completed là trạng thái cuối trong snapshot; chưa xác minh thời điểm từng nhãn lịch sử thực sự sẵn có tại origin.
3. Timeliness SLA chưa đo được vì thiếu timestamp nạp/arrival. Accuracy đối soát với giao dịch sạch chỉ là proxy, không phải kiểm toán thực tế độc lập.
4. Chưa có nhãn phân khúc độc lập; purity/entropy/ARI của clustering dùng volume-bin Train làm proxy tham chiếu.
5. AccTEMPO nguyên bản dùng bằng chứng phân loại nhiều lớp. Đã có hàm tính M1/M2/M3 và kiểm thử; pipeline hồi quy ghi không áp dụng trực tiếp, không bịa điểm AccTEMPO.

Xem [hướng dẫn end-to-end và đối chiếu yêu cầu](../end_to_end.md) để chạy lại, đọc quy tắc xử lý và vận hành monitoring.
