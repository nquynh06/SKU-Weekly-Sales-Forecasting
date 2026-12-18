# Kết quả thực nghiệm cải thiện tuần thiếu

> **Báo cáo lịch sử (14/12/2026).** Các model, cohort và lệnh tích hợp trong tài liệu này thuộc workflow trước HGB Stability + augmentation; không dùng để chọn champion hoặc chạy lại pipeline hiện hành. Xem [kết quả chọn champion hiện hành](../data_improvement_decisions.md#stability-selection-after-augmentation) và [README](../../README.md).

Run đầy đủ: `20261214T161426850061Z`. Baseline: `20261214T153827117411Z`. Seed mask: 317/318/319. Hai luồng tính toán; thời gian ghi trong manifest: 1974.55 giây.

**Run tích hợp lịch sử:** `20261214T194633599912Z`, chạy từ baseline `20261214T193839853759Z`; verification passed (49 output hashes, nhãn gốc không đổi, forward cross-fit nhân quả, 12.320 common rows). Bảng dưới ghi lại kết quả của run này, không phải kết quả champion hiện hành.

## Kết luận theo challenger đã chọn trên Validation

Challenger **HGB_RECOVERED** được chọn trước khi chấm Test. Trên cùng **12,320 SKU–tuần có nhãn thật và đủ lịch sử**, MAE từ **2.580588** của BASE_HGB thành **2.483699**, tức **giảm 3.75%**. WAPE tương ứng 29.204449% → 28.107968%.

Delta MAE = candidate − baseline: -0.096888; CI 95% [-0.117939, -0.077123]. CI 95% nằm dưới 0: có tín hiệu giảm sai số trong thí nghiệm lịch sử này. CI là bootstrap theo tuần, mang tính mô tả, chưa hiệu chỉnh tìm kiếm nhiều variant; Test là lịch sử đã từng được xem.

Lựa chọn tổng thể trên Validation khi giữ cả baseline cũ: **HGB_RECOVERED**. Không thay challenger bằng mô hình đứng đầu Test sau khi xem kết quả.

## Tất cả ablation trên cùng cohort nhãn thật

| model | n | mae | rmse | wape_pct |
|---|---|---|---|---|
| BASE_RF | 12320 | 2.632113 | 3.701892 | 29.787566 |
| BASE_HGB | 12320 | 2.580588 | 3.608459 | 29.204449 |
| RF_GAP | 12320 | 2.645758 | 3.729468 | 29.941978 |
| HGB_GAP | 12320 | 2.584536 | 3.618017 | 29.249136 |
| RF_PEER | 12320 | 2.634828 | 3.708192 | 29.818290 |
| HGB_PEER | 12320 | 2.583132 | 3.612376 | 29.233242 |
| RF_INVENTORY | 12320 | 2.562844 | 3.559972 | 29.003645 |
| HGB_INVENTORY | 12320 | 2.486744 | 3.424801 | 28.142419 |
| RF_RECOVERED | 12320 | 2.561837 | 3.557806 | 28.992247 |
| HGB_RECOVERED | 12320 | 2.483699 | 3.420193 | 28.107968 |
| RF_RECLUSTERED | 12320 | 2.562681 | 3.558916 | 29.001797 |
| HGB_RECLUSTERED | 12320 | 2.485912 | 3.425533 | 28.133006 |

Bảng dưới dùng giao có MA4, khớp cách báo cáo ở lượt triển khai đầu. Hai bảng có mẫu số khác nhau; không so trực tiếp MAE giữa chúng.

| model | n | mae | rmse | wape_pct |
|---|---|---|---|---|
| MA4 | 10662 | 3.098199 | 4.288673 | 31.813892 |
| BASE_RF | 10662 | 2.824308 | 3.890759 | 29.001435 |
| BASE_HGB | 10662 | 2.764490 | 3.789751 | 28.387191 |
| RF_GAP | 10662 | 2.841966 | 3.918772 | 29.182757 |
| HGB_GAP | 10662 | 2.768791 | 3.797460 | 28.431361 |
| RF_PEER | 10662 | 2.829010 | 3.895411 | 29.049719 |
| HGB_PEER | 10662 | 2.765558 | 3.791741 | 28.398160 |
| RF_INVENTORY | 10662 | 2.754073 | 3.744993 | 28.280227 |
| HGB_INVENTORY | 10662 | 2.666001 | 3.600889 | 27.375861 |
| RF_RECOVERED | 10662 | 2.755085 | 3.744825 | 28.290616 |
| HGB_RECOVERED | 10662 | 2.664915 | 3.597366 | 27.364708 |
| RF_RECLUSTERED | 10662 | 2.755609 | 3.744160 | 28.296003 |
| HGB_RECLUSTERED | 10662 | 2.668085 | 3.603754 | 27.397262 |

### Phần đóng góp tăng thêm

| candidate | reference | delta_mae | ci95_low | ci95_high |
|---|---|---|---|---|
| HGB_RECOVERED | HGB_INVENTORY | -0.003044 | -0.008133 | 0.001658 |
| HGB_RECLUSTERED | HGB_RECOVERED | 0.002212 | -0.002476 | 0.006718 |

Đây là phân tích bổ sung trên các ablation đã định trước, không chọn lại mô hình. Phần lớn cải thiện đến từ inventory. Mức thay đổi rất nhỏ từ bù lịch sử hoặc tái phân cụm cần đọc cùng CI; CI cắt 0 không hỗ trợ kết luận cải thiện ổn định của riêng bước đó.

## Bù thiếu có kiểm soát

Phương pháp khóa bằng Validation point/block là **hgb**. Kết quả Test lấy trung bình ba seed:

| pattern | reference | reference_MAE | selected_method | selected_MAE | error_reduction_pct |
|---|---|---|---|---|---|
| points | rolling13 | 2.736536 | hgb | 2.593675 | 5.220499 |
| blocks | rolling13 | 2.699555 | hgb | 2.532954 | 6.171443 |
| censored | uncorrected | 5.842677 | hgb | 2.509478 | 57.049177 |

Point mask che 20% nhãn biết; block mask che bốn tuần lịch trên một nửa SKU. Censoring là hạ thấp nhãn dương có kiểm soát, không phải stockout được xác minh. Mọi phương pháp đều chấm cùng các nhãn bị che. Chỉ phục hồi nhãn dương đã biết nên chưa thể suy rộng thành chất lượng nhãn zero hay missing tự nhiên/MNAR.

| pattern | method | mean_mae | sd_mae | total_scored |
|---|---|---|---|---|
| blocks | global_median | 5.447407 | 0.212982 | 3669 |
| blocks | hgb | 2.532954 | 0.050401 | 3669 |
| blocks | hierarchical_peer | 3.127294 | 0.087883 | 3669 |
| blocks | locf | 3.617479 | 0.078234 | 3669 |
| blocks | rolling13 | 2.699555 | 0.060460 | 3669 |
| blocks | sku_median | 3.015048 | 0.139106 | 3669 |
| censored | global_median | 4.959850 | 0.149396 | 3669 |
| censored | hgb | 2.509478 | 0.046359 | 3669 |
| censored | hierarchical_peer | 3.091003 | 0.087063 | 3669 |
| censored | locf | 3.512824 | 0.060587 | 3669 |
| censored | rolling13 | 2.658448 | 0.064677 | 3669 |
| censored | sku_median | 2.937256 | 0.117035 | 3669 |
| censored | uncorrected | 5.842677 | 0.172899 | 3669 |
| points | global_median | 5.324728 | 0.077000 | 7437 |
| points | hgb | 2.593675 | 0.076977 | 7437 |
| points | hierarchical_peer | 3.069345 | 0.086131 | 7437 |
| points | locf | 3.588678 | 0.179554 | 7437 |
| points | rolling13 | 2.736536 | 0.105165 | 7437 |
| points | sku_median | 3.007799 | 0.096231 | 7437 |

`total_scored` là tổng lượt đo qua ba seed; có thể lặp lại cùng SKU–tuần giữa các seed, không phải số cặp phân biệt.

## Độ sẵn có dữ liệu và inventory

| stage | known | rows | meaning | availability_pct |
|---|---|---|---|---|
| original_labels | 68317 | 117260 | verified label availability | 58.261129 |
| estimated_history | 84639 | 117260 | history input availability only, includes estimates | 72.180624 |

Số lịch sử có ước lượng tăng không có nghĩa số nhãn đã xác minh tăng. Các ước lượng được lưu riêng, chỉ dùng tạo feature; nhãn supervised và Test gốc không đổi. Các fold tạo lịch sử Train đều fit trước block cần bù.

Inventory có 961,048 movement; 388 SKU có Opening Balance; 877 SKU có movement. Sổ cuối khớp 902/902 SKU và có 0 mức tồn âm theo timestamp. Với SKU không có opening, tồn trước movement đầu được giả định bằng 0. Snapshot chưa có timestamp độc lập nên sự khớp này chưa xác minh đầy đủ log hoặc tình trạng hết hàng tại cửa hàng.

Đối chiếu thêm có 1,352 SKU–tuần thiếu nhãn theo ngày đặt hàng nhưng có Sale movement trong cùng tuần lịch. Hai ngày ghi nhận có thể khác nhau do xử lý đơn; không tự đổi nhãn hoặc gọi những tuần đó là zero. Phân tích này phục vụ chẩn đoán sau chạy, không chọn mô hình bằng Test.

## Mô hình intermittent trong kịch bản zero giả định

| model | n | mae | rmse | wape_pct |
|---|---|---|---|---|
| MA4 | 16513 | 2.225474 | 3.567956 | 34.185667 |
| HGB | 16513 | 1.962024 | 3.034263 | 30.138795 |
| RF | 16513 | 2.002394 | 3.149118 | 30.758928 |
| OCCURRENCE_SIZE | 16513 | 1.949218 | 3.039904 | 29.942073 |
| Croston | 16513 | 3.610632 | 5.554888 | 55.463179 |
| SBA | 16513 | 3.458497 | 5.213461 | 53.126228 |
| TSB | 16513 | 2.147693 | 3.438194 | 32.990871 |
| HGB_TSB_BLEND | 16513 | 1.962024 | 3.034263 | 30.138795 |

| model | n | f1_at_0_5 | brier | labels |
|---|---|---|---|---|
| OCCURRENCE_SIZE | 16730 | 0.963550 | 0.039793 | positive vs ASSUMED zero |

Kịch bản giả định log đầy đủ và SKU tiếp tục hoạt động sau lần bán đầu. Zero đều gắn ASSUMED_ZERO_NOT_VERIFIED, không đi vào ground truth gốc. Các điểm trên không chứng minh mô hình nhận diện được zero thực tế; không được so với bảng nhãn thật như cùng bài toán.

## Kiểm tra độ bền trước bất nhất ngày giao dịch

Phát hiện 490 dòng bán trong kỳ có movement ở tuần trước tuần OrderDate, thuộc 489 SKU–tuần. Đây là bất nhất cần rà soát, chưa xác định ngày nào đúng. Không sửa nhãn hay chọn lại mô hình từ phép kiểm tra này.

| cohort | model | n | mae | rmse | wape_pct |
|---|---|---|---|---|---|
| original_common | BASE_HGB | 12320 | 2.580588 | 3.608459 | 29.204449 |
| original_common | HGB_RECOVERED | 12320 | 2.483699 | 3.420193 | 28.107968 |
| exclude_chronology_conflicts | BASE_HGB | 12229 | 2.569421 | 3.590938 | 29.187716 |
| exclude_chronology_conflicts | HGB_RECOVERED | 12229 | 2.472311 | 3.402197 | 28.084575 |

## Kiểm chứng run lịch sử

Kiểm tra đã chạy: **49 test và 5 subtest đạt**; có 1 cảnh báo sMAPE ở HGB cũ. AppTest được chạy lại trên artifact full và đạt. Notebook đã thực thi **9 cell code**, không có lỗi, tính lại điểm khớp bảng so sánh. Source hash vẫn khớp manifest. Chi tiết nằm ở `artifacts/missing_weeks/posthoc_audits/20261214T161426850061Z/validation_checks.json`.

Đã lưu model, mọi candidate Validation, dự báo, paired effects, điểm theo tuần/gap, seed stability, nhật ký, hash và verification trong run. Notebook `notebooks/05_missing_weeks_experiments.ipynb` đọc và tính lại từ các artifact. Hướng dẫn và nguồn nghiên cứu: [thiết kế thí nghiệm](missing_weeks_experiments.md).
