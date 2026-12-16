# Vì sao validation và test xếp hạng HGB/TabM khác nhau?

> **Cập nhật sau phân tích ban đầu:** phép thử 2-origin trên 13 đặc trưng bên dưới chỉ là chẩn đoán sơ bộ. Đã có phép thử mới trên pipeline 190 đặc trưng với sáu origin ngoài mẫu trước Test; xem [báo cáo time-stability](../artifacts/model_stability_selection/20261215T115052525811Z/REPORT.md). Kết quả mới chọn HGB theo MAE trung bình và độ ổn định qua thời gian, nhưng chưa cho thấy Test cải thiện so với HGB cũ.

## Kết luận điều hành

Chưa thấy bằng chứng split bị đảo thứ tự thời gian hoặc có lỗi rõ ràng trong ghép dự đoán. Split liên tục: train đến 2025-03-24, validation 2025-03-31–2025-08-04, test 2025-08-11–2025-12-22; HGB, TabM và RF được chấm trên common learned cohort. Kết quả hợp với ba yếu tố: chỉ có một cửa sổ validation và một cửa sổ test; một số đặc trưng thay đổi theo thời gian; và phần lớn tuần không có giao dịch vẫn là `NULL`, nên không được dùng trong loss hay scoring.

Hiện chưa đủ cơ sở gọi một mô hình là tối ưu phổ quát. TabM hơn validation rất ít; test cho thấy HGB mạnh hơn ở các giai đoạn sau, đặc biệt tháng 11.

## Bằng chứng đo được

### Validation: lợi thế TabM chưa ổn định

Trên 10.934 SKU-tuần chung, MAE TabM **2,4427** và HGB **2,4716**, chênh **0,0289**. Bootstrap ghép cặp theo tuần (19 tuần, 20.000 lần) cho khoảng 95% của `MAE(TabM) − MAE(HGB)` là **[-0,0750; 0,0084]**. Khoảng chứa 0; TabM thắng 11/19 tuần và HGB thắng 8/19. Cách kết luận phù hợp là “TabM có MAE validation thấp hơn một chút trong cửa sổ này”, không phải “đã chứng minh tốt hơn HGB”.

### Test: khoảng cách tập trung ở một số giai đoạn

Trên 12.320 SKU-tuần common, HGB MAE **2,4837**, TabM **2,6025**. Bootstrap theo 20 tuần cho `MAE(TabM) − MAE(HGB)` là **0,1188**, CI 95% **[0,0330; 0,2192]**; HGB thắng 13/20 tuần.

| Tháng test | HGB MAE | TabM MAE | Bias HGB | Bias TabM | Actual mean |
|---|---:|---:|---:|---:|---:|
| 2025-08 | 2,378 | 2,342 | +0,150 | -0,536 | 8,434 |
| 2025-09 | 2,466 | 2,587 | -0,305 | -1,044 | 9,029 |
| 2025-10 | 2,361 | 2,353 | +0,362 | -0,273 | 7,890 |
| 2025-11 | 2,704 | 3,158 | -0,544 | -2,133 | 10,072 |
| 2025-12 | 2,476 | 2,483 | -0,112 | -0,206 | 8,549 |

Tháng 10 gần như hòa; khoảng hụt TabM lớn nhất xuất hiện tháng 9 và tháng 11. Bias cho thấy TabM underforecast nặng hơn trong tháng 11. Đây là bằng chứng về khác biệt theo chế độ thời gian, nhưng chưa nói được nguyên nhân kinh doanh là mùa vụ, khuyến mãi, nguồn hàng hay SKU mix.

### Target dương tổng thể gần giống; một số feature drift rõ

Trong số nhãn đang biết, validation và test đều 100% là giá trị dương. Mean **8,72/8,80**, median **7/7**, p90 **19/19**, p99 **34/35**. Không có bằng chứng target dương toàn test tăng mạnh trên tổng thể. Nhưng tuần tháng 11 có actual mean quanh 10.

Drift screen theo decile của train cho PSI test-vs-train lớn nhất ở `ledger_available_end_1` (**0,390**), `known_13` (**0,149**), `coverage_13` (**0,109**) và `weeks_since_positive` (**0,101**). Tỷ lệ thiếu của `weeks_since_positive` giảm từ **36,1%** ở train xuống **7,3%** ở test. Điều này có thể do lịch sử SKU dài hơn, thay đổi thành phần SKU hoặc cơ chế log; PSI chỉ chỉ ra biến cần rà, không tự chứng minh data sai.

### 1.136 assumed zeros không giải thích được rank change

Thí nghiệm riêng giữ nguyên Gold và gán 0 giả định cho đúng 1.136 ứng viên **không đảo thứ hạng**: TabM vẫn trước HGB trên validation, HGB vẫn trước TabM trên test. Trên 12.320 tuần có nhãn Gold gốc, TabM cải thiện nhẹ từ MAE 2,6025 xuống 2,5843 sau retraining; HGB gần như không đổi ở 2,4837. Trong common scoring cohort có 161 ứng viên test. Đây làm yếu giả thuyết rằng riêng 1.136 tuần giải thích rank change, nhưng không loại trừ ảnh hưởng của các tuần `NULL` còn lại.

## Có lỗi trong split/model không?

- Split theo thời gian liên tục, test sau validation; chưa thấy lỗi thứ tự thời gian rõ ràng.
- Điểm yếu là chỉ có một validation window 19 tuần và một test window 20 tuần. Một pha kinh doanh cụ thể có thể quyết định thứ hạng.
- TabM hơn validation 0,029 MAE, nhỏ hơn độ bất định theo tuần. Chọn nó làm winner chỉ theo point estimate là mong manh.
- Ngân sách tuning trước đây không đồng nhất hoàn toàn: RF/HGB được giữ từ pipeline so sánh nhiều biến thể đặc trưng; TabM tìm trong ba cấu hình trên `RESEARCH_RECOVERED`. Đây không phải bằng chứng leakage, nhưng là khác biệt trong cơ hội chọn mô hình.
- Test đã được xem qua nhiều lần so sánh và zero-sensitivity. Nó còn hữu ích như đánh giá hồi cứu, nhưng không còn là holdout mù để liên tục chọn cấu hình mới.

## Hướng cải tiến có căn cứ nghiên cứu

1. **Sửa cách chọn trước khi đổi kiến trúc:** tạo 3–4 expanding-window validation origins chỉ trước test; chọn hyperparameters theo MAE trung bình/median qua origins, báo biến động giữa origins và bootstrap theo tuần. Rolling-origin/multi-period giảm nhạy với một pha kinh doanh; TabReD cũng ghi nhận split theo thời gian có thể đổi model ranking. [Forecast evaluation best practices](https://link.springer.com/article/10.1007/s10618-022-00894-5), [TabReD](https://arxiv.org/abs/2406.19380).

2. **Thử HGB cho dữ liệu đếm và drift:** so sánh squared error với Poisson loss, rồi expanding-window với rolling-window/recency-weighted training. Chỉ chọn bằng nhiều validation origins. Đây là giả thuyết cần đo, không phải gain đã được chứng minh.

3. **Đánh giá TabM qua seed/origin và thử time-aware representation:** TabM hiện `log1p + SmoothL1` và underforecast nhiều hơn HGB ở một số test windows. Cấu hình `identity + MAE` đã có trong search nhưng kém hơn nhẹ trên validation. Bài TabM nhấn mạnh training/ensemble details ảnh hưởng kết quả; bài NeurIPS 2025 đề xuất feature-aware temporal modulation để xử lý temporal shift. Có thể tạo nhánh time-aware riêng rồi kiểm tra bằng rolling validation; paper không đảm bảo nó cải thiện SKU này. [TabM, ICLR 2025](https://arxiv.org/abs/2410.24210), [Feature-aware Modulation, NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/file/ddc20f403d0d296c87940393838d5971-Paper-Conference.pdf).

4. **Chưa dùng hurdle classifier trên nhãn strict:** nghiên cứu fashion retail gần đây thử tách xác suất có bán và lượng bán khi có nhu cầu; kết quả mixed giữa thuật toán. Cần zero/non-zero label đáng tin cậy. Xem `NULL` là zero sẽ làm classifier học nhầm “chưa biết” thành “không bán”. [Two-stage intermittent fashion retail study](https://www.mdpi.com/2571-9394/8/4/56).

## Hồ sơ thực nghiệm

- [Tóm tắt bootstrap và drift](../artifacts/model_rank_diagnostics/20261215/REPORT.md)
- [Metrics theo split và target profile](../artifacts/model_rank_diagnostics/20261215/split_metrics_and_target_profile.csv)
- [Metrics theo tuần](../artifacts/model_rank_diagnostics/20261215/weekly_model_metrics.csv)
- [Metrics test theo tháng](../artifacts/model_rank_diagnostics/20261215/test_month_metrics.csv)
- [Feature drift](../artifacts/model_rank_diagnostics/20261215/feature_drift.csv)
- [Kết quả giả định zero](../artifacts/zero_week_model_sensitivity/20261215T103526806971Z/RESULTS.md)

## Câu kết có thể trình bày

“Trên validation đơn lẻ, TabM có MAE thấp hơn HGB 0,029 nhưng chênh này chưa ổn định theo tuần; trên test, HGB thấp hơn 0,119 và lợi thế tập trung ở tháng 9/11 khi TabM underforecast. Target dương tổng thể gần nhau, nhưng một số đặc trưng tồn kho/lịch sử có drift. Gán 0 giả định cho 1.136 ứng viên không đổi thứ hạng. Chưa thể khẳng định mô hình tối ưu phổ quát; cần multi-origin validation và chu kỳ test mới, đồng thời bổ sung zero đã xác minh.”

## Kiểm tra tiền nghiệm theo rolling origin

Để phân biệt drift thời gian với cấu hình đã được chọn thuận lợi cho một cửa sổ, chạy thêm quy trình tiền nghiệm: chọn cấu hình tại origin cũ, khóa cấu hình, fit lại trên dữ liệu đã có rồi dự báo origin kế tiếp; chỉ sau khi origin đó trở thành lịch sử mới được chọn cấu hình tiếp. Không dùng Test. Do phép này hiện triển khai trên 13 đặc trưng `RAW+HISTORY` có tính nhân quả (không phải 190 đặc trưng của benchmark chính), chỉ dùng nó để so thứ hạng theo cửa sổ, không so MAE tuyệt đối với benchmark.

| Cửa sổ được chấm | Cấu hình chọn tại | HGB MAE | TabM MAE | TabM − HGB |
|---|---|---:|---:|---:|
| 2024-11-11–2025-03-17 | 2024-07-01–2024-11-04 | 2,6099 | 2,6862 | +0,0763 |
| 2025-03-31–2025-08-04 | 2024-11-11–2025-03-17 | 2,5436 | 2,5435 | −0,0001 |

HGB thắng một cửa sổ, TabM thắng cửa sổ còn lại (gần như hòa); MAE trung bình hai cửa sổ lần lượt 2,5768 và 2,6149. Hai origin là mẫu nhỏ, cấu hình TabM vẫn dùng 3 candidate trong ngân sách hiện có, và đặc trưng chỉ có 13 cột; kết quả không đủ để tuyên bố HGB tốt nhất. Nhưng nó không ủng hộ giả thuyết TabM là winner ổn định: thứ hạng thay đổi theo thời kỳ ngay cả khi cấu hình được chọn tuần tự. Mốc thứ ba gần như hòa cũng phù hợp với lợi thế validation chính 0,029 là nhỏ.

Chi tiết: [báo cáo rolling-origin](../artifacts/model_rank_diagnostics/20261215/prequential_validation/REPORT.md), [kết quả máy đọc](../artifacts/model_rank_diagnostics/20261215/prequential_validation/summary.json), [điểm từng origin](../artifacts/model_rank_diagnostics/20261215/prequential_validation/prequential_scores.csv), [script chạy lại](../scripts/prequential_validation_model_check.py).
