# Quy tắc gán 0 giả định cho kịch bản độ nhạy

## Mục đích và giới hạn

Tài liệu này định nghĩa một **nhánh thí nghiệm** cho các SKU-tuần không có dòng bán, nhằm đo độ nhạy của huấn luyện/dự báo khi giả định file trích xuất giao dịch là đầy đủ. Nhánh này không sửa Gold nghiêm ngặt và không xác nhận các nhãn thành ground truth. Mọi nhãn được tạo bởi nhánh này phải mang trạng thái ASSUMED_ZERO_STATIC_EXTRACT_NOT_VERIFIED.

Target của đồ án là tổng số lượng bán gộp trên đơn hoàn tất theo SKU-tuần. Không được diễn giải nhãn giả định thành nhu cầu tiềm ẩn. Tuần hết hàng có thể có doanh số ghi nhận thấp hơn nhu cầu, kể cả bằng 0.

## Cơ sở phương pháp

- Hung et al. (2022) so sánh zero-fill và mean-imputation trên bốn chuỗi sản phẩm; hiệu quả phụ thuộc nhóm sản phẩm. Bài ủng hộ kiểm nghiệm zero-fill khi lý do thiếu có thể truy nguyên, không đưa ra quy tắc phổ quát cho mọi tuần vắng giao dịch. [Sustainability 14(4), 2382](https://doi.org/10.3390/su14042382).
- Ducharme et al. (2024) dùng clustering đa biến có giám sát và dữ liệu POS/giao hàng tương tự để **cải thiện dự báo** cho đối tác thiếu POS. Đầu ra là dự báo, không phải nhãn bán hàng lịch sử được quan sát. [Journal of Forecasting, 43(5), 1661–1681](https://doi.org/10.1002/for.3095).
- Svetunkov & Sroginis (2025) phân biệt zero tự nhiên với zero nhân tạo do stockout/lỗi ghi nhận và đề xuất phát hiện theo mô hình. Bộ phát hiện tạo cờ/rủi ro, không thể tự xác minh log đã ingest đầy đủ. [arXiv:2504.05894](https://arxiv.org/abs/2504.05894).
- FreshRetailNet-50K (Wang et al., 2025) sử dụng nhãn stockout theo thời gian để khôi phục nhu cầu bị kiểm duyệt; phương pháp phụ thuộc tín hiệu availability, không thay thế nhãn bán hàng quan sát. [arXiv:2505.16319](https://arxiv.org/abs/2505.16319).

## Liên kết bảng đã rà soát

| Bảng/quan hệ | Bằng chứng có thể rút ra | Không chứng minh được |
|---|---|---|
| SalesOrderLines -> SalesOrders -> SalesChannels | Đếm dòng bán hợp lệ theo SKU-tuần; ngày đặt; trạng thái cuối đơn; kênh có phát sinh đơn | Kênh/ngày không phát sinh đơn đã được trích xuất đầy đủ; manifest ingest không có trong nguồn |
| SalesOrderLines -> ProductVariants -> Products | SKU thuộc sản phẩm nào; metadata ngày sản phẩm; xung đột ngày với các dòng bán đã thấy | Lịch listing thực tế theo cửa hàng/kênh; metadata sản phẩm không tương đương khả năng mua được |
| SalesOrderLines -> InventoryMovements qua mã dòng bán | Đối soát dòng bán dương với movement xuất kho liên quan | Không có movement/bán không chứng minh không có bán; ledger có thể thiếu hoặc khác grain |
| InventoryMovements -> Locations và InventoryBalances | Tái dựng/tổng hợp tín hiệu tồn kho, phát hiện khả năng stockout hoặc tồn dương | Tồn tại điểm/kênh thực sự mở bán; InventoryBalances là snapshot không thay thế lịch sử đầy đủ |
| PurchaseReceiptLines -> PurchaseReceipts -> PurchaseOrderLines | SKU có nhận hàng được chấp nhận trong tuần, tăng độ tin cậy về hoạt động kinh doanh | Hàng đã lên kệ/mở bán; receipts không phải POS demand |
| SalesOrders -> Payments, SalesOrders -> Shipments | Đối soát/caveat đơn quan sát được và trạng thái hoàn tất | Độ đầy đủ của toàn bộ feed bán hàng trong các tuần không có đơn |
| Promotions, danh mục sản phẩm/nhãn hàng/nhà cung cấp/khách hàng | Tạo ngữ cảnh, phân tầng phân tích | Tự xác nhận tuần được bày bán hoặc không có giao dịch |

Mã sàng lọc hiện hành là scripts/audit_zero_week_cross_tables.py; đầu ra là artifacts/zero_week_review/current/cross_table/. Mã hiện tại tìm 1.136 ứng viên mạnh: metadata sản phẩm bao phủ tuần, không có xung đột ngày bán đã thấy, và tồn tái dựng tổng hợp dương đủ 7 ngày; 209 ứng viên có thêm receipt liên kết. Tất cả đều chỉ là tín hiệu rà soát, vì ledger khởi tạo bằng 0 trước movement đầu tiên, chưa xác minh availability theo điểm bán, và không có bằng chứng đầy đủ log theo kênh/ngày.

## Quy tắc phân tầng cho nhánh giả định

Trước tiên yêu cầu khóa SKU-tuần duy nhất, nằm trong cửa sổ panel, không có dòng bán hoàn tất hợp lệ sau khi xử lý trùng và kiểm tra trạng thái. Bất kỳ mâu thuẫn ngày sản phẩm, xung đột dòng bán, ID SKU/variant không ánh xạ được, hoặc bất thường đối soát đều loại khỏi nhánh.

### Tier A — ứng viên giả định mạnh (được dùng trong thí nghiệm độ nhạy)

Gán 0 **chỉ trong bản scenario** khi đồng thời:

1. Không có dòng bán hoàn tất hợp lệ trong tuần.
2. Tuần nằm trong metadata cửa sổ sản phẩm và không có xung đột ngày bán đã quan sát.
3. Tồn kho khả dụng tái dựng tổng hợp dương cả 7 ngày trong tuần.
4. Feed đơn hàng được giả định là một static extract hoàn chỉnh cho các kênh/ngày liên quan.

Điều kiện 4 là giả định thí nghiệm, hiện **không được dữ liệu chứng minh**. Vì vậy gắn ASSUMED_ZERO_STATIC_EXTRACT_NOT_VERIFIED, tuyệt đối không verified_zero.

### Tier B — ứng viên giả định bổ sung, chỉ chạy như scenario riêng nếu cần

Không có dòng bán hợp lệ; metadata nằm trong cửa sổ; không có xung đột ngày; nhưng tồn dương không đủ 7 ngày hoặc tồn tái dựng không xác định. Có thể xét riêng nếu có tín hiệu độc lập cùng tuần như receipt được chấp nhận, một movement tồn khả dụng, hoặc SKU có bán ở cả hai phía tuần. Từng tín hiệu chỉ hỗ trợ xếp hạng review; không được gộp thành bằng chứng availability chắc chắn. Báo cáo phải tách kết quả Tier B khỏi Tier A, không nhập chung theo mặc định.

### Tier C — giữ NULL/ngoài phạm vi

- Không đủ bằng chứng đang được chào bán, có lifecycle conflict, thiếu mapping/đối soát: giữ chưa xác minh; nếu có bằng chứng SKU chưa launch/đã ngừng bán thì ghi ngoài phạm vi, không gán 0.
- Không có log coverage theo kênh/ngày: status strict tiếp tục unverified_no_sale; chỉ đưa vào kịch bản giả định nếu được định nghĩa rõ là giả định static extract, không dùng như truth.
- Stockout: không dùng để kết luận nhu cầu bằng 0. Với target doanh số ghi nhận, zero chỉ có ý nghĩa khi feed hoàn chỉnh; với target nhu cầu chưa bị giới hạn bởi tồn kho, cần phương pháp phục hồi nhu cầu và nhãn availability.

## Thiết kế đánh giá

1. Giữ nguyên strict Gold và hash nguồn.
2. Tạo bản scenario riêng; thêm các cột scenario_label_status, zero_rule_tier, zero_rule_evidence, scenario_assumption. Không ghi đè label_status/Gold.
3. Chỉ dùng đặc trưng có sẵn tại thời điểm dự báo; không đưa tín hiệu trong tuần mục tiêu vào X. Tín hiệu cùng tuần ở trên chỉ quyết định **nhãn của scenario trong tập huấn luyện/đánh giá**, không làm đặc trưng dự báo.
4. Huấn luyện cả bốn phương pháp với cùng feature matrix, temporal split, eligibility và tuning protocol. Báo cáo hai loại điểm: (a) điểm assumption-dependent gồm zero giả định, (b) điểm trên cohort gốc có nhãn strict không NULL, cùng chính xác các key để cô lập ảnh hưởng huấn luyện.
5. Chọn mô hình/quy tắc bằng Validation; chỉ mở Test sau khi khóa lựa chọn. Không tuyên bố cải thiện ground truth khi không có nhãn độc lập xác nhận.

## Chạy sau khi áp dụng nhãn giả định

Lệnh full pipeline trong README chạy dữ liệu strict và chọn champion mới theo sáu-origin stability; nó **không** tự động đọc nhãn scenario tuần 0. Không dùng smoke mode --quick để tạo kết quả lựa chọn mô hình.

### Luồng hiện có: tái tạo thí nghiệm độ nhạy bốn mô hình

Từ thư mục gốc repo, với 27 CSV nguồn trong data/raw/ và các đầu vào lineage theo manifest của script còn sẵn, chạy:

    .\.venv\Scripts\python.exe -X utf8 scripts\run_zero_candidate_four_model_sensitivity.py
    .\.venv\Scripts\python.exe -X utf8 scripts\finalize_zero_candidate_four_model_sensitivity.py

Script tạo một thư mục mới dưới artifacts/zero_week_model_sensitivity/<run_id>/; không sửa strict Gold. Nó gán 0 cho đúng 1.136 key ứng viên Tier A, giữ các tuần còn lại NULL, dựng scenario feature grid bằng lineage RECOVERED đã lưu, rồi huấn luyện RF/HGB/TabM và comparator MA4 trên cùng split, cùng 190 đặc trưng và cùng eligibility. RF/HGB chọn siêu tham số trên Validation; Test không dùng để chọn. Script finalize kiểm tra hash Gold, nhãn scenario, khóa dự báo và feature schema, rồi ghi RESULTS.md, strict_vs_assumed_zero_metrics.csv, manifest.json và verification.json.

Đọc RESULTS.md trước, sau đó dùng CSV kết quả để so sánh:

- strict_known_common_*: cùng key có nhãn Gold gốc; đây là phép so chính để biết huấn luyện với nhãn giả định có thay đổi sai số trên kết quả đã quan sát hay không.
- scenario_all_labeled_common_*: gồm cả các số 0 giả định; đây chỉ là điểm **có điều kiện theo giả định**, không phải accuracy được xác nhận.
- So sánh strict-trained với scenario-trained trên cùng key strict-known; xem MAE, WAPE, bias và sai số theo tuần/SKU. Ghi số lượng dòng, coverage và phân bổ ứng viên theo Train/Validation/Test.
- Khóa quyết định trên Validation; Test chỉ báo cáo sau khi khóa. Không dùng score tính trên nhãn giả định làm bằng chứng tự xác nhận chính giả định đó.

### Chạy với HGB Stability champion hiện hành

Kết quả nhạy cảm cũ ở mục dưới **không phải** lượt chạy HGB Stability champion sau augmentation. Để trả lời liệu nhánh zero có tác dụng với champion hiện hành hay không, quy trình cần lấy cấu hình/model family HGB từ release được tạo bởi lệnh full pipeline README, rồi tạo hai lần fit đối chứng:

1. **Strict reference:** train HGB Stability trên strict Gold.
2. **Scenario treatment:** train cùng HGB Stability với cùng feature contract, split theo thời gian, augmentation train-only và thông số đã khóa; chỉ khác là 1.136 nhãn Tier A trong Train được gán 0 cùng status scenario.
3. Dùng cùng các key Validation/Test có strict nhãn gốc để tính paired metrics cho cả hai lần fit; ngoài ra báo cáo riêng cohort có nhãn giả định và không gọi đó là ground-truth score.
4. Cả hai lần fit dùng cùng seeds/cấu hình stability và cùng quy tắc refit. Không chọn siêu tham số hay champion bằng Test. Nếu muốn đánh giá ổn định theo thời gian, lặp đối chứng strict/scenario tại đủ sáu prequential origin hiện hành, chỉ cho mỗi origin dùng nhãn Train có sẵn tại mốc đó.
5. Ghi manifest gồm release/model config hash, raw/split/label hashes, feature list, augmentation parameters, candidate keys, metrics theo origin và paired bootstrap/confidence interval. Kết quả scenario không được ghi vào champion pointer hoặc current serving data.

### Điều kiện để kết quả so sánh trực tiếp với pipeline hiện hành

Không được chỉ nạp 1.136 số 0 vào một lần train rồi so với ranking lịch sử. Cần tạo một lần chạy đối chứng mới có **hai nhánh Strict và Scenario chạy song song**, và trong mỗi nhánh huấn luyện lại từ đầu:

- Dùng cùng snapshot 27 CSV và cùng hash nguồn; cùng grain SKU-tuần, cửa sổ panel, quy tắc xử lý giao dịch và cùng candidate SKU-week keys.
- Dùng đúng sáu prequential origins, ngày chốt/cutoff, train-prefix, validation block, test block, eligibility, feature builder/190-feature contract và quy tắc không leakage của pipeline champion hiện hành.
- Tại **mỗi origin**, fit lại từ đầu cùng các họ được stability rank hiện hành (RF, HGB Stability, TabM; MA4 giữ làm baseline nếu bảng ranking hiện hành có đưa vào). Giữ nguyên candidate config, tuning budget, seed protocol và tiêu chí chọn tham số. Fit mọi transform và augmentation chỉ trên Train prefix của origin đó; augmentation phải dùng đúng tham số/train-only behavior của pipeline hiện hành.
- Khác biệt duy nhất giữa hai nhánh là target Train: Strict giữ 1.136 key là NULL; Scenario đổi đúng các Tier A key đã thuộc quá khứ tại origin thành 0 và giữ nguyên status giả định. Các nhãn giả định nằm trong validation/test không được dùng để fit ở origin đó. Không đổi X, split, preprocessing hay tuning để giúp riêng một nhánh.
- Ghi điểm của mỗi origin trên **cùng exact key cohort có nhãn Gold strict**, cho cả hai mô hình/nhánh; đây là bảng paired chính để đo ảnh hưởng của nhãn huấn luyện. Báo cáo thêm kết quả scenario trên các key có nhãn giả định thành cột riêng, đánh dấu assumption-dependent. Không dùng cohort khác nhau để xếp hạng.
- Giữ metric chính và công thức y như stability ranking hiện hành (mean MAE qua sáu origin; tie-break SD rồi tên mô hình), đồng thời xuất RMSE, WAPE, bias, n/coverage và paired weekly bootstrap/CI theo đúng định nghĩa trong báo cáo hiện hành. Tính lại toàn bộ ranking Strict và Scenario từ các điểm per-origin vừa tạo; không lấy một winner cũ làm cố định rồi chỉ đánh giá HGB.
- Với phần Train/Validation/Test cuối, dựng cùng các ranh giới hiện hành và fit lại từ đầu trên từng nhánh. Dùng Validation để khóa quyết định; Test chỉ báo cáo một lần sau khóa. Vì Test lịch sử đã được xem trong các phân tích trước, ghi rõ đây là so sánh hồi cứu, không tuyên bố holdout mù.

Bảng kết quả phải đặt cạnh nhau ít nhất các cột: nhánh, model, origin/split, train rows và assumed-zero rows, common strict-known n, MAE, RMSE, WAPE, bias, coverage, paired chênh lệch so với strict, CI, và thứ hạng. Như vậy có thể phân biệt (1) dữ liệu giả định làm mô hình học khác đi trên những kết quả gốc đã quan sát hay không, (2) ranking sáu-origin có đổi không, và (3) metric nào chỉ tốt vì chấm trên nhãn số 0 do chính quy tắc tạo ra.

Chỉ cân nhắc đưa quy tắc vào **pipeline chính như treatment mặc định** nếu HGB Stability scenario cải thiện metric đã chọn trên các cohort strict-known qua nhiều origin, không làm xấu đi rõ rệt các nhóm SKU/tuần trọng yếu, và lợi ích còn tồn tại khi kiểm tra giả định sai nhãn. Nếu bằng chứng chỉ là điểm tốt trên các số 0 do chính quy tắc gán ra, giữ nó ở nhánh sensitivity. Để chuyển sang ground truth đã xác minh, vẫn cần bằng chứng độc lập về độ đầy đủ log và SKU hoạt động; không có ngưỡng MAE nào thay thế được bằng chứng đó.

## Hiện trạng thí nghiệm đã chạy

Thí nghiệm artifacts/zero_week_model_sensitivity/20261215T103526806971Z/ gán giả định Tier A cho 1.136 tuần (798 Train, 177 Validation, 161 Test), giữ nguyên các tuần chưa chọn là NULL, cùng split và cùng 190 đặc trưng cho RF/HGB/TabM (MA4 là comparator). Trên Test với nhãn strict đã biết, so sánh paired ghi nhận:

| Mô hình | Strict Gold MAE | Assumed-zero-trained MAE | Nhận xét |
|---|---:|---:|---|
| RF | 2.5618 | 2.5526 | cải thiện nhẹ |
| HGB | 2.4837 | 2.4837 | gần như không đổi |
| TabM | 2.6025 | 2.5843 | cải thiện nhẹ |

Thứ hạng TabM/HGB vẫn không nhất quán giữa Validation và Test. Điểm chấm trên chính các zero giả định là phụ thuộc giả định và không thể dùng làm bằng chứng chúng là ground truth. Kết quả hiện có **không ủng hộ bật Tier A làm nhãn Gold/pipeline production mặc định**; có thể giữ kịch bản này như một nhánh sensitivity được ghi rõ. Nếu bổ sung feed-completeness manifest hoặc lịch listing đáng tin cậy, chạy lại quy tắc strict rồi mới cân nhắc chuyển các key đủ bằng chứng thành verified_zero.
