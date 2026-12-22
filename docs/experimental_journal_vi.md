# Nhật ký thực nghiệm đồ án dự báo doanh số SKU theo tuần

## 1. Mục đích và phạm vi

Tài liệu này tổng hợp các thí nghiệm đã có bằng chứng trong mã nguồn, báo cáo và thư mục `artifacts` của đồ án. Trình tự được dựng lại từ ngày trong báo cáo và timestamp của run; đây là nhật ký tổng hợp, không khẳng định mọi thao tác thủ công đều đã được ghi lại.

Đề tài xây dựng quy trình dự báo lượng bán của từng SKU trong tuần kế tiếp (H=1), từ dữ liệu CSV đến xử lý dữ liệu, tạo đặc trưng, huấn luyện/đánh giá mô hình và đóng gói kết quả phục vụ dashboard. Kết quả được đánh giá trên nhãn lượng bán quan sát được. Các tuần không đủ bằng chứng vẫn để `NULL`, không tự chuyển thành số 0.

**Nguyên tắc xuyên suốt**

- Chia tập theo thời gian, không xáo trộn: Train đến 24/03/2025, Validation 31/03/2025–04/08/2025, Test 11/08/2025–22/12/2025.
- Seed chính: 317. Tập nguồn có 27 CSV và bảng SKU–tuần có 117.260 dòng.
- Chỉ dùng nhãn đã biết để fit và chấm điểm. Trong snapshot có 68.317 nhãn dương quan sát được, 48.943 tuần chưa xác minh và 0 verified zero.
- Chỉ số giữa các bảng cần được so trên cùng cohort SKU–tuần. Cỡ mẫu khác nhau có thể làm MAE khác nhau dù cùng mô hình.
- Test đã được xem trong các phân tích lịch sử; các điểm Test trong nhật ký là kết quả hồi cứu, không phải một holdout mù mới.

## 2. Nhật ký theo tiến trình

### Giai đoạn 1 — Dựng baseline, ground truth và quy trình đánh giá  
**14/12/2026**

**Câu hỏi:** Có thể tạo bảng SKU–tuần và đánh giá dự báo mà không làm lẫn tuần chưa biết với tuần bán bằng 0 hay không?

**Thực hiện**

- Nạp và xử lý dữ liệu nguồn thành bảng SKU–tuần; xác định tuần mục tiêu theo tuần bắt đầu thứ Hai.
- Tạo các tập Train/Validation/Test theo thời gian. Chỉ dòng có `WeeklyQuantity` được dùng làm target; các tuần chưa xác minh được giữ là `NULL`.
- Dựng baseline MA4, dự báo bằng trung bình bốn tuần lịch trước đó; so sánh với các mô hình học máy.
- Đặt quy tắc ghép dự báo với nhãn theo cả `SKU_ID` và `WeekStart`, kiểm tra khóa trùng và tính metric trên giao cohort.

**Kết quả/ghi nhận**

- MA4 chấm được 9.471/10.997 nhãn Validation, MAE 2,961; và 10.662/12.393 nhãn Test, MAE 3,098.
- Các số này là baseline trên các dòng MA4 dự báo được; khi so với mô hình khác cần dùng lại cùng giao cohort.
- Lịch sử nguồn không có verified zero. Vì vậy kết quả ở giai đoạn này chỉ phản ánh tuần có lượng bán quan sát, không đo được sai số trên tuần bán bằng 0.

**Quyết định:** Giữ nhãn chưa xác minh là thiếu; không coi việc không có dòng giao dịch là bằng chứng đủ để gán 0.

**Hồ sơ:** [Đánh giá ground truth](ground_truth_evaluation.md), [báo cáo thực nghiệm tuần thiếu đời đầu](archive/missing_weeks_results.md).

### Giai đoạn 2 — Thử phục hồi lịch sử thiếu và so sánh các mô hình  
**14/12/2026**

**Câu hỏi:** Ước lượng lịch sử thiếu bằng cách nào có thể tạo đặc trưng hữu ích mà không làm thay đổi nhãn thật?

**Thực hiện**

- Che giả lập các nhãn dương đã biết theo điểm đơn lẻ và đoạn liên tiếp; so sánh global median, SKU median, LOCF, rolling mean, hierarchical peer và HGB.
- Chọn phương pháp bằng Validation. Các giá trị ước lượng chỉ được dùng tạo lag/đặc trưng lịch sử, không trở thành target.
- Huấn luyện MA4, RF, HGB và TabM trên RAW (7 đặc trưng), ENRICHED (17) và RESEARCH_RECOVERED (190), dùng cùng cách chia thời gian và cohort kiểm tra.

**Kết quả/ghi nhận**

- HGB được chọn cho phục hồi trong các kịch bản che giả lập. Trên mask điểm/đoạn, HGB tốt hơn các phương pháp đối chứng trong run đã lưu.
- Trên Test, ở common cohort 12.320 dòng của báo cáo tuần thiếu, HGB giảm MAE từ 2,580588 (BASE_HGB/ENRICHED) xuống 2,483699 (HGB_RECOVERED), giảm khoảng 3,75%. Phần cải thiện tăng thêm so với HGB_INVENTORY chỉ là 0,003044 MAE và khoảng tin cậy cắt 0.
- Trong bảng bốn mô hình trên cohort 10.662 dòng có dự báo cho cả MA4, RAW HGB đạt MAE 2,9624; ENRICHED HGB 2,7645; RESEARCH_RECOVERED HGB 2,6649. Đây là cohort khác với cohort 12.320; không so trực tiếp hai bảng để kết luận mức giảm.
- Bảng bốn mô hình xác nhận TabM là đối chứng cần thiết nhưng không luôn tốt hơn cây. Ở RESEARCH_RECOVERED và cohort 10.662, HGB đạt 2,6649 còn TabM 2,8108.

**Quyết định:** Giữ phục hồi như một cách tạo feature có tính nhân quả; không tuyên bố các giá trị phục hồi là ground truth hoặc chứng minh sự thật của các tuần vốn thiếu.

**Hồ sơ:** [Báo cáo bốn mô hình lịch sử](archive/four_models_results.md), [quyết định cải thiện dữ liệu](data_improvement_decisions.md).

### Giai đoạn 3 — Điều tra tuần thiếu và thử kịch bản gán zero  
**14–18/12/2026**

**Câu hỏi:** Tuần không có dòng bán có phải là tuần bán 0? Việc giả định zero có làm thay đổi kết quả hoặc thứ hạng mô hình không?

**Thực hiện**

- Rà soát trạng thái đơn, ngày hoạt động sản phẩm, tồn kho và các bảng liên quan để tạo danh sách ưu tiên kiểm chứng.
- Chạy một kịch bản cũ giả định 4.381 tuần sau lần bán đầu tiên là zero; sau đó xây kịch bản hẹp hơn với 1.136 SKU–tuần có tín hiệu hỗ trợ từ nhiều bảng.
- Giữ các kịch bản ở nhánh/bản dữ liệu riêng, gắn trạng thái như `ASSUMED_ZERO_STATIC_EXTRACT_NOT_VERIFIED`; không sửa ground truth chính.
- Ngày 18/12, tiếp tục đánh giá kịch bản 1.136 zero trên sáu mốc rolling-origin, sau khi hoàn tất lượt notebook Kaggle.

**Kết quả/ghi nhận**

- Trong phép thử 1.136 ứng viên, phân bổ là 798 Train, 177 Validation và 161 Test. Trên các nhãn gốc đã biết, HGB hầu như không đổi; RF và TabM thay đổi nhẹ. Thứ hạng TabM/HGB giữa Validation và Test vẫn không biến mất.
- Phép thử Kaggle cho HGB MAE trung bình sáu mốc 2,504777 ở bản gốc và 2,498524 ở kịch bản thêm zero; mức giảm nhỏ. RF gần như không đổi, còn TabM có biến động theo hướng không nhất quán. Mới chỉ có một seed và tập Test lịch sử đã từng được xem.
- Thí nghiệm cũ giả định 4.381 zero cho điểm MAE thấp hơn trên tập giả định, nhưng đây là kết quả có điều kiện theo chính giả định tạo nhãn, không phải xác nhận độ chính xác của nhãn.
- Rà soát hiện tại vẫn không có bằng chứng độc lập về độ đầy đủ log từng kênh và từng ngày; do đó số verified zero vẫn bằng 0. Tín hiệu tồn kho/receipts chỉ giúp ưu tiên con người rà soát.

**Quyết định:** Không đưa zero giả định vào pipeline chính. Cần xác minh SKU có hoạt động và nguồn ghi nhận đơn đã đầy đủ cả tuần trước khi phê duyệt zero.

**Hồ sơ:** [Quy tắc và bằng chứng zero](zero_week_policy_research.md), [kết quả Kaggle](zero_label_kaggle_results.md), [kết quả ranking sau khi thêm zero](../artifacts/kaggle_zero_label/20261218-completed/reports/RESULTS.md), [kịch bản zero 1.136 tuần](../artifacts/zero_week_model_sensitivity/20261215T103526806971Z/RESULTS.md).

### Giai đoạn 4 — Chẩn đoán vì sao thứ hạng mô hình thay đổi  
**15/12/2026**

**Câu hỏi:** Vì sao TabM có thể đứng đầu trên một cửa sổ Validation nhưng HGB đứng đầu trên Test?

**Thực hiện**

- So sánh HGB/TabM trên các tuần chung; bootstrap cặp theo tuần; xem metric theo tháng, bias và drift của đặc trưng.
- Kiểm tra tác động của 1.136 zero giả định lên thứ hạng.
- Chạy chẩn đoán prequential ban đầu trên 13 đặc trưng RAW+HISTORY để xem thứ hạng có ổn định qua thời kỳ hay không.

**Kết quả/ghi nhận**

- Trên Validation 10.934 dòng chung, TabM MAE 2,4427 và HGB 2,4716; chênh lệch nhỏ, khoảng tin cậy bootstrap theo tuần chứa 0.
- Trên Test 12.320 dòng chung, HGB MAE 2,4837 và TabM 2,6025; khác biệt chủ yếu rõ hơn ở một số tháng, đặc biệt khi TabM dự báo thấp hơn.
- Các đặc trưng lịch sử/tồn kho có dấu hiệu phân phối thay đổi giữa Train và Test; phân tích này chỉ chỉ ra biến cần xem xét, không xác định nguyên nhân kinh doanh.
- Gán zero cho 1.136 ứng viên không đảo thứ hạng chính. Chẩn đoán hai-origin ban đầu cho thấy thứ hạng có thể đổi theo giai đoạn, nhưng mẫu nhỏ và bộ feature 13 cột nên không dùng làm căn cứ chọn champion.

**Quyết định:** Không chọn mô hình chỉ theo point estimate của một Validation đơn lẻ; chuyển sang chọn bằng nhiều rolling-origin trước khi chấm Test.

**Hồ sơ:** [Phân tích bất ổn thứ hạng](model_rank_instability_analysis.md), [chẩn đoán theo tháng và drift](../artifacts/model_rank_diagnostics/20261215/REPORT.md).

### Giai đoạn 5 — Đo đóng góp của đặc trưng tồn kho và augmentation  
**16/12/2026**

**Câu hỏi:** Thành phần làm giàu nào đóng góp rõ nhất? Augmentation có cải thiện ổn định không?

**Thực hiện**

- Ablation trên cùng cohort để tách BASE, GAP, PEER, INVENTORY, RECOVERED và RECLUSTERED.
- Thử nhân bản có kiểm soát ở cấp SKU với hệ số quy mô 0,90–1,10 và 0,75–1,25. Chỉ target/đặc trưng magnitude của Train được nhân; Validation/Test và nhãn thiếu giữ nguyên.
- So sánh ba seed 317/318/319, sau đó chạy lại protocol sáu rolling-origin với augmentation chỉ trong Train của từng origin.

**Kết quả/ghi nhận**

- HGB_INVENTORY giảm MAE từ 2,580588 xuống 2,486744 trên 12.320 dòng; delta −0,093844, bootstrap theo tuần 95% CI [−0,115230; −0,073082]. Đây là bằng chứng đo được mạnh nhất cho lợi ích enrichment trong các ablation đã lưu.
- HGB_RECOVERED đạt 2,483699; cải thiện tăng thêm so với HGB_INVENTORY nhỏ và CI [−0,008133; 0,001658] chứa 0.
- Augmentation rộng được chọn trên Validation; cải thiện HGB nhỏ khoảng 0,11% ở một thí nghiệm seed-matched. Các khoảng tin cậy riêng từng seed cắt 0; vì vậy không xem là gain lớn hay bảo đảm tổng quát.
- Khi đưa augmentation vào lựa chọn sáu origin, HGB vẫn có MAE trung bình thấp nhất và thắng 5/6 origin. So với lượt không augmentation, thay đổi mean/SD là khiêm tốn.

**Quyết định:** Giữ inventory enrichment vì có cải thiện rõ trên cohort chung. Giữ RECOVERED contract cho nhất quán phát hành nhưng không gán toàn bộ mức tăng cho bước recovery. Giữ augmentation train-only như một chính sách đã kiểm tra, đồng thời ghi rõ bằng chứng vẫn là hồi cứu.

**Hồ sơ:** [Quyết định cải thiện dữ liệu và augmentation](data_improvement_decisions.md), [run stability có augmentation](../artifacts/model_stability_selection/20261216T060441407830Z/REPORT.md).

### Giai đoạn 6 — Chọn champion bằng sáu rolling-origin  
**20/12/2026**

**Câu hỏi:** Họ mô hình nào có sai số trung bình và độ ổn định tốt hơn qua nhiều cửa sổ trước Test?

**Thực hiện**

- Đánh giá RF, HGB và TabM trên sáu origin trước Test, dùng các cấu hình được tìm trong từng origin.
- Xây lại feature pipeline theo dữ liệu có sẵn tại từng origin; fit các phép biến đổi trên phần huấn luyện tương ứng.
- Khóa lựa chọn theo mean MAE của sáu outer origins; chỉ sau đó mới chấm cửa sổ Test lịch sử.

**Kết quả**

| Họ mô hình | Mean MAE 6 origin | SD | Origin thắng |
|---|---:|---:|---:|
| HGB | **2,5048** | **0,0562** | **5/6** |
| RF | 2,5439 | 0,0698 | 0/6 |
| TabM | 2,5670 | 0,0871 | 1/6 |

- HGB được chọn theo tiêu chí đã đặt trước: mean outer-origin MAE thấp nhất.
- Test lịch sử của cấu hình đã khóa: MAE 2,4893; RMSE 3,4324; WAPE 28,17%; n=12.320.
- Một bảng so sánh khác dùng cohort common-with-MA4 n=10.662 cho HGB Test MAE khoảng 2,6627. Không mâu thuẫn: đây là cohort nhỏ hơn, có quy tắc bao gồm các dòng mà MA4 cũng dự báo được; không trộn với n=12.320.

**Quyết định:** Chọn HGB làm champion theo độ ổn định qua sáu origin, không theo việc HGB thắng một bảng Test đơn lẻ. Kết quả Test chỉ báo cáo hồi cứu.

**Hồ sơ:** [Báo cáo stability hiện hành](../artifacts/model_stability_selection/20261220T163835545752Z/REPORT.md), [quy trình hai slide kết quả](two_slide_results_narrative_run_A.md).

### Giai đoạn 7 — Đóng gói, kiểm tra chất lượng và tái lập  
**20/12/2026**

**Thực hiện**

- Chạy pipeline đầy đủ từ 27 CSV, tạo baseline, so sánh bốn mô hình, stability selection, refit champion, release và đánh giá chất lượng.
- Chạy lại quy trình độc lập bằng Run B với cùng code/config/seed và nguồn dữ liệu để so sánh đầu ra.
- Đo sáu chiều chất lượng trên Bronze/Silver/Gold cùng grain SKU–tuần.

**Kết quả/ghi nhận**

- Run A chọn HGB; các bước verification của release và quality assessment được ghi nhận `passed`.
- Run A/B đạt 13/13 checks. Hash 27 bảng nguồn, ground truth/split, stability summary và dự báo release khớp; sai khác số học nằm trong tolerance `atol=1e-6`, `rtol=0`.
- Bronze/Silver/Gold mỗi lớp có 117.260 dòng SKU–tuần. Silver và Gold khớp 68.317/68.317 nhãn đã biết với InventoryMovements trên cohort có tham chiếu; đây là đối chiếu nội bộ trong nguồn, không phải xác minh độc lập bên ngoài.
- Nhãn chưa xác minh vẫn là 48.943; quality report không biến completeness trung bình của các ô thành tỷ lệ nhãn đã xác minh.

**Quyết định:** Phát hành kết quả có thể tái lập trên snapshot hiện có. Không diễn giải việc tái lập thành bằng chứng rằng dữ liệu nguồn hoàn toàn đầy đủ hoặc mô hình đã được xác nhận trên tương lai.

**Hồ sơ:** [Nhật ký Run A](experiment_log_run_A.md), [đối chiếu tái lập A/B](../artifacts/reproducibility/reports/report.md), [đánh giá chất lượng cuối](../artifacts/quality_assessment/20261220T173347917386Z/REPORT.md).

### Giai đoạn 8 — Mở rộng đối soát nguồn, kinh tế SKU và phép đo AccTEMPO-R  
**20–21/12/2026**

**Mục tiêu:** Bổ sung bằng chứng chất lượng và nghiệp vụ, nhưng không thay đổi tiêu chí chọn champion.

**Thực hiện và kết quả**

- Đối soát SalesOrderLine với InventoryMovements; tổng hợp payment/shipment/delivery và tạo queue để rà soát sai lệch chronology. Có 553.261 dòng bán được đối chiếu với movement; kết quả không được dùng để tự suy 0 từ việc vắng movement.
- Đo độ trễ theo timestamp nghiệp vụ có sẵn. Đây là operational latency hồi cứu, không phải SLA thời điểm file đến hệ thống.
- Tạo các kịch bản chi phí theo SKU trên cohort có giá/cost hợp lệ; dùng calibration residual và quy tắc làm tròn theo kịch bản. Đơn vị tiền tệ nguồn chưa xác minh, nên không gọi là VND hay tuyên bố tiết kiệm đã hiện thực hóa.
- Chạy AccTEMPO-R bằng recent-mean và Ridge trên các lớp dữ liệu theo cùng nhãn quan sát, split, pha và cohort. Gold đạt M1 +0,0194 Validation và +0,0208 Test so với mốc Silver recent-mean; tín hiệu nhỏ, chưa có CI và không tham gia chọn champion.
- Khởi tạo collector ghi nhận thời điểm first-observed cho các lần nạp mới. Dữ liệu lịch sử backfill không dùng để tuyên bố SLA prospective; cần thời gian thu thập mới để có mẫu đến trễ thực tế.

**Quyết định:** Xem đây là bằng chứng bổ sung và công cụ theo dõi. Champion chính vẫn do quy trình sáu rolling-origin và MAE/WAPE quyết định; phép đo AccTEMPO-R không thay thế quy trình này.

**Hồ sơ:** [Báo cáo kết quả mở rộng](evidence_extension_results.md).

## 3. Kết quả cuối cùng có thể kết luận

1. Đồ án đã hoàn thiện pipeline dự báo SKU–tuần từ dữ liệu nguồn đến báo cáo/release; có baseline MA4 và đối chứng RF, HGB, TabM.
2. Trên snapshot hiện có, HGB được chọn theo mean MAE thấp nhất qua sáu rolling-origin (2,5048; thắng 5/6). Test lịch sử của cấu hình đã khóa đạt MAE 2,4893, RMSE 3,4324 và WAPE 28,17% trên 12.320 cặp SKU–tuần có nhãn và dự báo chung.
3. Inventory enrichment là thành phần có cải thiện được đo rõ nhất trong ablation HGB. Recovery tăng thêm ít; augmentation có thay đổi nhỏ và cần kiểm chứng tiếp bằng các tuần tương lai.
4. Chạy Run A/B đã tái lập thành công theo 13/13 phép kiểm tra trên cùng snapshot, code, cấu hình và seed.
5. Dữ liệu còn giới hạn: 48.943/117.260 SKU–tuần chưa xác minh và không có verified zero. Vì vậy không thể tuyên bố metric phản ánh đầy đủ tuần bán 0, latent demand, mọi SKU hoặc khả năng tổng quát trên tương lai.
6. Các phép đo đối soát nguồn, tồn kho, chi phí và AccTEMPO-R giúp giải thích/giám sát kết quả nhưng không chứng minh độc lập tính đầy đủ của dữ liệu hay khoản tiết kiệm thực tế.

## 4. Cách trích dẫn khi đưa vào báo cáo

Nên mô tả kết quả là “trên cohort SKU–tuần có nhãn quan sát được của snapshot nghiên cứu”. Khi trình bày metric, ghi kèm số mẫu và cohort. Nêu rõ HGB được chọn bằng sáu rolling-origin, còn Test lịch sử chỉ dùng báo cáo sau khi khóa lựa chọn. Các kịch bản zero giả định, dự báo phục hồi và các phép đo chi phí cần được gọi đúng là kịch bản/ước lượng, không gọi là nhãn thật hoặc kết quả triển khai.

## 5. Tài liệu và hiện vật chính

- [README và hướng dẫn tái lập](../README.md)
- [Nhật ký Run A chi tiết](experiment_log_run_A.md)
- [Quyết định làm giàu và augmentation](data_improvement_decisions.md)
- [Phân tích độ bất ổn thứ hạng](model_rank_instability_analysis.md)
- [Quy tắc ground truth](ground_truth_evaluation.md)
- [Quy tắc và bằng chứng tuần zero](zero_week_policy_research.md)
- [Đối chiếu Run A/B](../artifacts/reproducibility/reports/report.md)
- [Báo cáo stability cuối](../artifacts/model_stability_selection/20261220T163835545752Z/REPORT.md)
