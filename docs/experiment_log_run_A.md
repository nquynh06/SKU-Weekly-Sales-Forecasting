# Nhật ký thực nghiệm — Run A

## Thông tin chung

| Trường | Nội dung |
|---|---|
| Đề tài | Dự báo doanh số SKU theo tuần |
| Ngày ghi nhận | 20/12/2026, theo timestamp UTC trong manifest |
| Người thực hiện | Nhóm thực hiện đề tài |
| Dữ liệu | 27 CSV nguồn; bảng SKU–tuần có 117.260 dòng |
| Khoảng thời gian | 03/07/2023–22/12/2025 |
| Chia dữ liệu | Train đến 24/03/2025; Validation đến 04/08/2025; Test từ 11/08/2025 |
| Seed | 317 |
| Nguyên tắc | Chia theo thời gian, không shuffle; nhãn chưa xác minh giữ NULL |
| Commit nguồn Run A | `876d45f7c8fcc2c1aebbbd3acb1edf20dbcac537` |

Đây là nhật ký tổng hợp từ manifest, báo cáo và kết quả đã lưu trong artifacts. Chỉ ghi nhận những kết quả có tệp kiểm chứng; không suy diễn thao tác thủ công không được lưu log.

## Các lần chạy và kết quả

### 1. Pipeline dự báo cơ sở

**Run:** `20261220T124308335461Z`  
**Mục tiêu:** Hoàn tất pipeline từ dữ liệu nguồn đến đặc trưng, huấn luyện, đánh giá và dự báo.

- Kiểm tra dữ liệu, lập bảng SKU–tuần và chia Train/Validation/Test theo thời gian.
- Fit bước làm giàu trên Train; tạo đặc trưng lịch sử, cụm và ngoại lai.
- So sánh MA4 với RF, HGB và TabM trên các cấu hình đầu vào.
- Lưu metrics, dự đoán, cấu hình được chọn và báo cáo chất lượng.

**Kết quả/ghi nhận:** Pipeline hoàn tất và báo cáo kiểm chứng đạt. Ở pipeline cơ sở, mô hình được chọn trên Validation là `HGB_ENRICHED`; Test được dùng để báo cáo sau khi lựa chọn, không dùng để chọn champion.

**Artifacts:** [manifest](../artifacts/reproducibility/reports/run_A/end_to_end/manifest.json), [model comparison](../artifacts/reproducibility/reports/run_A/end_to_end/models/comparison.csv), [verification](../artifacts/reproducibility/reports/run_A/end_to_end/verification.json).

### 2. Thí nghiệm phục hồi lịch sử thiếu

**Run:** `20261220T130230039440Z`  
**Mục tiêu:** So sánh phương pháp ước lượng lịch sử khi một phần nhãn vốn đã quan sát được bị che trong kịch bản kiểm thử.

- Tạo kịch bản che điểm và che đoạn liên tiếp; đánh giá các phương pháp trên cùng nhãn đã biết.
- Chọn phương pháp bằng MAE trung bình trên Validation; không dùng Test để chọn.
- Dùng phương pháp được chọn để tạo đặc trưng lịch sử bổ sung; không thay nhãn gốc.

**Kết quả/ghi nhận:** HGB được chọn trên Validation. Đây là bằng chứng về khả năng phục hồi trong các kịch bản che giả lập; không chứng minh giá trị thật của những tuần vốn chưa xác minh. Các ước lượng chỉ dùng để tạo đặc trưng quá khứ.

**Artifacts:** [báo cáo thí nghiệm recovery](../artifacts/reproducibility/reports/run_A/missing_weeks/REPORT.md), [manifest](../artifacts/reproducibility/reports/run_A/missing_weeks/manifest.json).

### 3. So sánh RAW, ENRICHED và RESEARCH_RECOVERED

**Run:** `20261220T133751801695Z`  
**Mục tiêu:** Đánh giá tác động của các mức đặc trưng trên cùng giao thức và cohort.

| Bộ đầu vào | Số đặc trưng | HGB Test MAE | Số dòng chấm HGB |
|---|---:|---:|---:|
| RAW | 7 | 2,7630 | 12.320 |
| ENRICHED | 17 | 2,5750 | 12.320 |
| RESEARCH_RECOVERED | 190 | 2,4813 | 12.320 |

**Nhận định:** Trong lần chạy này, MAE HGB giảm qua ba mức đầu vào. Đây là kết quả trên cohort nhãn quan sát được của Test; không khẳng định các đặc trưng mới đều có đóng góp như nhau hoặc cải thiện trên mọi SKU.

**Artifacts:** [kết quả so sánh các bộ đầu vào](../artifacts/reproducibility/reports/run_A/four_models/comparison_all_cases.csv), [hợp đồng đặc trưng RESEARCH_RECOVERED](../artifacts/reproducibility/reports/run_A/four_models/RESEARCH_RECOVERED/shared_input_contract.json), [verification](../artifacts/reproducibility/reports/run_A/four_models/verification.json).

### 4. Đánh giá độ ổn định bằng rolling-origin

**Run:** `20261220T134208408653Z`  
**Mục tiêu:** So sánh các họ mô hình trên sáu origin trước khi chấm Test cuối.

| Họ mô hình | Mean MAE 6 origin | SD | Số origin thắng |
|---|---:|---:|---:|
| HGB | 2,5048 | 0,0562 | 5/6 |
| RF | 2,5439 | 0,0698 | 0/6 |
| TabM | 2,5670 | 0,0871 | 1/6 |

**Quyết định:** Chọn HGB theo tiêu chí mean MAE thấp nhất trên sáu origin. Với cấu hình đã khóa, Test lịch sử đạt MAE 2,4893, RMSE 3,4324, WAPE 28,17% trên 12.320 dòng.

**Lưu ý:** Trong thí nghiệm rolling-origin này, recovery lịch sử được cố định theo phương pháp causal rolling13. Đây là giao thức khác với thí nghiệm recovery ở mục 2, nơi HGB được chọn trong các kịch bản che nhãn.

**Artifacts:** [báo cáo stability](../artifacts/reproducibility/reports/run_A/stability/REPORT.md), [cấu hình đã chọn](../artifacts/reproducibility/reports/run_A/stability/selected_configurations.json), [verification](../artifacts/reproducibility/reports/run_A/stability/verification.json).

### 5. Đóng gói và đánh giá chất lượng

**Runs:** champion refit `20261220T145921644146Z`; completed project `20261220T145926749957Z`; quality assessment `20261220T150647600356Z`.

- Refitting và lưu mô hình đã chọn cùng dự báo phục vụ.
- Kiểm tra đối soát đầu ra, trạng thái nhãn chưa biết và các bảng báo cáo.
- Các verification hiện có đều ghi trạng thái `passed`.

**Artifacts:** [báo cáo refit](../artifacts/reproducibility/reports/run_A/champion_refit/report.json), [verification completed project](../artifacts/reproducibility/reports/run_A/completed_project/verification.json), [báo cáo quality assessment](../artifacts/reproducibility/reports/run_A/quality_assessment/REPORT.md).

### 6. Tái lập Run A bằng Run B

**Run B:** `20261220T154830839487Z`  
**Mục tiêu:** Chạy lại quy trình với cùng cấu hình và đối chiếu dữ liệu, chỉ số, dự đoán và đầu ra đã băm.

**Kết quả:** Báo cáo A/B ghi **PASSED, 13/13 checks**. Hash của 27 bảng nguồn trùng khớp; các split và ground truth trùng khớp; sai khác số học nằm trong tolerance `atol=1e-6`, `rtol=0`.

**Kết luận:** Quy trình tái lập đã được chạy và đối chiếu thành công trong phạm vi các checks được báo cáo. Kết quả này không đồng nghĩa với việc mọi giới hạn về nhãn chưa xác minh hoặc tính đại diện ngoài dữ liệu hiện có đã được giải quyết.

**Artifact:** [báo cáo đối chiếu Run A/B](../artifacts/reproducibility/reports/report.md).

## Nhật ký cho các lần chạy tiếp theo

| Ngày/giờ | Run ID | Mục tiêu/thay đổi | Kết quả và metrics | Quyết định / việc cần làm | Artifact |
|---|---|---|---|---|---|
|  |  |  |  |  |  |

Khi chạy lại, ghi rõ phiên bản code/commit, seed, thay đổi cấu hình, tập dữ liệu, chỉ số trên cùng cohort và đường dẫn báo cáo. Không ghi “tái lập thành công” nếu chưa có đối chiếu đầu ra tương ứng.
