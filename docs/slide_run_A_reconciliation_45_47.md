# Chỉnh slide 45–47 theo Run A

Nguồn chuẩn là gói `artifacts/reproducibility/reports/run_A/`. Các số bên dưới chỉ dùng dữ liệu Run A. Không trộn với kết quả cũ hoặc Run B.

## Slide 45 — Ablation HGB

**Đổi tiêu đề phụ thành** `Ablation HGB · Test theo nhãn quan sát · n = 12.320 SKU–tuần`.

| Cấu hình | MAE | Δ MAE so cấu hình trước |
|---|---:|---:|
| BASE_HGB | 2,5750 | — |
| + Inventory | 2,4841 | −0,0909 |
| + Recovery | 2,4813 | −0,0028 |
| + Recluster | 2,4804 | −0,0009 |

Sửa ô diễn giải thành `Inventory tạo phần giảm MAE lớn nhất. Recovery và recluster giảm thêm ít ở ước lượng điểm. So với BASE_HGB, khoảng tin cậy bootstrap theo tuần của cả ba cấu hình đều dưới 0; đây là so sánh với BASE_HGB, chưa phải kiểm định riêng từng bước liền kề.`

Xóa câu hiện tại về CI `[-0,1152; −0,0731]` và “Recovery, recluster có CI chứa 0”, vì không khớp số Run A. Dòng dưới cùng hiện ghi “cần chạy permutation importance/SHAP” có thể giữ như việc cần làm tiếp, nhưng nên đổi thành `Ablation cho biết nhóm đặc trưng nào hữu ích; chưa diễn giải mức đóng góp của từng thuộc tính. Không dùng RF importance để giải thích HGB.`

**Nguồn:** `missing_weeks/main/comparison.csv`, các hàng `BASE_HGB`, `HGB_INVENTORY`, `HGB_RECOVERED`, `HGB_RECLUSTERED`, split `test`, cohort `own`. CI ghép cặp theo tuần nằm cùng file.

## Slide 46 — Lỗi theo nhóm và giả định zero

Bỏ bảng HGB-vs-TabM và SKU cụ thể hiện tại. Các số cũ như MAE `1,700 / 1,501`, bias `+1,325`, SKU0000478 `+0,8315` và mức tăng `0,0081` không thuộc kết quả Run A theo đúng giao thức được ghi ở slide.

**Tiêu đề phụ đề xuất** `MAE theo mức bán · HGB và TabM · Test Run A · 12.320 mẫu chung`.

| Nhóm doanh số thực tế | Số SKU–tuần | MAE HGB | MAE TabM |
|---|---:|---:|---:|
| 0–5 SP/tuần | 5.115 | 1,625 | 1,468 |
| 6–20 SP/tuần | 6.237 | 2,689 | 2,814 |
| >20 SP/tuần | 968 | 5,666 | 6,762 |

**Ô Nhận xét:** `HGB có MAE thấp hơn TabM ở nhóm 6–20 và >20 SP/tuần, nhưng cao hơn ở nhóm 0–5. Kết quả cho thấy ưu thế của HGB phụ thuộc nhóm bán, không đồng đều trên mọi SKU.`

**Ô Hướng kiểm tra và xử lý:** `Theo dõi MAE và bias theo nhóm trên các tuần mới đã xác minh. Rà đặc trưng lag, khuyến mãi và tồn kho nếu sai số nhóm bán cao tiếp tục lớn; chỉ hiệu chỉnh sau khi xu hướng lặp lại.`

Thêm một ô nhỏ riêng ở cạnh hoặc cuối slide, tiêu đề `Thử nghiệm gán 0 (giả định)` và nội dung `4.381 nhãn zero giả định. Trên toàn kịch bản: HGB MAE 1,962; Occurrence–Size 1,949. Trên riêng 4.381 nhãn zero giả định: HGB MAE 0,467; Occurrence–Size 0,405. Kết quả phụ thuộc giả định, chưa xác minh ground truth.` Ghi chú chân trang `Bảng theo mức bán dùng nhãn quan sát và mô hình chính; ô zero dùng nhánh thí nghiệm riêng, không so trực tiếp MAE giữa hai phần. Nhánh zero không có TabM.` Xóa kết luận nguyên nhân cho SKU đơn lẻ nếu không kèm hồ sơ kiểm tra nguồn.

**Nguồn:** bảng nhóm từ `artifacts/four_models/20261220T133751801695Z/RESEARCH_RECOVERED/predictions.csv`, lọc `split=test` và chỉ giữ mẫu có cả HGB, TabM, WeeklyQuantity; số zero từ `missing_weeks/zero_sensitivity/comparison_ASSUMPTION_ONLY.csv`, các hàng HGB và OCCURRENCE_SIZE cho `all_scenario_labels` và `assumed_zero`.

## Slide 47 — Chi phí tồn kho theo kịch bản

Giữ bố cục, thay các giá trị bằng Run A. Đổi tiêu đề phụ thành `Chi phí chuẩn hóa trên cùng 10.662 nhãn Test được cả bốn mô hình dự báo`.

| Mô hình | Cᵤ:Cₒ = 1:1 | 4:1 | 9:1 |
|---|---:|---:|---:|
| MA4 | 3,0911 | 6,0036 | 8,1986 |
| RF | 2,7256 | 5,3941 | 7,3749 |
| HGB | 2,6583 | 5,2195 | 7,0762 |
| TabM | 2,7652 | 5,6227 | 7,7938 |

Thay kết luận bằng `HGB có normalized cost thấp nhất trong cả ba kịch bản trên cohort chung. Ở kịch bản 1:1, thấp hơn MA4 khoảng 14,0%. Đây là chi phí chuẩn hóa theo đơn vị, không phải số tiền tiết kiệm thực tế; chỉ tính trên các tuần có nhãn quan sát.`

**Nguồn:** `completed_project/reports/inventory_cost_scenarios.csv`, `case=RESEARCH_RECOVERED`, `decision=validation_quantile`, các scenario `balanced`, `shortage_4x`, `shortage_9x`. Số mẫu 10.662 ở mỗi hàng. Không lấy giá trị `point_forecast` thay cho `validation_quantile`.

## Ghi chú thống nhất Run A

- Run A là gói báo cáo phát hành có lineage ở `artifacts/reproducibility/reports/run_A/manifest.json`. Run ID con khác nhau theo thí nghiệm, nên ghi rõ nguồn con dưới chân slide như trên.
- Slide 45 dùng thí nghiệm ablation/zero-gap Test có 12.320 nhãn. Slide 47 là so sánh bốn mô hình trên giao của các dự báo, 10.662 nhãn. Hai cỡ mẫu khác nhau do cohort đánh giá khác nhau, cần ghi rõ như tiêu đề để không tạo cảm giác mâu thuẫn.
- Kết quả ablation/zero-sensitivity là phân tích phụ. Kịch bản zero không thay ground truth chính và không được dùng để khẳng định mô hình tốt hơn trên nhãn đã xác minh.
- Các biểu đồ hiện có thể tái sử dụng nếu dựng lại từ các file nguồn Run A. Nếu ảnh biểu đồ đang chứa số cũ, cần xuất lại ảnh theo bảng đã cập nhật.
