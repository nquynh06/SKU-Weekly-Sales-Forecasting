# Slide kết quả thực nghiệm chính theo Run A

## Tiêu đề

`KẾT QUẢ LỰA CHỌN VÀ ĐÁNH GIÁ MÔ HÌNH`

## Bố cục đề xuất

Chia slide thành hai khối ngang. Khối trái trình bày **căn cứ chọn champion** từ sáu rolling-origin. Khối phải trình bày **so sánh cuối trên Test** của bốn phương pháp, cùng cohort dự báo được. Không dùng MAE của một Validation đơn lẻ làm tiêu chí champion.

### Khối trái — Chọn mô hình bằng sáu rolling-origin

| Mô hình | Mean MAE | SD | Origin thắng |
|---|---:|---:|---:|
| HGB | 2,5048 | 0,0562 | 5/6 |
| RF | 2,5439 | 0,0698 | 0/6 |
| TabM | 2,5670 | 0,0871 | 1/6 |

Chọn HGB theo tiêu chí đã đặt trước là **mean MAE thấp nhất qua sáu mốc**. Dưới bảng có thể ghi paired bootstrap: HGB−RF = −0,0424, CI95% [−0,0534; −0,0317]; HGB−TabM = −0,0654, CI95% [−0,0902; −0,0417].

### Khối phải — So sánh Test trên cùng cohort

Tiêu đề phụ: `Test · 10.662 SKU–tuần chung · MAE ↓ tốt hơn`

| Mô hình | MAE Test |
|---|---:|
| MA4 | 3,0982 |
| RF | 2,7335 |
| **HGB** | **2,6627** |
| TabM | 2,7661 |

HGB có MAE thấp nhất trong so sánh bốn mô hình trên cohort chung. HGB thấp hơn MA4 khoảng 14,1% theo MAE. Ghi rõ đây là đánh giá hồi cứu trên Test lịch sử.

## Dòng kết luận dưới slide

`HGB được chọn bằng mean MAE thấp nhất qua 6 rolling-origin và tiếp tục đứng đầu trên Test cùng cohort.`

## Hình nên dùng

- Trái: bảng rolling-origin, có cột Mean MAE, SD, wins; tô xanh nhạt hàng HGB. Đây là bằng chứng chọn model.
- Phải: biểu đồ thanh ngang MAE Test bốn mô hình, cùng một trục và cùng thang đo. Ghi `n=10.662` ngay dưới tiêu đề.
- Mũi tên nhỏ giữa hai khối: `Chọn theo rolling-origin` → `Kiểm tra trên Test sau khi khóa lựa chọn`.
- Không để ô Validation MAE đơn lẻ làm tiêu đề bảng xếp hạng vì nó không phải tiêu chí chọn champion cuối cùng của Run A.

## Số liệu cần bỏ từ slide cũ

Các số Val/Test hiện trên slide (`Val n=9.471`, `Test n=10.662`, HGB Test 2,6627...) không đồng bộ hoàn toàn: Test comparison gần với Run A, nhưng Val MAE và lời kết luận “TabM tốt nhất ở Validation đơn lẻ” không thể hiện giao thức chọn model cuối. Thay toàn bộ bằng hai khối ở trên để tiêu chí lựa chọn và cohort Test được nêu rõ.

## Nguồn

- Rolling-origin: `artifacts/reproducibility/reports/run_A/stability/family_stability_summary.csv`, `paired_week_bootstrap.csv`.
- So sánh Test cohort chung: `artifacts/reproducibility/reports/run_A/four_models/RESEARCH_RECOVERED/comparison.csv`, `split=test`, `cohort=common_with_ma4`.
- Lưu ý giao thức: Test lịch sử đã được xem trong phân tích trước, nên mô tả là bằng chứng hồi cứu.
