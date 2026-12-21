# Hai slide kết quả liên tiếp theo Run A

## Cách kể chuyện

Theo ý bạn, slide Validation/Test đứng trước để chỉ ra thứ hạng khác nhau giữa hai lần đánh giá. Slide sáu rolling-origin đứng ngay sau để giải thích căn cứ chọn champion. Đây là thứ tự thuyết trình; pipeline thực tế chọn mô hình bằng rolling-origin trước khi chấm Test. Cần nói rõ Test không dùng để chọn champion.

## Slide 1 — Validation và Test cho thứ hạng khác nhau

**Tiêu đề:** `KẾT QUẢ THỰC NGHIỆM`

Tiêu đề phụ: `RESEARCH_RECOVERED · MAE thấp hơn là tốt hơn`

| Mô hình | Validation MAE · n=9.471 | Test MAE · n=10.662 |
|---|---:|---:|
| MA4 | 2,9609 | 3,0982 |
| RF | 2,6875 | 2,7335 |
| HGB | 2,6581 | 2,6627 |
| TabM | **2,6357** | 2,7661 |

Giữ biểu đồ thanh Test nếu đủ chỗ. Dòng nhận xét ngắn: `TabM thấp nhất ở Validation đơn lẻ; HGB thấp nhất trên Test cùng cohort.` Chú thích: `Test được đưa ra để đối chiếu, không dùng chọn champion. Test lịch sử đã được xem trong phân tích trước.`

**Lời thuyết trình:**

“Ở lần chia Validation đơn lẻ, TabM có MAE thấp nhất. Trên Test cùng cohort, HGB có MAE thấp nhất. Hai kết quả cho thấy thứ hạng có thể thay đổi theo giai đoạn đánh giá. Test ở đây chỉ dùng để đối chiếu và là kết quả hồi cứu. Nhóm không chọn champion theo Test; căn cứ lựa chọn sẽ trình bày ở slide tiếp theo.”

## Slide 2 — Chọn champion bằng 6 rolling-origin

**Tiêu đề:** `KIỂM TRA ĐỘ ỔN ĐỊNH VÀ CHỌN MÔ HÌNH`

| Mô hình | Mean MAE | SD | Origin thắng |
|---|---:|---:|---:|
| HGB | 2,5048 | 0,0562 | 5/6 |
| RF | 2,5439 | 0,0698 | 0/6 |
| TabM | 2,5670 | 0,0871 | 1/6 |

Khung paired weekly bootstrap:

- HGB − RF: −0,0424; CI 95% [−0,0534; −0,0317].
- HGB − TabM: −0,0654; CI 95% [−0,0902; −0,0417].

Kết luận: `HGB có mean MAE thấp nhất qua sáu rolling-origin nên được chọn làm champion.`

Thay thanh đáy zero cũ `1.136 ứng viên zero` bằng: `Năm cửa sổ Validation dài 13 tuần, cửa sổ cuối dài 5 tuần. Test không tham gia lựa chọn.` Không đưa số nhánh zero vào slide này vì đây là trang chọn model bằng nhãn quan sát.

**Lời thuyết trình:**

“Do thứ hạng ở một Validation đơn lẻ có thể khác trên giai đoạn khác, nhóm đánh giá RF, HGB và TabM qua sáu rolling-origin trước Test. Mỗi origin dùng lịch sử trước đó để dự báo Validation kế tiếp. HGB có mean MAE thấp nhất, 2,5048, và thắng 5 trên 6 origin. Paired bootstrap theo tuần cho thấy chênh lệch HGB so với RF và TabM đều âm, khoảng tin cậy không chứa 0. Vì vậy HGB được chọn theo tiêu chí đã đặt trước. Test không tham gia bước này.”

**Đoạn kết luận về đặc tính mô hình và dữ liệu:**

“TabM có MAE thấp nhất ở một Validation đơn lẻ, cho thấy mô hình này có thể bắt tốt một số giai đoạn. HGB có mean MAE thấp hơn, độ dao động giữa các mốc nhỏ hơn và thắng 5/6 rolling-origin. Điều này phù hợp hơn với dữ liệu của nhóm em là bảng SKU–tuần có lịch sử ngắn theo từng SKU, mức bán khác nhau giữa sản phẩm và các đặc trưng trễ/nhóm/tồn kho. Với tiêu chí ưu tiên kết quả ổn định theo thời gian, nhóm chọn HGB làm mô hình chính. Kết luận này dựa trên kết quả Run A, không khẳng định HGB tốt hơn TabM ở mọi SKU hay mọi giai đoạn.”

## Lưu ý khi trình bày

- Slide 1 đưa Test lên trước chỉ để kể vấn đề thứ hạng khác nhau. Nói rõ thứ tự slide không phải thứ tự chạy pipeline.
- Không nói TabM được chọn vì thắng Validation đơn lẻ. Champion Run A được chọn bằng mean MAE qua sáu rolling-origin.
- Run A có năm cửa sổ Validation 13 tuần và cửa sổ cuối 5 tuần. Không nói cả sáu cửa sổ đều 13 tuần.
- Cỡ mẫu Validation và Test khác nhau vì cohort common-with-MA4 khác theo split. Ghi n ngay trong tiêu đề cột.
- Slide 1 Test table dùng cùng cohort 10.662 mẫu: MA4, RF, HGB, TabM. HGB thấp hơn MA4 khoảng 14,1% theo MAE.
- Test lịch sử từng được xem trong phân tích trước, nên gọi đây là kết quả hồi cứu, không gọi là holdout mù.

## Nguồn số liệu

- Validation/Test: `artifacts/reproducibility/reports/run_A/four_models/RESEARCH_RECOVERED/comparison.csv`, `cohort=common_with_ma4`.
- Rolling-origin/bootstrap: `artifacts/reproducibility/reports/run_A/stability/family_stability_summary.csv`, `paired_week_bootstrap.csv`.
