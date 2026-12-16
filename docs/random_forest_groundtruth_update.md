# Cập nhật RF với GroundTruth đã chia tập

Lượt chạy local ngày 28/11/2026 dùng bộ positive-only pilot, trạng thái `PROVISIONAL_BLOCKED`. Không sửa nhãn, không đổi NA thành 0 và không chia ngẫu nhiên lại.

Đã kiểm tra 117.260 khóa SKU–tuần. Toàn bộ 68.317 nhãn bán dương, tổng 618.745 units, khớp 553.261 dòng completed trong raw. Lag 1/2/3 đúng tuần lịch; mean3, std3 với ddof=0 và chu kỳ calendar 52.1775 khớp dữ liệu. Các file data/docs được kiểm đều khớp hash; manifest cũ còn nhắc vài file không nằm trong ZIP. Cờ xung đột ngày sản phẩm được giữ để rà, không tự xóa giao dịch.

Train/validation/test có 38.543 / 9.705 / 10.952 hàng; target cuối lần lượt là 24/03, 04/08 và 22/12/2025. Tìm kiếm 30 ứng viên với seed 317, dùng 13 tuần validation đầu và 6 tuần cuối để lựa chọn hai vòng. Lưu cấu hình khóa trước khi chấm test. Cả hai phần validation đều tham gia lựa chọn, không gọi sáu tuần cuối là holdout độc lập.

| RF | WAPE validation | WAPE test | MAE test |
|---|---:|---:|---:|
| Mốc 7 features, 80 cây/depth10/leaf5 | 31,4123% | 32,1389% | 3,0822 |
| History mở rộng + tuning, 180 cây/depth12/leaf10 | 27,8059% | 28,4595% | 2,7293 |

WAPE giảm tương đối khoảng **11,48% trên validation** và **11,45% trên test** so với RF mốc chạy lại trên cùng data. Không quy mức giảm chỉ cho việc có GroundTruth vì đồng thời đã thêm feature và tuning. Không so trực tiếp với điểm RF pilot cũ, vốn khác cohort và zero policy.

Các đối chứng đã khóa có WAPE test: HGB 27,9284%; ExtraTrees 28,6772%; phối hợp 75% RF + 25% HGB 28,2423%; MA3 33,0813%. Phối hợp mô hình không được gọi là RF thuần; không tune tiếp bằng test.

Test có 11.270 hàng đủ lịch sử tại origin, nhưng 318 target chưa xác minh nên chỉ chấm 10.952 nhãn dương. Forecast replay tuần 29/12/2025 có 902 SKU: 574 available và 328 unavailable. Model đánh giá fit qua 04/08/2025; không refit qua test rồi báo holdout. Reload khớp tolerance 1e-12. Chưa có nhãn zero xác minh nên không kết luận khả năng dự báo tuần không bán hoặc ground truth hoàn chỉnh.

Code và cách chạy ở [groundtruth_tuning](<../history/legacy_models/random forest/groundtruth_tuning/README.md>). Raw, predictions và model artifacts không đưa vào Git. Bộ nhãn vẫn cần bằng chứng coverage và rà vòng đời sản phẩm trước khi chốt chính thức.
