# Các phương pháp bổ sung theo năm tiêu chí

Bảng chính MA4/RF/HGB/TabM/MiniBatchKMeans/IsolationForest nằm trong [end_to_end.md](end_to_end.md). Bảng này bổ sung phương pháp nghiên cứu và vận hành thực sự được cài đặt; ký hiệu N=số hàng, F=số feature, T=số cây/vòng lặp.

| Phương pháp | Thời gian / chi phí tính | Loại | Ý tưởng | Ưu điểm | Hạn chế |
|---|---|---|---|---|---|
| Global/SKU median recovery | O(N) sau groupby | Thống kê, fit prefix | Trung vị quá khứ, fallback global | Đơn giản, bền với peak | Không mô tả động học; không xác minh missing tự nhiên |
| LOCF / rolling13 | O(N), cửa sổ cố định | Thống kê causal | Quan sát gần nhất / trung bình cửa sổ | Dễ giải thích và rẻ | Trễ khi có thay đổi; không bù trước khi có lịch sử |
| Hierarchical peer | O(N) theo group/time | Shrinkage có tham chiếu nhóm | Kết hợp lịch sử SKU và nhóm danh mục | Hỗ trợ lịch sử thưa | Nhóm không đồng nhất; cần metadata đáng tin |
| HGB recovery + forward cross-fit | Mỗi fold xấp xỉ O(TNF) | Supervised regression | Học từ nhãn dương đã biết trước block, tạo thêm lịch sử feature | So được trên masking; không dùng nhãn block để fit | Tốn nhiều fold; sai lệch positive-only/MNAR; estimate không là ground truth |
| Croston/SBA/TSB | O(N) | Thống kê nhu cầu gián đoạn | Smooth kích thước/khoảng cách hoặc xác suất có nhu cầu | Baseline chuyên biệt và dễ audit | Chỉ dùng zero scenario giả định ở snapshot này vì không có zero xác minh |
| Occurrence-size | Hai predictor, xấp xỉ O(TNF) | Supervised hurdle | P(có bán) × kích thước khi có bán | Tách occurrence và size | Cần cả zero và positive thật; hiện chỉ đánh giá ở sensitivity scenario |
| ABC/XYZ reference | O(S log S + N), S=số SKU | Chính sách nghiệp vụ | Phần đóng góp units và CV trên Train | Có hành động quản trị rõ, cấu hình được | Không thay nhãn chuyên gia; coverage thấp được giữ U |
| Quantile residual calibration | O(N_val log N_val) mỗi quantile | Calibration thống kê | Quantile residual Validation tương ứng Cu/(Cu+Co) | Cân đối over/under theo kịch bản | Global residual không chắc phù hợp từng SKU; không bảo đảm service level demand thật |
| Two-origin H=1 check | Hai origin × ba predictor | Backtest thời gian | Train prefix tại origin, candidate cố định trước đo | Kiểm tra nhạy cảm theo thời gian | Cùng dữ liệu lịch sử đã xem; TabM budget 10 epoch khác tuning full, không trộn bảng xếp hạng |

Nguồn và các quy tắc áp dụng được liên kết trong [business_standards_sources.md](business_standards_sources.md); phần rà soát nghiên cứu tuần thiếu cũ được lưu trong [kho lưu trữ](archive/missing_weeks_research_review.md). Cấu hình và metric từng origin được giữ trong artifact; runtime của các mô hình chính nằm ở validation search. Không gọi độ phức tạp lý thuyết là thời gian đo trên mọi máy.
