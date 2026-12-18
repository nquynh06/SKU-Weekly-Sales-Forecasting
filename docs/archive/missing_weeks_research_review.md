# Tuần thiếu dữ liệu, zero sales và hướng nghiên cứu cho đồ án

**Tài liệu rà soát nghiên cứu lịch sử.** Các phương pháp đã được thử nghiệm theo workflow cũ; xem [thiết kế lưu trữ](missing_weeks_experiments.md), [kết quả lịch sử](missing_weeks_results.md) và `notebooks/05_missing_weeks_experiments.ipynb`. Nội dung dưới đây ghi nhận trạng thái/giới hạn tại thời điểm rà soát, không chứa lệnh chạy pipeline hiện hành. Dùng [README](../../README.md) cho pipeline chính.

Rà soát ngày 14/12/2026. Các bài dưới đây mới được đối chiếu trong lượt rà soát này; không phải các phương pháp đã được tái hiện trong run `20261214T153827117411Z`. Những kết quả MAE/WAPE trước đó thuộc pipeline RF/HGB hiện có.

## Hiện trạng đã kiểm tra trên artifact thật

117.260 SKU–tuần gồm 68.317 nhãn dương, 48.943 nhãn thiếu (41,74%) và **không có nhãn zero đã xác minh**.

Chia 48.943 nhãn thiếu theo lịch sử bán quan sát được:

| Vị trí tuần thiếu | Số SKU–tuần |
|---|---:|
| Trước lần bán quan sát đầu tiên của SKU | 28.591 |
| Sau lần bán quan sát cuối cùng của SKU | 10.334 |
| Nằm giữa các lần bán quan sát được | 5.988 |
| SKU chưa từng có bán quan sát được trong kỳ | 4.030 |

Có 31 SKU chưa từng có bán quan sát được trong kỳ. Phân chia trên là chẩn đoán hồi cứu; không chứng minh thời điểm SKU được ra mắt/ngừng bán. Không dùng lần bán cuối của toàn bộ dữ liệu để lọc mẫu huấn luyện hoặc tạo đặc trưng vì sẽ dùng thông tin tương lai. Kiểm toán vòng đời còn ghi nhận 23 SKU có giao dịch mâu thuẫn ngày hoạt động product.

## Bản đã xây đang cải thiện gì?

`src/data/clean_transactions.py` bỏ bản trùng, cách ly khóa/ngày/Quantity lỗi và chọn đơn hoàn tất. `src/data/sku_lifecycle.py` dựng lịch SKU–tuần, đối chiếu metadata product, nhưng chưa có bằng chứng hoạt động SKU và độ đầy đủ log để phát hành nhãn zero. Các tuần vắng bản ghi giữ NA.

`src/process/features.py` tạo lag, mean/std quá khứ, known_13, trend và zero_fraction_8. `src/modeling/modeling.py` dùng median imputer kèm cờ thiếu cho **đặc trưng đầu vào**, không bù nhãn mục tiêu. Fit/score loại dòng có nhãn NA sau khi đã giữ lịch để tạo lag. `src/enrich/enrichment.py` thêm cụm MiniBatchKMeans và điểm/cờ IsolationForest, fit trên Train.

Những bước này giúp mô hình sử dụng lịch sử thiếu, nhưng **chưa khôi phục hay xác định bản chất của 48.943 nhãn thiếu**. Kiểm tra artifact cho thấy `zero_fraction_8` chỉ có giá trị hữu hạn bằng 0 (hoặc NA), nên chưa cung cấp thông tin về mức gián đoạn bán hàng. Rolling mean hiện bỏ qua NA; nếu một phần NA thực ra là zero sales, trung bình này có thể cao hơn trung bình trên toàn bộ tuần hoạt động.

Vì tất cả nhãn được chấm đều dương, điểm hiện tại chỉ chứng minh chất lượng dự báo trên những tuần có bán đã quan sát. Chưa đo được khả năng phân biệt tuần bán/không bán hoặc độ chính xác trên toàn bộ lịch kinh doanh.

## Các nghiên cứu mới có liên quan

### Svetunkov & Sroginis — Why do zeroes happen? A model-based approach for demand classification

[Bản tháng 11/2025](https://arxiv.org/html/2504.05894v2). Nghiên cứu phân biệt zero tự nhiên với zero do bất thường và xây dựng quy trình nhận diện, phân loại demand trước khi dự báo. Đề xuất đặc trưng phù hợp cơ chế phát sinh dữ liệu và cách tách occurrence khỏi size.

Áp dụng phù hợp cho đồ án: phân tích cơ chế tuần không có bán trước khi tính tỷ lệ zero; tạo đặc trưng khoảng cách đến lần bán trước, mật độ quan sát, độ biến động lượng bán dương. Khi có zero đáng tin, thử mô hình hai phần: xác suất có bán × lượng bán kỳ vọng khi có bán. **Không huấn luyện classifier bằng cách gọi toàn bộ NA là lớp 0.** Phương pháp nhận diện thống kê có thể tạo bằng chứng mô hình, không thay thế chứng từ nguồn để xác nhận log đủ.

### Wang et al. — FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for Latent Demand Recovery and Forecasting in Fresh Retail

[Nghiên cứu 2025, bản cập nhật tháng 11/2026](https://arxiv.org/html/2505.16319v6). Công trình dùng chú thích tình trạng hết hàng theo giờ và mô hình hai giai đoạn: phục hồi nhu cầu bị che khuất rồi dự báo. Dữ liệu/công cụ được công bố cùng nghiên cứu.

Áp dụng có điều kiện: kiểm toán `InventoryMovements`, thử tái dựng trạng thái tồn theo SKU–địa điểm–thời gian, rồi mới tạo tín hiệu thiếu hàng đáng tin. `InventoryBalances` hiện không có timestamp snapshot, nên không thể tự coi nó là tồn kho của mọi tuần quá khứ. Cần xác minh mốc tồn đầu/cuối kỳ, đầy đủ movements và quy ước dấu/điều chuyển trước khi tái dựng. Không có nhãn stockout đáng tin thì chưa được tuyên bố đã tái hiện phương pháp phục hồi nhu cầu của nghiên cứu.

Lưu ý mục tiêu: đồ án hiện dự báo **gross completed sales**, còn nghiên cứu giải quyết **latent demand**. Nếu xác minh log đủ, tuần hết hàng bán bằng 0 vẫn có thể là nhãn sales 0 đúng; nó không chứng minh demand bằng 0. Phục hồi demand là một mục tiêu/thí nghiệm riêng, không sửa âm thầm ground truth sales.

### Kislinskii & Hameed — Are Gradient Boosting Models Suitable for Intermittent Demand Forecasting?

[Preprint tháng 9/2026](https://arxiv.org/abs/2609.14718). Công trình so sánh mô hình chuyên cho intermittent demand với boosting, ghi nhận lợi ích của kết hợp hai nhóm trong các thí nghiệm của tác giả. Không suy ra mức cải thiện tương tự cho dataset này.

Áp dụng có điều kiện: khi đã phân biệt được observed zero với unknown, thêm Croston/SBA/TSB hoặc mô hình occurrence–size làm đối chứng; thử kết hợp dự báo với HGB và chọn trọng số bằng Validation. Chưa có zero đáng tin thì một mô hình chuyên intermittent demand không tự giải quyết được lỗi ngữ nghĩa nhãn.

## Thứ tự bổ sung cần thiết

1. **Làm rõ nhãn và phạm vi hoạt động.** Phân biệt known positive, verified sales zero, outside verified lifecycle và unknown. Stockout là trạng thái bổ sung; không đồng nghĩa thiếu log. Lifecycle của product và lần bán đầu/cuối chỉ là bằng chứng cần kiểm tra, không là sự thật SKU tự động.
2. **Enrichment hướng vào sự thưa và thiếu.** Thêm số tuần từ lần bán quan sát gần nhất, số tuần kể từ nhãn biết gần nhất, số tuần thiếu liên tiếp, tỷ lệ quan sát/zero đã xác minh trong 4/8/13 tuần, thống kê lượng bán dương và thông tin nhóm sản phẩm. ADI chỉ diễn giải như khoảng cách nhu cầu khi đã biết những tuần giữa là zero, không tính NA thành zero. Mọi biến phải dùng thông tin có tại origin.
3. **Đo riêng chất lượng bù thiếu.** Giấu có kiểm soát các nhãn Train/Validation đã biết theo cả điểm rời rạc và block dài; so sánh median, phương pháp nhân quả theo lịch sử, và mô hình dùng thông tin SKU liên quan. Không nội suy hai chiều qua tương lai trong bài toán H=1. Không chấm nhãn dự đoán như ground truth. Với snapshot chỉ có nhãn dương, thí nghiệm masking chỉ kiểm tra phục hồi nhãn dương, chưa xác nhận khả năng phục hồi zero hoặc cơ chế thiếu tự nhiên.
4. **Mô hình phù hợp sau khi đủ nhãn.** Thêm occurrence–size và baseline intermittent khi Train có cả positive và verified zero. Giữ nhánh chỉ dùng observed labels làm mốc; kịch bản giả định đầy đủ log phải được báo riêng và không đổi thành “verified”.
5. **Đánh giá theo trạng thái và độ thưa.** Giữ Test thật; báo MAE/WAPE/coverage theo độ dài gap và nhóm SKU. Khi có zero thật, đo cả occurrence và sai số trên các tuần zero; nếu hướng đến tồn kho, bổ sung mô phỏng thiếu hàng/tồn dư với giả định nghiệp vụ rõ ràng.

Các thay đổi mô hình trên là **hướng cần triển khai và kiểm chứng tiếp**, chưa phải tính năng đã có trong run hiện hành. Việc enrich hiện tại giảm MAE trên nhãn dương không chứng minh rằng vấn đề tuần không có dữ liệu đã được giải quyết.
