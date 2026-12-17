# Kế hoạch tiền xử lý dữ liệu bán hàng theo SKU–tuần

Quy trình sử dụng `SalesOrders` để xác định ngày và trạng thái đơn, `SalesOrderLines` để lấy SKU và số lượng, cùng `ProductVariants` và `Products` để đối soát mã SKU và vòng đời sản phẩm. Đầu ra là bảng ground truth có một dòng cho mỗi cặp `SKU_ID`, `WeekStart`. Dữ liệu gốc được giữ tại `data/raw/`, còn kết quả xử lý và báo cáo đối soát được lưu riêng.

| Phát hiện | Phương pháp đã áp dụng | Cách làm và kết quả thực tế | Vì sao / giới hạn |
|---|---|---|---|
| Trạng thái đơn có nhiều cách viết như `Complete`, `Completed`, `Canceled`, `Cancelled`. | Chuẩn hóa trạng thái trước khi chọn giao dịch. | Bỏ khoảng trắng, chuyển về chữ thường rồi ánh xạ `complete`/`completed` thành `completed`, `canceled`/`cancelled` thành `cancelled`. Chỉ đơn `completed` được đưa vào tổng sản lượng; trạng thái không nhận diện được bị loại với lý do riêng. | Tránh bỏ sót đơn chỉ vì khác cách viết; không đoán trạng thái chưa biết. |
| Có **845 bản ghi đầu đơn trùng hệt**. | Khử trùng lặp chính xác và kiểm tra khóa trước khi join. | So sánh toàn bộ trường nguồn để bỏ bản sao y hệt trước khi nối. Nếu cùng ID nhưng nội dung khác nhau thì cách ly thay vì chọn tùy tiện. Báo cáo hiện ghi nhận **0 khóa đầu đơn và 0 khóa dòng đơn mâu thuẫn** sau rà soát; join `SalesOrderLines` → `SalesOrders` được kiểm tra many-to-one và bảo toàn số dòng. | Ngăn phép join nhân đôi Quantity và giữ lại dấu vết bản ghi bị loại/cách ly. |
| Có **23.478 dòng bán thuộc đơn hủy**. | Lọc theo trạng thái nghiệp vụ; lưu lý do loại. | Những dòng này bị loại khỏi tập giao dịch được chấp nhận và được ghi reason `cancelled_order`; dòng hợp lệ từ đơn hoàn tất được giữ. | Đơn hủy không được tính là sản lượng bán hoàn tất. |
| ID hoặc ngày giao dịch có thể thiếu, lỗi định dạng hoặc không nối được. | Chuẩn hóa khóa, parse ngày và kiểm tra quan hệ cha–con. | ID được đọc dạng chuỗi để giữ số 0 đầu, khoảng trắng được bỏ; `OrderDate` được parse thành ngày. Thiếu ID/SKU, ngày lỗi, thiếu đơn cha, ID xung đột hoặc không nhận diện được trạng thái sẽ bị loại có mã lý do trong `excluded_sales_lines.csv`. Cuối bước đối soát để bảo đảm `dòng đầu vào = dòng hợp lệ + dòng bị loại`. | Chỉ tính nhãn khi xác định được dòng bán, đơn, SKU và tuần; thiếu thuộc tính phụ như `CustomerID` không tự động làm mất giao dịch hợp lệ. |
| `Quantity` có thể sai kiểu, bằng 0 hoặc âm; có bảng trả hàng riêng. | Ép kiểu số và áp dụng điều kiện hợp lệ cho target. | Chỉ nhận `Quantity` parse được và **lớn hơn 0** từ đơn hoàn tất. Giá trị không parse được, bằng 0 hoặc âm bị loại khỏi phép cộng với lý do. Hàng trả được theo dõi riêng qua `CustomerReturns`; không trừ khỏi target gross sales. | Định nghĩa target nhất quán là sản lượng bán gộp; không tự diễn giải điều chỉnh/trả hàng thành bán âm. |
| **92.544** đầu đơn thiếu `CustomerID`; **524.977** dòng thiếu `PromotionID`. | Giữ thiếu ở các trường không bắt buộc cho target; không điền giả. | Các dòng vẫn có thể được dùng để tính nhãn nếu ID đơn, SKU, ngày, trạng thái và Quantity hợp lệ. Chỉ xem xét mã hóa thiếu cho feature khuyến mãi sau khi xác minh NULL nghĩa là “không khuyến mãi” hay “không có dữ liệu”. | Tránh xóa giao dịch hợp lệ hoặc tạo thông tin nhân tạo; NULL của thuộc tính phụ không đồng nghĩa với NULL của target. |
| **23.478** dòng thiếu `UnitCostAtSale`; tất cả thuộc đơn hủy. | Không nội suy giá vốn để dựng target. | Giữ nguyên giá vốn thiếu trong dữ liệu nguồn; khi phân tích độ đầy đủ/kinh tế chỉ đánh giá trên cohort giao dịch hoàn tất cần giá vốn. Vì các dòng thiếu hiện thuộc đơn hủy, chúng không làm thiếu Quantity của target bán hoàn tất. | Tránh điền giá vốn suy đoán và dùng sai mẫu số cho chỉ số giá vốn. |
| IQR gắn cờ **55.421** giá trị `Quantity` và **10.584** giá trị `ActualSellingPrice`. | Dùng IQR để phát hiện ngoại lệ, không tự động xóa hoặc winsorize. | Trên từng cột số của bảng, gắn cờ giá trị ngoài `[Q1 − 1,5×IQR, Q3 + 1,5×IQR]`; đây là ngưỡng toàn cột, không phải ngưỡng riêng cho từng SKU. Các dòng được lưu để rà soát theo giao dịch/SKU/khuyến mãi và vẫn giữ nếu hợp lệ theo quy tắc nghiệp vụ; đây là **cờ kiểm tra**, không phải số dòng đã sửa/xóa. | Đơn số lượng lớn hoặc giá khuyến mãi có thể là thật. Xóa máy móc sẽ làm thấp tổng bán và bóp méo phân phối. |
| **2.833** dòng bán đã làm sạch nằm ngoài kỳ nghiên cứu. | Tách phạm vi phân tích khỏi dữ liệu đã làm sạch. | Panel dùng các tuần thứ Hai từ **03/07/2023 đến 22/12/2025**. Dòng ngoài kỳ vẫn nằm trong dữ liệu sạch để truy vết/đối soát, nhưng không tham gia panel và đánh giá trong kỳ. | Giữ một cửa sổ nhất quán giữa SKU và mô hình mà không mất bằng chứng nguồn ngoài cửa sổ. |
| **23 SKU** có giao dịch ngoài ngày `ActiveFrom`/`ActiveTo` ghi ở cấp sản phẩm. | Kiểm tra vòng đời và gắn cờ xung đột, không tự loại giao dịch. | So ngày bán với ngày sản phẩm; giữ dòng giao dịch hợp lệ nhưng đặt cờ để rà soát. Ngày ở `Products` là metadata cấp sản phẩm, chưa chắc mô tả đúng ngày hoạt động của từng SKU. | Không dùng ngày cấp sản phẩm làm bằng chứng đủ mạnh để xóa một giao dịch ở cấp SKU. |
| **48.943 SKU–tuần** không có giao dịch nhưng chưa chứng minh được là tuần bán 0. | Giữ nhãn chưa biết thay vì điền 0. | Tạo đủ lịch SKU × tuần; tuần có bán nhận tổng Quantity, tuần vắng bán chỉ thành 0 khi hoạt động SKU, độ phủ log và quyền duyệt zero đều được xác nhận. Snapshot hiện tại có **0 verified zero**; 48.943 tuần còn lại giữ `NULL`/`unverified_no_sale`. | Phân biệt “không quan sát thấy giao dịch” với “đã xác nhận không bán”; tránh dạy mô hình nhãn 0 sai. |
| Dự báo tuần tương lai cần tránh rò rỉ dữ liệu. | Chia theo thời gian và chỉ tạo đặc trưng từ quá khứ. | Train 91 tuần, Validation 19 tuần, Test 20 tuần; tất cả SKU dùng chung mốc. `lag`/rolling dịch ít nhất một tuần. Khi tuning, phép biến đổi có học tham số fit trên Train; sau khi khóa lựa chọn, model serving hiện refit trên Train+Validation, không dùng Test (xem lưu ý ở mục chia tập). | Mô phỏng dự báo tương lai và không để tuần mục tiêu hoặc Test ảnh hưởng việc chọn mô hình. |

## Làm giàu dữ liệu: clustering và phát hiện ngoại lai

Lý do cần khám phá thêm: 902 SKU không có cùng mức bán và độ biến động lịch sử; panel còn 48.943 tuần chưa xác minh nên không thể dùng chúng như các nhãn 0 để tự chia nhóm “bán”/“không bán”. Clustering và IsolationForest được dùng để tìm cấu trúc và tuần có lịch sử khác thường **mà không cần nhãn phân khúc do người gán**. Tuy vậy, trong triển khai, hai thuật toán được fit trên các dòng Train đủ điều kiện có lịch sử quan sát; target tuần hiện tại không nằm trong đầu vào. `WeeklyQuantity` chỉ được dùng để tạo các nhóm volume Train làm proxy khi báo cáo purity/entropy/ARI; nó không phải input để KMeans/IsolationForest tạo cụm/cờ, và proxy này không phải nhãn chuyên gia.

| Phương pháp | Cách áp dụng | Phát hiện/kết quả | Cách diễn giải |
|---|---|---|---|
| Đặc trưng lịch sử hỗ trợ enrichment | Tạo `mean_8`, `std_8`, `mean_13`, `known_13`, `trend_4`, `zero_fraction_8` từ các tuần trước; dùng `shift(1)` để không nhìn vào tuần mục tiêu. Median imputer và `StandardScaler` được fit trên Train, rồi đóng băng khi biến đổi Validation/Test. | Tạo mô tả mức bán gần đây, độ biến động, lượng lịch sử đã biết, xu hướng và tỷ lệ tuần 0 đã biết cho mỗi SKU–tuần. | Đây là đầu vào cho clustering/outlier, không phải nhãn mới. Vì hiện chưa có verified zero, `zero_fraction_8` gần như không giúp nhận diện nhu cầu gián đoạn thật; không được diễn giải các tuần `NULL` thành 0. |
| **Clustering – MiniBatchKMeans** | Fit trên các đặc trưng lịch sử đã impute/scale; thử `K=2,3,4,5`, chọn theo Silhouette trên mẫu tối đa 2.000 dòng Train. Kết quả được biến thành các cột one-hot `cluster_0`, `cluster_1`, … | Chọn **K=2**, Silhouette **0,425804**. Profile Train cho thấy hai nhóm khác rõ về mức lịch sử: `mean_8` trung bình khoảng **18,80** ở cụm 0 và **5,82** ở cụm 1; `std_8` khoảng **5,04** và **2,12**. | Dữ liệu có nhóm lịch sử mức bán cao hơn/biến động hơn và nhóm thấp hơn/ít biến động hơn. Cụm chỉ là nhóm thống kê, chưa phải phân khúc nghiệp vụ hoặc nhãn đúng/sai được chuyên gia xác nhận. |
| **Outlier detection – IsolationForest** | Fit 100 cây trên cùng vector lịch sử của Train, với `contamination=0,03`; xuất `anomaly_score` liên tục và `outlier_flag` nhị phân cho các dòng đủ điều kiện. | Báo cáo có **1.769 SKU–tuần** được gắn cờ: 1.354 Train, 185 Validation, 230 Test. | Đây là các lịch sử hiếm/khác phần còn lại để ưu tiên kiểm tra, **không đồng nghĩa lỗi dữ liệu**. Cờ được giữ làm đặc trưng/chẩn đoán; không tự động xóa các đỉnh bán hợp lệ. Chưa có reviewer xác nhận 1.769 trường hợp là lỗi hay bất thường nghiệp vụ. |

### Phân biệt IQR với IsolationForest

IQR trong bảng tiền xử lý phát hiện giá trị lạ **trên từng cột giao dịch** như `Quantity` hoặc `ActualSellingPrice`; IsolationForest tìm tổ hợp lịch sử bất thường **ở grain SKU–tuần** trên nhiều đặc trưng cùng lúc. Cả hai hiện là cơ chế gắn cờ để rà soát, không phải quy tắc tự động sửa/xóa. Nếu bỏ một điểm chỉ vì nó vượt ngưỡng, đơn mua lớn hoặc đỉnh bán hợp lệ có thể bị xóa nhầm.

### Tác động lên mô hình và giới hạn kết luận

Trong benchmark lịch sử cùng cohort 10.662 SKU–tuần Test, bộ ENRICHED tổng thể (thêm thống kê lịch sử, cluster và anomaly features) giảm MAE so với RAW: RF **3,036430 → 2,824308**, HGB **2,962441 → 2,764490**, TabM **3,049470 → 2,840926**; MA4 không đổi. Đây là tác động của **cả bộ enrichment**, không thể quy toàn bộ phần cải thiện cho clustering hoặc IsolationForest riêng lẻ.

Thử nghiệm reclustering riêng trên HGB cho MAE **2,485912** so với **2,483699** của HGB_RECOVERED; chênh lệch **+0,002212**, khoảng tin cậy 95% **[−0,002476; 0,006718]** cắt qua 0. Vì vậy chưa có bằng chứng clustering riêng làm dự báo tốt hơn. Hai phương pháp vẫn đáp ứng mục tiêu khám phá mẫu không nhãn và hỗ trợ rà soát/giám sát; chúng không chứng minh độ đúng của ground truth và không tự giải quyết 48.943 tuần chưa xác minh. Các kết quả Test là hồi cứu, không phải đánh giá trên kỳ tương lai chưa từng xem.

**Phạm vi đồ án cơ bản:** phần khớp trực tiếp yêu cầu của cô là clustering, IsolationForest và giải thích profile/cờ ngoại lai. Pipeline đầy đủ còn có enrichment danh mục, peer, tồn kho và phục hồi lịch sử; đó là phần mở rộng, không nên nhầm với kết quả riêng của hai thuật toán không giám sát.

## Ground truth: dữ liệu ban đầu có nhãn chưa?

Dữ liệu nguồn **chưa có sẵn nhãn dự báo ở cấp SKU–tuần**. Trong `SalesOrderLines` đã có `Quantity` cho từng dòng giao dịch, còn `SalesOrders` cung cấp ngày và trạng thái đơn. Nhóm dùng các trường này để **tạo nhãn** `WeeklyQuantity`; đây là suy ra có quy tắc từ giao dịch, không phải nhãn do người gán thủ công.

Định nghĩa mục tiêu:

```text
WeeklyQuantity(SKU_ID, WeekStart)
  = tổng Quantity của các dòng thuộc đơn hoàn tất
    trong tuần thứ Hai đến Chủ nhật của SKU đó
```

`CustomerReturns` không bị trừ khỏi nhãn này; vì vậy mục tiêu là gross sales, không phải doanh số thuần hoặc nhu cầu không bị giới hạn bởi tồn kho.

| Trạng thái nhãn | Cách tạo/diễn giải | Dùng để huấn luyện và chấm? |
|---|---|---|
| `observed_positive` | Có giao dịch hoàn tất hợp lệ; nhãn là tổng `Quantity` dương theo SKU–tuần. | Có. |
| `verified_zero` | Không có giao dịch, **đồng thời** có bằng chứng SKU được kinh doanh trong tuần, log tuần đầy đủ và zero được duyệt. | Có, nếu đủ bằng chứng. Snapshot hiện tại có **0** nhãn loại này. |
| `unverified_no_sale` | Không thấy giao dịch nhưng chưa chứng minh được SKU hoạt động và log đầy đủ. `WeeklyQuantity` để `NULL`, không tự điền 0. | Không dùng làm target để fit/chấm; vẫn giữ tuần trên lịch để lag phản ánh khoảng trống. |

Pipeline dựng lịch SKU–tuần, tổng hợp giao dịch sạch rồi đối soát lại số dòng và tổng lượng bán với nguồn sạch. Kết quả hiện tại là **117.260 SKU–tuần** (902 SKU × 130 tuần): **68.317 nhãn dương**, **48.943 nhãn chưa xác minh**, **0 verified zero**. Do đó ground truth hiện là provisional: nhãn bán quan sát được có thể dùng để đánh giá, nhưng chưa thể kết luận các tuần không có giao dịch là tuần bán bằng 0.

### Độ đồng thuận Cohen’s κ

Không thể tính Cohen’s κ từ `Quantity` số học được cộng tự động; κ đo độ đồng thuận của **hai người đánh giá độc lập trên cùng các nhãn phân loại**, không đo độ đúng của tổng lượng bán. Dự án có schema để hai reviewer phân loại một mẫu SKU–tuần là `ELIGIBLE_ZERO`, `UNKNOWN` hoặc `OUT_OF_SCOPE`, rồi tính κ và phần trăm đồng thuận. Tuy nhiên, hiện chưa có hai bộ đánh giá độc lập được cung cấp nên **κ giữa người đánh giá đang UNAVAILABLE**, không được tự tạo hoặc báo bằng 0.

Nếu cần hoàn thành phép đo này, lấy một mẫu các tuần không có giao dịch; cung cấp cho hai reviewer độc lập cùng bằng chứng về hoạt động SKU và độ phủ log; lưu quyết định, mã reviewer và ngày đánh giá; sau đó tính κ trên các cặp quyết định. κ cao chỉ cho biết hai reviewer nhất quán, không tự chứng minh một zero là đúng. Báo cáo source audit hiện ghi **κ = 1,000000 giữa hai kênh dữ liệu vận hành theo tier**; con số này không phải κ giữa hai người đánh giá.

## Chia Train / Validation / Test và chống leakage

Dữ liệu có trục thời gian theo tuần nên chia theo **tuần mục tiêu**, không xáo trộn ngẫu nhiên các dòng. Cả 902 SKU dùng cùng một lịch và cùng ranh giới:

| Tập | Tuần mục tiêu | Số tuần | Vai trò |
|---|---|---:|---|
| **Train** | 03/07/2023–24/03/2025 | 91 | Fit mô hình ứng viên và các phép biến đổi có học tham số. |
| **Validation** | 31/03/2025–04/08/2025 | 19 | So sánh candidate, chọn siêu tham số/champion và chọn epoch; không dùng Test để ra quyết định. |
| **Test** | 11/08/2025–22/12/2025 | 20 | Đánh giá sau khi đã khóa lựa chọn; không dùng để fit hoặc chọn mô hình. Đây là test lịch sử đã từng được xem trong quá trình phát triển, không phải blind prospective holdout. |

Các biện pháp chống leakage:

1. `lag_1` và các rolling feature được dịch ít nhất một tuần (`shift(1)`); đặc trưng của tuần `t` chỉ dùng lịch sử trước `t`. Tuần không có nhãn vẫn nằm trên lịch và giữ thiếu, không bị xóa để nối các tuần không liền nhau.
2. Khi tuning, chỉ các dòng Train có nhãn đã biết và đủ điều kiện lịch sử được đưa vào `fit`. Imputer của RF/HGB/TabM và các phép học của enrichment (imputer/scaler, clustering, IsolationForest) được fit bằng Train; Validation chỉ dùng để chọn candidate/epoch. Augmentation, nếu bật, chỉ tạo bản tổng hợp từ Train, không thay nhãn gốc và không thêm dòng Validation/Test vào fit.
3. Sau khi khóa cấu hình, artifact phục vụ suy luận được **refit trên Train+Validation**, còn phép biến đổi enrichment vẫn được giữ cố định từ Train. Đây là bước refit sau lựa chọn để tận dụng thêm nhãn trước Test; vì vậy, nếu yêu cầu của giảng viên được hiểu theo nghĩa đen là *mọi model fit cuối cùng cũng chỉ được dùng Train*, cần dùng artifact Train-only thay cho release refit này.
4. Các lần dự báo Test là H=1 cuốn chiếu: nhãn của tuần trước có thể trở thành lịch sử cho dự báo tuần sau khi tuần đó đã đóng. Nguồn không lưu thời điểm nhãn thực sự được nạp/đến, nên giả định nhãn tuần trước sẵn có là hạn chế cần công bố; không dùng nhãn của chính tuần mục tiêu làm feature.

**Cách trình bày ngắn gọn:** “CSV gốc có số lượng từng dòng giao dịch nhưng chưa có nhãn SKU–tuần. Nhóm lọc đơn hoàn tất, cộng Quantity theo SKU và tuần để tạo `WeeklyQuantity`. Tuần có bán là nhãn dương; tuần không thấy bán chỉ gán 0 khi chứng minh được SKU hoạt động và log đầy đủ, nếu không giữ NULL. Sau đó nhóm chia tuần theo thứ tự thời gian: Train, Validation, Test; feature chỉ nhìn về quá khứ và các bước học tiền xử lý không được fit trên Test.”

**Mã liên quan:** [build_ground_truth.py](../src/data/build_ground_truth.py) dựng target; [sku_lifecycle.py](../src/data/sku_lifecycle.py) tạo lịch SKU–tuần và điều kiện zero; [features.py](../src/process/features.py) chia tuần và tạo feature quá khứ; [modeling.py](../src/modeling/modeling.py) tuning/refit; [enrichment.py](../src/enrich/enrichment.py) fit enrichment; [evidence.py](../src/serving/evidence.py) xử lý κ giữa reviewer; các mốc thời gian nằm trong [end_to_end.json](../configs/end_to_end.json).

## Quy tắc đo 6 khía cạnh chất lượng dữ liệu

Bộ đo chạy ở hai grain: **mỗi dòng theo khóa chính của 27 bảng nguồn**, và **mỗi cặp `(SKU_ID, WeekStart)`** trong panel bán hàng. Ở panel, cùng một quy tắc, cohort, mẫu số và nguồn đối chiếu được áp dụng cho Bronze, Silver, Gold. Score là `số đạt / mẫu số`; `NOT_APPLICABLE` hoặc `UNAVAILABLE` không được tính thành 100%.

| Khía cạnh | Quy tắc ở grain SKU–tuần: đo gì? | Kết quả gần nhất |
|---|---|---|
| **Completeness – đầy đủ** | Đếm ô có giá trị trong ba trường bắt buộc `SKU_ID`, `WeekStart`, `WeeklyQuantity` trên toàn bộ panel. | **302.837/351.780 ô = 86,087%** ở cả ba layer. Đây là tỷ lệ ô đầy đủ, **không phải tỷ lệ nhãn có thể dùng**. Nhãn đã biết là **68.317/117.260 SKU–tuần = 58,261%**; 48.943 target vẫn `NULL`. |
| **Uniqueness – duy nhất** | Kiểm tra khóa ghép `(SKU_ID, WeekStart)` chỉ xuất hiện một lần. | **117.260/117.260 = 100%** ở Bronze, Silver, Gold; không có dòng SKU–tuần trùng khóa. |
| **Timeliness – kịp thời** | So tuần bán có nhãn mới nhất với mốc cuối kỳ yêu cầu `2025-12-22`. | Cả ba layer đạt mốc: **1/1 = 100%**, tuần mới nhất `2025-12-22`, trễ theo event time 0 ngày. Đây là **độ mới theo ngày sự kiện**, không chứng minh file được nạp đúng hạn hoặc đạt SLA ingest. |
| **Validity – hợp lệ** | Kiểm tra `WeekStart` là thứ Hai; `WeeklyQuantity` đã biết là số hữu hạn, không âm; `label_status` thuộc miền đã định nghĩa. Target `NULL` được giữ là chưa xác minh, không tự coi là số 0. | **117.260/117.260 = 100%** ở cả ba layer theo các quy tắc hợp lệ này. Điểm này không có nghĩa 100% nhãn đã biết hoặc ground truth đã được xác nhận độc lập. |
| **Consistency – nhất quán** | So target của mỗi layer với target Silver chuẩn trên cùng khóa SKU–tuần có giá trị đã biết ở cả hai phía. | Bronze: **66.892/68.317 = 97,914%**; Silver và Gold: **68.317/68.317 = 100%**. Bronze có 1.425 tuần cần truy vết khác biệt; Silver đối chiếu với chính nó nên 100% là mốc chuẩn, không phải kiểm chứng độc lập. |
| **Accuracy – chính xác** | So tổng bán tuần với `InventoryMovements` đã nối được tới giao dịch bán, chỉ trên SKU–tuần có tham chiếu so sánh được. | Bronze: **66.892/68.317 = 97,914%**; Silver và Gold: **68.317/68.317 = 100%** trên cohort có movement reference. Đây là đối soát với nguồn vận hành nội bộ, không phải kiểm toán độc lập và không chứng minh nhu cầu thực bị kiểm duyệt bởi tồn kho. |

Ở **27 bảng nguồn**, quy tắc được điều chỉnh theo grain/ý nghĩa của từng bảng: completeness đếm các trường bắt buộc có dữ liệu (không phạt NULL ở trường tùy chọn); uniqueness kiểm tra khóa chính hoặc khóa ghép; validity kiểm tra định dạng ngày, kiểu/phạm vi số và miền trạng thái khi có quy tắc đủ căn cứ; consistency kiểm tra các khóa ngoại có giá trị có nối được sang bảng cha; timeliness kiểm tra độ phủ/ngày sự kiện như proxy hoặc ghi `NOT_APPLICABLE` với bảng snapshot tĩnh; accuracy so SHA-256 file nguồn với bản Bronze để xác nhận tính toàn vẹn sao chép, **không xác nhận nội dung nguồn đúng nghiệp vụ**. Các chiều không áp dụng được phải ghi trạng thái và lý do, không tự gán điểm hoàn hảo.

**Mã và kết quả:** [measure_six_dimensions.py](../scripts/measure_six_dimensions.py) cài đặt bộ quy tắc; [báo cáo assessment](../artifacts/quality_assessment/20261217T093802684303Z/REPORT.md) trình bày tử số, mẫu số, score và giới hạn; [bảng đo SKU–tuần](../artifacts/quality_assessment/20261217T093802684303Z/reports/bronze_silver_gold_comparison.csv) và [bảng đo 27 nguồn Bronze](../artifacts/quality_assessment/20261217T093802684303Z/reports/bronze_source_tables.csv) lưu kết quả theo grain tương ứng.

**Kết quả đối soát.** Sau khi làm sạch có **556.094 dòng bán hợp lệ**, trong đó **553.261 dòng** thuộc kỳ nghiên cứu. Tổng hợp theo SKU–tuần cho ra **117.260 dòng**, gồm **68.317 nhãn dương** với tổng **618.745 sản phẩm** và **48.943 nhãn chưa xác minh**. Khi đánh giá mô hình, các tuần có nhãn `NULL` vẫn nằm trên lịch để tạo lag, nhưng không tham gia tính sai số.

**Chỉ số theo dõi cải thiện.** Đo tỷ lệ bản sao đầu đơn trước và sau xử lý. Kết quả giảm từ **845/322.577 (0,26%)** xuống **0/321.732 (0%)**. Đối với các tuần chưa xác minh, cập nhật tỷ lệ có nhãn khi thu thập được bằng chứng về vòng đời SKU và độ phủ log.

[Notebook đánh giá chất lượng](../history/legacy_data/notebooks/02_data_quality_assessment.ipynb) · [Báo cáo làm sạch giao dịch](../data/silver/legacy_lab/ground_truth_splits/audit/transaction_cleaning_report.csv) · [Báo cáo xây dựng ground truth](../data/silver/legacy_lab/ground_truth_splits/audit/ground_truth_build_report.csv) · [Hướng dẫn đánh giá mô hình](ground_truth_evaluation.md)
