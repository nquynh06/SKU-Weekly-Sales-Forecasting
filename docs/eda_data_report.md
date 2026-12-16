# Báo cáo EDA và đánh giá dữ liệu

> Báo cáo lịch sử này đánh giá notebook cũ. Workflow mới đã bổ sung EDA doanh số đúng nguồn,
> nhận định theo hình, quy tắc chất lượng và lưu trữ có phiên bản. Xem
> [kết quả hoàn thiện hiện tại](lecturer_requirements_completion.md) trước khi dùng kết luận cũ để đánh giá trạng thái đồ án.

**Phạm vi:** Electronics Sales Dataset (B-Tech Style), phục vụ đề tài dự báo sản lượng bán theo SKU-tuần.  
**Mục đích:** Tổng hợp kết quả EDA hiện có, đối chiếu yêu cầu đồ án DS317 và chỉ ra các điểm cần xác minh trước khi dùng số liệu trong báo cáo cuối.

> **Cách đọc số liệu:** Báo cáo này tổng hợp từ notebook và các file kết quả đang có trong repository; không chạy lại toàn bộ notebook trên dữ liệu raw. Vì vậy, các con số dưới đây là số được ghi trong artifacts hiện có, không phải kết quả kiểm toán mới. Riêng đánh giá Timeliness cần chạy lại với mốc chốt dữ liệu nhất quán.

> **Phạm vi phiên bản:** Các nhận xét về biểu đồ “weekly sales” và phần EDA chưa hoàn tất bên dưới nói về notebook/artifact EDA cũ. Workflow hiện hành tạo EDA mới từ panel SKU-tuần và giao dịch bán đã làm sạch, gồm 7 hình cùng nhận định trong `figures/interpretations.csv`. Dùng [tài liệu workflow và run hiện hành](end_to_end.md) làm bằng chứng mới; không coi kết luận notebook cũ là trạng thái mới nhất.

## 1. Tóm tắt điều hành

- Dữ liệu gồm **27 bảng CSV có cấu trúc**, thuộc các nhóm bán hàng, sản phẩm, tồn kho, thanh toán, khách hàng, vận chuyển và mua hàng. Cả 27 bảng được notebook thu thập đọc thành công.
- Hai bảng cốt lõi cho nhãn dự báo là `SalesOrders` (ngày, trạng thái đơn) và `SalesOrderLines` (SKU, số lượng). Cần nối chúng theo `SalesOrderID`, sau đó nối `ProductVariants` để kiểm tra SKU và thuộc tính sản phẩm.
- Sau chuẩn hóa trạng thái và loại đơn hủy, báo cáo làm sạch ghi nhận **556.094 dòng bán hợp lệ**; ba bước JOIN liên tiếp giữ nguyên số dòng. Trong phạm vi nghiên cứu, có **553.261 dòng bán** và **618.745 đơn vị bán gộp**.
- Ground truth hiện có **117.260 SKU-tuần** (902 SKU × 130 tuần): 68.317 tuần có bán quan sát được, 48.943 tuần chưa xác minh và **0 tuần được xác minh là bán bằng 0**. Ground truth vẫn ở trạng thái provisional.
- Notebook có tạo nhiều hơn 5 hình, nhưng các biểu đồ mang tên “weekly sales” hiện được tạo từ `CustomerReturns`, `InventoryMovements` và `PurchaseReturns`; chưa có biểu đồ chuỗi thời gian doanh số thực sự từ `SalesOrderLines` nối với ngày/trạng thái của `SalesOrders`. Do đó, tiêu chí “EDA ≥ 5 biểu đồ, mỗi biểu đồ có nhận định nghiệp vụ” **chưa thể xem là hoàn tất** chỉ dựa vào số lượng hình.
- Báo cáo CLDL đã có bảng điểm theo bảng dữ liệu, nhưng một số định nghĩa cần chỉnh: uniqueness đang dựa trên dòng trùng hoàn toàn, accuracy chưa có đối chiếu tham chiếu, timeliness phụ thuộc ngày chạy, và một phép dò cột trạng thái đã nhận nhầm cột ngày.

**Kết luận theo artifacts notebook được rà soát:** Dữ liệu đủ để tiếp tục thực nghiệm dự báo trên **nhãn bán quan sát được**, nhưng chưa đủ bằng chứng để diễn giải các tuần không có giao dịch là tuần bán 0. Các đề xuất sửa EDA doanh số/nhận định ở các mục dưới đây áp dụng cho notebook cũ; workflow mới đã có EDA theo giao dịch bán đúng nguồn. Giới hạn về nhãn zero, độ chính xác độc lập và timeliness vẫn còn áp dụng.

## 2. Nguồn, cấu trúc và phạm vi dữ liệu

| Tiêu chí | Kết quả hiện có | Điểm cần lưu ý |
|---|---|---|
| Nguồn | Electronics Sales Dataset (B-Tech Style), Kaggle; thông tin nguồn ghi ngày truy cập 30/11/2026 | Báo cáo nguồn ghi giấy phép chưa xác minh. Cần xác nhận điều khoản sử dụng trước khi nộp/chia sẻ dữ liệu. |
| Loại dữ liệu | 27 file CSV dạng bảng, tức dữ liệu có cấu trúc | Có thông tin khách hàng trong một số bảng. Chỉ giữ trường cần thiết, hạn chế đưa dữ liệu định danh vào demo hoặc tài liệu công khai. |
| Quy mô chính | `SalesOrderLines`: 579.572 dòng; `SalesOrders`: 322.577 dòng; `InventoryMovements`: 961.048 dòng; `ProductVariants`: 902 SKU; `Products`: 576 dòng | Các bảng có grain khác nhau. Không cộng hay JOIN chỉ dựa trên tên cột giống nhau; cần xác nhận ý nghĩa và khóa nghiệp vụ. |
| Phạm vi dự báo | 03/07/2023–22/12/2025, 130 tuần bắt đầu vào thứ Hai | Dữ liệu nguồn có một số ngày vượt ngoài kỳ nghiên cứu; phải lọc theo cùng quy tắc tuần cho mọi mô hình. |
| Ngày trong dữ liệu | Workbook EDA ghi `SalesOrders` có ngày lớn nhất 03/12/2026; `CustomerReturns` 20/12/2026; `Payments` 15/12/2026 | Nguồn ghi ngày truy cập 30/11/2026, nên các bản ghi sau ngày đó cần xác minh. Tại ngày tổng hợp 09/12/2026, ngày 15/12 và 20/12 vẫn nằm trong tương lai. Không kết luận chúng sai trước khi kiểm tra bản chất dataset, nhưng không nên dùng mốc “ngày hiện tại” thay cho mốc snapshot có phiên bản. |
| Từ điển dữ liệu | Đã xuất trong workbook Data Understanding | Nên bổ sung/kiểm tra mô tả nghiệp vụ, đơn vị đo, khóa, khả năng thiếu có chủ đích và vai trò của từng trường đối với target. |

Nguồn tham chiếu nội bộ: [báo cáo nguồn](../reports/data_sources.md), [Data Understanding notebook](../history/legacy_data/notebooks/01_data_understanding.ipynb), [workbook Data Understanding](../reports/data_understanding_report.xlsx).

## 3. Grain, khóa và quan hệ dùng cho bài toán

Đối với dự báo, grain đích là **một dòng cho một `SKU_ID` trong một tuần**. Target là tổng `Quantity` của các dòng đơn hoàn tất trong tuần đó; doanh số đang được định nghĩa là **gross sales**, chưa trừ hàng trả.

Luồng nối dữ liệu chính:

```text
SalesOrderLines
  -- SalesOrderID --> SalesOrders (lấy OrderDate, OrderStatus)
  -- SKU_ID -------> ProductVariants (xác nhận SKU)
  -- ProductID ----> Products (thuộc tính và ngày vòng đời tham khảo)
```

Sau làm sạch, log ghi nhận ba bước JOIN đều giữ nguyên **556.094 dòng**. Audit vòng đời SKU ghi nhận 0 xung đột khóa sản phẩm, 0 xung đột khóa SKU và không có SKU thiếu ánh xạ sản phẩm trong lần chạy đó.

**Điểm cần chú ý:**

- `SalesOrderLines` không có ngày đơn cần cho phân tích chuỗi thời gian; phải JOIN `SalesOrders` để lấy ngày. EDA không nên tự nhận diện “bảng bán hàng theo thời gian” chỉ vì bảng nào có cột ngày và số lượng.
- `InventoryBalances` là snapshot tồn kho; `InventoryMovements` là sự kiện nhập/xuất/điều chỉnh. Chúng không thay thế `SalesOrderLines` làm nguồn duy nhất để tính số lượng bán.
- Báo cáo quan hệ ứng viên có phép so sánh tập SKU giữa các bảng. Giá trị không khớp có thể do phạm vi kinh doanh hoặc thời gian khác nhau, không tự động đồng nghĩa khóa ngoại sai.

Tham chiếu: [join log](../reports/tables/join_log.csv), [audit vòng đời SKU](../data/silver/legacy_lab/ground_truth_splits/audit/sku_lifecycle_summary.csv).

## 4. Kết quả profiling và chất lượng dữ liệu

### 4.1 Đầy đủ (Completeness)

Workbook CLDL tính tỷ lệ đầy đủ chung theo **tổng số ô không thiếu / tổng số ô của bảng**. Một số kết quả được lưu:

| Bảng | Completeness trong workbook | Diễn giải |
|---|---:|---|
| `CustomerReturns` | 87,76% | Thiếu tập trung ở các trường như RefundAmount/RefundDate và thông tin trả hàng; cần xét theo mục đích sử dụng. |
| `Customers` | 99,84% | `CustomerName` thiếu 0,79%; trường này không cần cho target dự báo. |
| `InventoryBalances` | 99,62% | `WeightedAvgUnitCost` thiếu 3,46%. |
| `InventoryMovements` | 62,03% | Nhiều trường nguồn/đích, đơn bán, đơn nhập, trả hàng chỉ áp dụng cho một số loại movement; không nên hiểu toàn bộ ô trống là lỗi. |
| `SalesOrders` | 92.544 `CustomerID` thiếu (28,69%) và 123.376 `SalesLocationID` thiếu (38,25%) theo báo cáo missing | Hai trường này không trực tiếp cần để cộng target bán theo SKU-tuần, nhưng hạn chế phân tích khách hàng/địa điểm. |
| `SalesOrderLines` | `PromotionID` thiếu 524.977/579.572 (90,58%); `UnitCostAtSale` thiếu 23.478/579.572 (4,05%) | Báo cáo tiền xử lý ghi 23.478 dòng thiếu giá vốn đều thuộc đơn hủy. Cần xác minh ô `PromotionID` trống nghĩa là không có khuyến mãi hay là thiếu dữ liệu trước khi dùng làm feature. |
| `Products` | `ProductLine`, `ModelCode`, `SpecificationSummary` thiếu toàn bộ; `ActiveTo` thiếu 72,22% | Các thuộc tính này không nên được dùng như thông tin đầy đủ. Thiếu `ActiveTo` không chứng minh SKU ngừng hoặc còn hoạt động. |
| `ProductVariants` | Nhiều thông số kỹ thuật thiếu 71–87% | Có thể là thuộc tính tùy loại sản phẩm; đánh giá theo nhóm sản phẩm thay vì điền đồng loạt. |

Tỷ lệ toàn bảng hữu ích để sàng lọc, nhưng có thể gây hiểu nhầm khi một cột chỉ áp dụng cho một loại sự kiện. Nên bổ sung tỷ lệ thiếu **theo trường trọng yếu và theo điều kiện nghiệp vụ**. Ví dụ, độ đầy đủ của `UnitCostAtSale` nên tính trên dòng bán hoàn tất, không tính cả đơn hủy.

### 4.2 Duy nhất (Uniqueness)

Profiling dữ liệu gốc ghi nhận các dòng trùng hoàn toàn:

| Bảng | Dòng trùng hoàn toàn | Tỷ lệ ghi trong profile |
|---|---:|---:|
| `SalesOrders` | 845 | 0,26% |
| `Customers` | 368 | 0,26% |
| `Shipments` | 371 | 0,26% |
| `CustomerReturns` | 25 | 0,11% |
| `Products` | 1 | 0,17% |

Tiền xử lý đã loại các bản sao hoàn toàn trên những bảng có ghi nhận; sau làm sạch, `SalesOrders` còn 321.732 đơn. Báo cáo transaction cleaning không ghi nhận dòng khóa trùng mâu thuẫn ở `SalesOrders` và `SalesOrderLines` sau audit.

**Lưu ý phương pháp:** điểm uniqueness trong notebook CLDL được tính từ **dòng trùng toàn bộ**, không phải tính duy nhất của khóa nghiệp vụ. Trước khi kết luận một bảng “duy nhất”, cần kiểm tra khóa đúng theo bảng, ví dụ `SalesOrderID`, `SalesOrderLineID`, `SKU_ID`, hoặc khóa ghép phù hợp.

### 4.3 Hợp lệ (Validity)

Các quy tắc hiện có đã chuẩn hóa trạng thái đơn (`Complete`/`Completed`, `Canceled`/`Cancelled`) và kiểm tra một số giá trị số. Báo cáo tiền xử lý ghi không có `Quantity` âm trong `SalesOrderLines` và `InventoryMovements` ở lần chạy đó.

IQR đã gắn cờ **55.421 giá trị Quantity** và **10.584 giá trị ActualSellingPrice**. Đây là cờ rà soát thống kê, **không chứng minh các giá trị đó sai**: đơn mua số lượng lớn hoặc mức giá khuyến mãi có thể hợp lệ.

**Lưu ý phương pháp:** công thức Validity trong notebook hiện kiểm tra tính số và hữu hạn cho Quantity; phép kiểm tra này không đồng nghĩa đã kiểm tra mọi quy tắc miền nghiệp vụ. Giá trị thiếu bị loại khỏi mẫu số; Quantity âm được ghi chú để điều tra nhưng không được tính là invalid bởi điều kiện tính điểm hiện tại. Cần trình bày rõ rule, mẫu số và số bị vi phạm cho từng trường trọng yếu.

### 4.4 Chính xác (Accuracy)

Trong workbook, Accuracy để **N/A** vì chưa có nguồn tham chiếu độc lập để so sánh. Đây là cách báo cáo thận trọng; không nên đổi thành 100% hoặc suy ra “chính xác” chỉ từ việc dữ liệu đọc được.

Có thể cải thiện bằng cách đối soát các con số tổng hợp độc lập (ví dụ tổng số lượng đơn hoàn tất với báo cáo nguồn), lấy mẫu dòng để kiểm chứng với nguồn, và lưu số mẫu, quy tắc đối chiếu, kết quả sai lệch. Với ground truth, kiểm tra tổng lượng trong bảng tuần khớp với tổng lượng giao dịch cùng kỳ.

### 4.5 Nhất quán (Consistency)

Các bước JOIN chính bảo toàn 556.094 dòng sau mỗi bước. Trạng thái đơn có các cách viết khác nhau nhưng đã được chuẩn hóa trước khi lọc.

Workbook consistency còn có hai giới hạn quan trọng:

1. Hàm dò cột dùng khớp chuỗi con. Với bảng `Shipments`, từ khóa `Status` đã khớp nhầm `FinalStatusDate`, nên hàng “Status values” của bảng này thực chất hiển thị ngày. Cần sửa dò cột bằng alias chính xác/ưu tiên cột trạng thái thật rồi chạy lại.
2. Phép so khớp khóa hiện so sánh tập giá trị cùng tên giữa nhiều cặp bảng. Đây là kiểm tra sàng lọc, chưa phải kiểm tra foreign key có xác nhận quan hệ và chiều tham chiếu. Không nên gọi mọi giá trị không khớp là lỗi trước khi kiểm tra grain, cohort và quan hệ nghiệp vụ.

### 4.6 Kịp thời (Timeliness)

Notebook CLDL hiện tính tỷ lệ ngày không vượt `REFERENCE_DATE`, và `REFERENCE_DATE` mặc định lấy ngày chạy notebook. Workbook đang lưu được tạo với mốc tham chiếu 25/11/2026; báo cáo nguồn lại ghi truy cập ngày 30/11/2026. Đây là hai mốc khác nhau, làm cho điểm timeliness khó tái lập và không phản ánh rõ độ trễ cập nhật nguồn.

Nên xác định một `snapshot_as_of`/ngày chốt dữ liệu cố định trong cấu hình, sau đó đo:

- Số bản ghi có ngày sau ngày chốt.
- Độ trễ từ thời điểm sự kiện đến thời điểm dữ liệu được nhận (nếu có timestamp ingest).
- Phạm vi ngày được kỳ vọng so với thực tế.

Không có timestamp ingest thì chỉ có thể báo cáo phạm vi/ngày tương lai, không kết luận được feed cập nhật nhanh hay chậm.

### 4.7 Khoảng trống SKU-tuần và nhãn

Audit ground truth ghi:

| Chỉ số | Giá trị |
|---|---:|
| SKU trong panel | 902 |
| Tuần trong kỳ | 130 |
| Tổng dòng SKU-tuần | 117.260 |
| SKU có ít nhất một dòng bán quan sát được | 871 |
| SKU-tuần có Quantity dương quan sát được | 68.317 |
| SKU-tuần không có dòng bán quan sát được | 48.943 |
| Nhãn zero đã xác minh | 0 |

Không có giao dịch quan sát được không đồng nghĩa với bán bằng 0: có thể SKU chưa được kinh doanh hoặc log tuần chưa đầy đủ. Vì vậy các tuần đó đang để NA. Cần tiếp tục thu thập bằng chứng vòng đời SKU và độ phủ nguồn trước khi đổi nhãn.

Ground truth hiện ghi nhận **23 SKU có dòng bán mâu thuẫn với ngày hoạt động cấp sản phẩm**. Đây là nhóm cần rà soát, không nên tự động loại các giao dịch hợp lệ hoặc tự động gán zero.

Tham chiếu: [kế hoạch tiền xử lý](preprocessing_plan.md), [tóm tắt vòng đời SKU](../data/silver/legacy_lab/ground_truth_splits/audit/sku_lifecycle_summary.csv), [báo cáo dựng ground truth](../data/silver/legacy_lab/ground_truth_splits/audit/ground_truth_build_report.csv), [hướng dẫn đánh giá ground truth](ground_truth_evaluation.md).

## 5. Đánh giá biểu đồ EDA

Notebook đã lưu khoảng 20 hình trong thư mục [plots/](../history/legacy_plots/) và workbook Data Understanding có thống kê mô tả, data dictionary, profile bảng/cột. Như vậy có đủ số lượng hình để bắt đầu đáp ứng ngưỡng tối thiểu 5 hình, nhưng cần sửa nội dung và bổ sung nhận định nghiệp vụ:

| Hạng mục | Hiện trạng | Cần làm |
|---|---|---|
| Tỷ lệ thiếu | Có `01_missing_rate.png` | Thêm nhận định trường nào quan trọng cho dự báo; phân biệt thiếu có chủ đích và thiếu bất thường. |
| Phân phối Quantity | Có histogram và boxplot cho nhiều bảng | Với SalesOrderLines, lọc trạng thái hoàn tất và mô tả lệch/phân vị; không gộp các bảng nhập kho, trả hàng thành doanh số. |
| Top SKU | Hình hiện tại là Top SKU từ `InventoryMovements` | Nếu mục tiêu là bán hàng, dùng `SalesOrderLines` sau khi JOIN và lọc đơn hoàn tất; nếu giữ movement thì đổi tên và lọc `MovementType` rõ ràng. |
| Chuỗi thời gian | Các file “weekly sales” hiện có được tạo từ `CustomerReturns`, `InventoryMovements`, `PurchaseReturns` | Tạo lại chuỗi doanh số theo tuần từ `SalesOrderLines` JOIN `SalesOrders`, lọc Completed, thống nhất timezone và tuần thứ Hai–Chủ nhật. |
| Giá/khuyến mãi/tồn kho | Có một số phân phối và biểu đồ liên quan | Chỉ phân tích quan hệ khi hai biến có cùng grain và join đúng; ghi rõ trường thiếu và mẫu số. |
| Nhận định nghiệp vụ | Notebook có tiêu đề phân tích và code sinh hình; chưa thấy phần giải thích nghiệp vụ dưới từng hình | Với mỗi hình, ghi 1–3 câu: quan sát, ý nghĩa nghiệp vụ, giới hạn dữ liệu và quyết định tiếp theo. |

Nguyên nhân lỗi chính là EDA dò cột ngày/số lượng theo tên gợi ý trên từng bảng độc lập. `SalesOrderLines` không có ngày đơn cần để vẽ doanh số theo tuần; notebook không JOIN với `SalesOrders` ở bước tạo biểu đồ. Do đó các hình chuỗi thời gian đã sinh không phải chuỗi doanh số bán hàng cần cho đề tài.

## 6. Đối chiếu tiêu chí đồ án liên quan đến EDA và CLDL

| Tiêu chí theo yêu cầu DS317 | Hiện trạng trong dự án | Đánh giá và việc cần bổ sung |
|---|---|---|
| Phân loại dữ liệu, profiling và từ điển dữ liệu | 27 bảng CSV; workbook có profile cột, bảng và data dictionary | Đã có nền tảng. Bổ sung mô tả grain, PK/FK đã xác nhận, đơn vị, nguồn, vai trò trong bài toán và quyền sử dụng dữ liệu. |
| EDA ít nhất 5 biểu đồ, mỗi biểu đồ có nhận định nghiệp vụ | Có nhiều hình và workbook | Chưa hoàn tất: cần sửa các hình “weekly sales” để dùng đúng giao dịch bán và thêm nhận định bằng văn bản cho từng hình. |
| Kế hoạch tiền xử lý theo phát hiện–hành động–lý do | Có trong [preprocessing_plan.md](preprocessing_plan.md) | Đã có nội dung đáng kể; cần thống nhất số liệu với artifacts hiện hành và ghi phiên bản/ngày chạy. |
| Ground truth, định nghĩa nhãn và Cohen’s κ | Đã định nghĩa nhãn SKU-tuần; hiện còn 48.943 NA và 0 zero xác minh | Ground truth còn provisional. Cohen’s κ phù hợp nếu hai người độc lập phân loại trạng thái (ví dụ eligible-zero/unknown) trên cùng mẫu; không dùng κ để đánh giá sai số của Quantity số học. |
| Chia tập theo thời gian và chống leakage | Có train/validation/test theo tuần | Giữ cùng mốc và khóa cho mọi mô hình; chỉ dùng dữ liệu trước tuần dự báo. Xác nhận từng pipeline không tự zero-fill hoặc tự chia lại khác quy ước. |
| Đo 6 khía cạnh CLDL tại grain phù hợp | Workbook có Completeness, Uniqueness, Timeliness, Validity, Accuracy, Consistency theo bảng | Có khung đo, nhưng một số phép đo còn là proxy. Bổ sung grain/rule/mẫu số rõ ràng, kiểm tra khóa thực, mốc chốt cố định, và mô tả Accuracy N/A khi chưa có tham chiếu. |
| Tổng hợp theo bảng/phiên bản và theo thời gian | Có kết quả theo bảng | Chưa thấy tổng hợp nhất quán theo lô/thời gian và D0–D4. Cần lưu run ID, ngày chốt và phiên bản dữ liệu; vẽ xu hướng khi có nhiều lần chụp dữ liệu. |
| Cải thiện chất lượng và đo trước/sau bằng cùng bộ độ đo | Có loại trùng, chuẩn hóa và báo cáo preprocessing | Có thao tác cải thiện; cần xuất bảng trước/sau chạy cùng một bộ rule và cùng mẫu số để định lượng tác động trên 6 khía cạnh. |
| Outlier detection | IQR gắn cờ Quantity và giá | Có bước sàng lọc thống kê; cần kết hợp kiểm tra nghiệp vụ và báo cáo xử lý/giữ lại. Không được xóa tự động chỉ vì vượt IQR. |

Theo tài liệu yêu cầu, “Phân tích bộ dữ liệu” là một tiêu chí trọng số cao trong phần báo cáo. Không thể suy ra điểm cụ thể từ artifacts; bảng trên chỉ đánh giá mức độ có bằng chứng hiện tại và khoảng trống cần hoàn thiện.

## 7. Danh sách ưu tiên trước khi chốt báo cáo

1. **Sửa biểu đồ doanh số theo tuần:** JOIN `SalesOrderLines` với `SalesOrders`, chuẩn hóa status, lọc đơn hoàn tất, kiểm tra phạm vi ngày và tuần.
2. **Viết nhận định cho ít nhất 5 biểu đồ đúng mục tiêu:** câu nhận định phải gắn quan sát với quyết định nghiệp vụ, không chỉ mô tả hình.
3. **Sửa phép dò cột trong notebook CLDL:** tránh khớp chuỗi con làm `FinalStatusDate` bị hiểu là trạng thái; xác định alias cột rõ theo bảng.
4. **Cố định ngày chốt và làm mới Timeliness:** thống nhất ngày trích xuất/snapshot, kiểm tra các ngày sau snapshot và giải thích các ngày ngoài kỳ nghiên cứu.
5. **Định nghĩa lại sáu phép đo:** completeness theo trường trọng yếu/cohort; uniqueness theo khóa nghiệp vụ; validity theo miền giá trị; consistency theo quan hệ đã xác nhận; accuracy dựa tham chiếu hoặc N/A; timeliness dựa mốc snapshot và độ trễ nếu có.
6. **Giữ ground truth provisional cho đến khi có bằng chứng:** rà soát 23 SKU xung đột ngày, tìm bằng chứng activity/coverage; không chuyển NA thành 0 chỉ để tăng số nhãn.
7. **Đối soát trước/sau:** lưu bảng so sánh cùng quy tắc và mẫu số, tránh so sánh hai lần chạy có scope khác nhau.
8. **Xác minh giấy phép và dữ liệu cá nhân:** ghi điều khoản nguồn; hạn chế trường định danh khi xuất mẫu, app và báo cáo.

## 8. Kết luận

Dữ liệu có cấu trúc phù hợp để xây dựng bài toán dự báo **gross quantity theo SKU-tuần**, và quy trình làm sạch/join/ground truth đã có nền tảng cùng số liệu đối soát cụ thể. Điểm rủi ro lớn nhất của phần EDA hiện tại không phải thiếu số lượng biểu đồ, mà là **một số biểu đồ không đo đúng doanh số bán hàng**, cùng với các phép đo CLDL chưa phản ánh đầy đủ quy tắc nghiệp vụ. Hoàn thành các mục ưu tiên ở trên sẽ làm cho kết luận EDA đáng tin cậy, có thể bảo vệ được khi trình bày và nhất quán với ground truth dùng trong thực nghiệm.

## 9. Tệp bằng chứng đã đối chiếu

- [Notebook thu thập dữ liệu](../history/legacy_data/notebooks/00_data_collection.ipynb)
- [Notebook Data Understanding/EDA](../history/legacy_data/notebooks/01_data_understanding.ipynb)
- [Notebook đánh giá CLDL](../history/legacy_data/notebooks/02_data_quality_assessment.ipynb)
- [Notebook tiền xử lý](../history/legacy_data/notebooks/03_data_preprocessing.ipynb)
- [Workbook Data Understanding](../reports/data_understanding_report.xlsx)
- [Workbook Data Quality](../reports/data_quality_report.xlsx)
- [Workbook tiền xử lý](../reports/preprocessing_report.xlsx)
- [Báo cáo transaction cleaning](../reports/tables/transaction_cleaning_report.csv)
- [Báo cáo thiếu dữ liệu](../reports/tables/missing_values_report.csv)
- [Log JOIN](../reports/tables/join_log.csv)
- [Tổng hợp ground truth](../data/silver/legacy_lab/ground_truth_splits/audit/ground_truth_build_report.csv)
