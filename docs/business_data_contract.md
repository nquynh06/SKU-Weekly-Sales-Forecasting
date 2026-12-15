# Hợp đồng dữ liệu và bằng chứng nghiệp vụ

Các quy ước dưới đây được áp dụng cho đồ án theo [nguồn nghiên cứu](business_standards_sources.md), không tuyên bố là định nghĩa do chủ nguồn xác nhận.

| Bảng | Grain / khóa được kiểm tra | Vai trò và quy tắc |
|---|---|---|
| SalesOrders | Một đầu đơn / SalesOrderID | OrderDate là ngày sự kiện theo lịch nguồn; chỉ Complete/Completed tạo target. Snapshot OrderStatus chưa chứng minh trạng thái đã biết ở thời điểm quá khứ. |
| SalesOrderLines | Một dòng bán / SalesOrderLineID | Nối nhiều-một với SalesOrders và SKU; Quantity dương, finite, đơn vị sản phẩm theo nguồn. Target gross units, không tự trừ bảng trả hàng. |
| ProductVariants | Một SKU / SKU_ID | Nối nhiều-một với Products; mã nội bộ, không tự gọi là GS1 GTIN; giữ ID dạng string. |
| Products / Subcategories / Brands / Categories | Một thành viên danh mục / ID tương ứng | Danh mục để join và tạo peers; chưa có lịch sử SCD/as-of, coi là metadata snapshot. Không dùng thuộc tính tương lai có ngày hiệu lực chưa đến. |
| InventoryMovements | Một movement / InventoryMovementID | From/To và Available condition quyết định chiều; cộng các event cùng timestamp; chỉ nhận event trước cuối tuần origin. Internal transfer trong mạng có net delta=0. |
| InventoryBalances | SKU–location–condition snapshot theo các khóa nguồn | Chỉ dùng đối soát, không làm feature vì thiếu ngày snapshot. Khớp balance không chứng minh mọi sale log đầy đủ. |
| Ground truth | Một SKU–WeekStart; thứ Hai–Chủ nhật | Sum Quantity đơn hoàn tất. Vắng giao dịch giữ NA. Verified zero chỉ từ quy trình evidence/release nhãn; CSV inference không tự có quyền biến NA thành 0. |
| Research features | Một SKU–tuần; cùng target, 190 cột ordered | Phép biến đổi đóng băng; lag/peer/ledger chỉ t−1. Dự báo H=1 cuốn chiếu, không phải dự báo đồng thời nhiều tuần từ một origin. |

## Nạp dữ liệu mới

`predict-research` nhận thư mục nguồn có Products, ProductVariants, Subcategories, InventoryMovements, InventoryBalances và, nếu không truyền lịch sử tuần, SalesOrders/SalesOrderLines. Khai báo `--closed-through-week YYYY-MM-DD` là thứ Hai của tuần đã chốt. Trong dashboard có thể chọn thư mục nguồn và upload một hoặc nhiều file thay thế.

Lịch sử được ghép với prefix đã đóng gói; các tuần không cung cấp sau snapshot được giữ NA. Thay Quantity trước mốc đã fit bị từ chối và yêu cầu release huấn luyện mới. SKU mới trong fitted prefix và zero chưa được review cũng bị từ chối. Mọi movement sau origin bị cắt; balance snapshot không tham gia feature. Không fit imputer, encoder, clustering hoặc recovery khi dự báo.

## Evidence độc lập

Các CSV mẫu nằm trong `evidence_templates/` của mỗi completion run:

- `accuracy.csv`: SKU_ID, WeekStart, reference_quantity, reference_uri, reviewer. Chỉ chấm các nhãn gốc đã biết; không dùng reference tự động để ghi đè ground truth. Nguồn phải là chứng từ/audit khác, không chính bảng model vừa tổng hợp lại.
- `arrivals.csv`: SKU_ID, WeekStart, available_at_utc, arrival_log_uri. Tuần tính theo Asia/Ho_Chi_Minh. available_at là thời điểm nhãn tuần thực sự sẵn có, không phải file mtime. SLA mặc định 24 giờ sau kết thúc tuần là **giả định dự án**, đổi được trong policy.
- `annotations.csv`: SKU_ID, WeekStart, decision_1, decision_2, reviewer_1, reviewer_2. Hai reviewer phải khác nhau; decision thuộc ELIGIBLE_ZERO/UNKNOWN/OUT_OF_SCOPE. Báo Cohen κ và tỷ lệ đồng thuận; kết quả không tự cấp quyền tạo zero.

Log request ghi actual processing timestamp và hash nguồn mới. Đây là quan sát hệ thống hiện tại, không được dùng lùi về để gán historical arrival timestamp. Pipeline hoàn thiện không cần human để chạy; evidence chưa tồn tại được công bố đúng trạng thái.
