# Sơ đồ quan hệ các bảng dữ liệu

Sơ đồ dưới đây gom 27 file CSV thành các nhóm nghiệp vụ. Mục tiêu là giúp hiểu dữ liệu đi qua đâu, không khẳng định các CSV đã có ràng buộc khóa ngoại ở mức database.

## Phân loại dữ liệu

| Loại | Có trong dự án | Ví dụ và cách dùng |
|---|---|---|
| **Structured (có cấu trúc)** | **Có — đây là loại dữ liệu nguồn chính.** Bộ đầu vào gồm 27 file CSV dạng bảng, có hàng, cột và tên trường. | `SalesOrders`, `SalesOrderLines`, `ProductVariants`, `Products`, `InventoryMovements`, cùng các bảng danh mục, thanh toán, khách hàng, mua hàng và kho. Pipeline kiểm tra schema/khóa, làm sạch, nối và tổng hợp các bảng này để tạo panel SKU–tuần. Một số cột có giá trị văn bản tự do vẫn là thuộc tính trong bảng có cấu trúc; không vì vậy mà cả CSV trở thành dữ liệu phi cấu trúc. |
| **Semi-structured (bán cấu trúc)** | **Có ở phần cấu hình và metadata chạy, không phải nguồn nhãn bán hàng.** | Tệp JSON như `configs/*.json` lưu cấu hình; `manifest.json` của một số lần chạy lưu thông tin lần chạy, phiên bản và dấu vết đầu vào/đầu ra. JSON có cấu trúc key-value nhưng schema linh hoạt hơn bảng quan hệ. Các tệp này điều khiển/ghi nhận pipeline, không được xem là giao dịch bán hàng hay nhãn huấn luyện. |
| **Unstructured (phi cấu trúc)** | **Không có trong đầu vào của pipeline dự báo hiện hành.** | Pipeline không nhận ảnh, âm thanh, video hay tài liệu tự do làm dữ liệu nguồn để huấn luyện/dự báo. README, báo cáo, notebook, hình biểu đồ và sơ đồ trong repository là tài liệu hoặc sản phẩm phân tích, không phải dữ liệu giao dịch đầu vào. |

**Kết luận phạm vi:** Dữ liệu nghiệp vụ dùng cho phân tích và dự báo là dữ liệu có cấu trúc từ 27 CSV. JSON chỉ phục vụ cấu hình/lineage; hiện không có nhánh khai phá dữ liệu phi cấu trúc. Xem thêm [báo cáo EDA và mô tả dữ liệu](eda_data_report.md).

**Kế hoạch tiền xử lý:** Bảng đầy đủ theo mẫu **Phát hiện → Hành động → Lý do**, gồm trùng lặp, khóa/ngày lỗi, trạng thái đơn, Quantity, giá trị thiếu, ngoại lệ, phạm vi thời gian và nhãn SKU–tuần, nằm trong [preprocessing_plan.md](preprocessing_plan.md).

## 1. Sơ đồ tổng thể

```mermaid
flowchart LR
  subgraph PRODUCT["Sản phẩm và danh mục"]
    CATEGORIES["Categories<br/>key: CategoryID"]
    SUBCATEGORIES["Subcategories<br/>key: SubcategoryID<br/>ref: CategoryID"]
    BRANDS["Brands<br/>key: BrandID"]
    BRAND_SUBCATEGORY_MAP["BrandSubcategoryMap<br/>key ghép: BrandID + SubcategoryID"]
    PRODUCTS["Products<br/>key: ProductID<br/>ref: BrandID, SubcategoryID"]
    PRODUCT_VARIANTS["ProductVariants<br/>key: SKU_ID<br/>ref: ProductID"]
    PROMOTIONS["Promotions<br/>key: PromotionID"]
  end

  subgraph SALES["Bán hàng, khách hàng và giao nhận"]
    CUSTOMERS["Customers<br/>key: CustomerID<br/>ref: HomeGovernorateID"]
    SALES_CHANNELS["SalesChannels<br/>key: SalesChannelID"]
    SALES_ORDERS["SalesOrders<br/>key: SalesOrderID<br/>ref: CustomerID, SalesChannelID, SalesLocationID"]
    SALES_ORDER_LINES["SalesOrderLines<br/>key: SalesOrderLineID<br/>ref: SalesOrderID, SKU_ID, PromotionID"]
    CUSTOMER_RETURNS["CustomerReturns<br/>key: CustomerReturnID<br/>ref: SalesOrderLineID, ReturnLocationID"]
    PAYMENTS["Payments<br/>key: PaymentID<br/>ref: SalesOrderID, PaymentMethodID"]
    PAYMENT_METHODS["PaymentMethods<br/>key: PaymentMethodID"]
    SHIPMENTS["Shipments<br/>key: ShipmentID<br/>ref: SalesOrderID, FulfillmentLocationID, ShippingProviderID, ShippingGovernorateID"]
    SHIPPING_PROVIDERS["ShippingProviders<br/>key: ShippingProviderID"]
  end

  subgraph LOCATION["Địa điểm"]
    GOVERNORATES["Governorates<br/>key: GovernorateID"]
    LOCATIONS["Locations<br/>key: LocationID<br/>ref: GovernorateID"]
  end

  subgraph SUPPLY["Mua hàng, nhà cung cấp và kho"]
    SUPPLIERS["Suppliers<br/>key: SupplierID"]
    SKU_SUPPLIERS["SKUSuppliers<br/>key ghép: SKU_ID + SupplierID"]
    PURCHASE_ORDERS["PurchaseOrders<br/>key: PurchaseOrderID<br/>ref: SupplierID, DestinationLocationID"]
    PURCHASE_ORDER_LINES["PurchaseOrderLines<br/>key: PurchaseOrderLineID<br/>ref: PurchaseOrderID, SKU_ID"]
    PURCHASE_RECEIPTS["PurchaseReceipts<br/>key: PurchaseReceiptID<br/>ref: PurchaseOrderID"]
    PURCHASE_RECEIPT_LINES["PurchaseReceiptLines<br/>key: PurchaseReceiptLineID<br/>ref: PurchaseReceiptID, PurchaseOrderLineID"]
    PURCHASE_RETURNS["PurchaseReturns<br/>key: PurchaseReturnID<br/>ref: PurchaseOrderLineID, ReturnLocationID"]
    INVENTORY_BALANCES["InventoryBalances<br/>key ghép: SKU_ID + LocationID"]
    INVENTORY_MOVEMENTS["InventoryMovements<br/>key: InventoryMovementID<br/>ref tùy loại sự kiện: SKU, line/receipt/return, locations"]
  end

  %% JOINs used by the sales cleaning flow and checked in join_log.csv
  SALES_ORDERS -->|SalesOrderID · JOIN đã kiểm tra| SALES_ORDER_LINES
  PRODUCT_VARIANTS -->|SKU_ID · JOIN đã kiểm tra| SALES_ORDER_LINES
  PRODUCTS -->|ProductID · JOIN đã kiểm tra| PRODUCT_VARIANTS

  %% Product catalogue candidate relationships
  CATEGORIES -.->|CategoryID| SUBCATEGORIES
  SUBCATEGORIES -.->|SubcategoryID| PRODUCTS
  BRANDS -.->|BrandID| PRODUCTS
  BRANDS -.->|BrandID| BRAND_SUBCATEGORY_MAP
  SUBCATEGORIES -.->|SubcategoryID| BRAND_SUBCATEGORY_MAP

  %% Sales and customer relationships
  CUSTOMERS -.->|CustomerID| SALES_ORDERS
  SALES_CHANNELS -.->|SalesChannelID| SALES_ORDERS
  LOCATIONS -.->|SalesLocationID → LocationID| SALES_ORDERS
  PROMOTIONS -.->|PromotionID · có thể trống| SALES_ORDER_LINES
  SALES_ORDER_LINES -.->|SalesOrderLineID| CUSTOMER_RETURNS
  SALES_ORDERS -.->|SalesOrderID| PAYMENTS
  PAYMENT_METHODS -.->|PaymentMethodID| PAYMENTS
  SALES_ORDERS -.->|SalesOrderID| SHIPMENTS
  SHIPPING_PROVIDERS -.->|ShippingProviderID| SHIPMENTS
  LOCATIONS -.->|FulfillmentLocationID| SHIPMENTS
  GOVERNORATES -.->|ShippingGovernorateID| SHIPMENTS
  LOCATIONS -.->|ReturnLocationID| CUSTOMER_RETURNS

  %% Geography
  GOVERNORATES -.->|HomeGovernorateID| CUSTOMERS
  GOVERNORATES -.->|GovernorateID| LOCATIONS

  %% Purchasing and supplier relationships
  SUPPLIERS -.->|SupplierID| PURCHASE_ORDERS
  LOCATIONS -.->|DestinationLocationID| PURCHASE_ORDERS
  PURCHASE_ORDERS -.->|PurchaseOrderID| PURCHASE_ORDER_LINES
  PRODUCT_VARIANTS -.->|SKU_ID| PURCHASE_ORDER_LINES
  PURCHASE_ORDERS -.->|PurchaseOrderID| PURCHASE_RECEIPTS
  PURCHASE_RECEIPTS -.->|PurchaseReceiptID| PURCHASE_RECEIPT_LINES
  PURCHASE_ORDER_LINES -.->|PurchaseOrderLineID| PURCHASE_RECEIPT_LINES
  PURCHASE_ORDER_LINES -.->|PurchaseOrderLineID| PURCHASE_RETURNS
  LOCATIONS -.->|ReturnLocationID| PURCHASE_RETURNS
  PRODUCT_VARIANTS -.->|SKU_ID| SKU_SUPPLIERS
  SUPPLIERS -.->|SupplierID| SKU_SUPPLIERS

  %% Inventory relationships; movement reference columns are nullable and depend on event type
  PRODUCT_VARIANTS -.->|SKU_ID| INVENTORY_BALANCES
  LOCATIONS -.->|LocationID| INVENTORY_BALANCES
  PRODUCT_VARIANTS -.->|SKU_ID| INVENTORY_MOVEMENTS
  LOCATIONS -.->|FromLocationID / ToLocationID| INVENTORY_MOVEMENTS
  SALES_ORDER_LINES -.->|SalesOrderLineID · movement bán| INVENTORY_MOVEMENTS
  PURCHASE_RECEIPT_LINES -.->|PurchaseReceiptLineID · nhập kho| INVENTORY_MOVEMENTS
  CUSTOMER_RETURNS -.->|CustomerReturnID · có trường hợp không phát sinh movement| INVENTORY_MOVEMENTS
  PURCHASE_RETURNS -.->|PurchaseReturnID| INVENTORY_MOVEMENTS
```

### Cách đọc sơ đồ

- **Mũi tên liền**: ba phép JOIN trong luồng làm sạch bán hàng đã được ghi trong [join log](../reports/tables/join_log.csv); số dòng là 556.094 trước và sau mỗi bước JOIN.
- **Mũi tên nét đứt**: quan hệ ứng viên dựa trên tên cột, schema và ý nghĩa nghiệp vụ. Cần xác nhận khóa, giá trị thiếu và tính duy nhất trước khi coi là ràng buộc chính thức.
- `key` là khóa nhận diện bản ghi theo thiết kế logic. `ref` là cột có vẻ tham chiếu sang bảng khác. Vì file nguồn là CSV, đây là mô hình quan hệ logic, không phải database có khai báo PK/FK bắt buộc.
- Với `InventoryMovements`, các cột như `SalesOrderLineID`, `PurchaseReceiptLineID`, `CustomerReturnID`, `PurchaseReturnID` chỉ có ý nghĩa tùy `MovementType`; để trống trong loại sự kiện khác có thể là bình thường.
- `BrandSubcategoryMap` và `SKUSuppliers` là bảng nối: chúng biểu diễn quan hệ nhiều-nhiều giữa thương hiệu–nhóm hàng và SKU–nhà cung cấp.

## 2. Luồng quan trọng nhất cho bài toán dự báo

```mermaid
flowchart LR
  SO["SalesOrders<br/>OrderDate, OrderStatus"] -->|"SalesOrderID"| SOL["SalesOrderLines<br/>SKU_ID, Quantity"]
  PV["ProductVariants<br/>SKU_ID, ProductID"] -->|"SKU_ID"| SOL
  P["Products<br/>ProductID, BrandID, SubcategoryID"] -->|"ProductID"| PV
  SOL --> AGG["Lọc đơn hoàn tất<br/>cộng Quantity theo SKU + tuần"]
  AGG --> GT["Ground truth<br/>SKU_ID, WeekStart, WeeklyQuantity"]
  SOL -.->|"PromotionID nếu dùng feature"| PROMO["Promotions"]
  SOL -.->|"SalesOrderLineID"| RET["CustomerReturns<br/>theo dõi trả hàng riêng"]
```

Hiểu đơn giản:

1. `SalesOrders` cho biết **đơn nào, ngày nào, trạng thái gì**.
2. `SalesOrderLines` cho biết **trong đơn có SKU nào và số lượng bao nhiêu**.
3. Nối bằng `SalesOrderID`, bỏ đơn không hoàn tất; nối `ProductVariants` bằng `SKU_ID` nếu cần kiểm tra/thêm thuộc tính SKU.
4. Gom `Quantity` theo `SKU_ID` và tuần thứ Hai–Chủ nhật để tạo nhãn dự báo.
5. Hàng trả nằm riêng ở `CustomerReturns`; target hiện tại là **gross sales**, không tự trừ hàng trả.
6. Một tuần không có dòng bán chưa chắc là số 0. Hiện nhiều SKU-tuần được giữ `NA` đến khi có bằng chứng SKU hoạt động và nguồn dữ liệu tuần đầy đủ.

## 3. Danh mục bảng theo nhóm

| Nhóm | Các bảng | Vai trò chính |
|---|---|---|
| Sản phẩm | `Brands`, `BrandSubcategoryMap`, `Categories`, `Subcategories`, `Products`, `ProductVariants` | Mô tả danh mục và định danh SKU. |
| Bán hàng | `SalesOrders`, `SalesOrderLines`, `SalesChannels`, `Promotions` | Giao dịch bán, ngày/trạng thái đơn, kênh và khuyến mãi. |
| Khách hàng và trả hàng | `Customers`, `CustomerReturns` | Thông tin khách hàng và sự kiện hoàn trả; chỉ dùng trường cần thiết. |
| Thanh toán và giao nhận | `Payments`, `PaymentMethods`, `Shipments`, `ShippingProviders` | Thanh toán và thông tin vận chuyển theo đơn. |
| Địa điểm | `Locations`, `Governorates` | Địa điểm kho/chi nhánh và khu vực. |
| Mua hàng/nhà cung cấp | `Suppliers`, `SKUSuppliers`, `PurchaseOrders`, `PurchaseOrderLines`, `PurchaseReceipts`, `PurchaseReceiptLines`, `PurchaseReturns` | Theo dõi đặt mua, nhận hàng, nhà cung cấp và trả hàng mua. |
| Tồn kho | `InventoryBalances`, `InventoryMovements` | Ảnh chụp tồn kho theo SKU/địa điểm và các sự kiện thay đổi tồn. |

Thông tin schema và quan hệ ứng viên được lấy từ [Data Inventory](../reports/data_inventory.xlsx), [Relationship Candidates](../reports/relationship_candidates.xlsx) và danh sách header của 27 CSV trong `data/raw/`. Danh sách cột chung trong Relationship Candidates chỉ là gợi ý tự động; ví dụ hai bảng cùng có `OrderDate` hoặc `Quantity` không có nghĩa chúng liên hệ với nhau bằng cột đó.
