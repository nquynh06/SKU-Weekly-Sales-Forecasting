# SKU Weekly Sales Forecasting

This repository contains an end-to-end SKU-week sales forecasting and data-quality project. The current integrated workflow uses the shared four-model comparison and the stability-selected HGB release. See [the project structure](PROJECT_STRUCTURE.md) and [lecturer requirement completion map](docs/lecturer_requirements_completion.md).

For evidence on imputation, inventory/peer enrichment, clustering/outlier analysis, and the augmentation experiment and promotion decision, see [data improvement and enrichment decisions](docs/data_improvement_decisions.md).

## Loại bài toán KPDL, người dùng và quyết định nghiệp vụ

- **Loại bài toán chính:** Hồi quy chuỗi thời gian có giám sát. Mô hình dự báo số lượng bán ghi nhận (gross units) cho từng SKU trong tuần kế tiếp (H=1), dựa trên lịch sử SKU–tuần và thông tin có sẵn trước tuần cần dự báo.
- **Các loại không phải bài toán chính:** Đây không phải bài toán phân loại, luật kết hợp hay gom nhóm. Dự án có dùng gom nhóm SKU và phát hiện ngoại lệ như các bước phân tích/làm giàu hỗ trợ; chúng không thay thế mục tiêu hồi quy dự báo lượng bán.
- **Người dùng cuối:** Người phụ trách bán hàng/lập kế hoạch nhu cầu, quản lý kho và nhóm theo dõi chất lượng dữ liệu.
- **Quyết định nghiệp vụ được hỗ trợ:** Ưu tiên SKU cần xem xét bổ sung hàng trong tuần tới; rà soát SKU/tuần có dự báo hoặc dữ liệu bất thường; theo dõi chất lượng dữ liệu và hiệu quả mô hình để quyết định có cần điều tra hoặc đánh giá lại dự báo hay không.
- **Phạm vi diễn giải:** Dự báo là lượng bán hoàn tất được ghi nhận, không phải doanh thu, không tự động tạo lệnh đặt hàng và không đồng nghĩa với nhu cầu thực nếu SKU bị giới hạn bởi tồn kho. Người dùng cần kết hợp dự báo với tồn kho, lead time và chính sách bổ sung hàng trước khi quyết định.

## Kiến trúc dữ liệu lớn và BI

### Sơ đồ 7 thành phần

![Sơ đồ kiến trúc dữ liệu 7 thành phần và BI](docs/data_architecture.svg)

Tải hoặc mở trực tiếp [file sơ đồ SVG](docs/data_architecture.svg) để chèn vào báo cáo hoặc phóng to mà không giảm chất lượng.

### Công nghệ theo thành phần

| Thành phần | Công nghệ/đầu ra trong dự án |
|---|---|
| **Data sources** | 27 file CSV có cấu trúc về giao dịch bán hàng, danh mục SKU và dữ liệu liên quan; dữ liệu nguồn được khôi phục vào `data/raw/`. |
| **Ingest** | Python và pandas đọc các CSV, kiểm tra đầu vào, tạo manifest và checksum để truy nguyên bộ dữ liệu của lần chạy. |
| **Store** | Delta Lake (delta-rs/deltalake) lưu các bảng Bronze, Silver, Gold dưới dạng Parquet kèm transaction log; giữ đầu ra theo run/version để kiểm tra và tái lập. |
| **Process** | Python/pandas làm sạch và đối soát giao dịch, đánh giá chất lượng dữ liệu, tạo nhãn SKU–tuần, giữ tuần chưa xác minh là thiếu và chia Train/Validation/Test theo thời gian. |
| **Enrich** | Python/scikit-learn tạo đặc trưng lịch sử, peer và tồn kho; MiniBatchKMeans phân cụm và IsolationForest gắn cờ ngoại lệ. Các phép học được fit trên phần dữ liệu được phép; ước lượng lịch sử không thay ground truth. |
| **Serve** | HGB đã lưu để suy luận; BI dùng đúng star schema SQL demo: `fact_sales` cùng `dim_date`, `dim_sku`, `dim_location`, `dim_channel`, `dim_promotion`. Forecast, nhãn, clustering/anomaly và monitoring là file riêng, không thêm thành phần vào star SQL. |
| **Business users** | Nhóm bán hàng/lập kế hoạch, quản lý kho và phụ trách chất lượng dữ liệu sử dụng dashboard Streamlit để xem dự báo, KPI và tình trạng dữ liệu. |

### Lựa chọn kiến trúc: Delta

Chọn **Delta** vì đầu vào hiện tại là các snapshot CSV chạy theo lô (batch), cần lưu phiên bản, kiểm tra tính toàn vẹn và truy nguyên kết quả qua Bronze/Silver/Gold. Delta Lake cho phép lưu dữ liệu dạng Parquet cùng transaction log/version để đối soát các lần chạy và dùng chung dữ liệu cho pipeline ML lẫn BI.

Không chọn **Lambda** vì dự án chưa có yêu cầu duy trì đồng thời một nhánh batch và một nhánh streaming để hợp nhất kết quả. Không chọn **Kappa** vì nguồn hiện có không phải event stream và chưa có yêu cầu xử lý liên tục theo sự kiện. Đây là triển khai trên một máy; lựa chọn Delta mô tả định dạng/lớp lưu trữ đang dùng, không phải tuyên bố rằng hệ thống đã triển khai hạ tầng phân tán hoặc streaming.

## Quan hệ dữ liệu BI, khóa và KPI

![Sơ đồ star schema BI với đầy đủ thuộc tính](docs/bi_star_schema_attributes.svg)

Mở [sơ đồ SVG đầy đủ thuộc tính](docs/bi_star_schema_attributes.svg) để phóng to. Schema BI chính giữ grain bán theo ngày của SQL demo: một `fact_sales` và năm dimension. Forecast H=1, ground truth SKU–tuần, kết quả phân cụm/ngoại lai và monitoring lưu ở file/artifact riêng, không khai báo thành fact/dimension phụ trong SQL. Xem [quan hệ chi tiết các bảng nguồn](docs/data_relationship_diagram.md) để tra quan hệ ứng viên giữa 27 CSV.

#### Grain, khóa và quan hệ trong sơ đồ

| Bảng | Grain / khóa logic | Vai trò và quan hệ |
|---|---|---|
| `fact_sales` | Ngày × SKU × địa điểm × kênh × promotion; grain duy nhất theo năm FK dimension | Measures `gross_units`, `revenue`, `gross_profit`, `discount_amount`, `order_count`, `line_count`. |
| `dim_date` | Một dòng / ngày; `date_key`, unique `full_date` | Ngày, tuần bắt đầu, tháng, quý, năm. |
| `dim_sku` | Một dòng / SKU; `sku_key`, unique `sku_id` | Tên sản phẩm, ngành hàng, giá/giá vốn tham chiếu, tồn kho hiện tại và ngưỡng bổ sung. |
| `dim_location` | Một dòng / địa điểm; `location_key`, unique `location_id` | Tên địa điểm, tồn kho và giá trị tồn kho; có `__UNKNOWN__`. |
| `dim_channel` | Một dòng / kênh; `channel_key`, unique `channel_id` | Tên kênh bán. |
| `dim_promotion` | Một dòng / promotion; `promotion_key`, unique `promotion_id` | Tên promotion và cờ khuyến mãi. |

Đây là một star duy nhất: năm dimension có quan hệ **1:n** tới `fact_sales`, đúng DDL SQL Server và ETL demo. Fact giữ grain ngày/SKU/địa điểm/kênh/promotion để không gộp mất chiều promotion. Forecast và nhãn SKU–tuần có grain khác nên lưu ở file riêng, không join vào fact bán hàng.

Trong [mã tạo star schema](src/serving/serving.py), ETL tạo sáu bảng cùng tên/cột và surrogate-key mapping với [DDL SQL Server](app/sql/create_dw_sqlserver.sql), rồi kiểm tra grain, khóa tham chiếu và tổng `gross_units`. Bộ nạp SQL Server demo ở `app/db/etl.py` dùng cùng contract. SQLite kiểm tra FK ở ETL; SQL Server DDL khai báo PK/FK vật lý.

### Cách lưu và kết nối dữ liệu

- Các CSV nguồn là file, **không tự khai báo khóa chính/khóa ngoại trong database**. Khóa như `SalesOrderID`, `SalesOrderLineID`, `SKU_ID`, `ProductID` là khóa nghiệp vụ/logic dùng để nối và kiểm tra.
- Luồng bán hàng nối `SalesOrders` với `SalesOrderLines` bằng `SalesOrderID`, nối `ProductVariants` bằng `SKU_ID`; `ProductVariants` nối `Products` bằng `ProductID`. Star SQL tổng hợp theo ngày × SKU × địa điểm × kênh × promotion; nhãn và dự báo mô hình được tạo riêng ở grain SKU–tuần.
- BI star được xuất thành CSV, Delta và SQLite với đúng sáu bảng `fact_sales`, `dim_date`, `dim_sku`, `dim_location`, `dim_channel`, `dim_promotion`. Forecast, nhãn, model, cluster và monitoring được lưu ngoài star.
- Pipeline kiểm tra grain, khóa tham chiếu và đối soát tổng `gross_units` với giao dịch sạch. SQLite kiểm tra FK qua ETL; SQL Server DDL khai báo PK/FK vật lý tương ứng.

### KPI trên dashboard

Tab **KPI kinh doanh** của `app/app.py` trình bày năm KPI dưới dạng thẻ, có bộ lọc tuần/ngành hàng/kênh và biểu đồ theo tuần/ngành hàng. KPI được cập nhật sau mỗi lần chạy pipeline; đây không phải dashboard streaming thời gian thực.

| KPI | Công thức | Mục tiêu sử dụng / ngưỡng | Tần suất |
|---|---|---|---|
| **Sản phẩm bán (gross)** | `Σ fact_sales.gross_units` = `Σ Quantity` của giao dịch sạch | Theo dõi quy mô bán theo ngày/tuần/ngành/kênh và làm căn cứ tham khảo lập kế hoạch; tổng fact phải đối soát với giao dịch sạch. | Mỗi pipeline run |
| **Doanh thu** | `Σ fact_sales.revenue` | Theo dõi doanh thu tính từ đơn giá hợp lệ; không phải doanh thu thuần/lợi nhuận và không đặt target tiền tệ khi đơn vị tiền chưa được xác minh. | Mỗi pipeline run |
| **SKU có bán** | `COUNT DISTINCT dim_sku.sku_id` trong giao dịch đã lọc | Theo dõi độ rộng danh mục có phát sinh bán; không có quota cố định. | Mỗi pipeline run |
| **Dòng bán** | `Σ fact_sales.line_count` | Theo dõi hoạt động giao dịch và giúp diễn giải thay đổi sản lượng; không có target cố định. | Mỗi pipeline run |
| **Giảm giá ghi nhận** | `Σ fact_sales.discount_amount` | Theo dõi tổng mức giảm giá ghi nhận từ đơn giá niêm yết và đơn giá bán; diễn giải theo tiền tệ nguồn chưa xác minh. | Mỗi pipeline run |

Các ngưỡng KPI chưa được tự đặt thành tiêu chuẩn nghiệp vụ nếu thiếu quyết định của chủ dữ liệu. Công thức và cách hiển thị này được triển khai tại [serving.py](src/serving/serving.py) và tab KPI trong [app.py](app/app.py).

## Demo chính từ gói Run A

App dùng model HGB và báo cáo của release `20261220T145926749957Z` (Run A, seed 317). Gói `demo/results/flow_demo/` có đủ model, context suy luận, bảng BI và kết quả lịch sử; không cần huấn luyện lại hoặc artifact ngoài gói.

```powershell
.\.venv\Scripts\python.exe scripts/verify_demo_bundle.py
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

1. Mở app; kiểm tra Run A và release hiển thị.
2. Mở **Thí nghiệm tuần thiếu**, tìm **Dự báo RECOVERED từ nguồn mới**.
3. Upload ZIP chứa `SalesOrders.csv`, `SalesOrderLines.csv`, `Products.csv`, `ProductVariants.csv`, `Subcategories.csv`, `InventoryMovements.csv`, `InventoryBalances.csv`.
4. Chọn tuần đã chốt, bấm **Chạy dự báo RECOVERED từ nguồn mới**. App dùng tiền xử lý và mô hình đã lưu; không fit lại.
5. Xem và tải dự báo SKU–tuần; trình bày KPI và metric lịch sử từ các tab báo cáo. Dữ liệu mới chưa có actual chưa có metric accuracy mới.

Không dùng hai CSV giao dịch đơn lẻ thay cho đủ bảy bảng của model RECOVERED. Pipeline huấn luyện vẫn được giữ để tái lập, với hướng dẫn tại [runbook](docs/reproducibility_runbook.md).

### Monitoring, retraining và evidence

Mỗi lần dự báo có thể lưu chỉ số drift, độ thiếu, lỗi theo tuần và quyết định theo dõi trong output của release. Ngưỡng cảnh báo hiện cấu hình là PSI > 0,25, tỷ lệ thiếu > 20% và MAE tuần > 1,25 lần Validation. Đây là ngưỡng dự án để kích hoạt rà soát, không phải tiêu chuẩn ngành. Retrain chỉ được xem xét khi có snapshot/nhãn mới; gate ứng viên so trên cohort chung (ít nhất 4 tuần, 100 dòng, paired coverage ≥ 80%, MAE giảm ≥ 1%, WAPE ≤ 40%). Không tự động promote champion.

Bằng chứng accuracy độc lập, thời điểm nhận dữ liệu lịch sử hoặc rà soát của con người chỉ được ghi khi có nguồn và provenance; nếu thiếu thì giữ unavailable. Xem [hợp đồng dữ liệu](docs/business_data_contract.md). AccTEMPO-R là probe hồi quy thích ứng riêng, không phải công thức đa lớp gốc; không thay MAE/WAPE chính và không chọn champion.

## Shared run history and artifacts

Static reports are versioned in this repository. Models, run data, pointers, and Bronze/Silver/Enrich datasets are generated pipeline outputs, not training inputs. Large reports use Git LFS; install it before cloning if you want the archived reports:

```powershell
git lfs install
git clone https://github.com/nquynh06/SKU-Weekly-Sales-Forecasting.git
```

For an existing clone, run `git lfs pull` after `git pull`. Reports can be read without running the pipeline. The 27 raw CSVs are external inputs and intentionally are not committed. See [artifact storage and collaboration](docs/artifact_storage.md) for what is report-only and what the pipeline generates locally.

## Stage layout

- `data/raw/`: source tables.
- `data/bronze/current/`, `data/silver/current/`, `data/enrich/current/`: stable selected Bronze, Silver and Gold/Enrich datasets; immutable measured versions are stored alongside under `versions/`.
- `data/serve/current/`: stable BI star-schema tables, SQLite warehouse, next-week forecast and verified HGB stability serving model for the demo dashboard.
- `src/ingest/`: source snapshot ingestion and Bronze handling.
- `src/process/`, `src/data/`, `src/quality/`: cleaning, SKU-week construction, splits and quality measurement.
- `src/enrich/`: causal enrichment and recovery methods.
- `src/modeling/`: common model contract, four-model comparisons and training.
- `src/serving/`, `src/monitoring/`: BI serving, inference, drift and operational monitoring.
- `src/pipeline/`: stage orchestration; `src/workflow/`: CLI and backwards-compatible imports only.
- `history/`: archived standalone models, old lab data notebooks, static reports and plots.
- `artifacts/`: timestamped experiment and pipeline outputs grouped by stage/experiment family.


Run-scoped Bronze/Silver/Gold Delta data lives under `artifacts/end_to_end/<run_id>/lakehouse/`. See [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for the path map and compatibility details.
