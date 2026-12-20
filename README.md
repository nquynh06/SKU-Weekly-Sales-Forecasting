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

Tab **KPI kinh doanh** của `app/workflow_dashboard.py` trình bày năm KPI dưới dạng thẻ, có bộ lọc tuần/ngành hàng/kênh và biểu đồ theo tuần/ngành hàng. KPI được cập nhật sau mỗi lần chạy pipeline; đây không phải dashboard streaming thời gian thực.

| KPI | Công thức | Mục tiêu sử dụng / ngưỡng | Tần suất |
|---|---|---|---|
| **Sản phẩm bán (gross)** | `Σ fact_sales.gross_units` = `Σ Quantity` của giao dịch sạch | Theo dõi quy mô bán theo ngày/tuần/ngành/kênh và làm căn cứ tham khảo lập kế hoạch; tổng fact phải đối soát với giao dịch sạch. | Mỗi pipeline run |
| **Doanh thu** | `Σ fact_sales.revenue` | Theo dõi doanh thu tính từ đơn giá hợp lệ; không phải doanh thu thuần/lợi nhuận và không đặt target tiền tệ khi đơn vị tiền chưa được xác minh. | Mỗi pipeline run |
| **SKU có bán** | `COUNT DISTINCT dim_sku.sku_id` trong giao dịch đã lọc | Theo dõi độ rộng danh mục có phát sinh bán; không có quota cố định. | Mỗi pipeline run |
| **Dòng bán** | `Σ fact_sales.line_count` | Theo dõi hoạt động giao dịch và giúp diễn giải thay đổi sản lượng; không có target cố định. | Mỗi pipeline run |
| **Giảm giá ghi nhận** | `Σ fact_sales.discount_amount` | Theo dõi tổng mức giảm giá ghi nhận từ đơn giá niêm yết và đơn giá bán; diễn giải theo tiền tệ nguồn chưa xác minh. | Mỗi pipeline run |

Các ngưỡng KPI chưa được tự đặt thành tiêu chuẩn nghiệp vụ nếu thiếu quyết định của chủ dữ liệu. Công thức và cách hiển thị này được triển khai tại [serving.py](src/serving/serving.py) và tab KPI trong [workflow_dashboard.py](app/workflow_dashboard.py).

## Chạy pipeline: hai luồng được hỗ trợ

Khôi phục đúng **27 CSV raw** của cùng một snapshot vào `data/raw/`. Các model, artifact lịch sử và output xử lý không phải input bắt buộc. Cài dependency một lần:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-workflow.lock.txt
```

### Luồng 1 — chạy đầy đủ từ raw, huấn luyện và xếp hạng lại

Chạy từ thư mục gốc repo:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.workflow run
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Đây là luồng cần dùng trên clone mới để xử lý dữ liệu và tạo release. Nó chạy ingest → Bronze/Silver/Gold → đo sáu chiều CLDL trên 27 bảng nguồn và ba lớp dữ liệu → preprocessing/enrichment → augmentation chỉ trên Train → so sánh MA4/RF/HGB/TabM trên hợp đồng đầu vào chung → stability ranking sáu rolling origin → refit champion HGB → tạo BI. Stability selection được bật mặc định; không cần thêm `--with-stability-selection`. Kết quả theo run lưu dưới `artifacts/`; dữ liệu lớp ổn định được tạo ở `data/bronze/current/`, `data/silver/current/`, `data/enrich/current/` và BI ở `data/serve/current/`. `--quick` chỉ dành smoke run, không phát hành champion.

### Luồng 2 — mở gói kết quả đã đóng băng, không train lại

Repo có gói kết quả gọn tại `demo/results/flow2/`, gồm các báo cáo dashboard cần, bảng BI dạng CSV, model HGB phục vụ và manifest SHA-256. Gói được trích từ full run `20261214T193839853759Z` và release đã verify `20261216T070814719691Z`. Clone mới **không cần** `artifacts/`, snapshot 27 CSV hay chạy `complete-project` để quay demo này.

```powershell
.\.venv\Scripts\python.exe scripts/verify_demo_bundle.py
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Trong app chọn **Pipeline · Quality & Forecast**. Khi không có artifact local, dashboard tự đọc gói đóng băng trong `demo/results/flow2/`. Luồng này không train, tune hoặc rank model. `verify_demo_bundle.py` kiểm tra đủ file, hash và trạng thái verify của bốn nguồn run trước khi demo.

Nếu muốn tạo một release mới trên máy đã có đầy đủ artifact lịch sử, lệnh `complete-project` vẫn dùng được; đó là thao tác dựng release mới, không phải bước bắt buộc của demo Luồng 2 trên clone.

**Champion hiện hành:** HGB Stability sau augmentation Train-only, được chọn theo mean MAE qua sáu origin (5/6 lần thắng; mean MAE 2,5048, SD 0,0562). TabM vẫn được benchmark trên đầu vào chung nhưng không phải champion release hiện hành. Test đã được xem trong phân tích trước, nên kết quả Test chỉ là hồi cứu.

Luồng 1 tự lưu báo cáo phép đo sáu chiều cho Bronze, Silver, Gold và các bảng Bronze nguồn trong `artifacts/quality_assessment/`; không cần notebook hoặc lệnh đo riêng để hoàn tất pipeline. Accuracy đối chiếu với InventoryMovements liên kết; Timeliness so mốc event của từng lớp với cùng cutoff. Đây là phép so sánh snapshot, không phải xác nhận độc lập hoặc SLA nhận dữ liệu lịch sử. AccTEMPO là phép đo bổ sung cho tác vụ phân loại ba mức, không áp dụng cho hồi quy doanh số và không tham gia xếp hạng champion. Xem [báo cáo evidence](docs/evidence_extension_results.md).
## Mở ứng dụng demo (một lệnh, hai giao diện)

Sau khi hoàn tất một trong hai luồng chuẩn bị dữ liệu ở trên, luôn mở ứng dụng bằng:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Trong thanh điều hướng bên trái, chọn đúng mục đích:

| Mục trên app | Dùng khi nào | Đầu vào và đầu ra |
|---|---|---|
| **SQL Server · Sales & Inventory** | Demo nạp dữ liệu giao dịch vào warehouse SQL Server và xem KPI/dự báo của app DemandOps | Nạp các CSV nguồn mà trang này yêu cầu vào `DW_RetailSales`; không đọc release pipeline. |
| **Pipeline · Quality & Forecast** | Trình bày Bronze/Silver/Gold, đo CLDL, benchmark, monitoring và dự báo H=1 từ release pipeline | Đọc run/release trong `artifacts/` hoặc `data/serve/current/`; không tự train khi mở dashboard. |

Luồng 1 trong README tạo dữ liệu và release từ 27 CSV raw trước khi mở app. Luồng 2 kiểm chứng/tái sử dụng release đã có rồi mở cùng app. Hai luồng chuẩn bị khác mục đích nhưng dùng chung điểm mở ứng dụng; chọn **Pipeline · Quality & Forecast** để xem kết quả pipeline. Chọn **SQL Server · Sales & Inventory** khi demo nạp trực tiếp vào star schema SQL.

### Kịch bản quay video cho hai luồng pipeline

Hai video dưới đây dùng cùng trang **Pipeline · Quality & Forecast**. Khác biệt cần nói rõ là Luồng 1 huấn luyện/xếp hạng lại; Luồng 2 chỉ hoàn thiện và kiểm chứng một lần chạy bốn mô hình đã có. Không gọi trang SQL Server là Luồng 1/2: đó là giao diện warehouse riêng, dùng cho demo SQL.

#### Video A — Luồng 1: raw → Bronze/Silver/Gold → train/rank → dashboard

| Thứ tự | Thao tác trên màn hình | Nội dung thuyết minh |
|---|---|---|
| 1 | Mở thư mục repo và cho thấy `data/raw/` có đủ 27 CSV của cùng snapshot. | Đây là đầu vào duy nhất cần có trên clone mới; release/model cũ không phải đầu vào. |
| 2 | Mở terminal tại repo root và chạy `python -X utf8 -m src.workflow run`. Chờ tiến trình kết thúc thành công. | Pipeline ingest, tạo Bronze/Silver/Gold, đo CLDL, xử lý/enrich, augmentation chỉ trên Train, so sánh MA4/RF/HGB/TabM trên cùng contract và chia thời gian, chạy stability ranking rồi phát hành champion HGB. |
| 3 | Cho thấy thư mục kết quả được tạo: `data/bronze/current/`, `data/silver/current/`, `data/enrich/current/`, `data/serve/current/` và run mới trong `artifacts/end_to_end/`. | Bản `current` là đầu ra ổn định để demo; `artifacts/end_to_end/<run_id>/` lưu bằng chứng chi tiết của lần chạy. |
| 4 | Chạy `python -m streamlit run app/app.py`; trong sidebar chọn **Pipeline · Quality & Forecast**. Chọn run vừa tạo nếu app hỏi lần chạy. | App chỉ đọc release đã tạo; mở dashboard không train lại. |
| 5 | Mở lần lượt **Chất lượng dữ liệu**, **Thực nghiệm**, **Phân cụm & ngoại lai**, **Giám sát**. | Nêu kết quả CLDL, so sánh mô hình, phân tích không nhãn và ngưỡng/cách review monitoring. Dùng số liệu hiển thị trong run này. |
| 6 | Mở **Dự báo H=1 → Giao dịch gốc**; tải `SalesOrders.csv` và `SalesOrderLines.csv` template, điền lịch sử bán đã đóng tuần, upload, chọn tuần chốt và chạy dự báo bằng model đã lưu. | App áp dụng contract/transform lúc train và trả forecast SKU tuần kế tiếp. Chưa có actual thì không gọi đây là accuracy mới; đối chiếu metric offline ở tab Thực nghiệm. |

#### Video B — Luồng 2: release đã chọn → hoàn thiện/verify → dashboard, không train

| Thứ tự | Thao tác trên màn hình | Nội dung thuyết minh |
|---|---|---|
| 1 | Tại repo root chạy `python scripts/verify_demo_bundle.py`; cho thấy dòng xác minh thành công. | Gói có 72 file được khóa bằng SHA-256 và có verification status `passed` cho full run, benchmark bốn mô hình, thí nghiệm tuần thiếu và release hoàn thiện. |
| 2 | Chạy `python -m streamlit run app/app.py`; chọn **Pipeline · Quality & Forecast**. | Trên clone mới dashboard tự dùng gói đóng băng; không cần `artifacts/` hoặc 27 CSV raw. |
| 3 | Mở **KPI kinh doanh**, **Chất lượng dữ liệu**, **Thực nghiệm**, **Phân cụm & ngoại lai**, **Giám sát** và **Dự báo H=1**; nêu `run_id` ở phần đầu trang. | Trình bày cùng một bộ kết quả đã đóng băng; model serving là HGB được chọn bởi stability ranking. |
| 4 | Nếu trình diễn suy luận, tải template `SalesOrders.csv` và `SalesOrderLines.csv`, upload bộ dữ liệu demo đã chuẩn bị, rồi chạy dự báo. | Đây là inference bằng model HGB đã lưu; không thay kết quả benchmark đóng băng và không huấn luyện lại. |

**Mẹo quay:** chuẩn bị terminal ở repo root, tắt thông báo desktop, phóng to chữ terminal/dashboard, và chờ mỗi lệnh hoàn tất trước khi chuyển bước. Không quay toàn bộ thời gian train nếu lâu: có thể quay đoạn bắt đầu lệnh, chèn ảnh/clip ngắn log hoàn tất, rồi mở dashboard; ghi rõ đây là cùng một `run_id`. Với Luồng 2, quay lệnh `verify_demo_bundle.py` và kết quả thành công để chứng minh gói có đủ file và không bị sửa kể từ lúc đóng gói.

## Demo nạp dữ liệu → xử lý → dự báo → giải thích

Với clone mới, chạy Luồng 1 để tạo release; nếu release và artifact đã có, có thể dùng Luồng 2. Sau đó chạy `streamlit run app/app.py`, mở **Pipeline · Quality & Forecast**, rồi chọn **Dự báo H=1 → Giao dịch gốc**. Đây là demo suy luận bằng model đã lưu; không train lại trong lúc demo.

1. Download the `SalesOrders.csv` and `SalesOrderLines.csv` templates from that dashboard tab, fill them with a closed history that includes at least two completed weeks, and upload both files. Preserve the headers and SKU identifiers. The input must include the business history needed to construct model features, not just the single week being forecast.
2. Select the Monday of the latest fully closed week. The app applies the same transaction cleaner used in training, shows the cleaning summary and quarantined rows count, aggregates valid completed sales to SKU-week, and keeps no-sale weeks unknown unless verified evidence supports zero.
3. Select **Chạy dự báo từ mô hình đã lưu**. Inference loads the stability-selected HGB `RECOVERED.joblib` from `data/serve/current/model/` when its release matches the selected run; it uses the saved training feature contract and transforms. The model returns next-week SKU forecasts and an eligibility/reason field. Download the result as `forecast.csv`.
4. Explain the figures in business terms: predicted observed units by SKU for the next week, and the portfolio sum for planning. The dashboard's **Thực nghiệm** tab shows the offline validation/test metrics and model-selection evidence from the report. These are historical benchmark results, not a fresh accuracy score for uploaded data. A new forecast has no actual label yet; once actual sales arrive, compare them with that forecast to calculate realized MAE/RMSE/WAPE.

For the seven-source RECOVERED HGB demo, use the blank schemas under `demo/input_templates/recovered_hgb/` and fill them with the source-system history before upload. The populated example ZIP is not included in this checkout. In Streamlit, open **Thí nghiệm tuần thiếu → RECOVERED**, upload the seven CSVs, set the closed-week date to match their snapshot, and run the forecast.

The dashboard also displays its precomputed BI snapshot from `data/serve/current/tables/`. That snapshot is for a convenient overview; an uploaded RECOVERED ZIP produces a separate forecast and does not overwrite the snapshot or pipeline data.

### Monitoring, retraining và evidence

Mỗi lần dự báo có thể lưu chỉ số drift, độ thiếu, lỗi theo tuần và quyết định theo dõi trong output của release. Ngưỡng cảnh báo hiện cấu hình là PSI > 0,25, tỷ lệ thiếu > 20% và MAE tuần > 1,25 lần Validation. Đây là ngưỡng dự án để kích hoạt rà soát, không phải tiêu chuẩn ngành. Retrain chỉ được xem xét khi có snapshot/nhãn mới; gate ứng viên so trên cohort chung (ít nhất 4 tuần, 100 dòng, paired coverage ≥ 80%, MAE giảm ≥ 1%, WAPE ≤ 40%). Không tự động promote champion.

Evidence accuracy độc lập, arrival lịch sử hoặc nhãn người rà soát chỉ được ghi nhận khi có nguồn và provenance tương ứng; thiếu evidence thì vẫn để unavailable. Tùy chọn evidence CSV được mô tả trong [hợp đồng dữ liệu](docs/business_data_contract.md). Không dùng AccTEMPO phân loại phụ làm điểm đánh giá hồi quy doanh số.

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

Tài liệu đã gộp lệnh chạy và các hướng dẫn release chính từ `docs/archive/completed_project_guide.md`; bản lưu trữ chỉ giữ để truy vết trong [docs/archive](docs/archive/README.md). Hai luồng ở mục **Chạy pipeline** phía trên là hướng dẫn chạy duy nhất.

Run-scoped Bronze/Silver/Gold Delta data lives under `artifacts/end_to_end/<run_id>/lakehouse/`. See [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for the path map and compatibility details.
