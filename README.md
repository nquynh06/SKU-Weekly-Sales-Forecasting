# Dự báo lượng bán SKU–tuần và chất lượng dữ liệu

Đồ án xây dựng quy trình từ dữ liệu CSV đến làm sạch, tạo nhãn SKU–tuần, làm giàu đặc trưng, đánh giá mô hình và dashboard BI. Mục tiêu là dự báo **số lượng sản phẩm bán trong tuần kế tiếp (H=1)**, hỗ trợ lập kế hoạch bổ sung hàng và rà soát dữ liệu.

**Báo cáo và demo sử dụng Run A**, release `20261220T145926749957Z`, seed **317**. Demo dùng HGB đã huấn luyện. Pipeline huấn luyện được giữ để tái lập kết quả, không phải chạy lại mỗi lần demo.

## 1. Cài đặt môi trường

Thực hiện các lệnh bằng **PowerShell tại thư mục gốc repository**.

- Windows 64-bit; môi trường A/B đã ghi nhận dùng **Python 3.10.11**, CPU.
- Git và Git LFS để tải đủ báo cáo lưu bằng LFS.
- Internet để cài thư viện lần đầu.
- Để demo nạp kho BI: cài riêng **SQL Server** và **Microsoft ODBC Driver 17 hoặc 18 for SQL Server**. Pipeline huấn luyện không cần SQL Server.

```powershell
git lfs install
git clone https://github.com/nquynh06/SKU-Weekly-Sales-Forecasting.git
cd SKU-Weekly-Sales-Forecasting
git lfs pull
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Nếu đã tải repository, bỏ bước clone. Không cần kích hoạt môi trường vì các lệnh gọi trực tiếp Python trong `.venv`.

**Chỉ dùng [requirements.txt](requirements.txt)** cho pipeline, app và notebook. File gồm pandas/NumPy, scikit-learn, PyTorch CPU/TabM, Delta Lake/PyArrow, thư viện biểu đồ, Jupyter, Streamlit và pyodbc. Các phiên bản lõi khớp A/B; toàn bộ môi trường lần chạy gốc được ghi tại [pip_freeze.txt](artifacts/reproducibility/reports/pip_freeze.txt).

## 2. Chuẩn bị dữ liệu raw

Nhận bộ raw từ gói dữ liệu/Drive do nhóm nộp kèm và giải nén **27 CSV trực tiếp vào `data/raw/`**. Raw không có trong Git, phải tải riêng; không đổi tên hoặc sửa nội dung nếu muốn đối chiếu Run A.

```text
data/raw/
  Brands.csv                 BrandSubcategoryMap.csv     Categories.csv
  CustomerReturns.csv        Customers.csv               Governorates.csv
  InventoryBalances.csv      InventoryMovements.csv      Locations.csv
  PaymentMethods.csv         Payments.csv                Products.csv
  ProductVariants.csv        Promotions.csv              PurchaseOrderLines.csv
  PurchaseOrders.csv         PurchaseReceiptLines.csv    PurchaseReceipts.csv
  PurchaseReturns.csv        SalesChannels.csv           SalesOrderLines.csv
  SalesOrders.csv            Shipments.csv               ShippingProviders.csv
  SKUSuppliers.csv           Subcategories.csv           Suppliers.csv
```

Kiểm tra số file và hash so với snapshot báo cáo:

```powershell
$rawFiles = @(Get-ChildItem -LiteralPath data/raw -File -Filter '*.csv')
if ($rawFiles.Count -ne 27) { throw "Cần đủ 27 CSV trong data/raw." }
$rawManifest = Import-Csv artifacts/reproducibility/reports/raw_manifest.csv
foreach ($item in $rawManifest) {
    $path = Join-Path data/raw $item.Name
    if (-not (Test-Path -LiteralPath $path)) { throw "Thiếu: $path" }
    $actualHash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash
    if ($actualHash -ne $item.SHA256) { throw "Khác snapshot Run A: $path" }
}
```

Để huấn luyện lại, chỉ cần code, môi trường và raw. **Không cần nhập artifact lịch sử, Silver hoặc Gold trước khi chạy.**

## 3. Chạy toàn bộ pipeline từ đầu

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.workflow run
```

Lệnh sử dụng [configs/end_to_end.json](configs/end_to_end.json) và các cấu hình đi kèm trong `configs/`, thực hiện:

1. Nạp raw, ghi nguồn và tạo Bronze; làm sạch, tổng hợp Silver và ground truth.
2. Chia thời gian; tạo đặc trưng lịch sử, nhóm, ngoại lai, tồn kho và recovery.
3. Huấn luyện và so sánh MA4, RF, HGB, TabM trên các cấu hình đầu vào.
4. Đánh giá sáu rolling-origin trước Test, chọn mô hình theo stability và refit model phát hành.
5. Tạo release, dữ liệu BI, báo cáo chất lượng; đo lại Bronze/Silver/Gold và công bố các bản `current`.

Không dùng `--quick` cho báo cáo: tùy chọn này giảm cấu hình và không tạo release stability đầy đủ. Full pipeline có nhiều lượt huấn luyện; giữ máy hoạt động và đợi lệnh kết thúc. Chạy nền trên máy cá nhân vẫn dừng nếu tắt máy.

| Quy ước | Giá trị |
|---|---|
| Seed | 317 |
| Train | 03/07/2023–24/03/2025, 91 tuần |
| Validation | 31/03/2025–04/08/2025, 19 tuần |
| Test | 11/08/2025–22/12/2025, 20 tuần |
| Mục tiêu | Dự báo tuần kế tiếp; chỉ dùng thông tin trước tuần mục tiêu |
| Chọn mô hình | Tinh chỉnh trên Validation; chọn họ mô hình cuối bằng Mean MAE sáu rolling-origin trước Test |
| Nhãn | Tạo từ Silver; tuần chưa xác minh giữ NULL |
| Đầu vào | RAW: 7; ENRICHED: 17; RESEARCH_RECOVERED: 190 đặc trưng |

RESEARCH_RECOVERED gồm các đặc trưng ENRICHED và ngữ cảnh bổ sung. Recovery tạo lịch sử ước lượng làm đầu vào, không ghi đè ground truth. Các phép fit chỉ học từ phần huấn luyện tương ứng. Test trong báo cáo là đánh giá hồi cứu, không dùng để chọn lại champion.

### Đầu ra sau khi chạy

| Đường dẫn | Nội dung |
|---|---|
| `data/bronze/current/` | Bronze được công bố |
| `data/silver/current/` | Dữ liệu làm sạch và nhãn |
| `data/enrich/current/` | Gold/làm giàu; tên thư mục trong code là `enrich` |
| `data/serve/current/` | Model và dữ liệu BI của lượt chạy mới |
| `artifacts/end_to_end/<run_id>/` | Manifest, EDA, chia tập và kết quả nền |
| `artifacts/four_models/<run_id>/comparison_all_cases.csv` | So sánh các mô hình/bộ đầu vào |
| `artifacts/model_stability_selection/<run_id>/` | Điểm từng origin và bảng stability |
| `artifacts/completed_project/<run_id>/` | Release hoàn chỉnh, báo cáo và dự báo |
| `artifacts/quality_assessment/<run_id>/` | So sánh sáu chiều giữa các lớp |

`latest.json` chỉ tới lượt mới nhất của từng giai đoạn. Một full run có nhiều stage ID. Huấn luyện cập nhật dữ liệu `current`, nhưng **app vẫn dùng gói Run A cố định** trong `demo/results/flow_demo/`.

## 4. Kiểm chứng tái lập A/B

Muốn kiểm chứng từ đầu, chạy script sau **thay cho việc tự chạy full pipeline hai lần**:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_reproducibility_audit.ps1
```

Script ghi hash raw, commit và môi trường; chạy full pipeline A rồi B, xác minh release và so sánh kết quả. Giữ nguyên raw/code/config/môi trường giữa hai lượt. Nên dùng một bản clone riêng vì script ghi lại các file audit cùng tên trong `artifacts/reproducibility/`.

| File trong `artifacts/reproducibility/` | Mục đích |
|---|---|
| `run_A.json`, `run_B.json` | Lineage các stage của mỗi lượt |
| `run_A.stdout.log`, `run_B.stdout.log` | Tiến độ; lỗi ở file `.stderr.log` tương ứng |
| `reports/report.md`, `reports/summary.json` | Kết luận PASS/FAIL |
| `reports/checks.csv`, `reports/numeric_deltas.csv` | Kiểm tra chi tiết và sai khác số học |
| `reports/raw_manifest.csv`, `reports/pip_freeze.txt` | Snapshot nguồn và môi trường |

Nếu đã chạy xong A/B và vẫn giữ đầy đủ output, chỉ chạy lại đối chiếu:

```powershell
.\.venv\Scripts\python.exe scripts/compare_reproducibility_runs.py `
  --reference artifacts/reproducibility/run_A.json `
  --repeat artifacts/reproducibility/run_B.json `
  --output-dir artifacts/reproducibility/reports
```

Code/config/raw/chia tập và khóa so sánh phải khớp; ngưỡng số học mặc định `atol=1e-6`, `rtol=0`. Chỉ kết luận tái lập khi trả `passed`. Seed cần đi cùng dữ liệu, cấu hình và môi trường tương ứng.

[Báo cáo A/B đã lưu](artifacts/reproducibility/reports/report.md) ghi nhận **13/13 kiểm tra đạt** trên môi trường đã chạy. `verification.json` xác minh tính hợp lệ/toàn vẹn của một stage; so sánh A/B kiểm tra nhất quán giữa hai lượt. Máy mới phải kiểm chứng lại trước khi khẳng định kết quả giống nhau.

## 5. Demo bằng model Run A đã huấn luyện

Giao diện duy nhất: [app/app.py](app/app.py). Gói [demo/results/flow_demo/](demo/results/flow_demo/) chứa model, context suy luận, BI và báo cáo Run A; không cần full artifact bên ngoài gói.

```powershell
.\.venv\Scripts\python.exe scripts/verify_demo_bundle.py
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Mở `http://localhost:8501`. Nếu bundle thiếu file hoặc sai hash, tải lại đúng gói repository/LFS trước khi demo.

### SQL Server

Mặc định: `localhost`, database `DW_RetailSales`, Windows Authentication. Cần dịch vụ SQL hoạt động, ODBC Driver và quyền tạo database/schema, nạp dữ liệu. Với instance Express, đặt trước khi chạy app:

```powershell
$env:SQLSERVER_HOST = '.\SQLEXPRESS'
$env:SQLSERVER_DB = 'DW_RetailSales'
Get-OdbcDriver | Where-Object { $_.Name -like '*SQL Server*' } | Select-Object Name, Platform
```

Nếu dùng SQL Authentication, cấu hình `SQLSERVER_TRUSTED=false`, `SQLSERVER_USER`, `SQLSERVER_PASSWORD` trong môi trường máy; không lưu mật khẩu trong Git. DDL: [create_dw_sqlserver.sql](app/sql/create_dw_sqlserver.sql).

### Tạo đầu vào và thao tác demo

Tạo ZIP từ bảy bảng raw:

```powershell
$demoTables = @('SalesOrders','SalesOrderLines','Products','ProductVariants','Subcategories','InventoryMovements','InventoryBalances')
$demoPaths = $demoTables | ForEach-Object { Join-Path data/raw "$_.csv" }
Compress-Archive -LiteralPath $demoPaths -DestinationPath demo_input.zip -Force
```

1. Thanh bên trái: **Tải ZIP chứa đủ 7 bảng CSV**, chọn `demo_input.zip`.
2. Kiểm tra **Tuần đã chốt dữ liệu**: thứ Hai của tuần có dữ liệu đầy đủ; bộ nguồn báo cáo chốt ở `22/12/2025`.
3. Bấm **Nạp vào Data Warehouse (SQL Server)** để làm sạch, đo chất lượng và nạp star schema.
4. Bấm **Chạy mô hình HGB** để tiền xử lý và suy luận bằng model đã lưu, không train lại.
5. Xem **Dự đoán & Ưu tiên**, **KPI kinh doanh**, **Chất lượng dữ liệu** và xuất kết quả từ app.
6. Trình bày metric Validation/Test lịch sử của Run A riêng với dự báo mới. Tuần tương lai chưa có actual thì chưa có MAE mới.

ZIP bảy bảng phục vụ demo suy luận; đủ 27 CSV trong `data/raw/` phục vụ tái lập toàn pipeline.

## 6. Nguồn kết quả và tài liệu báo cáo

| Nội dung | Nguồn |
|---|---|
| Kết quả chuẩn cho slide/báo cáo | [Gói báo cáo Run A](artifacts/reproducibility/reports/run_A/README.md) |
| Nhật ký thực nghiệm theo tiến trình | [Nhật ký thực nghiệm tiếng Việt](docs/experimental_journal_vi.md) |
| Kiểm chứng tái lập | [Báo cáo A/B](artifacts/reproducibility/reports/report.md) |
| Quy tắc nhãn | [Ground truth](docs/ground_truth_evaluation.md) |
| Kế hoạch xử lý | [Preprocessing](docs/preprocessing_plan.md) |
| Quyết định cải thiện/làm giàu | [Data improvement](docs/data_improvement_decisions.md) |
| Thực nghiệm gán 0 riêng | [Zero scenario](docs/zero_label_scenario_rules.md) |
| Cấu trúc dự án | [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) |

Các kết quả báo cáo phải cùng lineage Run A. Gán 0 là kịch bản riêng, không trộn với nhãn và metric pipeline chính. Báo cáo lưu sẵn có thể đọc sau clone mà không chạy lại mô hình. `docs/archive/` và `history/` là tư liệu lịch sử, không dùng làm hướng dẫn chạy hiện hành.

## 7. Kiến trúc dữ liệu và BI

![Kiến trúc bảy thành phần](docs/data_architecture.svg)

Data sources → Ingest → Store → Process → Enrich → Serve → Business users. Pipeline xử lý theo lô bằng Python/pandas, lưu các lớp bằng Delta Lake/Parquet; dashboard dùng Streamlit và SQL Server.

![Star schema BI](docs/bi_star_schema_attributes.svg)

Kho SQL có `fact_sales` tại grain ngày × SKU × địa điểm × kênh × khuyến mãi, nối năm bảng `dim_date`, `dim_sku`, `dim_location`, `dim_channel`, `dim_promotion`. Ground truth và dự báo SKU–tuần lưu riêng để không trộn grain với fact bán hàng.

| Mã nguồn | Vai trò |
|---|---|
| `src/ingest/`, `src/process/` | Nạp, làm sạch, tạo dữ liệu tuần |
| `src/enrich/` | Đặc trưng, phân cụm, ngoại lai, recovery |
| `src/modeling/`, `src/pipeline/` | Huấn luyện, đánh giá, điều phối |
| `src/serving/`, `src/monitoring/` | Suy luận, BI, giám sát |
| `app/` | Giao diện demo và kết nối SQL |

## 8. Xử lý lỗi thường gặp

| Tình huống | Cách xử lý |
|---|---|
| Thiếu CSV | Giải nén trực tiếp vào `data/raw/`, tránh lồng thêm thư mục |
| Thiếu thư viện | Dùng Python trong `.venv`, cài `requirements.txt`, chạy `pip check` |
| Lỗi SQL/ODBC | Kiểm tra dịch vụ, tên instance, driver và quyền truy cập |
| Bundle thiếu/sai hash | Chạy `git lfs pull`, khôi phục đúng `demo/results/flow_demo/` |
| A/B FAIL | Đọc `checks.csv` và log; kiểm tra raw/code/config/môi trường, không tăng tolerance để chuyển FAIL thành PASS |
| Kết quả mới khác slide | Giữ bộ báo cáo Run A; chỉ thay sau khi đối chiếu và cập nhật đồng bộ |
