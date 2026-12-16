# DemandOps — Ứng dụng Quản trị Nhu cầu & Tồn kho Doanh nghiệp

Ứng dụng web nội bộ xây dựng bằng Streamlit kết nối trực tiếp tới **Microsoft SQL Server Data Warehouse (`DW_RetailSales`)** theo kiến trúc tách lớp rõ ràng, dễ bảo trì.

---

## 1. Cấu trúc thư mục (`app/`)
```text
app/
├── app.py                        # Điểm khởi chạy chính (kết nối DB, điều hướng 2 tab)
├── config.py                     # Cấu hình tập trung (SQL Server, mô hình chính, màu sắc)
├── requirements.txt              # Thư viện Python cần thiết (gồm pyodbc cho SQL Server)
├── sql/
│   └── create_dw_sqlserver.sql   # T-SQL tạo DW_RetailSales (1 Fact + 5 Dimensions + 5 FKs)
├── db/
│   ├── connection.py             # Kết nối pyodbc, tự nhận ODBC Driver 17/18, khởi tạo schema
│   ├── etl.py                    # Pipeline ETL làm sạch ngầm & nạp CSV vào SQL Server
│   └── queries.py                # Các truy vấn đọc dữ liệu (trạng thái kho, chuỗi tuần, BI)
├── services/
│   └── forecasting.py            # Nạp 1 mô hình tốt nhất & tính kế hoạch nhập hàng
├── ui/
│   ├── styles.py                 # Giao diện Graphite Light & cấu hình biểu đồ Altair
│   ├── components.py             # Các thành phần dùng chung (KPI card, header, định dạng số)
│   ├── tab_overview.py           # Tab 1: Tổng quan và Kế hoạch nhập hàng (bố cục chữ Z)
│   └── tab_analytics.py          # Tab 2: Phân tích kinh doanh đa chiều
└── models/
    ├── hist_gradient_boosting_d0.joblib  # Mô hình chính đang tích hợp (HGB)
    └── README_MODELS.md                  # Hướng dẫn thay mô hình
```

---

## 2. Yêu cầu hệ thống trước khi cài đặt

1. **Python 3.10 trở lên** (đã thêm vào `PATH`).
2. **Microsoft SQL Server** đang chạy (bản Developer, Express hoặc Standard; dịch vụ `MSSQLSERVER` hoặc `SQLEXPRESS` ở trạng thái *Running*).
3. **Microsoft ODBC Driver 17 hoặc 18 for SQL Server** (64-bit).
   - Kiểm tra nhanh máy đã có driver chưa bằng PowerShell:
     ```powershell
     Get-OdbcDriver | Where-Object { $_.Name -like "*SQL Server*" } | Select-Object Name, Platform
     ```
   - Nếu danh sách đã có `ODBC Driver 18 for SQL Server` hoặc `ODBC Driver 17 for SQL Server` thì **không cần cài thêm**.
   - Nếu máy chưa có, tải và cài bản chính thức từ Microsoft: [Download ODBC Driver for SQL Server](https://learn.microsoft.com/en-us/sql/connect/odbc/download-odbc-driver-for-sql-server).

---

## 3. Hướng dẫn cài đặt (chỉ làm 1 lần trên máy mới)

Mở PowerShell hoặc Terminal tại thư mục gốc dự án và cài đặt thư viện Python:

```powershell
cd "d:\2026_2027_UIT\DS317\Product\SKU-Weekly-Sales-Forecasting"
python -m pip install -r app/requirements.txt
```

*(Danh sách thư viện gồm: `streamlit`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `altair`, `pyodbc`.)*

---

## 4. Cấu hình kết nối SQL Server (tùy chọn)

Mặc định ứng dụng tự kết nối tới SQL Server cục bộ với thông số trong `app/config.py`:
- **Server:** `localhost`
- **Database:** `DW_RetailSales` *(tự động tạo mới nếu chưa tồn tại)*
- **Xác thực:** Windows Authentication (`Trusted_Connection=yes`)

Nếu chạy trên máy dùng instance khác (ví dụ `.\SQLEXPRESS`) hoặc đăng nhập bằng tài khoản SQL (`sa`), có thể cấu hình bằng biến môi trường trước khi chạy mà không cần sửa code:

```powershell
# Ví dụ dùng SQL Server Express (Windows Auth)
$env:SQLSERVER_HOST = ".\SQLEXPRESS"
$env:SQLSERVER_DB   = "DW_RetailSales"

# Ví dụ dùng tài khoản SQL (SQL Server Authentication)
$env:SQLSERVER_TRUSTED  = "false"
$env:SQLSERVER_USER     = "sa"
$env:SQLSERVER_PASSWORD = "MatKhauCuaBan"
```

*(Hoặc chỉnh trực tiếp các hằng số `DEFAULT_SQL_*` trong `app/config.py`.)*

---

## 5. Cách chạy ứng dụng

Từ thư mục gốc dự án, chạy lệnh:

```powershell
streamlit run app/app.py
```

Trình duyệt sẽ tự mở tại địa chỉ `http://localhost:8501`.

---

## 6. Quy trình sử dụng & Data Warehouse (`DW_RetailSales`)

1. **Lần chạy đầu tiên (hoặc khi cần cập nhật dữ liệu mới):**
   - Mở mục **`Tải dữ liệu nguồn vào kho`** ở thanh bên trái.
   - Chọn cùng lúc bộ **7 tệp CSV nguồn** (hoặc 1 tệp `.zip` chứa các tệp này):
     - **Bắt buộc (2 bảng):** `SalesOrders.csv`, `SalesOrderLines.csv`
     - **Danh mục & Tồn kho (5 bảng bổ trợ):** `Products.csv`, `ProductVariants.csv`, `Subcategories.csv`, `InventoryBalances.csv`, `InventoryMovements.csv`
   - Hệ thống tự động nhận diện từng bảng theo cấu trúc cột, gộp danh mục sản phẩm & tồn kho, làm sạch ngầm và nạp vào SQL Server `DW_RetailSales` theo mô hình **Star Schema (1 bảng Fact + 5 bảng Dimension, 100% từ 7 bảng nguồn)** khi nhấn **`Nạp dữ liệu vào kho`**:
     - **1 Fact:** `dbo.fact_sales`
     - **5 Dimensions:** `dbo.dim_date`, `dbo.dim_sku`, `dbo.dim_location`, `dbo.dim_channel`, `dbo.dim_promotion`
2. **Các lần mở app tiếp theo:**
   - Ứng dụng đọc trực tiếp dữ liệu đã lưu trong SQL Server `DW_RetailSales` (không cần nạp lại file CSV).
   - Có thể mở **SSMS** → kết nối `localhost` → `DW_RetailSales` → `Database Diagrams` để xem trực tiếp sơ đồ Star Schema 1 Fact – 5 Dimensions.

---

## 7. Xử lý nhanh lỗi thường gặp

| Tình huống | Cách xử lý |
| :--- | :--- |
| Báo không tìm thấy ODBC Driver | Cài *Microsoft ODBC Driver 17/18 for SQL Server* (Mục 2) rồi chạy lại app. |
| Báo `Server is not found or not accessible` | Mở **Services** (`services.msc`) kiểm tra dịch vụ `SQL Server (MSSQLSERVER)` đang *Running*; nếu dùng bản Express thì đặt `$env:SQLSERVER_HOST = ".\SQLEXPRESS"`. |
| Lệnh `streamlit` không nhận diện | Chạy thay thế bằng `python -m streamlit run app/app.py`. |
| Muốn đổi sang mô hình dự báo khác | Chép file `.joblib`/`.pkl` vào `app/models/` và đổi 2 dòng `ACTIVE_MODEL_FILENAME`, `ACTIVE_MODEL_DISPLAY_NAME` trong `app/config.py`. |
