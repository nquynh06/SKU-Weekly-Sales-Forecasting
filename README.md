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
| **Serve** | HGB đã lưu để suy luận; SQLite/CSV/Delta phục vụ BI gồm fact giao dịch, forecast, nhãn SKU–tuần và các dimension SKU, tuần, kênh, địa điểm, model, business segment; cung cấp KPI, dự báo và ngữ cảnh ABC/XYZ cho dashboard. |
| **Business users** | Nhóm bán hàng/lập kế hoạch, quản lý kho và phụ trách chất lượng dữ liệu sử dụng dashboard Streamlit để xem dự báo, KPI và tình trạng dữ liệu. |

### Lựa chọn kiến trúc: Delta

Chọn **Delta** vì đầu vào hiện tại là các snapshot CSV chạy theo lô (batch), cần lưu phiên bản, kiểm tra tính toàn vẹn và truy nguyên kết quả qua Bronze/Silver/Gold. Delta Lake cho phép lưu dữ liệu dạng Parquet cùng transaction log/version để đối soát các lần chạy và dùng chung dữ liệu cho pipeline ML lẫn BI.

Không chọn **Lambda** vì dự án chưa có yêu cầu duy trì đồng thời một nhánh batch và một nhánh streaming để hợp nhất kết quả. Không chọn **Kappa** vì nguồn hiện có không phải event stream và chưa có yêu cầu xử lý liên tục theo sự kiện. Đây là triển khai trên một máy; lựa chọn Delta mô tả định dạng/lớp lưu trữ đang dùng, không phải tuyên bố rằng hệ thống đã triển khai hạ tầng phân tán hoặc streaming.

## Quan hệ dữ liệu BI, khóa và KPI

![Sơ đồ star schema BI với đầy đủ thuộc tính](docs/bi_star_schema_attributes.svg)

Mở [sơ đồ SVG đầy đủ thuộc tính](docs/bi_star_schema_attributes.svg) để phóng to. Sơ đồ mô tả schema của completion release: star giao dịch chính `fact_weekly_sales` cùng hai fact bổ sung và `dim_business_segment` dùng cho view nghiệp vụ; toàn bộ thành phần được xuất thành bảng CSV/SQLite/Delta. Đây là **fact constellation** khi nhìn cả ba fact, còn `fact_weekly_sales` là star chính. Xem [quan hệ chi tiết các bảng nguồn](docs/data_relationship_diagram.md) để tra các quan hệ ứng viên giữa 27 CSV.

#### Grain, khóa và quan hệ trong sơ đồ

| Bảng | Grain / khóa logic | Vai trò và quan hệ |
|---|---|---|
| `fact_weekly_sales` | SKU × tuần × kênh × địa điểm; khóa ghép `SKU_ID, WeekStart, SalesChannelID, SalesLocationID` | Fact giao dịch; tham chiếu `dim_sku`, `dim_week`, `dim_channel`, `dim_location`. Measures: `gross_units`, `observed_revenue`, `lines`, `missing_revenue_lines`. |
| `fact_forecast` | SKU × tuần mục tiêu × model; khóa ghép `SKU_ID, WeekStart, model` | Fact dự báo/đánh giá; tham chiếu `dim_sku`, `dim_week`, `dim_model`. Có `WeeklyQuantity` (nhãn có thể NULL), `split`, `prediction`. |
| `fact_sku_week_labels` | SKU × tuần; khóa ghép `SKU_ID, WeekStart` | Fact nhãn, giữ `WeeklyQuantity` chưa xác minh là NULL; tham chiếu logic `dim_sku`, `dim_week`. |
| `dim_business_segment` | Một dòng / SKU; `SKU_ID` | Bảng ngữ cảnh ABC/XYZ, độ phủ và hành động tham khảo; được nối vào `vw_forecast_business` theo `SKU_ID`, không phải bảng doanh số. |

Các quan hệ dimension → fact là **1:n**. `dim_sku` làm phẳng thuộc tính SKU/sản phẩm/thương hiệu/ngành hàng; `dim_week` biểu diễn tuần; `dim_channel`, `dim_location` và `dim_model` mô tả các khóa tương ứng. Với các fact bổ sung, `SKU_ID` và `WeekStart` cùng tham chiếu các dimension dùng chung; sơ đồ không coi chúng là quan hệ fact-to-fact. Không join `fact_sku_week_labels` trực tiếp với `fact_weekly_sales` rồi cộng lượng bán: một nhãn SKU–tuần có thể lặp theo nhiều kênh/địa điểm.

Trong [mã tạo star schema](src/serving/serving.py), ETL kiểm tra khóa tham chiếu/grain và đối soát tổng `gross_units`; [completion release](src/serving/completion.py) bổ sung `fact_forecast`, `dim_model`, `dim_business_segment` và view `vw_forecast_business`. Khóa PK/FK trên sơ đồ là khóa logic được kiểm tra trong ETL; SQLite được nạp bằng `pandas.to_sql` nên chưa cưỡng chế constraint `FOREIGN KEY` vật lý.

### Cách lưu và kết nối dữ liệu

- Các CSV nguồn là file, **không tự khai báo khóa chính/khóa ngoại trong database**. Khóa như `SalesOrderID`, `SalesOrderLineID`, `SKU_ID`, `ProductID` là khóa nghiệp vụ/logic dùng để nối và kiểm tra.
- Luồng bán hàng nối `SalesOrders` với `SalesOrderLines` bằng `SalesOrderID`, nối `ProductVariants` bằng `SKU_ID`; `ProductVariants` nối `Products` bằng `ProductID`. Giao dịch hợp lệ được làm sạch rồi tổng hợp theo SKU–tuần.
- BI được xuất thành các bảng CSV, Delta và SQLite. `fact_weekly_sales` có grain `(SKU_ID, WeekStart, SalesChannelID, SalesLocationID)`; `fact_forecast` có grain `(SKU_ID, WeekStart, model)`; `fact_sku_week_labels` có grain `(SKU_ID, WeekStart)`.
- Các fact tham chiếu logic tới `dim_sku`, `dim_week`, `dim_channel`, `dim_location` và `dim_model` theo các khóa cùng tên. `dim_sku` đã làm phẳng thuộc tính sản phẩm/thương hiệu/ngành hàng; địa điểm online thiếu được biểu diễn bằng thành viên `__UNKNOWN__`.
- Pipeline kiểm tra giá trị khóa tham chiếu và grain của `fact_weekly_sales`, đồng thời đối soát tổng `gross_units` với giao dịch sạch. Các bảng SQLite hiện được nạp bằng `pandas.to_sql`, nên quan hệ là khóa logic được xác minh trong ETL, **chưa phải constraint `FOREIGN KEY` vật lý được SQLite cưỡng chế**. Các fact có grain khác nhau; không join fact với fact rồi cộng số liệu để tránh nhân bản.

### KPI trên dashboard

Tab **KPI kinh doanh** của `app/workflow_dashboard.py` trình bày năm KPI dưới dạng thẻ, có bộ lọc tuần/ngành hàng/kênh và biểu đồ theo tuần/ngành hàng. KPI được cập nhật sau mỗi lần chạy pipeline; đây không phải dashboard streaming thời gian thực.

| KPI | Công thức | Mục tiêu sử dụng / ngưỡng | Tần suất |
|---|---|---|---|
| **Sản phẩm bán (gross)** | `Σ gross_units` = `Σ Quantity` của giao dịch sạch | Theo dõi quy mô bán theo SKU/tuần/ngành/kênh và làm căn cứ tham khảo lập kế hoạch; không có target số lượng cố định trong cấu hình. Tổng fact phải đối soát bằng tổng giao dịch sạch. | Mỗi pipeline run; xem được theo tuần |
| **Doanh thu quan sát** | `Σ (Quantity × ActualSellingPrice)` trên giá hợp lệ, không âm | Theo dõi phần doanh thu tính được từ đơn giá có sẵn; không phải doanh thu thuần/lợi nhuận và không đặt target tiền tệ khi đơn vị tiền chưa được xác minh. | Mỗi pipeline run; lọc theo tuần/ngành/kênh |
| **SKU có bán** | `COUNT DISTINCT SKU_ID` trong các dòng bán đã lọc | Theo dõi độ rộng danh mục có phát sinh bán, hỗ trợ rà soát SKU/nhóm hàng; không có quota cố định. | Mỗi pipeline run; xem được theo tuần |
| **Dòng bán** | `Σ lines` = số dòng bán sạch được tổng hợp | Theo dõi hoạt động giao dịch và giúp diễn giải thay đổi sản lượng; không có target cố định. | Mỗi pipeline run; xem được theo tuần |
| **Độ phủ doanh thu** | `1 − Σ missing_revenue_lines / Σ lines` | Theo dõi mức đủ giá để tính doanh thu; hướng tới 100%, nhưng ngưỡng SLA cụ thể chưa được chủ nghiệp vụ xác nhận. Khi không có dòng bán, hiển thị `N/A`. | Mỗi pipeline run; lọc theo tuần/ngành/kênh |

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
.\.venv\Scripts\python.exe -m streamlit run app/workflow_dashboard.py
```

Đây là luồng cần dùng trên clone mới để xử lý dữ liệu và tạo release. Nó chạy ingest → Bronze/Silver/Gold → đo sáu chiều CLDL trên 27 bảng nguồn và ba lớp dữ liệu → preprocessing/enrichment → augmentation chỉ trên Train → so sánh MA4/RF/HGB/TabM trên hợp đồng đầu vào chung → stability ranking sáu rolling origin → refit champion HGB → tạo BI. Stability selection được bật mặc định; không cần thêm `--with-stability-selection`. Kết quả theo run lưu dưới `artifacts/`; dữ liệu lớp ổn định được tạo ở `data/bronze/current/`, `data/silver/current/`, `data/enrich/current/` và BI ở `data/serve/current/`. `--quick` chỉ dành smoke run, không phát hành champion.

### Luồng 2 — dùng release/model đã có để dựng hoặc kiểm chứng BI, không train lại

Chỉ dùng khi máy đã có release cùng các artifact và snapshot nguồn mà release tham chiếu:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.workflow complete-project
$release = (Get-Content artifacts/completed_project/latest.json | ConvertFrom-Json).run_dir
.\.venv\Scripts\python.exe -X utf8 -m src.workflow verify-project --run-dir "$release"
.\.venv\Scripts\python.exe -m streamlit run app/workflow_dashboard.py
```

Luồng này tái sử dụng champion đã chọn; không train, tune hay rank lại. Clone mới chỉ có code và 27 CSV raw chưa có các artifact cần thiết, nên phải chạy **Luồng 1** trước. Chạy Streamlit riêng chỉ mở các đầu ra BI sẵn có, không tự dựng dữ liệu hoặc model bị thiếu.

**Champion hiện hành:** HGB Stability sau augmentation Train-only, được chọn theo mean MAE qua sáu origin (5/6 lần thắng; mean MAE 2,5048, SD 0,0562). TabM vẫn được benchmark trên đầu vào chung nhưng không phải champion release hiện hành. Test đã được xem trong phân tích trước, nên kết quả Test chỉ là hồi cứu.

Luồng 1 tự lưu báo cáo phép đo sáu chiều cho Bronze, Silver, Gold và các bảng Bronze nguồn trong `artifacts/quality_assessment/`; không cần notebook hoặc lệnh đo riêng để hoàn tất pipeline. Accuracy đối chiếu với InventoryMovements liên kết; Timeliness so mốc event của từng lớp với cùng cutoff. Đây là phép so sánh snapshot, không phải xác nhận độc lập hoặc SLA nhận dữ liệu lịch sử. AccTEMPO là phép đo bổ sung cho tác vụ phân loại ba mức, không áp dụng cho hồi quy doanh số và không tham gia xếp hạng champion. Xem [báo cáo evidence](docs/evidence_extension_results.md).
## Demo nạp dữ liệu → xử lý → dự báo → giải thích

Với clone mới, chạy Luồng 1 để tạo release; nếu release và artifact đã có, có thể dùng Luồng 2. Sau đó mở dashboard, chọn **Dự báo H=1 → Giao dịch gốc**. Đây là demo suy luận bằng model đã lưu; không train lại trong lúc demo.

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
