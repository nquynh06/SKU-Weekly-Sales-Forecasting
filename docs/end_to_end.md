# Chạy toàn bộ đồ án SKU–Weekly Sales Forecasting

Workflow mới nằm trong `src/workflow/`, tái sử dụng trực tiếp bộ làm sạch, kiểm toán vòng đời SKU và dựng nhãn của repo. Các pipeline riêng và notebook cũ vẫn có thể chạy độc lập. Dashboard của workflow mới là `app/workflow_dashboard.py`; `app/app.py` là demo cũ với hợp đồng model khác.

## Lệnh chạy trên Windows PowerShell

Chạy từ thư mục gốc repo, với một snapshot chứa 27 CSV tại `data/raw/`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m src.workflow run
.\.venv\Scripts\python.exe -m streamlit run app/workflow_dashboard.py
```

Nếu `.venv` đã có thì bỏ dòng tạo môi trường. Không cần kích hoạt môi trường hoặc đổi execution policy. Mở địa chỉ Streamlit in trên terminal, thường là `http://localhost:8501`. Pipeline chạy đầy đủ ba ứng viên RF và ba ứng viên HGB cho mỗi nhóm đặc trưng. `--quick` chỉ là smoke test với ít ứng viên, không dùng cho kết quả cuối. Để ghim các phiên bản lõi đúng với môi trường đã kiểm chứng, thay requirements bằng `requirements-workflow.lock.txt` ở lệnh cài đặt (Python 3.10 được dùng khi kiểm tra).

```powershell
# Snapshot ở nơi khác
.\.venv\Scripts\python.exe -X utf8 -m src.workflow run --raw-dir "D:\dataset\btech" --output-dir artifacts/end_to_end

# Lấy đường dẫn lần chạy thành công gần nhất
$run = (Get-Content artifacts/end_to_end/latest.json | ConvertFrom-Json).run_dir

# Kiểm tra checksum, Delta, nhãn, chia thời gian, mẫu chấm chung và tổng BI
.\.venv\Scripts\python.exe -X utf8 -m src.workflow verify --run-dir "$run"

# Nạp model đã lưu để dự báo tuần kế tiếp của snapshot
.\.venv\Scripts\python.exe -X utf8 -m src.workflow predict --run-dir "$run" --output artifacts/forecast.csv

# Dùng lịch sử SKU-tuần mới: SKU_ID,WeekStart,WeeklyQuantity
.\.venv\Scripts\python.exe -X utf8 -m src.workflow predict --run-dir "$run" --history "D:\dataset\weekly_history.csv" --output artifacts/new_forecast.csv

# Demo giao dịch gốc: cùng bộ làm sạch, tổng hợp và transformer lúc train
.\.venv\Scripts\python.exe -X utf8 -m src.workflow predict --run-dir "$run" --raw-dir data/raw --closed-through-week 2025-12-22 --output artifacts/raw_demo_forecast.csv

# Kiểm thử các hợp đồng quan trọng
.\.venv\Scripts\python.exe -m pytest tests/test_workflow.py history/legacy_models/MA4/tests -q

# Notebook đọc kết quả đã chạy; không tự huấn luyện lại
.\.venv\Scripts\python.exe -m jupyter notebook notebooks/04_end_to_end_measurement.ipynb
```

Lịch sử mới phải bắt đầu vào thứ Hai, khóa SKU–tuần duy nhất, Quantity không âm. Tuần trống được thêm vào lịch với nhãn thiếu. Cần ít nhất hai tuần lịch sử đã đóng; mô hình chỉ dự báo SKU có ít nhất một lượng bán đã biết trong 13 tuần trước. Tuần dự báo phải sau mốc dữ liệu model đã fit. Đây là H=1 cuốn chiếu: quan sát tuần trước có thể trở thành lịch sử cho tuần sau. Không phải dự báo cùng lúc toàn bộ 20 tuần từ một mốc.

Dashboard nhận cả lịch sử SKU–tuần lẫn hai bảng giao dịch gốc. Với giao dịch, khai báo thứ Hai của tuần cuối đã chốt dữ liệu; cùng hàm làm sạch và cách dựng nhãn quan sát được dùng trước suy luận. CLI xuất thêm `.excluded.csv` và `.cleaning.csv` cho lần demo này. Bộ dữ liệu đến sau cutoff không tham gia lịch sử dự báo.

Nhật ký terminal của mỗi run được lưu ở `artifacts/end_to_end/logs/<run_id>.log`; đường dẫn cũng có trong manifest. Nếu mã xử lý thay đổi khi pipeline còn chạy, run dừng và yêu cầu chạy lại để tránh gắn sai checksum mã nguồn với kết quả.

## Bài toán theo 5 thành phần

| Thành phần | Định nghĩa |
|---|---|
| **Cho trước** | Bộ **27 file CSV nguồn** về giao dịch bán hàng, danh mục SKU và dữ liệu liên quan, được dùng làm đầu vào cho một lần chạy; chỉ dùng dữ liệu đến tuần cuối đã đóng tại thời điểm lập dự báo. Mục tiêu là dự báo theo từng cặp SKU–tuần, không phải dự báo tổng doanh thu. |
| **Cần tìm** | Với mỗi SKU đủ điều kiện dự báo, ước lượng tổng số đơn vị bán qua đơn hoàn tất trong tuần kế tiếp (horizon H=1). |
| **Đầu vào** | Lịch tuần của từng SKU; lượng bán đã biết trong các tuần trước; đặc trưng trễ/tổng hợp quá khứ, lịch tuần và metadata SKU. Các đặc trưng phân cụm, ngoại lệ, peer và tồn kho chỉ được dùng nếu được tạo từ thông tin có sẵn trước tuần mục tiêu. |
| **Đầu ra** | Một dự báo không âm `ŷ(SKU_ID, WeekStart)` cho từng SKU–tuần đủ điều kiện; kèm đánh giá MAE/RMSE/WAPE, độ phủ, so sánh mô hình và các KPI/chất lượng dữ liệu phục vụ người dùng bán hàng, kho và quản lý chất lượng. |
| **Ràng buộc** | Khóa duy nhất `(SKU_ID, WeekStart)` và tuần bắt đầu thứ Hai; chia Train/Validation/Test theo thời gian; fit phép biến đổi trên Train và chọn cấu hình bằng Validation; không dùng dữ liệu hoặc nhãn của tuần mục tiêu hay dữ liệu tương lai. Chỉ nhãn đã biết mới được dùng để fit/chấm: tuần không có giao dịch chỉ là `0` khi có bằng chứng SKU hoạt động, log tuần đầy đủ và được duyệt; nếu chưa xác minh thì giữ `NULL`, không coi là zero. Ước lượng lịch sử chỉ được dùng làm feature, không thay ground truth. Mọi phép tăng cường bằng cách scale lượng bán là dữ liệu tổng hợp, chỉ được thêm vào Train và phải báo cáo tách biệt; không được trình bày như quan sát mới từ nguồn. |

Loại bài toán: hồi quy chuỗi thời gian có giám sát, một mô hình toàn cục cho nhiều SKU. Người dùng: người phụ trách bán hàng, kho và chất lượng dữ liệu. Quyết định được hỗ trợ: ưu tiên bổ sung hàng và điều tra sai lệch dữ liệu. Lượng bán gross không trừ trả hàng, không phải doanh thu và chưa phải nhu cầu không bị giới hạn bởi tồn kho. Nguồn là 27 file CSV có cấu trúc; không khẳng định có dữ liệu phi cấu trúc khi nguồn không có.

Với dữ liệu giao dịch sạch `Q`, nhãn quan sát cho SKU `s` và tuần `t` là
`y(s,t) = Σ Quantity` trên các dòng bán hợp lệ thuộc đơn hoàn tất trong tuần đó.
Định nghĩa này đo **lượng bán ghi nhận**, không suy ra nhu cầu tiềm ẩn khi hết hàng.
Script `scripts/run_sales_scale_augmentation.py` là thí nghiệm tăng cường có kiểm
soát cho HGB: tạo một bản sao tổng hợp của từng dòng Train với hệ số nhân nhất
quán theo SKU, rồi so sánh với baseline qua nhiều seed. Nó không thay đổi ground
truth gốc và không đưa dòng Validation/Test vào fit; kết quả của thí nghiệm không
được xem là dữ liệu bán hàng mới hoặc bằng chứng xác minh các nhãn `NULL`/zero.

## Bảy thành phần và lựa chọn Delta

```mermaid
flowchart LR
    A[1. Sources: 27 CSV] --> B[2. Ingest: snapshot + SHA256]
    B --> C[3. Delta Bronze]
    C --> D[4. Process: EDA, clean, quarantine, join, SKU-week]
    D --> E[Delta Silver + chronological train/validation/test]
    E --> F[5. Enrich: causal history + clustering + outlier flags]
    F --> G[Delta Gold]
    G --> H[6. Serve: star schema + saved models]
    H --> I[7. Business users: Streamlit]
    E --> J[RAW: MA4, RF, HGB, TabM]
    G --> K[ENRICHED: RF, HGB, TabM; MA4 shared]
    E --> R[Research: causal gaps, peers, inventory, frozen recovery]
    R --> RG[Delta Gold RECOVERED]
    RG --> RS[Delta Serve + saved models + live source inference]
    RS --> I
    RG --> O[Group monitoring + business scenarios + evidence status]
    O --> I
    J --> L[Validation tuning then locked test comparison]
    K --> L
    RG --> L
    L --> I
```

Delta phù hợp nguồn batch, snapshot có thể tái lập, cần truy nguyên phiên bản và dùng chung bảng cho ML/BI. Dùng Delta Lake thật bằng `deltalake`/delta-rs, có Parquet và `_delta_log`; không mô phỏng Delta bằng CSV. Không chọn Lambda vì chưa có nhu cầu hai nhánh stream/batch; không chọn Kappa vì nguồn không phải event stream. Thực thi một máy bằng pandas + scikit-learn, lưu trữ Delta; chưa chứng minh hiệu năng hệ phân tán hay triển khai streaming. Mỗi run tạo một snapshot độc lập; version Delta và bảng của run được ghi trong `reports/delta_tables.csv`.

Nhánh RECOVERED đã được khép qua `complete-project` với Delta Gold/Serve, model đóng gói, inference từ nguồn mới, monitoring theo nhóm và kịch bản nghiệp vụ. Xem [hướng dẫn hoàn thiện](completed_project_guide.md), [nguồn quy ước nghiệp vụ](business_standards_sources.md) và [bảng năm tiêu chí bổ sung](additional_algorithm_criteria.md).

## Đối chiếu yêu cầu giảng viên

| Yêu cầu | Cài đặt và minh chứng trong thư mục run |
|---|---|
| Hiểu nguồn, phân loại, từ điển | `reports/source_inventory.csv`, `reports/data_dictionary.csv`, snapshot và SHA256 cho toàn bộ nguồn; mô tả trường được suy luận từ tên, cần data owner xác nhận nghĩa mơ hồ/đơn vị |
| EDA ≥5 biểu đồ, nhận định nghiệp vụ | 10 hình PNG trong `figures/`; nhận định trong `figures/interpretations.csv` |
| Kế hoạch phát hiện → hành động → lý do | Bảng xử lý dưới đây; `reports/excluded_sales_lines.csv`, báo cáo vòng đời và cleaning |
| Sáu khía cạnh ở đúng grain | Pipeline lưu `quality_measurements.csv`; chạy thêm `scripts/measure_six_dimensions.py` để đo cùng sáu rule SKU–tuần trên Bronze/Silver/Gold và đo applicable rules cho 27 Bronze source tables. Report immutable: `artifacts/quality_assessment/<run_id>/REPORT.md`; NA dimension có status/lý do thay vì bỏ dòng. Accuracy là mức khớp với InventoryMovements liên kết; Timeliness là freshness theo tuần event tới cutoff chung. Đây là so sánh lớp dữ liệu, không phải audit ngoài hay SLA arrival lịch sử. |
| Đo trước/sau cùng thước đo | `quality_before_after.csv`: cùng rule, bảng và grain giao dịch; công bố cả mẫu số trước/sau |
| Theo phiên bản và thời gian | `quality_history.csv` ở thư mục cha, `quality_by_week.csv` về độ phủ nhãn và `quality_dimensions_by_week.csv` theo tuần × layer × dimension; Delta version và manifest theo run |
| Phân cụm + ngoại lai | MiniBatchKMeans chọn K bằng silhouette Train; IsolationForest fit Train; `clustering_search.csv`, `cluster_profiles.csv`, `outliers.csv` và hình phân cụm |
| Nội bộ, bên ngoài, trực quan, nghiệp vụ | Silhouette; purity/entropy/ARI với volume-bin Train làm **proxy**, chưa có nhãn phân khúc độc lập; hình và profile cụm để phân tích nghiệp vụ |
| Raw so với Raw+Enriched | `models/comparison.csv`; `enrichment_effect.csv` có delta MAE và CI bootstrap theo tuần trên cùng mẫu |
| ≥3 phương pháp gồm baseline | MA4, RandomForest, HistGradientBoosting, TabM chính thức; ba mô hình học chạy cả RAW và ENRICHED, MA4 dùng chung |
| Tuning và nhật ký | `validation_search.json`, `locked_selection.json`, manifest, thời gian fit, seed và phiên bản thư viện |
| Đánh giá, độ ổn định, mẫu sai | MAE chính, RMSE, WAPE, bias, độ phủ; `metrics_by_week.csv`, `metrics_by_sku.csv`, `largest_errors.csv`, CI tác động enrichment |
| Serve + dashboard + demo | Delta serve, SQLite, CSV star schema; model `.joblib`; suy luận dùng đúng cùng mã và transformer như train |
| Monitoring + failure modes | PSI với bin từ Train, tỷ lệ thiếu và MAE tuần; `drift_by_week.csv`, `performance_monitoring.csv`; quy trình vận hành phía dưới |

`RAW` trong thí nghiệm nghĩa là **đặc trưng cơ sở trên dữ liệu đã làm sạch**, không phải giao dịch bẩn: lag 1–4, sin/cos tuần, tháng. `ENRICHED` thêm mean/std quá khứ, số nhãn biết trong 13 tuần, xu hướng, tỷ lệ zero đã biết, one-hot cụm, anomaly score và outlier flag. Hai nhánh dùng cùng nhãn và cùng điều kiện đủ lịch sử. Không dùng label_status hoặc cờ kiểm toán tuần mục tiêu làm đặc trưng. Xóa nhãn chưa biết chỉ ở bước fit/score, không xóa tuần khỏi lịch tạo lag.

## Quy tắc xử lý và chất lượng

| Phát hiện | Hành động | Lý do |
|---|---|---|
| Dòng nguồn trùng hoàn toàn | Bỏ bản dư trước join, ghi số lượng và bản bị loại | Tránh nhân giao dịch |
| Cùng ID nhưng nội dung mâu thuẫn | Quarantine giao dịch; dừng nếu dimension BI không thể xác định khóa | Không chọn tùy ý một bản |
| Đơn cancelled / trạng thái không nhận diện | Loại khỏi mục tiêu completed; xuất reason | Đúng định nghĩa lượng bán |
| Thiếu khóa, ngày lỗi, Quantity ≤0 | Quarantine có lý do, đối soát input = retained + excluded | Không tạo nhãn không đáng tin |
| Giá 0 / thiếu cost / thiếu promotion | Giữ giao dịch, gắn cờ; revenue chỉ cộng giá hợp lệ | Không nhầm NULL tùy chọn với lỗi làm mất lượng bán |
| Kênh online thiếu cửa hàng vật lý | Dimension `__UNKNOWN__` có tên rõ ràng | Không làm mất doanh số online khi join BI |
| Không thấy bán trong một tuần | Giữ NA, chỉ zero khi có xác minh hoạt động SKU + log đủ + cho phép zero | Vắng giao dịch chưa chứng minh không bán |
| Đặc trưng quá khứ thiếu | Median imputer, cờ thiếu, chỉ fit Train khi tuning; refit Train+Validation sau khóa | Không học từ tương lai |
| Lượng bán bất thường | IsolationForest cho anomaly flag, giữ nhãn | Đỉnh bán hàng hợp lệ không tự động là dữ liệu lỗi |
| Product active dates mâu thuẫn giao dịch | Xuất lifecycle audit, giữ bằng chứng quan sát và giới hạn kết luận | Metadata product chưa chứng minh lịch bán của từng SKU |

Completeness = ô bắt buộc có giá trị / tổng ô bắt buộc. Uniqueness = 1 − số khóa trùng dư / số dòng. Validity = dòng qua domain rule / số dòng. Consistency = giá trị target của lớp khớp Silver trên khóa SKU–tuần chung. Accuracy = giá trị target khớp tham chiếu InventoryMovements đã liên kết trên phần có tham chiếu; đây là kiểm tra tham chiếu trong nguồn dữ liệu, không phải audit bên ngoài. Timeliness = tuần event mới nhất có dữ liệu đã biết đạt cutoff chung của panel; so độ freshness giữa lớp, không đo SLA đến hệ thống. Không thay NA bằng 1 để tạo điểm chất lượng hoàn hảo.

`quality_dimensions_by_week.csv` có một dòng cho mỗi tuần × layer × chiều trong pipeline chính. Báo cáo so sánh Bronze/Silver/Gold dùng đúng cùng cohort SKU–tuần, cùng trường, mẫu số và cutoff. Nhãn NA không bị tính là Quantity hợp lệ hoặc sai; mỗi score đi kèm trạng thái và mẫu số.

Đo lại trên dữ liệu giữ lại có thể cải thiện tỷ lệ nhưng làm giảm số dòng: luôn đọc `excluded_sales_lines.csv` và denominator. Không so completeness giao dịch Bronze với completeness đặc trưng Gold như thể cùng grain. Không tăng cường nhãn giả cho chuỗi thời gian. Có thể bổ sung bằng chứng zero bằng quy trình review hiện có trong `src/quality/`; pipeline mặc định giữ đúng dữ liệu chưa xác minh.

## Chia dữ liệu, tuning và chấm điểm

Mặc định trong `configs/end_to_end.json`: 130 tuần 03/07/2023–22/12/2025; Train đến 24/03/2025; Validation 31/03–04/08/2025; Test 11/08–22/12/2025. Các mốc là tuần mục tiêu. Lưu bản chia riêng trong `splits/`. Ground truth được dựng lại từ nguồn, không lấy nhãn từ dự báo của mô hình.

MiniBatchKMeans, scaler, median cho enrichment và IsolationForest chỉ fit Train rồi đóng băng. Các imputer trong RF/HGB/TabM fit Train ở bước tuning. Bốn mô hình MA4/RF/HGB/TabM dùng cùng temporal splits, feature contract và cohort so sánh trong bước benchmark; Validation MAE dùng để chọn siêu tham số bên trong từng phương pháp. MA4 là baseline cố định. Bảng benchmark RAW/ENRICHED mô tả hiệu quả từng phương pháp và không tự quyết định champion triển khai. Champion của full pipeline được chọn riêng bằng stability selection: sáu rolling origins trước Test, tối thiểu mean MAE và tie-break theo SD. Sau khi khóa family/config, HGB được refit trên Train+Validation của shared 190-feature RECOVERED contract. SKU-scale augmentation chỉ được áp dụng cho bản sao các dòng Train đã biết nhãn, không đổi Validation/Test hoặc nhãn NULL. HGB tắt random early-stopping. Test không tham gia chọn K, candidate, family hoặc champion; historical Test đã được xem trong phân tích trước nên chỉ là bằng chứng hồi cứu.

MA4 cần cả bốn tuần trước đã biết; RF/HGB/TabM cần ít nhất một nhãn đã biết trong 13 tuần trước. Do đó báo cả own coverage và common intersection của **cả bảy cột dự báo** ở run mới (run lịch sử trước tích hợp TabM có năm cột). Bảng common là so sánh chính. Nhãn test đã từng được khảo sát trong repo nên không gọi đây là blind holdout.

Với e=ŷ−y: MAE=mean(|e|), RMSE=sqrt(mean(e²)), WAPE=100×Σ|e|/Σ|y|, bias=mean(e). WAPE để NA khi Σ|y|=0. Mục tiêu demo đề xuất trước chạy: WAPE ≤40% và coverage ≥80% trên nhãn đã biết của champion, lưu ở `acceptance.json`; đây là ngưỡng đồ án cần thẩm định nghiệp vụ, không phải cam kết triển khai. Đánh giá acceptance không đổi champion bằng Test. Delta MAE âm mới cho thấy enrichment giảm lỗi; CI cắt 0 thì chưa đủ bằng chứng cải thiện ổn định.

## Thuật toán theo năm tiêu chí

| Phương pháp | Thời gian thực thi/độ phức tạp | Loại | Ý tưởng | Ưu điểm | Nhược điểm |
|---|---|---|---|---|---|
| MA4 | O(N), không có fit | Baseline thống kê, H=1 | Trung bình đúng 4 tuần trước | Dễ diễn giải | Mất dự báo khi lịch sử thiếu; không học quan hệ chéo |
| RF | Xấp xỉ O(T·N log N·F); ghi thời gian candidate | Supervised regression ensemble | Bagging cây ngẫu nhiên | Quan hệ phi tuyến, bền với scale | Tốn RAM/CPU, hạn chế ngoại suy |
| HGB | Xấp xỉ O(I·N·F) sau binning; ghi thời gian candidate | Supervised boosting regression | Cộng cây giảm residual loss | Nhanh với bảng số, regularization | Nhạy cấu hình, khó ngoại suy |
| TabM (thư viện chính thức) | Chi phí thực nghiệm theo epoch, số dòng và độ rộng đầu vào; thời gian/siêu tham số lưu theo candidate | Deep tabular regression | Học quan hệ phi tuyến bằng mô hình neural tabular | Đối chứng neural dùng cùng split và đặc trưng với RF/HGB | Tốn tài nguyên huấn luyện; trên snapshot hiện tại không vượt HGB |
| MiniBatchKMeans | O(I·batch·K·F), silhouette sample ≤2000 | Unsupervised clustering | Tối thiểu hóa khoảng cách tới tâm | Mở rộng tốt, profile rõ | Giả định cụm gần cầu, nhạy scale và K |
| IsolationForest | O(T·ψ log ψ), subsample mặc định | Unsupervised anomaly detection | Điểm cô lập bằng cây ngẫu nhiên | Giữ được peak và chỉ gắn cờ | Contamination là giả định, không chứng minh lỗi dữ liệu |

Không dùng semi-supervised, reinforcement hay transfer learning vì không có thành phần tương ứng trong triển khai. TabM hiện dùng thư viện chính thức, chung đầu vào với RF/HGB và đã tích hợp vào pipeline mặc định. Mã standalone cũ chỉ chạy khi yêu cầu rõ `--legacy-standalone`. Xem [hướng dẫn TabM](tabm_shared_pipeline.md) và [kết quả bốn mô hình](four_models_results.md); việc dùng kiến trúc từ nghiên cứu không bảo đảm vượt mô hình cây trên dữ liệu này.

## Star schema và KPI

`fact_weekly_sales`: một dòng `(SKU_ID, WeekStart, SalesChannelID, SalesLocationID)`, gross_units, observed_revenue, lines, missing_revenue_lines. Các chiều: `dim_sku` (product, brand, category), `dim_week`, `dim_channel`, `dim_location`. `fact_forecast`: một dòng SKU–tuần–model và split; `dim_model`. `fact_sku_week_labels`: một dòng SKU–tuần, giữ NA. Không join nhãn SKU–tuần trực tiếp vào nhiều channel rồi cộng nhãn. Kiểm tra FK, khóa fact và tổng Quantity trước khi xuất.

| KPI | Công thức | Mục tiêu / quyết định | Cập nhật |
|---|---|---|---|
| Gross units | ΣQuantity completed | Quy mô bán, ưu tiên cung ứng | Mỗi pipeline run / hàng tuần |
| Doanh thu quan sát | ΣQuantity×giá thực hợp lệ | Phân tích cơ cấu bán, đọc cùng coverage | Mỗi run |
| SKU có bán | count distinct SKU | Độ rộng danh mục bán | Mỗi run |
| Số dòng bán | count sales line | Khối lượng giao dịch | Mỗi run |
| Độ phủ doanh thu | 1−dòng thiếu doanh thu/tổng dòng | Kiểm tra độ tin cậy KPI doanh thu | Mỗi run |

Dashboard còn hiển thị MAE/WAPE, coverage nhãn và cảnh báo như chỉ số mô hình/chất lượng. Không báo doanh thu là lợi nhuận hoặc áp đơn vị tiền chưa được xác minh từ nguồn.

## AccTEMPO

Nguồn phương pháp: [TEMPO-DQ, Nguyen et al., DOI 10.1016/j.ipm.2026.105175](https://doi.org/10.1016/j.ipm.2026.105175), mục 5.2, công thức (5)–(7). M3 = S_perf^0.6 × S_san^0.4; S_perf là trung bình nhân MacroF1, BalancedAccuracy, (MCC+1)/2, (Kappa+1)/2; S_san là trung bình nhân sáu sanity factors. M2 tổng hợp mô hình theo phase và M1 tổng hợp phase. Module triển khai M1/M2/M3 với trọng số đều, kiểm tra cùng đủ model×phase cho mọi variant.

Bài toán chính là hồi quy nên `reports/acctempo_status.json` ghi **không áp dụng trực tiếp**, value=null. Không gọi trung bình sáu chiều DQ hay 1−WAPE là AccTEMPO. Tài liệu giảng viên chụp khuyến khích bổ sung chỉ số này; việc hiện thực nguyên bản cho bài toán phân loại phụ cần nhãn lớp và sáu sanity factors được đo theo phương pháp. Khi có bằng chứng phù hợp:

```powershell
.\.venv\Scripts\python.exe -m src.workflow acctempo --evidence measured_multiclass_factors.csv --output-dir artifacts/acctempo
```

Schema evidence: `variant,model,phase,macro_f1,balanced_accuracy,mcc,kappa,s_nan,s_maj_jsd,s_ent,s_drift,s_eff,s_leak`. Các giá trị là số đo, không tự điền 1 vào factor chưa có. Các hàm và kiểm thử có sẵn; pipeline hồi quy không tạo số minh họa để đưa vào báo cáo thực nghiệm.

## Giám sát, lỗi và tái huấn luyện

Tần suất đề xuất: sau khi chốt dữ liệu mỗi tuần. Run lưu PSI của từng đặc trưng RAW so với Train (bin quantile đóng băng; có bin ngoài miền và xử lý cột hằng), tỷ lệ thiếu theo tuần, MAE tuần so với MAE Validation. Ngưỡng mặc định: PSI >0,25, thiếu >20%, MAE >1,25 lần tham chiếu. Biến lịch có mùa vụ nên PSI cao cần phân tích ngữ cảnh, không tự kết luận drift gây giảm chất lượng.

| Chế độ lỗi | Tín hiệu | Khắc phục |
|---|---|---|
| Rò rỉ thời gian | Target/future perturbation test; feature allowlist | Chỉ dùng t−1 trở về trước; khóa các phép fit theo split |
| Nhãn lịch sử chưa sẵn có ở origin | Không có timestamp hoàn tất/arrival | Thu thập log availability; hiện đánh giá ghi rõ giả định |
| Thiếu dữ liệu | DQ coverage, missing_rate, prediction reason | Kiểm tra snapshot/log; giữ NA; không tự gán zero |
| Lệch nguồn/khóa | Reconciliation, FK, hash/schema failures | Dừng run, sửa nguồn hoặc hợp đồng trước khi xuất mới |
| Drift / mùa vụ | PSI, MAE theo tuần, lỗi SKU | Rà soát nguồn và danh mục; nếu đủ nhãn mới, chạy challenger với split thời gian mới |
| Nhiễu / đỉnh bán | Isolation score, worst errors | Điều tra giao dịch; chỉ sửa/xóa khi có bằng chứng |
| Phân bố mất cân bằng | Chênh độ phủ, profile cụm, MAE mỗi SKU | Đánh giá phân đoạn, tránh chỉ nhìn tổng lỗi của SKU bán nhiều |

Chính sách đề xuất: review hàng tuần, tái huấn luyện định kỳ hàng tháng hoặc sau cảnh báo kéo dài hai tuần với đủ nhãn. Champion/challenger dùng mốc validation mới; chỉ thay model sau khi so sánh cùng mẫu và duyệt kết quả. Workflow cung cấp lệnh chạy lại và artifact theo run; không có scheduler hoặc tự thay model trên hệ thống thật. Lỗi run giữ manifest failed; `latest.json` chỉ trỏ lần hoàn tất và verify thành công.

## Hồ sơ đầu ra

Phần nghiên cứu bổ sung cho tuần thiếu chạy bằng `python -m src.workflow experiment`, hoặc dùng `python -m src.workflow run --with-experiments` để chạy từ nguồn thô. Xem [thiết kế thí nghiệm](missing_weeks_experiments.md) và [kết quả đã đo](missing_weeks_results.md). Dashboard có thêm tab **Thí nghiệm tuần thiếu**, và notebook 05 tính lại các kết quả từ artifact.

`artifacts/end_to_end/<run_id>/` có snapshot gốc, Delta, split, models, serve, reports, figures, manifest và verification. `latest.json` là con trỏ run thành công gần nhất. Chỉ các báo cáo tĩnh dưới `artifacts/**/reports/` được chia sẻ qua Git LFS; model, snapshot, con trỏ run và dữ liệu Bronze/Silver/Enrich không được commit. Vì vậy báo cáo có thể đọc sau clone, còn muốn chạy dashboard/inference hoặc tái tạo kết quả thì cần khôi phục `data/raw/` và chạy pipeline. Xem [chính sách lưu báo cáo](artifact_storage.md). Checksum giúp phát hiện thay đổi đầu ra; chạy lại trên snapshot giống nhau với cùng thư viện/seed giữ được logic thí nghiệm, không cam kết bitwise PNG/model trên mọi nền tảng. Notebook đọc kết quả run và xuất bảng đo bổ sung để dùng báo cáo.
