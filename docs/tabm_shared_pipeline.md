# TabM trong pipeline bốn mô hình dùng chung dữ liệu

Entry point mặc định dùng **thư viện TabM chính thức `tabm==0.0.3`**. Mã adapter ở `src/modeling/tabm_adapter.py`; không dùng mạng tự viết của pipeline standalone cũ trong benchmark này.

## Chạy

Tại thư mục gốc repo, dùng Python 3.10 trong `.venv`. Máy hiện tại đã cài và kiểm tra Torch CPU. Khi tạo môi trường mới, cài lần lượt:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-workflow.lock.txt
```

Từ 27 CSV trong `data/raw`, chạy đầy đủ Bronze → Silver → enrichment → bốn mô hình → Gold/BI/monitoring:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.workflow run
```

Chạy thêm toàn bộ thí nghiệm tuần thiếu và TabM trên bộ đặc trưng phục hồi:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.workflow run --with-experiments
```

Nếu đã có baseline và nghiên cứu được kiểm chứng, tái sử dụng RF/HGB đã lưu, huấn luyện TabM và đo cả bốn mô hình:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.workflow complete-tabm
.\.venv\Scripts\python.exe -m streamlit run app/workflow_dashboard.py
```

`complete-tabm` đọc hai con trỏ `artifacts/end_to_end/latest.json` và `artifacts/missing_weeks/latest.json`; hai run phải cùng lineage. Có thể truyền `--baseline-run PATH --research-run PATH`. Dùng `--baseline-only` nếu chỉ cần RAW/ENRICHED. `--quick` chỉ kiểm tra luồng với hai epoch, không dùng kết luận thực nghiệm. `history/legacy_models/TabM/run_tabm.py` và launcher local mặc định chuyển sang entry point chung; `--legacy-standalone` mới chạy mã cũ.

## Đầu vào thống nhất

Mỗi trường hợp RAW, ENRICHED, RESEARCH_RECOVERED có một bảng SKU–tuần và một danh sách cột có thứ tự. RF/HGB/TabM nhận **cùng hàng, cùng nhãn, cùng giá trị đặc trưng trước tiền xử lý riêng của mô hình**. RAW có 7 cột, ENRICHED có 17 cột, bộ RECOVERED của run nghiên cứu hiện tại có 190 cột.

- Train đến 2025-03-24; Validation đến 2025-08-04; Test từ 2025-08-11 đến 2025-12-22. Dự báo H=1 với lịch sử đến t−1, đánh giá cuốn chiếu một bước.
- Điều kiện học: nhãn được biết và ít nhất một nhãn được biết trong 13 tuần lịch trước. TabM không chia tập hay loại warm-up riêng.
- Tuần không có giao dịch chưa được xác minh vẫn giữ NA; không biến thành zero, không dùng nhãn bù để chấm điểm.
- MA4 dùng bốn lag trên cùng lịch và cùng nhãn. `common_with_ma4` chấm bốn mô hình trên cùng 10.662 dòng Test; `common_learned` chấm RF/HGB/TabM trên cùng 12.320 dòng. `own` chỉ phục vụ kiểm tra độ phủ.
- `shared_input_contract.json` lưu SHA-256 của khóa, nhãn và ma trận X từng split; verification tính lại từ parquet, đối chiếu nhãn gốc và chạy lại dự báo RF/HGB từ model nguồn.

TabM dùng imputer trung vị + cờ thiếu và StandardScaler fit trên Train trong tìm cấu hình; refit Train+Validation sau khi khóa cấu hình. Cây có tiền xử lý phù hợp riêng. Mọi phương pháp đều có thể tận dụng cùng thông tin đầu vào, dù tensor sau tiền xử lý khác nhau.

## Huấn luyện và kiểm chứng

`configs/tabm_shared.json` khai báo ba cấu hình CPU: hai cấu hình log1p/SmoothL1, một cấu hình quantity/MAE; k=8 hoặc 16, width=64 hoặc 96, hai block. Mỗi cấu hình tối đa 40 epoch, patience 8, seed 317. Tối ưu trung bình loss của từng thành viên; dự báo là trung bình thành viên trên thang số lượng không âm. Độ lệch chuẩn giữa thành viên chỉ là độ phân tán, không phải khoảng dự báo được hiệu chỉnh.

Chọn cấu hình và epoch bằng MAE Validation; lưu `locked_tabm.json` trước dự báo Test; refit Train+Validation với số epoch cố định. Không chọn mô hình bằng điểm Test. So sánh trên Test hiện tại mang tính mô tả vì dữ liệu đã được khảo sát trong các vòng trước; cần giai đoạn tương lai mới để xác nhận ngoài mẫu độc lập.

Mỗi run `artifacts/four_models/<run_id>` lưu cấu hình, đường học, model, đầu vào chung, dự báo, metric, forecast tuần sau snapshot, manifest và checksum. Các run trước được giữ nguyên. Kiểm chứng:

```powershell
$tabmRun = (Get-Content artifacts/four_models/latest.json | ConvertFrom-Json).run_dir
.\.venv\Scripts\python.exe -m src.workflow verify-four-models --run-dir $tabmRun
```

Xem [kết quả đã đo](four_models_results.md) và [notebook tính lại kết quả](../notebooks/06_four_models_shared_input.ipynb). Dashboard có mục so sánh bốn mô hình trong tab mô hình, cho chọn bộ đặc trưng và cohort.

Nguồn: [mã và hướng dẫn chính thức TabM](https://github.com/yandex-research/tabm), [gói TabM 0.0.3](https://pypi.org/project/tabm/0.0.3/). Chạy được kiến trúc chính thức không đồng nghĩa tái lập đầy đủ benchmark hoặc toàn bộ không gian tuning của bài báo.
