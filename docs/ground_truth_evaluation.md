# Dùng ground truth để đánh giá mô hình dự báo SKU–tuần

MA4, Random Forest và HistGradientBoosting dùng chung nhãn `WeeklyQuantity` và cùng mốc chia theo tuần mục tiêu. Bảng ground truth đo **số sản phẩm bán qua các đơn hoàn tất**, tính theo ngày đặt hàng và cộng theo SKU từ thứ Hai đến Chủ nhật.

## 1. Đọc bộ dữ liệu đã chia

Các CSV dưới đây nằm trong thư mục `data/silver/legacy_lab/ground_truth_splits/`.

| File | Tuần mục tiêu (`WeekStart`) | Số tuần | Nhãn dương | Nhãn `NULL` | Vai trò |
|---|---|---:|---:|---:|---|
| [train.csv](../data/silver/legacy_lab/ground_truth_splits/train.csv) | 03/07/2023 → 24/03/2025 | 91 | 44.927 | 37.155 | Huấn luyện và fit tiền xử lý |
| [validation.csv](../data/silver/legacy_lab/ground_truth_splits/validation.csv) | 31/03/2025 → 04/08/2025 | 19 | 10.997 | 6.141 | Chọn đặc trưng, siêu tham số và mô hình theo MAE |
| [test.csv](../data/silver/legacy_lab/ground_truth_splits/test.csv) | 11/08/2025 → 22/12/2025 | 20 | 12.393 | 5.647 | Đánh giá cuối sau khi khóa cấu hình |

Mỗi dòng mang khóa `(SKU_ID, WeekStart)`, với `WeekStart` là thứ Hai của tuần cần dự báo. Đọc trực tiếp các CSV này để sử dụng lại ground truth. Có thể nối ba tập theo hàng để dựng lịch liên tục cho lag. Giữ mốc chia ban đầu khi chọn các dòng mục tiêu.

- `observed_positive` là tuần có sản lượng bán quan sát được. Dùng `WeeklyQuantity` làm nhãn.
- `verified_zero` là tuần đã xác minh SKU đang hoạt động, log tuần đầy đủ và tổng bán bằng 0. Nếu xuất hiện trong bản cập nhật, dùng giá trị `0` khi huấn luyện và tính sai số.
- `unverified_no_sale` có `WeeklyQuantity` để trống. Giữ tuần trên lịch khi tạo lag và bỏ qua dòng đó khi dùng làm nhãn huấn luyện hoặc chấm điểm.

Snapshot hiện tại có **0 nhãn `verified_zero`**. Vì vậy, số liệu test chỉ đo sai số trên các tuần có bán quan sát được.

## 2. Tạo dự báo mà không dùng dữ liệu tương lai

1. **Dùng cùng lịch dự báo một tuần trước cho mọi mô hình.** Với tuần mục tiêu `t`, tạo lag từ các tuần trước `t` của chính SKU đó. Ví dụ, khi dự báo tuần **11/08/2025**, `lag_1` có thể dùng sản lượng tuần **04/08/2025** nếu nó đã sẵn có tại thời điểm dự báo. Trong đánh giá cuốn chiếu, tuần test trước đó có thể trở thành lịch sử cho lần dự báo tiếp theo theo cùng điều kiện.
2. **Giữ khoảng trống trong lịch.** Nếu sản lượng ba tuần liên tiếp là `12 → NULL → 21`, `lag_1` của tuần có nhãn `21` là `NULL`. MA4 lấy đúng bốn tuần lịch liền trước. Nếu thiếu một tuần và chưa có quy tắc xử lý thiếu đã thống nhất trên Validation, MA4 để trống dự báo cho dòng đó.
3. **Lọc nhãn sau khi tạo đặc trưng.** `WeeklyQuantity` của tuần `t` chỉ làm nhãn. `label_status`, cờ đối soát và số dòng bán trong tuần `t` phục vụ kiểm tra nhãn. Fit các phép biến đổi có học tham số trên Train khi tuning. Sau khi khóa cấu hình bằng Validation, nếu refit trên Train + Validation, áp dụng cùng chính sách cho các mô hình có huấn luyện và ghi rõ trong báo cáo.
4. **Khóa Test.** Dùng Validation để chọn mọi quy tắc ảnh hưởng đến dự báo, kể cả xử lý giá trị thiếu và dự báo âm. Tạo dự báo Test theo cấu hình đã khóa. File xuất của mỗi mô hình có `SKU_ID, WeekStart, y_pred`, mỗi khóa tối đa một dòng.

`OrderStatus` trong nguồn là trạng thái cuối ở thời điểm trích xuất. Dữ liệu thiếu lịch sử thời điểm đơn được đánh dấu hoàn tất, nên đánh giá cuốn chiếu dựa trên tuần giao dịch và chưa xác minh được thời điểm từng nhãn lịch sử có sẵn.

## 3. Chấm trên cùng các cặp SKU–tuần

1. Lấy các dòng có `WeeklyQuantity` trong `test.csv`. Snapshot hiện có **12.393 nhãn test**, trước khi xét mô hình có dự báo được hay không.
2. Ghép từng bảng dự báo với nhãn qua **cả hai cột** `SKU_ID` và `WeekStart`. Kiểm tra khóa trùng trước khi ghép.
3. Báo cáo số dòng có dự báo hợp lệ của từng mô hình trên 12.393 nhãn. Sau đó chỉ tính bảng so sánh chính trên **giao các dòng mà cả ba mô hình đều có dự báo hợp lệ**, và ghi rõ mẫu số của giao này. Nếu so sánh Raw với Raw + Enriched, đưa dự báo của cả hai phiên bản vào giao.
4. Báo cáo **MAE** (sai số tuyệt đối trung bình, đơn vị sản phẩm), **RMSE** (căn sai số bình phương trung bình, nhạy hơn với lỗi lớn) và **WAPE** (tổng sai số tuyệt đối chia tổng sản lượng thực tế, nhân 100%). Nếu tổng sản lượng thực tế bằng 0, báo WAPE là `N/A`.

Ví dụ, `SKU0000001` có nhãn test **3** và **6** ở tuần **11/08/2025** và **18/08/2025**. Nếu MA4 dự báo minh họa **2** và **8**, sai số tuyệt đối là **1** và **2**. Trên hai dòng đó, **MAE = 1,50**, **RMSE ≈ 1,58** và **WAPE = 33,33%**.

### Mẫu tính điểm với pandas

Chạy từ thư mục gốc của repo. Thay tên file dự báo trong `prediction_files` bằng đường dẫn thực tế. Nếu lưu đoạn mã thành `evaluate.py`, chạy `python -X utf8 evaluate.py` để hiển thị đúng tiếng Việt trên Windows.

```python
import numpy as np
import pandas as pd

keys = ["SKU_ID", "WeekStart"]
truth = pd.read_csv(
    "data/silver/legacy_lab/ground_truth_splits/test.csv",
    dtype={"SKU_ID": "string", "WeekStart": "string", "WeeklyQuantity": "Int64"},
)
if truth[keys].isna().any().any() or truth.duplicated(keys).any():
    raise ValueError("Ground truth có khóa SKU–tuần thiếu hoặc trùng.")

scored = truth.dropna(subset=["WeeklyQuantity"])[keys + ["WeeklyQuantity"]]
prediction_files = {
    "MA4": "predictions_ma4.csv",
    "RF": "predictions_rf.csv",
    "HGB": "predictions_hgb.csv",
}
for model, path in prediction_files.items():
    predictions = pd.read_csv(
        path, usecols=keys + ["y_pred"], dtype={key: "string" for key in keys}
    )
    if predictions[keys].isna().any().any() or predictions.duplicated(keys).any():
        raise ValueError(f"{model} có khóa SKU–tuần thiếu hoặc trùng.")
    predictions["y_pred"] = pd.to_numeric(predictions["y_pred"], errors="raise")
    predictions = predictions.loc[np.isfinite(predictions["y_pred"])]
    scored = scored.merge(
        predictions.rename(columns={"y_pred": model}),
        on=keys, how="left", validate="one_to_one",
    )
    print(f"{model} có dự báo cho {scored[model].count()}/{len(scored)} nhãn test")

common = scored.dropna(subset=list(prediction_files))
if common.empty:
    raise ValueError("Không có cặp SKU–tuần chung để chấm điểm.")

actual = common["WeeklyQuantity"].astype(float)
actual_total = actual.sum()
metrics = []
for model in prediction_files:
    error = common[model] - actual
    metrics.append({
        "model": model,
        "n_scored": len(common),
        "MAE": error.abs().mean(),
        "RMSE": np.sqrt(error.pow(2).mean()),
        "WAPE_pct": 100 * error.abs().sum() / actual_total if actual_total else None,
    })
print(pd.DataFrame(metrics).to_string(index=False, na_rep="N/A"))
```

## 4. Chạy baseline MA4

Từ thư mục gốc của repo, chạy `python -m src.models.ma4`. Baseline đọc ba CSV ground truth đã chia và xuất `predictions_validation.csv`, `predictions_test.csv` và `metrics.csv` tại `reports/tables/ma4/`. Tham số `--data-dir` và `--output-dir` cho phép chọn đường dẫn khác.

MA4 dự báo tuần `t` bằng trung bình sản lượng của bốn tuần lịch `t-4` đến `t-1` của cùng SKU. Quy tắc này dùng cửa sổ cố định và không cần huấn luyện. Nếu bất kỳ tuần nào trong cửa sổ có nhãn trống, dự báo cũng để trống. Giá trị 0 đã xác minh được tính vào trung bình.

| Tập | Nhãn đã chấm / nhãn có sẵn | MAE | RMSE | WAPE |
|---|---:|---:|---:|---:|
| Validation | 9.471 / 10.997 (86,12%) | 2,961 | 4,074 | 30,61% |
| Test | 10.662 / 12.393 (86,03%) | 3,098 | 4,289 | 31,81% |

Bảng trên dùng mọi dòng MA4 chấm được trên từng tập. Khi so sánh với mô hình khác, dùng file dự báo để tính lại điểm trên giao các khóa chung theo mục 3. Snapshot này chỉ có nhãn bán dương đã xác định, nên chưa đánh giá được sai số ở tuần bán bằng 0.
