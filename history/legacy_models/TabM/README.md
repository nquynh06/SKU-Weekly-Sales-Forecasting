# TabM: pipeline chung dùng thư viện chính thức

Mặc định `python history/legacy_models/TabM/run_tabm.py` chạy `python -m src.workflow complete-tabm`:
TabM nhận cùng bảng đặc trưng, nhãn và split với RF/HGB; MA4 dùng cùng lịch SKU–tuần.
Xem [hướng dẫn chạy và hợp đồng đầu vào](../../../docs/archive/tabm_shared_pipeline.md),
[kết quả bốn mô hình](../../../docs/archive/four_models_results.md) và
[notebook kiểm chứng](../../../notebooks/06_four_models_shared_input.ipynb).

Phần dưới mô tả **pipeline standalone cũ**, chỉ chạy khi truyền `--legacy-standalone`.
Kiến trúc tự viết và split riêng của pipeline cũ không dùng trong benchmark chung.

# models/TabM — TabM (ICLR 2025) SKU-Weekly Sales Forecasting Pipeline (legacy)

Pipeline độc lập cho mô hình mạng nơ-ron học sâu dữ liệu bảng **TabM (ICLR 2025 — CORE A\*)** thuộc đồ án **DS317 – Nhóm 5** (`sku-weekly-sales-forecasting`).

Tài liệu kiến trúc & workflow đầy đủ: xem [`../../../docs/archive/tabm_pipeline_workflow.md`](../../../docs/archive/tabm_pipeline_workflow.md).

---

## 1. Thông tin bài báo gốc & cơ chế cốt lõi
* **Bài báo:** Gorishniy, Y., Kotelnikov, A., & Babenko, A. (2025). *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*. **ICLR 2025 (CORE A\*)**.
* **Kiến trúc cài đặt (`tabm_core/tabm_architecture.py`):**
  * **PeriodicNumericalEmbedding (PLR):** Biến đổi từng đặc trưng số qua tần số lượng giác học được `[sin(2*pi*f*x), cos(2*pi*f*x)] -> Linear -> SiLU`.
  * **Categorical Embeddings:** Nhúng dày đặc cho `SKU_ID`, `BrandID`, `SubcategoryID`, `CategoryName` (mục `0` dự phòng cho nhãn chưa thấy).
  * **LinearBatchEnsemble ($k=16$ nhánh):** $k$ mạng MLP con chia sẻ cùng ma trận trọng số $W$ thông qua các vector điều chỉnh hạng-1 $r^{(m)}, s^{(m)}$ và bias $b^{(m)}$.
  * **Huấn luyện chuẩn bài báo:** Tối ưu **trung bình hàm mất mát của từng nhánh độc lập** $\mathcal{L} = \frac{1}{k}\sum_{m=1}^{k} \ell(\hat{y}^{(m)}, y)$ trên miền `log1p(Quantity)` bằng `AdamW` + `CosineAnnealingLR` + Early Stopping theo Val MAE thang gốc.

---

## 2. Cách test chạy trên Local (Thả CSV vào là chạy!)

### Bước 1: Cài thư viện (chỉ làm 1 lần)
```bash
cd models/TabM
pip install -r requirements.txt
```
*(Trên Windows nếu báo lỗi `pip is not recognized`, dùng `python -m pip install -r requirements.txt` hoặc `py -m pip install -r requirements.txt`).*

### Bước 2: Thả dữ liệu CSV vào `history/legacy_models/TabM/input_data/`
Hỗ trợ tự động **3 chế độ**:
1. **File CSV đã tiền xử lý theo SKU–tuần** (VD: `es_sales_wk_D0.csv`, `D1.csv`..`D4.csv`).
2. **File giao dịch đã làm sạch** từ bước cleaning của nhóm: `clean_sales_transactions.csv` (kèm `joined_sales_data.csv` để bổ sung `BrandID`, `SubcategoryID`). Code tự động cắt cửa sổ chuẩn `2023-07-03` .. `2025-12-28` để tránh nhiễu đuôi 2026.
3. **Bảng gốc Kaggle:** `SalesOrders.csv` + `SalesOrderLines.csv`.

*(Nếu chưa thả file nào vào `input_data/`, pipeline sẽ tự chạy bằng dữ liệu mẫu `sample_data/es_sales_wk_D0_sample.csv`. Toàn bộ file nặng trong `input_data/` và `outputs/` đã được chặn bởi `.gitignore`.)*

### Bước 3: Chạy kiểm thử tự động trước khi chạy chính / push Git
```bash
python tests/test_tabm_pipeline.py
```

### Bước 4: Chạy Pipeline TabM
```bash
# Chạy nhanh không tuning (kiểm tra luồng chạy & thu kết quả nhanh)
python run_tabm.py --no-tune --epochs 35 --forecast-days 28

# Chạy đầy đủ có Grid Search tuning trên tập Validation
python run_tabm.py --forecast-days 28

# Chạy hàng loạt nhiều file D0..D4 thả trong input_data/ (tự tính Delta_MAE_vs_D0)
python run_tabm.py --run-all-in-input --no-tune --forecast-days 28

# Tùy chỉnh cửa sổ thời gian quá khứ & hệ số scale nhu cầu
python run_tabm.py --no-tune --history-start 2023-07-03 --history-end 2025-12-28 --demand-scale 1.0 --forecast-days 28
```
*(Trên Windows có thể bấm đúp `run_local.bat`; trên macOS/Linux chạy `./run_local.sh`.)*

---

## 3. Đầu ra (`history/legacy_models/TabM/outputs/`)
| Tệp đầu ra | Mô tả |
| --- | --- |
| `tabm_<Dk>_test_predictions.csv` | Đúng 6 cột chuẩn Spec (`SKU_ID`, `Forecast_Week`, `Actual_Quantity`, `Predicted_Quantity`, `Model`, `Dataset_Version`) |
| `tabm_<Dk>_metrics.json` | Đầy đủ độ đo Test (`MAE`, `RMSE`, `WAPE_pct`, `MAPE_nonzero_pct`, `sMAPE_pct`, `R2`, `Bias`, `Skill_vs_MA4_pct`, `Delta_MAE_vs_D0`), tham chiếu MA4, độ bất định ensemble |
| `experiment_registry.csv` | Nhật ký thực nghiệm chuẩn Mục 13 Đặc tả (ghi nối tiếp) |
| `dq_comparison_summary.csv` | Bảng tổng hợp D0–D4 kèm `Delta_MAE_vs_D0` (khi chạy `--run-all-in-input`) |
| `tabm_<Dk>_forecast_<n>d_weekly.csv` & `_summary.csv` | Dự báo đệ quy cho `n` ngày tới |
| `tabm_<Dk>_model.pt` | Checkpoint PyTorch (kèm trọng số & trạng thái `TabMPreprocessor` để nạp lại) |
| `tabm_*.png` | 4 biểu đồ PNG (Actual vs Pred, Learning Curve, Residuals, Future Forecast) |

---

## 4. Quy trình Push lên nhánh `TabM` & Mở Pull Request vào `main`
Chạy từ thư mục gốc repo `sku-weekly-sales-forecasting/`:
```bash
git checkout main
git pull origin main
git checkout -b TabM

# Kiểm tra: .gitignore đã tự chặn file CSV trong input_data/ và các file trong outputs/
git status

git add history/legacy_models/TabM/ docs/archive/tabm_pipeline_workflow.md
git commit -m "feat(tabm): add standalone TabM (ICLR 2025) weekly SKU forecasting pipeline and workflow docs"
git push -u origin TabM
```
Sau đó lên GitHub mở **Pull Request** từ nhánh `TabM` vào `main`, copy nội dung trong `history/legacy_models/TabM/PR_TEMPLATE.md` và tag Thư ký **@nquynh06** duyệt.
