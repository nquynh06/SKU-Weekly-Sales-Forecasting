## Pull Request: Add Standalone TabM (ICLR 2025) Weekly SKU Forecasting Pipeline

**Reviewer:** @nquynh06 (Thư ký)
**Branch:** `TabM` -> `main`

### Tóm tắt thay đổi
* Thêm pipeline độc lập hoàn chỉnh cho mô hình mạng nơ-ron học sâu dữ liệu bảng **TabM (ICLR 2025 — CORE A\*)** tại `history/legacy_models/TabM/`, tuân thủ Project Specification v1.0.
* Bổ sung tài liệu kiến trúc và workflow chi tiết tại `docs/archive/tabm_pipeline_workflow.md`.
* Cài đặt đầy đủ kiến trúc từ bài báo gốc (`tabm_core/tabm_architecture.py`):
  * `PeriodicNumericalEmbedding` (PLR) + Categorical Embeddings.
  * `LinearBatchEnsemble` ($k=16$ nhánh con dùng chung trọng số $W$ qua adapter hạng-1 $r^{(m)}, s^{(m)}$).
  * Huấn luyện theo quy tắc trung bình loss từng nhánh độc lập trên miền `log1p`, tối ưu `AdamW` + `CosineAnnealingLR` + Early Stopping theo Val MAE.
* Hỗ trợ thả trực tiếp CSV D0–D4, `clean_sales_transactions.csv` (+ `joined_sales_data.csv`) hoặc bảng gốc Kaggle vào `history/legacy_models/TabM/input_data/` (đã chặn commit file nặng bằng `.gitignore`).
* Xuất chuẩn 6 cột dự báo (`SKU_ID`, `Forecast_Week`, `Actual_Quantity`, `Predicted_Quantity`, `Model`, `Dataset_Version`), đầy đủ độ đo (MAE, RMSE, WAPE, MAPE(>0), sMAPE, R2, Bias, Skill vs MA4, Delta_MAE_vs_D0), nhật ký `experiment_registry.csv`, checkpoint `.pt` và 4 biểu đồ PNG.

### Checklist kiểm thử trước khi merge
* [x] `python history/legacy_models/TabM/tests/test_tabm_pipeline.py` — PASSED (0 lỗi)
* [x] `python history/legacy_models/TabM/run_tabm.py --no-tune` — Chạy thành công trên local
* [x] Không commit dữ liệu CSV lớn hoặc file checkpoint `.pt` lên GitHub
