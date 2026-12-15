# Workflow & Kiến trúc Pipeline TabM (ICLR 2025) — DS317 Nhóm 5

> Tài liệu này mô tả pipeline standalone cũ. Pipeline mặc định hiện dùng thư viện
> TabM chính thức và đầu vào thống nhất với RF/HGB. Xem [hướng dẫn hiện tại](tabm_shared_pipeline.md),
> [kết quả đã đo](four_models_results.md) và [notebook kiểm chứng](../notebooks/06_four_models_shared_input.ipynb).
> Chỉ chạy standalone bằng cờ `--legacy-standalone`; kết quả cũ không gộp vào benchmark chung.

## 1. Tài liệu khoa học nền tảng

| # | Công trình | Hội nghị / Tạp chí | Xếp hạng | Đóng góp áp dụng vào Pipeline TabM |
| --- | --- | --- | --- | --- |
| 1 | Gorishniy, Y., Kotelnikov, A., & Babenko, A. (2025). *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*. [arXiv:2410.24210](https://arxiv.org/abs/2410.24210) | ICLR 2025 | **CORE A\*** | Kiến trúc cốt lõi `LinearBatchEnsemble` ($k$ nhánh chia sẻ trọng số $W$), khởi tạo bảo thủ và luật tối ưu trung bình loss từng nhánh. |
| 2 | Gorishniy, Y., Rubachev, I., & Babenko, A. (2022). *On Embeddings for Numerical Features in Tabular Deep Learning*. [arXiv:2203.05556](https://arxiv.org/abs/2203.05556) | NeurIPS 2022 | **CORE A\*** | Khối `PeriodicNumericalEmbedding` (PLR) nâng cao độ phân giải đặc trưng số cho MLP trên dữ liệu bảng. |
| 3 | Rubachev, I., Kartashev, N., Gorishniy, Y., & Babenko, A. (2025). *TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks*. [arXiv:2406.19380](https://arxiv.org/abs/2406.19380) | ICLR 2025 | **CORE A\*** | Quy chuẩn chia tập theo thứ tự thời gian (chronological split) và chống rò rỉ dữ liệu tiền xử lý. |

---

## 2. Sơ đồ kiến trúc Pipeline 6 giai đoạn

```text
+------------------------------------------------------------------------------+
|  [1] DATA LOADER (tabm_core/data_loader.py)                                  |
|      - Ho tro: D0..D4 CSV | clean_sales_transactions.csv | Kaggle Raw CSV    |
|      - Chuan hoa week_start (Thu Hai), cat cua so 2023-07-03 .. 2025-12-28   |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
|  [2] CAUSAL FEATURE ENGINEERING (tabm_core/feature_engineering.py)           |
|      - Lag: lag_1, lag_2, lag_3, lag_4, lag_8 (chi dung thong tin <= t-1)    |
|      - Rolling: rolling_mean_4/8, rolling_std_4, trend_slope_4, diff/ratio   |
|      - Lich & Vong doi: month, quarter, week_sin/cos, active_age_weeks       |
|      - Phan loai: SKU_ID, BrandID, SubcategoryID (hoac Category/BrandName)   |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
|  [3] CHRONOLOGICAL SPLIT & LEAKAGE-FREE PREPROCESSOR                         |
|      - Train (70%) < Validation (15%) < Test (15%) theo moc week_start       |
|      - TabMPreprocessor chi fit tren Train (median, z-score, cat_maps)       |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
|  [4] TABM ARCHITECTURE (tabm_core/tabm_architecture.py)                      |
|      x_num ---> [Raw Skip] + [PLR Periodic Embedding] ---+                   |
|                                                          +--> Concat         |
|      x_cat ---> [nn.Embedding per Categorical] ----------+       |           |
|                                                                  v           |
|                 Broadcast k=16 nhanh: (B, d_in) -> (B, k, d_in)              |
|                                                                  |           |
|                 2x [LinearBatchEnsemble -> LayerNorm -> SiLU -> Dropout]     |
|                                                                  |           |
|                 Per-Member Output Head -> y_hat_k: (B, k)                    |
|                 Train: Mean_m SmoothL1(y_hat_m, log1p(y))                    |
|                 Infer: expm1(Mean_m(y_hat_m)) -> clip(>= 0)                  |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
|  [5] EVALUATION & EXPERIMENT REGISTRY (metrics.py, experiment_logger.py)     |
|      - MAE, RMSE, WAPE (%), MAPE (>0), sMAPE, R2, Bias, Skill vs MA4         |
|      - Xuat 6 cot chuan Spec + tabm_<Dk>_metrics.json + experiment_registry  |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
|  [6] RECURSIVE FORECAST & VISUALIZATION (forecaster.py, visualizer.py)       |
|      - Du bao de quy n ngay toi (weekly & summary) + 4 bieu do PNG           |
+------------------------------------------------------------------------------+
```

---

## 3. Cấu trúc tệp bàn giao trên nhánh `TabM`

```text
sku-weekly-sales-forecasting/
├── docs/
│   └── tabm_pipeline_workflow.md
└── models/
    └── TabM/
        ├── .gitignore
        ├── README.md
        ├── PR_TEMPLATE.md
        ├── requirements.txt
        ├── config.json
        ├── run_tabm.py
        ├── run_local.bat / run_local.sh
        ├── input_data/
        │   ├── .gitkeep
        │   └── README.txt
        ├── tabm_core/
        │   ├── __init__.py
        │   ├── tabm_architecture.py
        │   ├── data_loader.py
        │   ├── feature_engineering.py
        │   ├── model_tabm.py
        │   ├── forecaster.py
        │   ├── metrics.py
        │   ├── experiment_logger.py
        │   └── visualizer.py
        ├── sample_data/
        │   ├── generate_sample_csv.py
        │   └── es_sales_wk_D0_sample.csv
        ├── tests/
        │   └── test_tabm_pipeline.py
        └── outputs/
            └── .gitkeep
```
