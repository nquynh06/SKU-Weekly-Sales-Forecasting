# Hướng dẫn thay thế mô hình dự báo chính (`app/models/`)

Ứng dụng chỉ tích hợp **duy nhất 1 mô hình dự báo tốt nhất** đã huấn luyện sẵn (không huấn luyện lại khi chạy).

## Mô hình đang kích hoạt mặc định
- Tệp: `app/models/hgb_btech_tuned.joblib` (cố định `seed = 317`, huấn luyện trên tập Train+Validation 2023-07-03 – 2025-08-04, đánh giá Test 2025-08-11 – 2025-12-22: `MAE = 2.62 sp`, `RMSE = 3.69 sp`, `WAPE = 29.6%`, `R² = 0.752`)
- Tên hiển thị: `Bộ dự báo HGB (Tuned)`
- Tự động ưu tiên gói `artifacts/completed_project/latest.json` (`RECOVERED.joblib`) khi có sẵn trên máy.

## Cách thay sang mô hình tốt nhất khác
1. Chép tệp mô hình đã huấn luyện (`.joblib` hoặc `.pkl`) vào thư mục `app/models/`.
2. Mở tệp `app/config.py` và sửa đúng 2 dòng cấu hình:
   ```python
   ACTIVE_MODEL_FILENAME = "ten_file_model_tot_nhat.joblib"
   ACTIVE_MODEL_DISPLAY_NAME = "Tên mô hình hiển thị"
   ```
3. Khởi động lại ứng dụng bằng `streamlit run app/app.py`.
