# Hướng dẫn thay thế mô hình dự báo chính (`app/models/`)

Ứng dụng chỉ tích hợp **duy nhất 1 mô hình dự báo tốt nhất** đã huấn luyện sẵn (không huấn luyện lại khi chạy).

## Mô hình đang kích hoạt mặc định
- Tệp: `app/models/hist_gradient_boosting_d0.joblib`
- Tên hiển thị: `HistGradientBoosting (HGB)`

## Cách thay sang mô hình tốt nhất khác
1. Chép tệp mô hình đã huấn luyện (`.joblib` hoặc `.pkl`) vào thư mục `app/models/`.
2. Mở tệp `app/config.py` và sửa đúng 2 dòng cấu hình:
   ```python
   ACTIVE_MODEL_FILENAME = "ten_file_model_tot_nhat.joblib"
   ACTIVE_MODEL_DISPLAY_NAME = "Tên mô hình hiển thị"
   ```
3. Khởi động lại ứng dụng bằng `streamlit run app/app.py`.
