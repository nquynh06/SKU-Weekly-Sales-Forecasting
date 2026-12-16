# RF trên GroundTruth mới

Bản này chạy riêng trên bộ GroundTruth đã chia sẵn, không thay pipeline raw ở thư mục cha. Bộ dữ liệu vẫn là **positive-only provisional**: 68.317 nhãn bán dương, 48.943 ô chưa xác minh và chưa có verified zero. Không đổi NA thành 0 hoặc gọi kết quả là độ chính xác toàn bộ SKU–tuần.

## GroundTruth trên main cập nhật 01/12/2026

Bộ `data/silver/legacy_lab/ground_truth_splits` hiện là full calendar grid bốn cột, khác schema gói ZIP trước. Dùng runner mới, không đưa thẳng vào `improve_models.py`:

```bash
python "history/legacy_models/random forest/groundtruth_tuning/run_latest_groundtruth.py" \
  --data-dir data/silver/legacy_lab/ground_truth_splits \
  --output-dir reports/random_forest/latest_run_001
```

Runner giữ NA, tạo calendar lags trước lọc y, chọn RF bằng MAE validation, báo own coverage và giao chung với MA4 strict4tuần known. Nhãn thực tế khớp ZIP cũ; thay đổi là packaging/protocol, không có verified zero mới. Xem [kết quả và nhận xét lần chạy mới](<../../../docs/random_forest_latest_groundtruth_results.md>).

## Cách chạy gói ZIP positive-only cũ

Dùng môi trường RF ở [requirements thư mục cha](<../requirements.txt>), thêm scipy, pyarrow và threadpoolctl nếu chưa có. Native NaN của RF/ExtraTrees cần version sklearn phù hợp; lần đo tham chiếu dùng 1.9.1.

```bash
python "history/legacy_models/random forest/groundtruth_tuning/improve_models.py" \
  --data-dir /path/to/GroundTruth/data \
  --output-dir reports/random_forest/groundtruth_run_001

python -m unittest discover \
  -s "history/legacy_models/random forest/groundtruth_tuning" -p "test_*.py" -v
```

Input gồm train.csv, validation.csv, test.csv và sku_week_ground_truth_provisional.csv. Giữ split gốc 38.543 / 9.705 / 10.952 hàng. Raw data, predictions và model artifacts không nằm trong commit.

## Đã thay đổi

Thêm lịch sử lag4/8/13; mean/std và số tuần known trong cửa sổ4/8/13; xu hướng3tuần; mức bán trung bình lịch sử và missing flags. Mọi feature chỉ dùng tuần trước target. Unknown giữ NaN, không tạo zero-label. Thử 30 ứng viên RF/HGB/ExtraTrees và các đối chứng identity/log-target, calibration, blend. Chỉ dùng seed317, chưa có kết luận nhiều seed.

13 tuần validation đầu dùng tìm kiếm,6tuần cuối lựa chọn vònghai; cảhai đều là bước chọn cấu hình, không phải holdout độc lập. Lưu locked_selection trước chấm test; không tune tiếp bằng test. Khi tái chạy, không gọi dữ liệu lịch sử đã được khảo sát là test hoàn toàn blind.

## Kết quả đã đo local

Cùng 10.952 hàng test positive-only:

| Phương pháp | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| MA3 | 3,1725 | 4,4438 | 33,0813% |
| RF mốc7features | 3,0822 | 4,2522 | 32,1389% |
| RF mở rộng | 2,7293 | 3,7851 | 28,4595% |
| HGB đối chứng | 2,6784 | 3,7085 | 27,9284% |
| ExtraTrees | 2,7502 | 3,8113 | 28,6772% |
| 75%RF+25%HGB | 2,7085 | 3,7522 | 28,2423% |

RF giảm **11,45% WAPE tương đối** so RF mốc chạy lại trên cùng bộ mới, không phải giảm11,45% chỉ do có GroundTruth. Cấu hình RF chọn bằng validation:180cây,depth12,min_samples_leaf10,max_features0,6. Feature mở rộng và tuning đều tham gia thay đổi; chưa tách hết đóng góp từng feature. HGB có điểm test tốt hơn RF, nhưng không dùng test đổi lựa chọn đã khóa.

Không so trực tiếp điểm này với RF32%/16.730hàng ở pilot cũ vì khác cohort và zero policy. GroundTruth hiện chưa đánh giá tuần không bán. Có23SKU mang cờ xung đột ngày sản phẩm cần rà, không auto-delete.

## Saved model

Dùng serve_saved.predict_locked để áp inverse-log/clip/calibration/blend theo locked_selection; không gọi estimator log-target.predict rồi coi là quantity. Chỉ load joblib đáng tin vì pickle có thể thực thi mã. Hàm ghi serving_bundle có hashes; reload đã được kiểm local khớp tolerance1e-12. Metadata/version và bundle giúp trace, không thay kiểm soát nguồn file.

Kết quả gốc và audit được tóm tắt tại [tài liệu cập nhật RF](<../../../docs/random_forest_groundtruth_update.md>). Script trong PR chỉ thêm CLI và sửa mô tả budget so với nguồn chạy local; không thay logic fit/feature đã đo.
