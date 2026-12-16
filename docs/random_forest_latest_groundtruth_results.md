# Chạy lại RF trên GroundTruth GitHub ngày 01/12/2026

Chạy từ main tại commit `ac6e046`, đọc trực tiếp `data/silver/legacy_lab/ground_truth_splits`. Nhãn và NA khớp hoàn toàn gói GroundTruth trước; thay đổi chính là cách đóng gói full grid và contract đánh giá, không phải có nhãn mới được xác minh. Vẫn có 0 verified zero, nên điểm chỉ phản ánh tuần bán dương đã quan sát.

## Dữ liệu và cách chạy

Train/validation/test có 82.082 / 17.138 / 18.040 hàng lịch; trong đó 44.927 / 10.997 / 12.393 nhãn known. Ghép lịch liên tục trước khi tạo lag; không đổi NA thành 0. Target=WeekStart, origin=target−7 ngày. label_status và các cờ actual tuần đích không đưa vào X.

RF dùng history mở rộng đã có: lag 4/8/13, mean/std/count known trong cửa sổ 4/8/13, xu hướng 3 tuần và trung bình lịch sử. Routing mới yêu cầu ít nhất 1 quantity quan sát trong 13 tuần trước target; đây là rule tại origin, không biết trước target có được ghi nhận hay không. RF nativeNaN xử lý những lag thiếu. MA4 strict yêu cầu cả 4 tuần lịch trước known theo docs; không lấy 4 lần bán gần nhất.

Đã thử 6 cấu hình, chọn MAE trên validation như hướng dẫn repo. Sau khóa cấu hình, refit RF trên train+validation và chấm test. Đây là replay H=1: actual tuần test đã đóng có thể trở thành lịch sử cho origin kế tiếp. Không có tuyên bố test blind vì giai đoạn dữ liệu đã được khảo sát trước.

```json
{
  "n_estimators": 160,
  "max_depth": 10,
  "min_samples_leaf": 5,
  "max_features": 0.8
}
```

## Bảng so sánh chính trên cùng khóa

Giao của MA4 và các RF có **10,662 hàng test**, từ 12.393 nhãn known. RF_base7 dùng 80 cây/depth10/leaf5; RF_previous_config giữ 180 cây/depth12/leaf10/max_features0.6; RF_selected chọn lại theo MAE validation. Mọi hàng trong bảng sau được chấm trên chính giao này.

| Phương pháp | Số hàng chung | MAE | RMSE | WAPE | Macro-SKU MAE |
|---|---:|---:|---:|---:|---:|
| MA4 | 10,662 | 3.0982 | 4.2887 | 31.8139% | 2.9096 |
| RF_base7 | 10,662 | 3.1151 | 4.2913 | 31.9879% | 2.9474 |
| RF_previous_config | 10,662 | 2.7570 | 3.8137 | 28.3099% | 2.5974 |
| RF_selected | 10,662 | 2.7653 | 3.8286 | 28.3957% | 2.6022 |

## Coverage và điểm trên phần riêng của mỗi mô hình

Bảng riêng dưới đây giúp đọc coverage, không dùng để xếp hạng trực tiếp vì tập hàng khác nhau.

| Phương pháp | Known test | Có dự báo | Coverage | MAE riêng | WAPE riêng |
|---|---:|---:|---:|---:|---:|
| MA4 | 12,393 | 10,662 | 86.03% | 3.0982 | 31.8139% |
| RF_base7 | 12,393 | 10,952 | 88.37% | 3.0855 | 32.1738% |
| RF_previous_config | 12,393 | 12,320 | 99.41% | 2.5672 | 29.0530% |
| RF_selected | 12,393 | 12,320 | 99.41% | 2.5746 | 29.1367% |

## Nhận xét

RF_selected thay đổi WAPE tương đối -10.74% so MA4 và -11.23% so RF7features trên cùng giao. So cấu hình RF trước, thay đổi +0.303%; không gọi chênh lệch rất nhỏ là cải thiện chắc chắn.
RF_selected có MAE thấp hơn MA4 ở 19/20 tuần test, cao hơn ở 1 tuần. Đây là mô tả theo thời gian, không phải confidence interval hoặc kiểm định nhiều seed.

Không so trực tiếp WAPE lần này với 28,4595% của RF trên 10.952 hàng trước: lần này training/cohort và giao MA4 thay đổi. Vì nhãn data khớp trước, không quy gain cho “ground truth mới tốt hơn”. Muốn so thay đổi model phải giữ cùng khóa/nhãn/routing như bảng chính.

GroundTruth vẫn provisional: 48.943 ô NA, không đo tuần không bán; final OrderStatus thiếu lịch sử ingest/update. Có 23 SKU xung đột ngày sản phẩm; không dùng cờ đó để tự lọc test. Số score coverage khác toàn lưới 902 SKU × 20 tuần; báo cả unknown labels và unavailable.

Đã kiểm reload model khớp 1e-12; các outputs có SKU_ID,WeekStart,y_pred, đúng key contract trong repo. Bản tổng hợp validation/config/metrics/hash được đưa lên docs; model.joblib và dự báo chi tiết từng SKU giữ local. Không huấn luyện HGB/TabM trong lượt này, nên chưa gọi bảng MA4–RF là benchmark đủ 3 model.

## Phân tích lỗi và mức quan trọng

Trên giao chung, bias của RF_selected khoảng **−2,70%** tổng actual: mô hình hơi dự báo thấp. Ví dụ SKU0000402 ở tuần 17/11/2025 có actual 55, RF khoảng 31,28 và MA4 30,75; sai số RF khoảng 23,72 units. SKU0000438 ở tuần 10/11 có actual 45, RF khoảng 21,93. Đây là các trường hợp cần đối chiếu nguồn, chưa đủ cơ sở gán nguyên nhân cho khuyến mãi hoặc stockout.

Impurity importance trong RF_selected tập trung vào historical_positive_mean **72,08%**, mean_13_known **16,78%** và mean_8_known **3,82%**. Đây là mô tả model fit train+validation, không phải tác động nhân quả hoặc phần trăm cải thiện sai số khi bỏ feature. Các feature lịch sử tương quan có thể thay thế nhau; chưa có permutation/SHAP trong lượt này.

**9/9 tests pass**: calendar lag, perturbation tương lai, observed mean không chứa target, MA4 strict, common metrics, Inf không được chấm và trường hợp không có nhãn. Model đã lưu được nạp lại, dự báo khớp tolerance1e-12. Chạy lại cuối để sửa evaluator/provenance giữ nguyên score so lượt đầu, không mở rộng search theo test.

## Tái chạy

```bash
python "history/legacy_models/random forest/groundtruth_tuning/run_latest_groundtruth.py" \
  --data-dir data/silver/legacy_lab/ground_truth_splits \
  --output-dir reports/random_forest/my_latest_run

python -m unittest discover -s "history/legacy_models/random forest/groundtruth_tuning" -p "test_*.py" -v
```

Dùng Python và dependencies RF đã công bố; lần này cần sklearn có RF native NaN. Thư mục output phải mới. Test được chấm sau file locked_selection được ghi; không tune tiếp bằng test. Lưu source commit/hash data để nhận biết thay đổi nguồn.
