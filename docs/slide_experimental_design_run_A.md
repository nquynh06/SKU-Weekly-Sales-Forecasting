# Hai slide thiết kế thực nghiệm theo Run A

Tách nội dung thành hai slide nối tiếp. Slide đầu mô tả pipeline tổng thể. Slide sau phóng to sáu mốc rolling-origin để giải thích cách đánh giá độ ổn định.

## Slide 1 — Luồng thực nghiệm

**Tiêu đề:** `THIẾT KẾ KỊCH BẢN THỰC NGHIỆM`

**Nội dung ngắn:**

- Dữ liệu gồm 902 SKU × 130 tuần, từ 03/07/2023 đến 22/12/2025. Dự báo doanh số tuần kế tiếp từ thông tin đã có đến tuần t.
- Chia theo thời gian, không xáo trộn: Train 91 tuần, Validation 19 tuần, Test 20 tuần.
- RF, HGB và TabM dùng chung đặc trưng nhân quả và hàng đủ điều kiện. MA4 là baseline cố định.
- Fit bước học được trên Train, chọn cấu hình trước Test, khóa lựa chọn rồi chấm Test cuối.

**Hình riêng cho slide này:**

```mermaid
flowchart LR
    A[SKU–tuần<br/>130 tuần] --> B[Đặc trưng nhân quả<br/>thông tin ≤ tuần t]
    B --> C[Phần phát triển<br/>Train + Validation<br/>110 tuần trước Test]
    C --> O[6 rolling-origin<br/>mỗi origin có Train → Validation]
    O --> M[Fit / tune RF · HGB · TabM<br/>cùng cohort, bước fit trên Train]
    M --> L[Tổng hợp 6 mốc<br/>khóa họ mô hình + cấu hình]
    L --> X[Test cuối<br/>20 tuần]
    X --> E[Chấm Test sau khi khóa]
    E --> R[Báo cáo / BI]
    B --> Q[MA4 baseline cố định<br/>không tuning]
    Q --> X
```

Để trình bày đẹp trên slide, vẽ luồng ngang. Phần phát triển gồm 110 tuần trước Test; Test gồm 20 tuần cuối. Ghi thêm cấu hình chia chính 91/19/20 tuần như mô tả snapshot. Ba mô hình RF, HGB, TabM dùng cùng cohort; MA4 là nhánh baseline cố định. Vẽ khối rolling-origin như một bước chọn ổn định nằm giữa phát triển và Test. Có thể thêm nhãn trong khối rằng mỗi origin tự có đoạn Train và Validation, để tránh hiểu sáu origin là một tập thứ tư độc lập. Không nối Test quay lại tuning.

![Luồng thực nghiệm Run A có bước 6 rolling-origin](figures/experiment_flow_run_A.png)

**Hình chia chính 91/19/20 và nhánh baseline (rolling-origin được trình bày riêng ở Slide 2):**

![Luồng chia thời gian và đánh giá mô hình Run A](figures/temporal_split_flow_run_A.png)

**Dải ghi chú dưới hình:** `Nhãn chưa xác minh giữ NULL · Không dùng nhãn chưa biết để fit/chấm · Seed 317`. Nếu đủ chỗ, thêm số nhãn quan sát: Train 44.927, Validation 10.997, Test 12.393.

## Slide 2 — Sáu rolling-origin

**Tiêu đề:** `KIỂM TRA ĐỘ ỔN ĐỊNH THEO 6 MỐC THỜI GIAN`

**Vì sao cần sáu mốc:** Một lần chia có thể phản ánh riêng một giai đoạn bán hàng. Sáu mốc đánh giá mô hình qua nhiều đoạn thời gian, mỗi lần dùng lịch sử trước đó để dự báo Validation kế tiếp. Run A có năm cửa sổ 13 tuần và cửa sổ cuối 5 tuần, là phần thời gian còn lại trước Test. Sáu mốc tận dụng lịch sử trước Test, không phải số vòng tối ưu phổ quát. Train → Validation lặp lại bên trong từng origin; sáu origin là sáu lần đánh giá cuốn chiếu trên phần phát triển, không phải sáu tập sau Validation.

**Hình riêng cho slide này:** vẽ timeline sáu hàng. Mỗi hàng có thanh Train xanh đậm bắt đầu từ 03/07/2023 và ô Validation cam tiếp theo. Train mở rộng dần. Ghi mốc kết thúc và độ dài:

| Origin | Train đến | Validation đến | Độ dài Validation |
|---|---|---|---:|
| 1 | 01/04/2024 | 01/07/2024 | 13 tuần |
| 2 | 01/07/2024 | 30/09/2024 | 13 tuần |
| 3 | 30/09/2024 | 30/12/2024 | 13 tuần |
| 4 | 30/12/2024 | 31/03/2025 | 13 tuần |
| 5 | 31/03/2025 | 30/06/2025 | 13 tuần |
| 6 | 30/06/2025 | 04/08/2025 | 5 tuần |

Sau sáu hàng, vẽ khối Test tách biệt từ 11/08/2025 đến 22/12/2025. Luồng là `6 origin → tổng hợp mean MAE / SD / số lần thắng → khóa họ mô hình và cấu hình → Test cuối`. Không đưa Test vào tuning.

![Timeline rolling-origin sáu mốc, tổng hợp MAE và Test cuối](figures/rolling_origin_selection_run_A.png)

**Bảng kết quả Run A:**

| Mô hình | Mean MAE | SD | Origin thắng |
|---|---:|---:|---:|
| HGB | 2,5048 | 0,0562 | 5/6 |
| RF | 2,5439 | 0,0698 | 0/6 |
| TabM | 2,5670 | 0,0871 | 1/6 |

Callout: **“HGB có mean MAE thấp nhất qua sáu mốc; hiệu quả được kiểm tra trên nhiều giai đoạn thời gian.”**

Nếu có chỗ, ghi paired weekly bootstrap: `HGB − RF = −0,0424; CI 95% [−0,0534; −0,0317]` và `HGB − TabM = −0,0654; CI 95% [−0,0902; −0,0417]`.

**Môi trường** có thể đặt ở chân slide 1 hoặc slide 2: `Python 3.10.11 · scikit-learn 1.7.2 · pandas 2.3.3 · NumPy 2.2.6 · CPU · 2 threads · seed 317`.

**Ghi chú về Test:** HGB Test cuối có n=12.320, MAE 2,4893, RMSE 3,4324, WAPE 28,17%, bias −0,1325. Test lịch sử từng được xem trước đây, nên trình bày đây là kết quả hồi cứu. Nên để số Test ở slide kết quả mô hình tiếp theo.

## Những chỗ cần sửa từ slide cũ

- Thay tỷ lệ `70/15/15` bằng số tuần thực tế `91/19/20` hoặc ghi tỷ lệ xấp xỉ kèm số tuần.
- Bỏ “HGB tuning 73 cấu hình”, “BatchEnsemble k=16” và “dự báo 28 ngày” nếu đang mô tả Run A. Run A chấm tuần kế tiếp và stability search có bốn ứng viên mỗi họ.
- Đổi “Phương pháp khai phá dữ liệu dự kiến” thành nội dung thực nghiệm đã chạy.
- TabM có thể ghi tên mô hình; để thông tin bài báo ở slide tài liệu tham khảo.
- Báo cáo stability dùng năm Validation 13 tuần và một Validation 5 tuần. Không ghi sáu cửa sổ đều 13 tuần.

## Nguồn Run A

- Chia tập: `artifacts/reproducibility/reports/run_A/end_to_end/reports/split_summary.csv`.
- Rolling-origin, môi trường và seed: `artifacts/reproducibility/reports/run_A/stability/manifest.json`, `prequential_scores.csv`, `family_stability_summary.csv`, `paired_week_bootstrap.csv`, `REPORT.md`.
- So sánh mô hình chung: `artifacts/reproducibility/reports/run_A/four_models/RESEARCH_RECOVERED/shared_input_contract.json` và `comparison.csv`.
