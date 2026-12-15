# Thí nghiệm cải thiện dữ liệu và enrich cho tuần thiếu

Thiết kế chốt trước chạy trong `configs/missing_weeks_experiments.json`. Mỗi run lưu cấu hình thực dùng, seed, model, dự báo, lịch sử tìm siêu tham số, checksum, log và báo cáo. Bản `--quick` chỉ để kiểm tra tích hợp, không dùng để chọn phương pháp hay lập kết luận cuối.

## Chạy lại

Từ thư mục gốc repo, dùng môi trường đã cài dependencies của pipeline:

```powershell
# Tận dụng baseline đầy đủ đã chạy, không nạp lại toàn bộ nguồn
.\.venv\Scripts\python.exe -X utf8 -m src.workflow experiment

# Hoặc chỉ rõ baseline
.\.venv\Scripts\python.exe -X utf8 -m src.workflow experiment --baseline-run "artifacts/end_to_end/<run_id>"

# Từ nguồn thô qua toàn bộ baseline và thí nghiệm mới
.\.venv\Scripts\python.exe -X utf8 -m src.workflow run --with-experiments

# Kiểm chứng kết quả nghiên cứu gần nhất
$research = (Get-Content artifacts/missing_weeks/latest.json | ConvertFrom-Json).run_dir
.\.venv\Scripts\python.exe -X utf8 -m src.workflow verify-experiment --run-dir "$research"

# Đọc notebook và dashboard
.\.venv\Scripts\python.exe -m jupyter notebook notebooks/05_missing_weeks_experiments.ipynb
.\.venv\Scripts\python.exe -m streamlit run app/workflow_dashboard.py
```

Lệnh `experiment` không thay `artifacts/end_to_end/latest.json` và không tự thay mô hình của demo gốc. Nó tạo run độc lập dưới `artifacts/missing_weeks/`. Dashboard có mục thí nghiệm riêng. Các artifact research nhận feature frame có metadata và inventory theo đúng hợp đồng được lưu cùng model; không nạp chúng bằng bộ predictor cũ chỉ nhận lịch sử SKU–tuần.

## Ba nhóm bằng chứng tách biệt

| Nhóm | Nhãn chấm | Kết luận hợp lệ |
|---|---|---|
| Main observed-label forecast | Ground truth gốc, chỉ các nhãn đã biết | Có giảm sai số dự báo lượng bán quan sát được trên cùng SKU–tuần hay không |
| Recovery point/block/censoring | Nhãn vốn đã biết, bị che/hạ thấp theo thiết kế | Khả năng phục hồi các quan sát bị làm thiếu có kiểm soát |
| Zero sensitivity | Positive gốc và zero **giả định** sau lần bán đầu tiên | Hiệu năng có điều kiện nếu log đầy đủ và SKU tiếp tục hoạt động; không xác minh giả định đó |

Không dùng điểm ở nhóm thứ ba để kết luận tốt hơn nhóm thứ nhất vì quần thể và nhãn khác nhau. Không tạo ground truth từ dự đoán, không chuyển zero giả định thành zero đã xác minh.

## Enrichment và ablation chính

Giữ RF/HGB baseline cũ và cùng train/validation/test theo tuần mục tiêu. Tất cả ablation có cùng điều kiện dự báo: ít nhất một nhãn biết trong 13 tuần trước. Nhãn NA không làm nhãn huấn luyện. MA4 dùng chung làm đối chứng.

| Variant | Thêm vào baseline RAW+Enriched đã chạy |
|---|---|
| GAP | Số tuần từ quan sát/positive gần nhất, chuỗi thiếu liên tiếp, độ phủ 4/8/13 tuần, mean/std/CV² lượng bán dương, cường độ bán quan sát trên lịch, giá trị quan sát gần nhất |
| PEER | GAP + mean/coverage tuần trước của cùng category/brand/subcategory, tỷ lệ so với nhóm, one-hot danh mục fit Train |
| INVENTORY | PEER + tồn khả dụng cuối tuần trước, số ngày mức tồn tái dựng bằng 0, nhập hàng, xuất bán, trả hàng, thay đổi tồn và cờ có bản ghi tồn đầu kỳ |
| RECOVERED | INVENTORY + lag/mean/std từ lịch sử được bù, và tỷ lệ lịch sử đã bù; vẫn giữ nguyên đặc trưng thiếu gốc |
| RECLUSTERED | RECOVERED + cụm và anomaly score học lại từ lịch sử thưa và inventory, fit Train |

RF và HGB chạy ba cấu hình mỗi variant trong bản đầy đủ. Khóa theo Validation MAE rồi refit Train+Validation và chấm Test. Catalog/cluster/scaler giữ fit Train. Lưu riêng điểm own, giao các mô hình học và giao có MA4; bảng theo độ dài gap dùng giao mô hình học vì MA4 loại các dòng có gap gần đây.

Số liệu bổ sung: MAE/RMSE/WAPE/bias, paired weekly bootstrap 2.000 mẫu so với BASE_HGB, điểm từng tuần/nhóm gap và độ ổn định qua ba seed cho challenger chọn bằng Validation. Không chọn seed tốt nhất bằng Test. CI mang tính mô tả, không hiệu chỉnh cho tìm kiếm nhiều variant; bộ Test này đã được khám phá từ các lượt trước.

## Bù thiếu và kiểm tra rò rỉ

So sánh global median, median mỗi SKU, LOCF, mean 13 tuần, shrinkage giữa lịch sử SKU và nhóm, HGB dùng đặc trưng nhân quả. Phương pháp nào cần học tham số chỉ fit Train trước khi dự báo Validation/Test.

Ba seed cố định 317/318/319; point mask 20% nhãn biết; block mask dài bốn tuần lịch trên 50% SKU. Nhãn trong block bị che đồng thời, nên mô hình không lấy lại nhãn đã che từ lịch sử của chính SKU. Inventory là nguồn phụ riêng: giá trị của tuần t chỉ có thể đi vào feature từ t+1, không phải feature của chính t.

Phục hồi censoring được kiểm tra riêng bằng cách giảm lượng bán quan sát xuống một phần của nhãn thật rồi dùng quan sát đó làm lower bound. Đây là mô phỏng, không phải nhãn hết hàng thực tế của nguồn. Thí nghiệm trên snapshot hiện tại chỉ đo phục hồi nhãn dương vì chưa có zero thật.

Point/block/censoring không tự tái hiện đầy đủ cơ chế thiếu MNAR tự nhiên. Catalog được dùng như metadata tĩnh từ snapshot vì nguồn không có phiên bản hiệu lực theo thời gian; sự sẵn có thực tế của metadata và trạng thái completed tại từng origin vẫn là giả định cần kiểm tra.

Chọn phương pháp bù bằng MAE Validation trung bình trên point/block và seed. Để tạo feature cho Train, dùng prefix huấn luyện trước mỗi block 13 tuần; 13 tuần đầu dùng fallback chỉ từ quá khứ. Với Validation/Test đóng băng bộ bù fit Train. Không dùng mô hình fit hết Train để quay về tạo pseudo-history cho các dòng Train quá khứ. Không bù trước khi SKU có quan sát lịch sử đầu tiên. Nhãn bù chỉ dùng tạo **đặc trưng bổ sung**, không làm nhãn supervised hay tăng số nhãn đã xác minh.

## Tái dựng inventory và giới hạn suy luận stockout

Nguồn thực tế có bản ghi `Opening Balance`, một bằng chứng chưa được tận dụng ở bản đầu. Sổ được tạo bằng cộng Quantity khi vào trạng thái Available và trừ khi ra trạng thái Available. Điều chuyển nội bộ Available→Available có tổng delta mạng lưới bằng 0; chuyển sang Non-Sellable giảm tồn khả dụng. Gộp cùng timestamp trước khi kiểm tra tồn âm.

Trước bản ghi đầu tiên của SKU, giá trị khởi tạo là 0 theo **giả định được công bố**; cờ có Opening Balance được giữ làm feature. Đối soát mức cuối với InventoryBalances không tham gia chọn/lọc feature của quá khứ. InventoryBalances không có timestamp nên sự khớp cuối kỳ không tự chứng minh mọi log đầy đủ. `ledger_zero_days_1` là số ngày mức tồn **mạng lưới tái dựng** bằng 0, không được gọi là nhãn hết hàng tại cửa hàng hay nhãn nhu cầu bằng 0.

Việc phục hồi latent demand không có nhãn độc lập để chấm trên dữ liệu tự nhiên; vì vậy nghiên cứu này chỉ thêm ledger proxy và bài thử censoring có kiểm soát. Không thay gross completed sales bằng latent demand dự đoán.

## Các mô hình intermittent đã triển khai

Croston cập nhật size và interval khi có positive; SBA hiệu chỉnh hệ số `(1−alpha/2)`; TSB cập nhật xác suất occurrence với mỗi quan sát biết, giảm khi thấy zero. Unknown không được tính là zero và không cập nhật trạng thái. Mỗi dự báo được xuất **trước** khi cập nhật bằng nhãn của tuần đó.

Occurrence-size dùng classifier ước lượng P(y>0|X) và regressor trên nhãn dương; dự báo kỳ vọng bằng tích xác suất với lượng bán có điều kiện. Nó từ chối fit nếu không có cả zero và positive đã biết. Vì dữ liệu gốc thiếu lớp zero, nhóm mô hình này được chạy trong kịch bản giả định riêng. Mô hình hybrid là tổ hợp lồi giữa HGB và TSB, chọn trọng số bằng Validation; đây là một biến thể áp dụng ý tưởng, không phải tái hiện IMAPA+CatBoost của bài báo.

## Nguồn khoa học và phạm vi áp dụng

- [Svetunkov & Sroginis, Why do zeroes happen? (2025)](https://arxiv.org/html/2504.05894v2): nhận diện cơ chế zero và tách occurrence/size. Triển khai ở đây dùng gap/peer features và occurrence-size; chưa tái hiện toàn bộ thuật toán AID dựa information criteria.
- [FreshRetailNet-50K (2025, bản cập nhật 2026)](https://arxiv.org/html/2505.16319v6): dùng bằng chứng stockout và phục hồi trước dự báo. Triển khai ledger/censoring experiment theo hướng này; không tuyên bố có nhãn stockout theo giờ được xác minh hay kiến trúc neural giống bài báo.
- [Kislinskii & Hameed, Are Gradient Boosting Models Suitable… (preprint 2026)](https://arxiv.org/html/2609.14718v1): đối chứng thuật toán chuyên biệt với boosting và hybrid. Các baseline Croston/SBA/TSB và hybrid ở đây phục vụ kiểm chứng trên dữ liệu đồ án, không mặc định kế thừa mức cải thiện của tác giả.

## Đầu ra cần dùng cho báo cáo

`REPORT.md` của run là bảng kết quả thực, không chứa con số giả định trước chạy. `main/` lưu toàn bộ so sánh và model; `recovery/` lưu masked predictions, summary, lựa chọn phương pháp và các fold nhân quả; `audit/` lưu đối soát inventory; `zero_sensitivity/` lưu nhãn/predictions có chữ NOT_VERIFIED/ASSUMPTION_ONLY; `figures/` có biểu đồ; `manifest.json` và `verification.json` xác nhận nguồn, cấu hình và tính nguyên vẹn. Notebook chỉ đọc/đo lại và xuất ra thư mục ngoài run đã đóng checksum.
