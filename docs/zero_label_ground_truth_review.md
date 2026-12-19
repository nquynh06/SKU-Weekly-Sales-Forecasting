# Báo cáo ground truth - 18/12/2026

Cập nhật 19/12: Kaggle đã chạy xong đủ sáu mốc, Validation và Test. Xem [kết quả đầy đủ](zero_label_kaggle_results.md). HGB vẫn đứng đầu ở cả hai bản; zero giả định giúp HGB nhẹ, chưa đưa vào pipeline chính.

## 1. Ground truth trong bài này là gì?

Ground truth là số lượng bán dùng làm đáp án để train và chấm mô hình. SKU là một mã hàng hoặc biến thể cụ thể. Mỗi dòng là một SKU trong một tuần, từ thứ Hai đến Chủ nhật. `NULL` nghĩa là chưa biết đáp án, khác với 0 là đã biết không bán được sản phẩm nào.

Nhãn được tính bằng tổng `Quantity` của các dòng bán hợp lệ thuộc đơn `Complete` hoặc `Completed`, theo ngày đặt hàng. Đây là số lượng bán gộp ghi nhận được, không phải doanh thu. Không trừ hàng trả lại. Cũng không coi số bán là nhu cầu thật khi sản phẩm bị hết hàng.

Ví dụ: một SKU có ba dòng bán hợp lệ trong tuần, số lượng lần lượt là 2, 1 và 4, thì nhãn tuần đó là 7. Nhưng nếu không thấy dòng bán nào, chưa thể tự kết luận nhãn là 0. Có thể thật sự không bán, chưa mở bán, hết hàng hoặc dữ liệu bị thiếu.

Vì vậy có hai bản dữ liệu:

- Bản gốc, gọi là `strict`: tuần có bán giữ số lượng đã ghi nhận; tuần chưa rõ giữ `NULL`.
- Bản thử nghiệm, gọi là `scenario`: giữ bản gốc, thêm nhãn 0 giả định cho những tuần đạt quy tắc Tier A. Không sửa nhãn của bản gốc.

## 2. Đã kiểm tra những gì?

Đã đọc số dòng, tên cột và mã kiểm tra SHA-256 của cả 27 file CSV. Cả 27 file trong bản dữ liệu của lần chạy đều khớp với dữ liệu gốc hiện có.

Phần dựng nhãn dùng đơn hàng, dòng bán, SKU và sản phẩm. Phần kiểm tra nhãn nối thêm dữ liệu xuất nhập kho, nhận hàng và danh mục kênh bán. Các bảng khách hàng, thanh toán và danh mục khác không được dùng để tự chứng nhận một tuần không bán.

Giao dịch được xử lý theo quy tắc sẵn có: bỏ dòng trùng hoàn toàn, loại đơn hủy, tách trường hợp trùng ID nhưng khác nội dung, kiểm tra ngày, mã SKU và số lượng. Không bỏ một giao dịch chỉ vì giá bằng 0 hoặc thiếu giá vốn.

Sau khi làm sạch có 556.094 dòng bán trong toàn bộ thời gian của nguồn. Cả 556.094 dòng đều khớp với movement bán hàng tương ứng. Trong đó, 2.833 dòng nằm ngoài các tuần dùng cho bài toán. Phần nằm trong bảng nhãn có tổng 618.745 sản phẩm.

Đã dựng lại nhãn từ nguồn và so với bản gốc: số lượng, trạng thái nhãn và khóa SKU-tuần khớp nhau. Mã SHA-256 của file ground truth trước và sau không đổi. Việc khớp movement chỉ cho thấy các giao dịch đã thấy khớp với nhau, không chứng minh nguồn không bỏ sót giao dịch.

Không dùng LLM bên ngoài để gán nhãn. Các điều kiện trong tài liệu kiểm tra được bằng code nên dùng code để dễ chạy lại và xem căn cứ. Không gửi dữ liệu khách hàng sang dịch vụ LLM.

## 3. Kết quả nhãn

Bảng gồm 902 SKU, 130 tuần, từ tuần 03/07/2023 đến tuần 22/12/2025. Tổng cộng 117.260 dòng SKU-tuần.

| Loại nhãn | Bản gốc | Bản thử nghiệm |
|---|---:|---:|
| Có bán ghi nhận | 68.317 | 68.317 |
| Zero đã xác minh | 0 | 0 |
| Zero giả định Tier A | 0 | 1.136 |
| Chưa rõ, giữ NULL | 48.943 | 47.807 |
| Tổng số dòng | 117.260 | 117.260 |

1.136 tuần Tier A thuộc 78 SKU. Trong đó có 209 tuần có thêm bằng chứng nhận hàng được chấp nhận. Đây vẫn là 1.136 số 0 theo giả định, không phải zero đã được xác minh.

Train dùng để mô hình học. Validation dùng chọn cấu hình. Test dùng chấm sau khi đã chọn xong, không dùng để điều chỉnh mô hình.

| Tập dữ liệu | Nhãn có bán | Zero giả định Tier A | Còn NULL trong bản thử nghiệm |
|---|---:|---:|---:|
| Train, đến 24/03/2025 | 44.927 | 798 | 36.357 |
| Validation, 31/03/2025 - 04/08/2025 | 10.997 | 177 | 5.964 |
| Test, 11/08/2025 - 22/12/2025 | 12.393 | 161 | 5.486 |

## 4. Quy tắc gán 0 được áp dụng thế nào?

Theo [quy tắc đã thống nhất](zero_label_scenario_rules.md), một tuần vào Tier A khi không có dòng bán hoàn tất hợp lệ, tuần nằm trong khoảng ngày sản phẩm, không có xung đột ngày bán hoặc lỗi nối/đối soát chưa giải quyết, và tồn khả dụng tái dựng dương ở cuối cả 7 ngày.

Ngoài các điều kiện trên còn một giả định: file đơn hàng đã chứa đầy đủ giao dịch của các kênh và ngày liên quan. Dữ liệu hiện tại chưa chứng minh được giả định này. Vì vậy nhãn mới mang tên `ASSUMED_ZERO_STATIC_EXTRACT_NOT_VERIFIED`, không phải `verified_zero`.

Trong file xuất, `WeeklyQuantity` và `label_status` gốc được giữ nguyên. Giá trị thử nghiệm nằm ở `scenario_quantity` và `scenario_label_status`. Có thêm tier, căn cứ gán nhãn và giả định đi kèm. Nhãn đang chờ người có hiểu biết nghiệp vụ duyệt; chưa có người xác nhận chúng là zero thật.

Tier B chỉ có dấu hiệu hỗ trợ nhưng chưa đủ Tier A. Cách lọc đang dùng tìm được 36 tuần: 33 Train và 3 Validation. Những tuần này vẫn giữ NULL, không train như số 0. Chưa dùng hết mọi cách xét Tier B trong tài liệu, chẳng hạn tín hiệu có bán ở hai phía của tuần thiếu.

Tier C là phần còn lại, chưa đủ điều kiện hoặc có vấn đề cần kiểm tra. Không tự gán 0, cũng không tự kết luận SKU đã ngừng bán. Có 23 SKU phát sinh bán ngoài khoảng ngày sản phẩm; các nhãn bán dương vẫn được giữ, còn metadata cần xem lại.

## 5. Nhận xét về quy tắc

Quy tắc này dùng để thử tác động của việc gán 0 thì hợp lý. Chưa đủ để nói đã bổ sung được ground truth zero đúng hoàn toàn.

Điểm cần lưu ý nhất là "tồn dương đủ 7 ngày". Code hiện tính tồn cuối mỗi ngày và cộng tất cả địa điểm. Hàng có thể chỉ nằm ở kho, chưa lên kệ; cũng có thể hết hàng giữa ngày rồi cuối ngày mới nhập thêm. Tồn dương cuối ngày không chứng minh SKU luôn mua được trong ngày.

Ngày sản phẩm cũng không phải lịch mở bán của từng SKU ở từng cửa hàng hoặc kênh. Nhiều `ActiveTo` để trống. Không nên dùng riêng trường này để khẳng định SKU đang bán hay đã ngừng bán.

Điểm còn thiếu lớn nhất là bằng chứng dữ liệu đơn hàng đã được lấy đủ theo kênh và ngày. Không thấy đơn bán có thể là không bán, cũng có thể là thiếu log. Khớp tồn kho hay khớp movement không tự giải quyết được việc này.

Đề xuất hiện tại là giữ 1.136 nhãn trong bản thử nghiệm riêng. Muốn chuyển sang zero đã xác minh cần thêm bằng chứng SKU thực sự được mở bán và dữ liệu đơn hàng đủ. Mô hình có MAE tốt hơn cũng không thay thế được hai điều đó.

## 6. Chạy lại ranking để trả lời câu gì?

Câu hỏi là: thêm các số 0 giả định vào dữ liệu train có giúp mô hình dự báo tốt hơn trên những tuần có đáp án gốc hay không?

Hai bản được train lại với cùng đặc trưng, cách chia thời gian, cấu hình thử và seed. Khác biệt là bản thử nghiệm được dùng thêm nhãn 0 Tier A đã nằm trong phần Train ở thời điểm đó. Không dùng zero giả định của Validation/Test để chọn tham số hoặc dừng sớm.

Đặc trưng vẫn tính từ lịch sử strict cho cả hai bản. Nếu đưa zero mới vào cả lag và đặc trưng nhóm thì đầu vào cũng đổi, không còn đo riêng tác động của nhãn Train nữa. Mỗi mốc thời gian đều fit lại phần xử lý dữ liệu từ lịch sử trước mốc đó. Không dùng dữ liệu tương lai để cố giữ đủ 190 cột.

RF, HGB và TabM cùng được chấm trên đúng các dòng có nhãn gốc. MA4 được báo riêng vì chỉ dự báo được khi đủ bốn tuần lịch sử. Có thêm bảng chấm trên giao các dòng mà cả bốn phương pháp đều dự báo được.

Ranking chính dùng MAE trung bình qua sáu lần đánh giá theo thời gian. MAE cho biết trung bình mỗi dòng SKU-tuần dự báo lệch bao nhiêu sản phẩm; càng thấp càng tốt. Nếu bằng nhau, xét độ dao động rồi tên mô hình. Mỗi họ có bốn cấu hình thử, seed 317. Cách tăng dữ liệu train giữ nguyên: một bản sao mỗi dòng, hệ số theo SKU trong khoảng 0,75 - 1,25; không áp dụng cho Validation/Test.

Điểm trên các zero do quy tắc tự tạo chỉ là kết quả phụ. Không dùng điểm đó làm bằng chứng zero đã đúng. Test lịch sử đã từng được xem trong các phân tích trước, nên đây là so sánh lại trên dữ liệu cũ, không phải một bộ Test hoàn toàn chưa từng xem.

## 7. Ranking đã hoàn tất

Trước khi dừng máy local đã hoàn tất hai trong sáu lần chấm. Bảng dưới là kết quả local tạm lúc đó, giữ để xem lại; **không dùng thay bảng Kaggle cuối cùng**. TabM có sai khác số nhỏ giữa môi trường local và cloud. MAE thấp hơn là tốt hơn.

| Lần chấm | Số dòng chung | Model | MAE bản gốc | MAE bản thêm zero |
|---|---:|---|---:|---:|
| 1 | 6.661 | RF | 2,6531 | 2,6524 |
| 1 | 6.661 | HGB | 2,6151 | 2,6212 |
| 1 | 6.661 | TabM | 2,7128 | 2,7011 |
| 2 | 6.916 | RF | 2,5221 | 2,5303 |
| 2 | 6.916 | HGB | 2,4937 | 2,4853 |
| 2 | 6.916 | TabM | 2,5491 | 2,5546 |

Lần đầu RF và TabM tốt hơn một ít, HGB kém hơn một ít. Lần sau HGB tốt hơn, RF và TabM kém hơn. HGB vẫn có MAE thấp nhất trong cả hai lần, ở cả hai bản. Chưa thấy việc thêm zero giúp đều qua các mốc. Hai lần chấm chưa đủ để kết luận ranking cuối hoặc đưa quy tắc vào pipeline chính.

Lượt [Kaggle private](https://www.kaggle.com/code/hexx123/sku-zero-label-paired-ranking) đã hoàn tất lúc 22:21 ngày 18/12/2026 giờ Việt Nam. Output có `ranking_completed=true`, không hết thời gian, đủ sáu mốc và Validation/Test. Đã tải về, tính lại điểm từ 491.320 dòng dự báo và kiểm tra hash, tất cả khớp.

| Model | MAE trung bình sáu mốc, bản gốc | Bản thêm zero | Hạng |
|---|---:|---:|---:|
| HGB | 2,504777 | 2,498524 | 1 |
| RF | 2,543879 | 2,543692 | 2 |
| TabM | 2,565911 | 2,555048 | 3 |

HGB tốt hơn ở 5/6 mốc, giảm khoảng 0,25% MAE trung bình. Trên Test, HGB từ 2,489297 xuống 2,477594, RF từ 2,546838 xuống 2,542833, nhưng TabM từ 2,548724 tăng lên 2,598406. Ranking không đổi. Có nhóm SKU bị xấu đi, nên chưa dùng cách gán zero làm mặc định. Xem [báo cáo kết quả](zero_label_kaggle_results.md) để đọc CI, nhóm bị ảnh hưởng và giới hạn của lượt chạy.

Gói đưa lên Kaggle có checkpoint cũ hơn một lần chấm so với checkpoint local. Kaggle đã chạy lại phần chưa có trong gói. Không ghép điểm local mới hơn vào bảng kết quả cloud. Xem [hướng dẫn Kaggle](zero_label_kaggle.md) để lấy output.

## 8. Đã push những gì?

Mọi thay đổi nằm trên nhánh [experiment/zero-label-ground-truth-20261218](https://github.com/nquynh06/SKU-Weekly-Sales-Forecasting/tree/experiment/zero-label-ground-truth-20261218). Chưa merge vào main. Không đổi dữ liệu serving, model đang dùng hoặc các file chỉ đến bản chạy hiện hành.

Đã push báo cáo này, tài liệu quy tắc, script dựng nhãn và chạy ranking, script đóng gói Kaggle, test và các file báo cáo kết quả tạm. Dữ liệu nguồn 27 bảng, model đã train, cache và token không được đưa vào Git.

Các file cần đọc nằm trong thư mục `/home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/zero_label_experiment/20261218/reports/`:

| File | Nội dung |
|---|---|
| `ground_truth_labels.csv.gz` | Đủ 117.260 dòng, có nhãn gốc và cột nhãn thử nghiệm; đọc bằng `pandas.read_csv` |
| `tier_a_labels_review.csv` | 1.136 tuần Tier A, có căn cứ để xem lại |
| `tier_b_review_only.csv` | 36 tuần cần xem thêm, vẫn giữ NULL |
| `source_27_table_audit.csv` | Số dòng, cột và SHA-256 của 27 bảng |
| `ground_truth_verification.json` | Kết quả dựng lại, đối soát và hash nhãn gốc |
| `label_counts.csv` | Số nhãn từng loại theo Train/Validation/Test |
| `origin_scores.csv` | Điểm từng lần chấm đã hoàn tất, chưa phải ranking cuối |
| `candidate_search.json` | Các cấu hình đã thử và điểm chọn tham số |
| `feature_contracts.json` | Danh sách đặc trưng và hash đầu vào từng mốc |
| `partial_paired_week_bootstrap_NOT_FINAL.csv` | Khoảng tin cậy tạm của lần chấm đầu, không phải đủ sáu lần |

Kaggle chỉ có dữ liệu cần để tiếp tục ranking: nhãn, đặc trưng tồn kho, ba bảng danh mục và checkpoint. Không upload bảng khách hàng hoặc toàn bộ giao dịch. Dataset và notebook đều private. Output đã được tải về và kiểm tra. Bộ kết quả cuối nằm tại `/home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/kaggle_zero_label/20261218-completed/reports/`, tách khỏi các báo cáo local tạm.

## 9. Kiểm tra và kết luận

Bộ test mới nhất đạt 66 passed, 1 skipped. Đã kiểm tra không sửa nhãn gốc, không dùng zero tương lai để train, hai bản giữ cùng đặc trưng, cách tính điểm, resume và gói Kaggle không chứa bảng khách hàng/token. Gói đã được giải nén sang thư mục khác và dựng được 117.260 dòng với 190 đặc trưng ở mốc kiểm tra. Bộ kiểm tra output cuối đã tính lại MAE/RMSE/WAPE/bias, ranking và bootstrap, không cần train lại model.

Chạy pytest trên cả thư mục legacy gặp lỗi có sẵn `ModuleNotFoundError: No module named 'models.MA4'`. Bộ test hiện hành trong `/home/hexx/SKU-Weekly-Sales-Forecasting/tests/` chạy được. Không sửa mô hình legacy ngoài yêu cầu này.

Phần dựng nhãn, kiểm tra ground truth và ranking đầy đủ đã xong. Có 1.136 zero giả định để thử, chưa có zero mới được xác minh. HGB cải thiện nhẹ nhưng chưa đủ lý do chuyển cách gán zero thành mặc định. Giữ nhánh thử nghiệm, không tích hợp pipeline chính.