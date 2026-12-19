# Kết quả ranking sau khi thêm zero giả định

Kaggle đã chạy xong version 1 của [notebook](https://www.kaggle.com/code/hexx123/sku-zero-label-paired-ranking). Không hết thời gian, không lỗi cuối lượt. Đã đủ sáu mốc chấm, Validation và Test. Phần ranking trên máy chủ chạy khoảng 2 giờ 42 phút, kết thúc lúc 22:21 ngày 18/12/2026 giờ Việt Nam. Số này không tính thời gian đã chạy trên local trước khi chuyển checkpoint.

Đã tải output về và tính lại điểm từ 491.320 dòng dự báo. Đã kiểm tra 15 hash báo cáo, 168 lượt thử cấu hình, số nhãn Train từng mốc, khóa SKU-tuần chung giữa hai bản, ranking và khoảng tin cậy. Tất cả khớp file Kaggle. Nhãn gốc và các tập chia thời gian không đổi. Pipeline chính chưa được cập nhật.

## Ranking có đổi không?

Không. Cả hai bản vẫn xếp HGB trước RF, rồi TabM. Bảng dưới dùng MAE trung bình của sáu mốc, chấm trên cùng các dòng có nhãn gốc. Thấp hơn là tốt hơn.

| Model | Bản gốc | Bản thêm zero | Chênh lệch | Hạng cả hai bản |
|---|---:|---:|---:|---:|
| HGB | 2,504777 | 2,498524 | -0,006254 | 1 |
| RF | 2,543879 | 2,543692 | -0,000187 | 2 |
| TabM | 2,565911 | 2,555048 | -0,010864 | 3 |

HGB giảm MAE khoảng 0,25%, tốt hơn ở 5/6 mốc. Đây là cải thiện nhỏ, không phải thay đổi lớn về khả năng dự báo. Độ dao động MAE giữa các mốc của HGB tăng từ 0,0562 lên 0,0605; mốc kém nhất cũng hơi xấu hơn.

## Chênh lệch có rõ không?

Đã dùng bootstrap theo tuần, lấy lại mẫu 5.000 lần. Bảng này gộp 38.357 dòng strict-known trong sáu mốc. Số âm nghĩa bản thêm zero tốt hơn.

| Model | Chênh lệch MAE gộp | Khoảng tin cậy 95% |
|---|---:|---|
| HGB | -0,006480 | [-0,010328; -0,002554] |
| RF | +0,000202 | [-0,002916; +0,003441] |
| TabM | -0,010255 | [-0,021889; +0,000917] |

Khoảng của HGB nằm hoàn toàn dưới 0, hỗ trợ nhận xét rằng HGB cải thiện nhẹ trong lượt chạy này. RF gần như không đổi. TabM có MAE trung bình thấp hơn nhưng khoảng vẫn đi qua 0, chưa rõ như HGB.

Chênh lệch gộp không đúng bằng chênh lệch trong bảng ranking vì hai bảng tính khác nhau. Ranking coi mỗi mốc có trọng số bằng nhau. Bảng gộp tính trên từng dòng, nên mốc nhiều dòng có trọng số lớn hơn. Vì vậy RF có thể âm rất nhẹ ở bảng đầu nhưng dương rất nhẹ ở bảng gộp; không phải lỗi tính điểm.

## Validation và Test

Validation có 10.934 dòng chung đủ điều kiện, Test có 12.320 dòng. Bản thêm zero không dùng nhãn giả định trong Validation/Test để chọn tham số. Bảng dưới chỉ chấm nhãn gốc đã biết.

| Tập | Model | MAE bản gốc | MAE bản thêm zero | Chênh lệch |
|---|---|---:|---:|---:|
| Validation | RF | 2,491892 | 2,486136 | -0,005756 |
| Validation | HGB | 2,471784 | 2,464944 | -0,006839 |
| Validation | TabM | 2,440408 | 2,443412 | +0,003004 |
| Test | RF | 2,546838 | 2,542833 | -0,004004 |
| Test | HGB | 2,489297 | 2,477594 | -0,011704 |
| Test | TabM | 2,548724 | 2,598406 | +0,049682 |

TabM vẫn đứng đầu nếu chỉ nhìn Validation cuối. HGB đứng đầu trên Test và ranking sáu mốc. Thêm zero không giải quyết việc TabM/HGB đổi thứ hạng giữa Validation và Test.

Trên Test, HGB giảm MAE khoảng 0,47%, từ 2,4893 xuống 2,4776. RMSE giảm từ 3,4324 xuống 3,4250. WAPE giảm từ 28,1713% xuống 28,0389%, tức 0,1324 điểm phần trăm. Khoảng tin cậy của chênh lệch MAE là [-0,018784; -0,004699].

RF tốt hơn một ít. TabM kém hơn khoảng 1,95% MAE, khoảng tin cậy chênh lệch là [+0,027959; +0,071758]. Không nên nói thêm zero giúp mọi mô hình.

## MA4 có được so cùng không?

Có bảng riêng cho giao 10.662 dòng Test mà cả bốn cách đều có dự báo. Không lấy MA4 trên một nhóm khác rồi so trực tiếp với bảng 12.320 dòng ở trên.

| Model | MAE bản gốc | MAE bản thêm zero |
|---|---:|---:|
| MA4 | 3,098199 | 3,098199 |
| RF | 2,739274 | 2,737126 |
| HGB | 2,671640 | 2,667717 |
| TabM | 2,750640 | 2,803653 |

MA4 không đổi vì hai bản dùng cùng lịch sử strict để tính đặc trưng. HGB vẫn tốt nhất trên nhóm chung này.

## Có nhóm nào kém đi không?

Có. HGB tốt hơn trên Test nhìn chung, nhưng không phải mọi SKU hoặc mức sản lượng đều tốt hơn.

| Nhóm theo số lượng bán thực tế trên Test | Số dòng | Chênh lệch MAE của HGB |
|---|---:|---:|
| 1 - 3 sản phẩm/tuần | 3.196 | -0,047370 |
| 4 - 10 sản phẩm/tuần | 5.328 | +0,008075 |
| Từ 11 sản phẩm/tuần | 3.796 | -0,009436 |

Đây là chia nhóm để đọc kết quả sau khi chấm, không phải phân khúc đã chọn trước. Nhóm 4 - 10 kém hơn nhẹ. Một số SKU kém hơn nhiều hơn mức trung bình; chẳng hạn `SKU0000478` tăng MAE khoảng 0,8315 trên 20 tuần Test. Chưa có ngưỡng nghiệp vụ để gọi mức này là chấp nhận được hay không.

Các file `hgb_group_deltas.csv`, `hgb_sku_deltas.csv`, `hgb_week_deltas.csv` giữ chi tiết. Nhóm SKU có Tier A được xác định từ toàn bộ danh sách ứng viên, chỉ dùng mô tả kết quả, không coi là phân nhóm biết trước tại từng mốc.

## Nhãn thực sự được dùng bao nhiêu?

Vẫn có 1.136 zero giả định trong bảng nhãn: 798 Train, 177 Validation, 161 Test. Tuy nhiên không phải dòng nào cũng đủ lịch sử để mô hình dự báo.

Ở Train chính thức, bản thử nghiệm dùng thêm 743/798 zero; các dòng còn lại chưa đủ điều kiện lịch sử. Khi refit trước Test, được thêm 896 zero trong quá khứ. Test chấm thêm được 154/161 zero ở bảng phụ theo giả định.

Các điểm trong báo cáo chính vẫn chỉ dựa trên nhãn gốc đã biết. Zero giả định vẫn mang `ASSUMED_ZERO_STATIC_EXTRACT_NOT_VERIFIED`. Số zero mới đã xác minh vẫn là 0.

## Những giới hạn cần nói rõ

Lượt Kaggle tiếp tục từ checkpoint và cache candidate đã chạy local, không phải train mới hoàn toàn trên cloud. Local dùng Python 3.11, Kaggle dùng Python 3.13. Các thư viện chính được ghim phiên bản và đều chạy CPU, nhưng không thể gọi hai môi trường giống hệt từng bit. Có sai khác số nhỏ của TabM giữa các lượt local/cloud; hai bản strict/scenario trong phần tiếp tục vẫn dùng cùng môi trường Kaggle.

Số đặc trưng theo mốc là 190 - 196 vì encoder/clustering được fit lại trên lịch sử từng mốc. Train/Validation/Test cuối có 195 đặc trưng. Hai bản vẫn dùng cùng danh sách cột và cùng giá trị đầu vào ở từng mốc; không được mô tả toàn bộ lượt là luôn cố định 190 cột.

Mới chạy một seed. Chưa thử cố tình thay đổi một phần các zero giả định để đo tác động khi gán nhãn sai. Test là dữ liệu lịch sử đã từng được xem. Đánh giá dùng ngày giao dịch và giả định nhãn quá khứ đã có, chưa có lịch sử thời điểm đơn thực sự được xác nhận hoàn tất.

Hai bản có cùng ngân sách tuning, nhưng được chọn cấu hình riêng trên Validation. HGB bản gốc chọn squared-error, bản thêm zero chọn Poisson ở split cuối. Vì vậy đây là so sánh cách xử lý nhãn cùng quy trình tuning, không phải chỉ đổi nhãn rồi giữ nguyên đúng một model/config đã khóa. Không gọi đây là phép thử duy nhất của HGB champion cũ với tham số cố định.

## Kết luận

Ranking đầy đủ đã xong. HGB vẫn đứng đầu; thêm zero giúp HGB nhẹ trong lượt này. RF gần như không đổi theo sáu mốc. TabM không ổn định và xấu hơn trên Test.

Chưa đưa vào pipeline chính. Lợi ích HGB nhỏ, có SKU bị xấu đi, chưa kiểm tra độ nhạy khi gán sai nhãn và chưa có bằng chứng xác minh zero thật. Giữ nhánh `experiment/zero-label-ground-truth-20261218` để xem tiếp.

Báo cáo gốc từ Kaggle, file dự báo và kết quả kiểm tra local nằm tại `/home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/kaggle_zero_label/20261218-completed/reports/`. `paired_predictions.csv.gz` là bản chia sẻ đủ 491.320 dòng để tính lại điểm, không phải dữ liệu đầu vào pipeline. `local_verification.json` ghi các kiểm tra đã chạy. Không push model/cache/token, không sửa main hoặc con trỏ serving.