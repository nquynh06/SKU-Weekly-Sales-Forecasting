# Chạy ranking trên Kaggle

## Job đang chạy

Notebook: <https://www.kaggle.com/code/hexx123/sku-zero-label-paired-ranking>.

Dataset: <https://www.kaggle.com/datasets/hexx123/sku-zero-label-ranking-input>.

Cả hai đều private. Kaggle chạy CPU, giữ cách train và cấu hình giống máy local. API đã xác nhận job `RUNNING`. Máy local đã dừng train và giữ checkpoint. Có thể tắt máy local; job trên Kaggle vẫn chạy riêng.

`RUNNING` không có nghĩa ranking đã xong. Lần kiểm tra lúc bàn giao chưa lấy được nội dung log, nên chưa xác nhận model đã chạy đến mốc nào trên cloud. Khi job xong vẫn phải kiểm tra output.

Bằng chứng bàn giao nằm tại `/home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/kaggle_zero_label/20261218/reports/cloud_handoff.json`. Notebook có ID `153070071`, dataset có ID `14551675`, bản upload đầu tiên là version 1.

## Đã đưa gì lên Kaggle?

Gói upload khoảng 5 MB, gồm code, nhãn gốc và nhãn thử nghiệm, đặc trưng tồn kho, ba bảng danh mục, checkpoint và kết quả các cấu hình đã thử. Không có bảng khách hàng, thanh toán hoặc toàn bộ đơn hàng/dòng bán. Không có API token trong gói.

Gói có checkpoint `select_1` và `score_2_select_2`, tức đã chọn cấu hình lần đầu và chấm xong một mốc. Trước khi dừng, máy local chạy thêm được `score_3_select_3`. Checkpoint local mới hơn này vẫn được giữ riêng, không ghép vào job cloud đang chạy. Kaggle sẽ chạy lại phần chưa có trong gói.

27 bảng nguồn đã được kiểm tra khi dựng nhãn ở local. Kaggle chỉ tiếp tục ranking, không kiểm tra lại toàn bộ 27 bảng.

Notebook kiểm tra SHA-256 của file, cài đúng phiên bản thư viện rồi chạy tiếp. Không bật GPU giữa chừng để tránh trộn kết quả khác cách chạy. Không dùng manifest chứa đường dẫn local trên cloud; Kaggle tạo manifest mới. Dataset để license `unknown`, không tự gán giấy phép mở cho dữ liệu nguồn.

## Lấy kết quả

Vào tab Output của notebook, tải `EXECUTION_STATUS.json`, `zero-label-results.zip` và `ranking.log`.

Chỉ coi ranking đã xong khi `EXECUTION_STATUS.json` có `ranking_completed=true` và manifest có `status=completed`. Notebook có thể chạy xong nhưng ranking vẫn thiếu, chẳng hạn hết thời gian hoặc một model lỗi. Khi đó file trạng thái sẽ ghi chưa xong; checkpoint đã lưu dùng để chạy tiếp.

Có thể kiểm tra và tải bằng CLI:

```bash
/home/hexx/.local/bin/kaggle kernels status hexx123/sku-zero-label-paired-ranking
/home/hexx/.local/bin/kaggle kernels logs hexx123/sku-zero-label-paired-ranking
/home/hexx/.local/bin/kaggle kernels output hexx123/sku-zero-label-paired-ranking \
  -p /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/kaggle_zero_label/downloaded
```

Kết quả không tự push lên GitHub. Sau khi tải về cần xem trạng thái, kiểm tra điểm và đủ sáu mốc chấm rồi mới push báo cáo vào nhánh `experiment/zero-label-ground-truth-20261218`. Không đổi main hoặc model đang phục vụ.

## Giới hạn thời gian và checkpoint

Notebook đặt thời gian train tối đa 10 giờ để còn xuất file kết quả. Giới hạn thực tế của Kaggle tùy tài khoản và quota. Nếu Kaggle dừng hẳn session trước lúc lưu output, phần chưa lưu có thể mất. Vì vậy không thể hứa một lần chạy sẽ luôn đủ.

Checkpoint chỉ giữ phần đã xong. Không nạp file `joblib` không rõ nguồn vì nó có thể chạy code khi đọc. Không chạy hai tiến trình ranking cùng ghi vào một thư mục output.

## Nếu cần đóng gói lại

Script nằm tại `/home/hexx/SKU-Weekly-Sales-Forecasting/scripts/package_zero_label_kaggle.py`. Gói đã upload nằm trong `/home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/kaggle_zero_label/upload-20261218/`.

Lệnh dưới tạo một gói mới. Chọn thư mục output chưa tồn tại:

```bash
/home/hexx/SKU-Weekly-Sales-Forecasting/.venv/bin/python \
  /home/hexx/SKU-Weekly-Sales-Forecasting/scripts/package_zero_label_kaggle.py \
  --baseline /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/end_to_end/20261217T144356196677Z \
  --research /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/missing_weeks/20261217T151513973861Z \
  --run /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/zero_label_experiment/20261218 \
  --output /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/kaggle_zero_label/new-package \
  --owner hexx123
```

Trong gói, `dataset/` chứa file dữ liệu, `kernel/` chứa notebook và metadata. `bundle-manifest.json` ghi phiên bản thư viện, mã kiểm tra và các mốc đã xong. Không copy file `.tmp` hoặc model đang train.

## Nếu cần upload một job mới

Có thể upload bằng trình duyệt: tạo dataset private, upload file zip, import notebook và thêm dataset đó làm Input. Chọn CPU, bật Internet để cài thư viện. Dùng **Save Version > Save & Run All**, không chỉ chạy interactive rồi đóng trang.

CLI được cài riêng, không đụng môi trường ML. Bản `kaggle==2.2.5` thiếu dependency `six` khi cài thường; lệnh đã dùng là `uv tool install --with six kaggle`. Khi tạo dataset, mặc định là private, không thêm `--public`. Với dataset đã tồn tại phải tạo version mới, không chạy lại lệnh create để ghi đè.

## Kiểm tra đã làm

Đã giải nén gói sang thư mục khác, kiểm tra toàn bộ SHA-256, đọc checkpoint và dựng được 117.260 dòng với 190 đặc trưng ở mốc kiểm tra. Bộ test đạt 65 passed, 1 skipped. Có kiểm tra metadata private, gói không chứa bảng khách hàng/token, cú pháp notebook và khả năng chạy tiếp.

Đây là kiểm tra gói trên local và xác nhận job đã được Kaggle nhận. Không phải kết quả ranking đầy đủ trên cloud.

## API token

Token từng gửi trong chat cần thu hồi tại <https://www.kaggle.com/settings/api> rồi thay token mới. File local là `/home/hexx/.kaggle/access_token`, quyền `600`. Không đặt token trong Git, notebook hoặc dataset. Notebook không cần token để tiếp tục chạy sau khi job đã được nhận.