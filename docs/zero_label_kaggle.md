# Chạy ranking zero-label trên Kaggle private

## An toàn tài khoản

Token từng gửi trong chat cần được **revoke** tại <https://www.kaggle.com/settings/api> và thay bằng token mới. Credential local nằm tại `/home/hexx/.kaggle/access_token`, quyền file `600`; không đặt token trong repo, notebook hoặc dataset. Gói chuyển máy không đọc, lưu hay upload token. Notebook không cần token để chạy sau khi job đã submit.

## Gói chuyển máy

Script `/home/hexx/SKU-Weekly-Sales-Forecasting/scripts/package_zero_label_kaggle.py` tạo:

- `dataset/zero-label-bundle.zip`: code, nhãn strict/scenario, inventory features, ba bảng danh mục, checkpoint và cache candidate hoàn tất.
- `kernel/zero-label-ranking.ipynb`: notebook xác minh checksum, cài đúng phiên bản đã chạy, tiếp tục CPU ranking.
- `bundle-manifest.json`: provenance, phiên bản thư viện, checksum, origin đã hoàn tất.
- Khi truyền `--owner`: metadata dataset/notebook cho Kaggle CLI, notebook luôn `is_private=true`, GPU tắt. Dataset dùng license `unknown`, không tự cấp giấy phép mở cho nguồn.

Không kèm bảng Customers, Payments, SalesOrders, SalesOrderLines, token hoặc toàn bộ 27 bảng nguồn. Ground truth đã được audit trước đó; Kaggle chỉ tiếp tục ranking. Bảng nguồn gốc 27 CSV không có trên Kaggle nên không được gọi đây là audit lại 27 bảng trên cloud.

CPU và ngân sách model giữ nguyên. Không bật GPU giữa chừng rồi ghép với checkpoint CPU. Không chuyển manifest chứa đường dẫn tuyệt đối của máy local; lượt chạy Kaggle tạo manifest mới. `joblib` chỉ nạp checkpoint do chính dự án tạo, không nạp file không tin cậy.

## Upload thủ công, không cần API

1. Tạo **New Dataset** tại <https://www.kaggle.com/datasets>, upload `/home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/kaggle_zero_label/20261218/dataset/zero-label-bundle.zip`. Chọn **Private**, không Publish.
2. Tạo notebook, import `/home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/kaggle_zero_label/20261218/kernel/zero-label-ranking.ipynb`; **Add Input** dataset private vừa tạo.
3. Chọn CPU, bật Internet để cài dependency. Kiểm tra quota/thời lượng session của tài khoản.
4. Chọn **Save Version → Save & Run All**. Sau khi Kaggle báo job đã được nhận/đang chạy trên máy chủ, có thể tắt máy local. Không chỉ chạy interactive rồi đóng trang.
5. Đọc `EXECUTION_STATUS.json` trong Output. Chỉ khi `ranking_completed=true` và manifest `status=completed` mới có kết quả đầy đủ. Tải `zero-label-results.zip`, `ranking.log`.

Notebook dừng sau ngân sách 10 giờ để còn thời gian xuất output; giới hạn Kaggle thực tế có thể khác theo quota. Notebook chạy xong **không nhất thiết ranking đã xong**: nếu hết thời gian hoặc model lỗi, output ghi incomplete và giữ checkpoint đã hoàn tất. Kaggle kill cứng trước khi lưu output có thể mất phần chưa được lưu. Không cam kết chạy nền vô hạn.

## Đóng gói lại

Chọn output mới mỗi lần. Khi tiến trình local đang chạy, gói chụp checkpoint/candidate đã lưu nguyên tử; không copy file `.tmp` hoặc model đang fit.

```bash
/home/hexx/SKU-Weekly-Sales-Forecasting/.venv/bin/python \
  /home/hexx/SKU-Weekly-Sales-Forecasting/scripts/package_zero_label_kaggle.py \
  --baseline /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/end_to_end/20261217T144356196677Z \
  --research /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/missing_weeks/20261217T151513973861Z \
  --run /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/zero_label_experiment/20261218 \
  --output /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/kaggle_zero_label/20261218
```

## Upload bằng API sau khi đã thay token an toàn

Cần Kaggle CLI riêng ngoài môi trường ML, username Kaggle xác thực và metadata tạo với `--owner`. Không có CLI Kaggle trong dependencies ML; không cài vào môi trường ML chỉ để upload. Bản CLI `kaggle==2.2.5` hiện cần bổ sung `six` do lỗi dependency của CLI: dùng `uv tool install --with six kaggle` nếu máy có `uv`.

- `kaggle datasets create -p /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/kaggle_zero_label/20261218/dataset`: mặc định private; **không** thêm `--public`.
- Sau khi dataset xử lý thành công: `kaggle kernels push -p /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/kaggle_zero_label/20261218/kernel` để submit server execution.
- Kiểm tra status của kernel bằng ID trong metadata; chỉ báo đã chuyển chạy thành công khi API xác nhận job.

Không tự push kết quả từ notebook sang GitHub: notebook không chứa GitHub credential. Khi tải kết quả về, review/checksum rồi commit riêng report lên nhánh thực nghiệm; không cập nhật main, serving hoặc champion.

## Kiểm tra gói thực tế

Gói local ban đầu khoảng 4,6 MB; bản upload có thêm candidate cache, khoảng 5 MB. Đã giải nén sang thư mục tạm tách biệt, xác minh toàn bộ checksum, nạp checkpoint và chạy feature builder với **117.260 dòng / 190 đặc trưng**. Bộ test đạt **65 passed, 1 skipped**; bao gồm privacy allowlist, metadata private, cú pháp notebook và resume ranking. Đây là kiểm tra local, không phải xác nhận ranking cloud đã hoàn thành.

## Handoff Kaggle đã xác nhận — 18/12/2026

- Notebook: <https://www.kaggle.com/code/hexx123/sku-zero-label-paired-ranking>, version 1, ID `153070071`.
- Dataset: <https://www.kaggle.com/datasets/hexx123/sku-zero-label-ranking-input>, version 1, ID `14551675`.
- API xác nhận dataset `ready`, dataset và notebook đều **private**, CPU, Internet bật, server status **RUNNING** tại thời điểm handoff.
- Đã dừng lượt training local, bảo toàn checkpoint. Gói upload tiếp tục từ `select_1`, `score_2_select_2`; checkpoint local mới hơn có thêm `score_3_select_3` nhưng không tự ghép vào job cloud đang chạy.
- Log cloud chưa trả nội dung khi kiểm tra; `RUNNING` xác nhận server job đang hoạt động, chưa chứng minh sáu origin đã fit xong. Không gọi job đã hoàn thành cho đến khi kiểm tra output.
- Có thể tắt máy local sau handoff; Kaggle giữ job độc lập. Không cần giữ VS Code, trình duyệt hay token local đang mở.
- Bằng chứng report-only: `/home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/kaggle_zero_label/20261218/reports/cloud_handoff.json`.

Kiểm tra/lấy output sau đó:

```bash
/home/hexx/.local/bin/kaggle kernels status hexx123/sku-zero-label-paired-ranking
/home/hexx/.local/bin/kaggle kernels logs hexx123/sku-zero-label-paired-ranking
/home/hexx/.local/bin/kaggle kernels output hexx123/sku-zero-label-paired-ranking \
  -p /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/kaggle_zero_label/downloaded
```

Kết quả chưa tự cập nhật GitHub. Sau khi hoàn tất, tải về và review `EXECUTION_STATUS.json`, manifest, ranking/CI; chỉ push report vào nhánh `experiment/zero-label-ground-truth-20261218`.