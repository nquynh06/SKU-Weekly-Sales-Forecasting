# Rà soát ground truth và nhánh zero giả định — 18/12/2026

## Kết luận về quy tắc

Quy tắc trong [zero_label_scenario_rules.md](zero_label_scenario_rules.md) **phù hợp để chạy sensitivity, chưa đủ để chứng nhận ground truth bằng 0**. Giữ nguyên Gold strict; không tích hợp treatment vào pipeline chính trong nhánh này.

Không cần LLM bên ngoài để quyết định các điều kiện xác định này. Mã kiểm tra toàn bộ 27 CSV, dựng lại nhãn từ giao dịch, nối bằng khóa và xuất căn cứ từng ứng viên. Không gửi dữ liệu khách hàng sang dịch vụ LLM. Kết quả tự động không giả danh reviewer nghiệp vụ; `review_decision=PENDING_HUMAN_REVIEW_NOT_CERTIFIED`.

## Kết quả dựng lại từ nguồn

Snapshot: `/home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/end_to_end/20261217T144356196677Z/source_snapshot/`. Cả 27 checksum khớp `/home/hexx/SKU-Weekly-Sales-Forecasting/data/raw/`.

| Kiểm tra | Kết quả |
|---|---:|
| SKU / tuần lịch | 902 / 130 |
| Tổng SKU-tuần | 117.260 |
| Nhãn dương quan sát | 68.317 |
| Zero được xác minh | **0** |
| Tuần chưa rõ trước scenario | 48.943 |
| Tier A được gán 0 **giả định**, không đổi strict | **1.136** |
| Tier B chỉ đưa vào review, không gán 0 | 36 |
| Tuần còn thiếu trong scenario | 47.807 |
| Tổng gross units trong panel, giữ nguyên | 618.745 |
| Dòng bán sạch, toàn bộ ngày nguồn | 556.094 |
| Dòng sạch ngoài tuần panel | 2.833 |
| Dòng sạch khớp sale movement ở cuối snapshot | 556.094 / 556.094 |
| Sale movement không nối được dòng bán sạch | 0 |
| SKU có xung đột ngày sản phẩm | 23 |

Dòng bán được đối soát trên **toàn bộ snapshot**, không cùng audit horizon của báo cáo cũ 553.261 dòng trong panel. Không diễn giải khác mẫu số thành dữ liệu bị thay đổi. Khớp movement chỉ là kiểm tra chéo nội bộ, không chứng minh feed không bỏ sót giao dịch.

| Split hiện hành | Nhãn dương strict | Tier A | Tier B review-only | Nhãn còn thiếu trong scenario |
|---|---:|---:|---:|---:|
| Train, đến 24/03/2025 | 44.927 | 798 | 33 | 36.357 |
| Validation, 31/03–04/08/2025 | 10.997 | 177 | 3 | 5.964 |
| Test, 11/08–22/12/2025 | 12.393 | 161 | 0 | 5.486 |

## Những điểm cần làm rõ trước khi sử dụng nhãn

1. **Tồn dương đủ 7 ngày chưa có nghĩa luôn có hàng.** Mã sàng lọc hiện tính tồn **cuối mỗi ngày**, cộng mọi địa điểm. Có thể hết hàng trong ngày, hoặc hàng chỉ ở kho không mở bán. Đây là tín hiệu ưu tiên review, không phải availability đã xác nhận. Muốn mạnh hơn: tái dựng intraday theo điểm bán và lịch listing; vẫn cần bằng chứng feed completeness.
2. **Tier B chưa là một quy tắc duy nhất.** Nhánh này chỉ đánh dấu trường hợp trong cửa sổ, không conflict, có tồn dương một phần tuần hoặc accepted receipt. Chưa dùng tín hiệu “có bán hai phía”, chưa gán zero cho Tier B. Không coi 36 dòng là toàn bộ mọi cách định nghĩa Tier B trong tài liệu.
3. **Không tự loại ngoài phạm vi bằng ngày sản phẩm.** Ngày ở grain sản phẩm, nhiều `ActiveTo` trống, 23 SKU có sale-date conflict. Tier C giữ thiếu; không xóa nhãn dương, không tự chứng nhận `OUT_OF_SCOPE`.
4. **Tách nhãn khỏi đặc trưng khi đo tác động target-only.** Tài liệu yêu cầu cùng X, chỉ khác target Train. Đưa scenario vào feature builder sẽ đổi lag, peer, missingness, eligibility và recovery; đó là thí nghiệm khác. Lượt ranking này fit lại transforms từ strict-known prefix ở từng origin, dùng cùng X cho hai nhánh, chỉ thêm zero Tier A đã thuộc Train. Không dùng zero giả định Validation/Test cho tuning hoặc early stopping. Khi tuần đó trở thành lịch sử Train của origin sau mới được dùng làm target.
5. **Hợp đồng số cột phụ thuộc origin.** Dùng nguyên `prepare_origin` của stability hiện hành. Encoder và clustering fit từng prefix nên số cột có thể khác 190 ở origin sớm; không ép thêm category/cluster từ tương lai chỉ để đủ 190. Danh sách cột và hash X được ghi từng origin.
6. **Test là hồi cứu.** Dữ liệu Test đã xuất hiện trong phân tích cũ; không gọi đây là holdout mù. Khóa lựa chọn trước khi sinh dự báo Test mới; ranking chính dùng mean MAE sáu origin, tie-break SD rồi tên model.

## Artifact và tái lập

Thư mục local: `/home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/zero_label_experiment/20261218/`.

- `label_panel.parquet`: toàn bộ nhãn strict cùng `scenario_quantity`, `scenario_label_status`, tier, căn cứ, giả định; không ghi đè `WeeklyQuantity` hoặc `label_status` strict.
- `reports/ground_truth_labels.csv.gz`: bản CSV nén đầy đủ 117.260 dòng để chia sẻ/đọc bằng `pandas.read_csv`, không cần chạy lại huấn luyện.
- `reports/tier_a_labels_review.csv`: 1.136 ứng viên và căn cứ, chờ reviewer nghiệp vụ.
- `reports/tier_b_review_only.csv`: 36 dòng review-only.
- `reports/source_27_table_audit.csv`: schema, số dòng, checksum cả 27 bảng; không chứa danh tính khách hàng.
- `reports/ground_truth_verification.json`: kiểm tra rebuild, đối soát, hash strict trước/sau.
- `reports/label_counts.csv`, `reports/label_manifest.json`: phân bổ và provenance.
- `reports/origin_scores.csv`, `reports/stability_ranking.csv`, `reports/paired_week_bootstrap.csv`: kết quả ranking khi lượt chạy hoàn tất; không lấy điểm lịch sử điền vào lượt chạy mới.

Lệnh chạy từ thư mục gốc, không gọi full pipeline, không cập nhật `current/`, champion hoặc `latest.json` hiện hành:

```bash
/home/hexx/SKU-Weekly-Sales-Forecasting/.venv/bin/python \
  /home/hexx/SKU-Weekly-Sales-Forecasting/scripts/run_zero_label_experiment.py \
  --baseline-run /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/end_to_end/20261217T144356196677Z \
  --output /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/zero_label_experiment/20261218

/home/hexx/SKU-Weekly-Sales-Forecasting/.venv/bin/python \
  /home/hexx/SKU-Weekly-Sales-Forecasting/scripts/run_zero_label_experiment.py \
  --baseline-run /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/end_to_end/20261217T144356196677Z \
  --research-run /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/missing_weeks/20261217T151513973861Z \
  --output /home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/zero_label_experiment/20261218 \
  --rank
```

Lệnh audit yêu cầu đầu ra nhãn chưa tồn tại; chọn thư mục mới khi dựng nhãn lại. Ranking có checkpoint sau mỗi origin hoàn tất, giữ nguyên candidate budget 4 RF + 4 HGB + 4 TabM, seed 317, augmentation train-only `[0.75, 1.25]`. MA4 giữ comparator, không xếp cùng learned families trên cohort khác.

Kiểm tra: `/home/hexx/SKU-Weekly-Sales-Forecasting/.venv/bin/python -m pytest -q /home/hexx/SKU-Weekly-Sales-Forecasting/tests` đã đạt **64 passed, 1 skipped**. Bao gồm kiểm tra mô phỏng toàn bộ sáu origin, Validation/Test, resume và giữ nguyên X khi đổi target Train. Chạy `pytest` không giới hạn thư mục gặp lỗi có sẵn ở legacy MA4 (`ModuleNotFoundError: No module named 'models.MA4'`); không sửa mô hình legacy ngoài phạm vi.

**Đề xuất hiện tại:** giữ nhánh thực nghiệm. Chỉ cân nhắc treatment mặc định sau kết quả paired strict-known đủ sáu origin và kiểm tra nhóm bị ảnh hưởng. Dù MAE tốt hơn, chỉ chứng nhận zero sau khi có feed-completeness và bằng chứng SKU thực sự mở bán độc lập.

## Trạng thái ranking tại thời điểm bàn giao ground truth

Lượt chạy đầy đủ đã khởi động lại từ checkpoint sau gián đoạn phiên làm việc. **Chưa hoàn thành sáu scored origin**, chưa công bố winner hoặc dùng điểm lịch sử thay kết quả mới. Xem `reports/ranking_manifest.json` và log local `/home/hexx/SKU-Weekly-Sales-Forecasting/artifacts/zero_label_experiment/20261218/logs/ranking.log` để xác định trạng thái thực. Checkpoint và cache candidate nằm ngoài Git; chạy lại lệnh `--rank` trên cùng máy sẽ tiếp tục từ origin/candidate đã lưu.

Không chạy đồng thời hai tiến trình `--rank` trên cùng output. Nhãn ground truth/scenario đã hoàn tất và được kiểm tra độc lập với trạng thái huấn luyện.

Checkpoint lúc 12:14 UTC đã hoàn tất origin chọn cấu hình đầu tiên và **1/6 scored origin**, đang chạy origin tiếp theo. Kết quả tạm trên **cùng 6.661 key strict-known**, không phải ranking sáu-origin:

| Model | Strict MAE | Scenario MAE | Chênh lệch Scenario − Strict | 95% CI bootstrap tuần |
|---|---:|---:|---:|---|
| RF | 2,653090 | 2,652388 | −0,000702 | [−0,006103; +0,005675] |
| HGB | 2,615129 | 2,621164 | +0,006035 | [−0,008128; +0,020619] |
| TabM | 2,712801 | 2,701138 | −0,011663 | [−0,018735; −0,005016] |

HGB vẫn tốt nhất trên origin này; zero giả định chưa cho thấy lợi ích rõ với HGB. Không ngoại suy kết quả một origin thành winner ổn định. `reports/partial_paired_week_bootstrap_NOT_FINAL.csv` ghi CI tạm; không dùng nó thay `paired_week_bootstrap.csv` cuối cùng. Ranking chưa hoàn tất đồng nghĩa phần chạy lại toàn bộ ranking của yêu cầu **chưa xong**.