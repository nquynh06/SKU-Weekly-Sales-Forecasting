# Hoàn tất đối soát, kinh tế SKU và AccTEMPO phụ

**Đo lại cho release HGB hiện hành:** `artifacts/limitations_completed/20261217T095324922060Z`, gắn đúng release `artifacts/completed_project/20261216T070814719691Z`; xác minh hoàn tất (`72` hàng factor được tính lại, `72` lần replay xác suất, `unknown_labels_unchanged=true`). Xem [báo cáo AccTEMPO gắn release](../artifacts/limitations_completed/20261217T095324922060Z/reports/acctempo_assessment.md) và [JSON công thức/provenance](../artifacts/limitations_completed/20261217T095324922060Z/reports/acctempo_assessment.json). Bảng chi tiết bên dưới là phép đo trên cùng baseline/four-model inputs trước đó và giữ nguyên các kết quả; run mới xác nhận cùng kết quả với đúng release HGB hiện hành.

Run gốc: `artifacts\limitations_completed\20261215T060127814985Z`. Ngày báo cáo ban đầu: **15/12/2026**.
Đọc song song [ma trận yêu cầu giảng viên](lecturer_requirements_completion.md): đây là phần bổ sung cho các mục từng ghi giới hạn.

| Phần trước đây còn giới hạn | Đã triển khai ở đâu | Cách làm và kết quả thực |
|---|---|---|
| Accuracy chỉ đối chiếu tổng hợp cùng bảng | `src/ingest/source_audit.py` | Nối SalesOrderLineID với InventoryMovements, cộng nhiều movement, kiểm tra SKU và mốc audit. {'MATCH': 553261} dòng bán; 68,317 tuần đối chiếu, lượng khớp 100.00%. Không suy zero từ việc vắng movement. |
| Đối soát tiền và giao hàng | `source_audit.operational_audit` | Tổng Quantity×ActualSellingPrice + phí ship so tổng payment trong horizon, timeline shipment/delivery riêng cho home delivery. Trạng thái: {'MATCH_AT_HORIZON': 307186, 'UNAVAILABLE_AT_HORIZON': 8}. Xuất queue thiếu tham chiếu, chronology âm, orphan và mismatch. |
| Timeliness chưa có số | `source_audit.delay_summary` | Đo order→sale movement/payment/shipment/delivery từ timestamp thật. Phân tách số âm, chưa quan sát, median/p90/p95 và các cửa sổ 1/3/7/14 ngày. Đây là operational latency, không gán thành SLA ingest quá khứ. |
| Kappa chưa có phép đo thực | `source_audit.py`, `auxiliary_classification.py` | Kappa giữa hai kênh nghiệp vụ theo tier Train: 1.000000; kappa dự đoán so nhãn thật của 36 bộ phân loại được đo riêng. Hai loại này không phải đồng thuận của hai người. |
| Cost chung cho mọi SKU | `source_audit.sku_economics`, `sku_costs.py` | 745 SKU có giá/cost/margin Train hợp lệ và lead time nhận hàng trong Train. Sáu kịch bản; bốn họ mô hình × ba tập đặc trưng, cùng cohort Test có nhãn và định giá được. Lượng quyết định làm tròn lên số nguyên. |
| AccTEMPO status trong release gây hiểu nhầm | `src/modeling/auxiliary_classification.py`, `src/modeling/layered_acctempo.py`, `src/workflow/quality.py`; `artifacts/limitations_completed/20261217T095324922060Z/reports/acctempo_assessment.json` | Đo lại và gắn đúng release HGB hiện hành: task phụ ba lớp có 36 model fits RAW/MEDIAN/MEAN × pha và 36 model fits Bronze/Silver/Gold; đủ bốn chỉ số performance, sáu sanity factors, M1/M2/M3 và replay. `NOT_APPLICABLE_TO_REGRESSION` chỉ áp dụng cho hồi quy doanh số; dashboard giờ hiển thị assessment phân loại riêng thay vì để người xem thấy mỗi N/A. |
| Chưa thu thập arrival cho tương lai | `arrival_log.py`, lệnh `record-arrivals` | Nhật ký SQLite first-observed có hash nguồn và timestamp UTC thật, giữ timestamp cũ khi chạy lặp. Đợt nạp lịch sử ban đầu là backfill và bị loại khỏi SLA prospective. Chưa có tuần mới sau khi khởi động collector thì mẫu prospective bằng 0. |

## Thời gian nghiệp vụ và lỗi cần điều tra

| event | applicable | observed_valid | negative_chronology | unobserved | median_days | p95_days | pct_within_7_days |
| --- | --- | --- | --- | --- | --- | --- | --- |
| delivery | 104895 | 104639 | 101 | 155 | 4.000000 | 6.000000 | 0.996875 |
| first_payment | 307194 | 306399 | 787 | 8 | 0.000000 | 0.000000 | 0.999204 |
| fully_paid | 307194 | 306399 | 787 | 8 | 0.000000 | 0.000000 | 0.999204 |
| sale_movement | 307194 | 306795 | 399 | 0 | 0.666667 | 5.708333 | 0.991548 |
| shipment | 104895 | 104618 | 273 | 4 | 1.000000 | 2.000000 | 0.999054 |

`negative_chronology_queue.csv` giữ nguyên dữ kiện lỗi; không tự đổi ngày đơn hàng để làm đẹp số.
Ngoài kiểm tra so với ngày đơn, `shipment_status_chronology_queue.csv` giữ các đơn có trạng thái cuối trước ngày xuất giao: **216 đơn**. Các delivered event này không được tính là độ trễ giao hàng hợp lệ.
Phần trăm trong cửa sổ tính trên sự kiện quan sát hợp lệ không âm. Các trường hợp chưa thấy sự kiện tại horizon có thể bị censoring; số âm được báo riêng. Không thể xem các queue là kết luận gian lận hay vi phạm cam kết giao hàng.

## Chi phí theo SKU

Giá và cost là trung bình theo units của các dòng hợp lệ trong Train; margin = price − cost, chỉ SKU margin>0 vào phép đo.
Lead time là median ReceiptDate−PurchaseOrderDate, chỉ receipt được chấp nhận trước cuối Train; không lấy điều khoản thanh toán Net30 làm lead time.

`Cu=margin`, `Co=unit_cost × [annual_rate × (lead_days+7)/365 + markdown_fraction]`.
Đây là quy ước xấp xỉ một kỳ cho mô hình H=1, không mô phỏng chính sách tồn kho nhiều kỳ.
Critical fractile `Cu/(Cu+Co)` xác định quantile residual trên Validation: đủ 8 dòng dùng riêng SKU, thiếu thì dùng pooled Validation cùng cohort.
Khóa adjustment trước Test; quyết định `ceil(max(0,prediction+adjustment))`.

Kịch bản trung tâm **25%/năm, markdown=0**, cùng phương pháp calibration:

| case | model | n | source_unit_mean_loss | shortfall_units | surplus_units |
| --- | --- | --- | --- | --- | --- |
| RAW | MA4 | 9319 | 1097.514613 | 1187.000000 | 64250.000000 |
| RAW | RF | 9319 | 1072.390569 | 1130.000000 | 63263.000000 |
| RAW | HGB | 9319 | 1012.058560 | 954.000000 | 63687.000000 |
| RAW | TabM | 9319 | 1080.810103 | 1126.000000 | 63860.000000 |
| ENRICHED | MA4 | 9319 | 1097.514613 | 1187.000000 | 64250.000000 |
| ENRICHED | RF | 9319 | 1026.558663 | 1049.000000 | 60188.000000 |
| ENRICHED | HGB | 9319 | 982.935802 | 903.000000 | 60261.000000 |
| ENRICHED | TabM | 9319 | 1035.896107 | 1088.000000 | 60638.000000 |
| RESEARCH_RECOVERED | MA4 | 9319 | 1097.514613 | 1187.000000 | 64250.000000 |
| RESEARCH_RECOVERED | RF | 9319 | 1022.341178 | 1110.000000 | 57909.000000 |
| RESEARCH_RECOVERED | HGB | 9319 | 980.275831 | 979.000000 | 57006.000000 |
| RESEARCH_RECOVERED | TabM | 9319 | 1069.445700 | 1409.000000 | 54437.000000 |

Các con số là **đơn vị tiền của nguồn chưa xác minh tên tiền tệ**. Không tuyên bố VND, tiết kiệm thực hiện, nhu cầu mất vì hết hàng hay đặt mua tối ưu có MOQ/pack size. Cost point và calibrated đều lưu trong `reports/sku_cost_scenarios.csv`; toàn bộ sensitivity, từng SKU, từng tuần và provenance calibration được lưu riêng.

Mức giảm chi phí kịch bản trung tâm của RECOVERED so với RAW, cùng mô hình và calibration:

| model | cost_reduction_pct_RAW_to_RECOVERED |
| --- | --- |
| HGB | 3.140404 |
| MA4 | 0.000000 |
| RF | 4.667086 |
| TabM | 1.051471 |

Đây là kết quả trên cohort được định giá và nhãn biết, không suy rộng thành lợi nhuận toàn danh mục. AccTEMPO phụ bên dưới lại chọn RAW, nên không có kết luận rằng mọi cách bù/làm giàu đều tốt hơn trên mọi tác vụ.

## AccTEMPO phụ và cách đọc

**Số đo gắn với HGB release hiện hành:** Validation M1 cho RAW/MEDIAN/MEAN lần lượt **0,7030/0,6609/0,6520**; trên cùng task so layer Bronze/Silver/Gold là **0,7022/0,7030/0,6870**. Test chỉ báo cáo: RAW/MEDIAN/MEAN **0,6970/0,6562/0,6482**; Bronze/Silver/Gold **0,6967/0,6970/0,6797**. Đây là score của tác vụ phân loại phụ, không phải score của hồi quy HGB. Test không tham gia lựa chọn; Validation chọn RAW cho biến thể imputations và Silver cho so sánh layer.

Lớp LOW/MID/HIGH là tercile của lượng bán quan sát **Train**. Tuần không có nhãn vẫn NA và bị loại khỏi supervised scoring; không trở thành lớp LOW/zero.
Cohort cố định theo lịch có ít nhất 13 tuần trước nhãn; mỗi pha chỉ mở 3/6/9/11 bước lịch sử cũ nhất trong cửa sổ 13 tuần. Vì vậy bằng chứng cuối mỗi pha cách nhãn 11/8/5/3 tuần. Không phải bốn tập Test khác nhau.
Fit log-scale/standardization/imputer trên Train; early stopping chọn epoch bằng Validation macro-F1, Test chỉ báo cáo.

`S_perf` kết hợp Macro-F1, balanced accuracy, MCC và kappa. Sáu sanity factors lấy trực tiếp từ xác suất: kiểm tra số học; JSD predictive prior với prior Train; entropy trung vị; JSD drift; tỉ lệ bước học hoạt động; `1−AUC` từ logistic probe chỉ thấy missingness gốc.
RAW bỏ bước thiếu khỏi recurrent sequence, giữ offset lịch; MEDIAN/MEAN kích hoạt các bước được bù. `s_eff` ở đây là mask bước tham gia học theo cấu trúc, không phải đo trị số gradient hay tuyên bố xác minh causal shortcut.
Theo lựa chọn distribution-aware trong phụ lục, hai yếu tố skew và drift dùng cùng JSD. Không thay chance-AUC bằng 0 và không tự điền sanity=1.
M3 dùng lũy thừa 0,6/0,4; M2 trung bình đều ba họ; M1 dùng trọng số pha 0,4/0,3/0,2/0,1.

| split | variant | AccTEMPO_M1 |
| --- | --- | --- |
| validation | MEAN | 0.651977 |
| validation | MEDIAN | 0.660909 |
| validation | RAW | 0.703018 |
| test | MEAN | 0.648221 |
| test | MEDIAN | 0.656164 |
| test | RAW | 0.697006 |

Variant chọn bằng **Validation M1**: `RAW`. Đây là phép áp dụng công thức bài báo sang retail, không tái tạo nguyên benchmark MOOC/bốn mô hình của tác giả. Điểm và ưu thế của task phụ không suy ra ưu thế dự báo hồi quy H=1. Checkpoint chính, nhãn và kết quả bốn họ dự báo được giữ nguyên.

### So sánh đúng ba lớp dữ liệu của đồ án

Run mới đánh giá thêm **36 model fits** (3 lớp × 4 pha × 3 họ) trên cùng nhãn phân loại Silver và cùng cohort. Bronze đầu vào được tổng hợp trực tiếp từ SalesOrderLines + SalesOrders thô, giữ các trạng thái và bản sao; Silver dùng bảng sku_week đã làm sạch và giữ NA; Gold dùng `history_estimate` của nhánh RECOVERED đã frozen, còn target label vẫn lấy từ Silver. Tiền xử lý/lớp LOW-MID-HIGH chỉ fit bằng Train; dừng sớm dùng Validation.

| layer | AccTEMPO_M1 | split |
| --- | --- | --- |
| BRONZE | 0.702203 | validation |
| GOLD | 0.687045 | validation |
| SILVER | 0.703018 | validation |
| BRONZE | 0.696713 | test |
| GOLD | 0.679748 | test |
| SILVER | 0.697006 | test |

Validation chọn **SILVER** theo M1; Test: Bronze **0.6967**, Silver **0.6970**, Gold **0.6797**. Gold có known-input fraction 95.62%, so với Silver 91.04%. Trong tác vụ phụ này, Gold chưa tăng điểm so Silver dù tăng lượng lịch sử có giá trị; đây là bằng chứng hữu ích để không giả định imputation luôn cải thiện dự đoán. M1 layer results là metric phân loại phụ; metric H=1 forecast và sáu dimensions DQ vẫn báo cáo riêng. Cùng nhãn được giữ cố định để khác biệt không đến từ định nghĩa nhãn giữa các lớp. Xem `auxiliary/layers/layer_contract.json` để biết nguồn và tỷ lệ dữ liệu mỗi lớp; `layered_inputs.parquet` và `class_predictions.parquet` cho phép tái lập phép đo.

### Quyết định mà AccTEMPO đóng góp cho đồ án

| Mục tiêu | Kết quả Validation | Quyết định |
|---|---|---|
| Phân loại phụ/đánh giá tác động layer | Silver đứng đầu AccTEMPO M1 (0.7030); Gold 0.6870. | Không dùng AccTEMPO làm bằng chứng rằng Gold/imputation luôn tốt hơn. Với classification use case riêng, Silver là lựa chọn theo Validation. |
| Dự báo lượng bán H=1 | TabM MAE: RAW 2.7026; ENRICHED 2.5495; RECOVERED 2.4427. | Giữ Gold/RECOVERED trong pipeline hồi quy vì Validation MAE giảm theo các bước giàu dữ liệu; champion TabM được chọn trên Validation. AccTEMPO là phép đo bổ sung, không thay MAE/WAPE. |

Như vậy, AccTEMPO ảnh hưởng cách diễn giải và quyết định: nó phát hiện Gold chưa có lợi cho phân loại phụ, trong khi phép đo hồi quy Validation ủng hộ RECOVERED cho mục tiêu bán hàng. Không gộp hai điểm thành một thước đo chung.

Năm tiêu chí lựa chọn committee phụ (thời gian dưới đây là fit CPU đo thực, không là benchmark giữa các máy):

| Họ | Thời gian/chi phí | Loại | Ý tưởng | Ưu điểm | Nhược điểm |
|---|---|---|---|---|---|
| RNN | Xem thời gian fit đo bên dưới | Supervised recurrent | Cập nhật trạng thái theo bước lịch sử hoạt động | Baseline chuỗi đơn giản; dễ kiểm tra mask | Nhớ dài hạn hạn chế; số thứ tự bước cần giữ khi compact |
| GRU | Xem thời gian fit đo bên dưới | Supervised gated recurrent | Gate điều tiết giữ/quên trạng thái | Ít thành phần hơn LSTM; hợp chuỗi ngắn | Vẫn nhạy imputation và khoảng trống; cần Validation |
| LSTM | Xem thời gian fit đo bên dưới | Supervised gated recurrent | Cell và gates quản lý bộ nhớ | Committee có cơ chế nhớ khác RNN/GRU | Nhiều tham số hơn; không bảo đảm tốt hơn trong 13 tuần |

| model | fits | mean_fit_seconds | total_fit_seconds |
| --- | --- | --- | --- |
| GRU | 12 | 1.708596 | 20.503150 |
| LSTM | 12 | 2.050221 | 24.602655 |
| RNN | 12 | 0.799269 | 9.591228 |

Kiến trúc cố định hidden=24, AdamW, tối đa 8 epoch, patience=3; ngân sách/hyperparameters được ghi trước trong `configs/evidence_extension.json`, chỉ epoch được chọn trên Validation. Ba họ hiện thực qua [PyTorch recurrent modules](https://docs.pytorch.org/docs/stable/nn.html#recurrent-layers).

## Khớp sơ đồ bảy thành phần

1. **Data sources:** thêm Payments/Shipments/PurchaseOrders/Lines/Receipts/Lines làm bằng chứng, giữ snapshot/hash nguồn gốc.
2. **Ingest:** collector ghi nhận thời điểm thực sự nhìn thấy snapshot; nạp lịch sử tách backfill.
3. **Store:** 9 bảng Delta bổ sung có transaction log; nhãn Bronze/Silver/main Gold cũ giữ nguyên.
4. **Process:** cross-source reconciliation, lỗi chronology, Train-only SKU economics; các audit hồi cứu không đi vào feature lịch sử.
5. **Enrich:** lịch sử bù/đặc trưng chính đã có; AccTEMPO phụ so trực tiếp đầu vào Bronze/Silver/Gold cùng cohort, thêm phân tích RAW/MEDIAN/MEAN.
6. **Serve:** bảng chi phí và evidence/AccTEMPO có CSV, Parquet, SQLite và Delta, dùng pipeline kiểm chứng có hash.
7. **Business users:** dashboard hiển thị source audit, latency, cost SKU và AccTEMPO phụ; notebook 08 tính lại. Dự báo chính vẫn được phục vụ từ release RECOVERED đã kiểm chứng.

## Nguồn và quy ước áp dụng

- [TEMPO-DQ — bản PDF chính trên Aalto, Appendix A/B/C](https://research.aalto.fi/files/238353270/TEMPO-DQ_framework_-_A_Temporal-Ensemble_multi-phase_operational_data_quality_approach_for_early_multi-class_prediction_under_heterogeneous_big_data.pdf), [DOI](https://doi.org/10.1016/j.ipm.2026.105175), [code tác giả](https://github.com/datachain-uit/TEMPO-DQ-Framework): công thức hiệu năng/sanity, các pha và cách tổng hợp. Đã đọc phần phụ lục qua nội dung PDF được lập chỉ mục; endpoint tải trực tiếp trả HTTP 403. Thay task/mask/committee được công khai ở trên.
- [ISM — Inventory Carrying Cost](https://www.ismworld.org/supply-management-news-and-reports/news-publications/inside-supply-management-magazine/blog/2022/2022-01/the-monthly-metric-inventory-carrying-cost/): không có benchmark ICC đồng thuận cho mọi doanh nghiệp. Dải 15/25/35% là sensitivity của dự án, không phải tiêu chuẩn bắt buộc; markdown 0/10% là giả định.
- [APQC — Inventory carrying cost](https://www.apqc.org/resources/benchmarking/open-standards-benchmarking/measures/inventory-carrying-cost-percentage): cấu phần vốn, lưu kho, bảo hiểm, hao hụt/obsolete; dùng giá vốn làm cơ sở và giữ riêng các giả định.
- [MITx CTL — Newsvendor](https://courses.edx.org/assets/courseware/v1/5856cf9a448c4ef63de1915a99f7f644/asset-v1%3AMITx%2BCTL.SC1x_1%2B3T2023%2Btype%40asset%2Bblock/W07_L2_Newsvendor_ANNOTATED.pdf): asymmetric underage/overage cost và critical fractile; quy đổi residual-SKU và horizon ở đây là thiết kế của dự án.
- [GS1 EPCIS 2.0.1](https://ref.gs1.org/standards/epcis/2.0.1/): phân biệt event time/record time; collector theo nguyên tắc tách thời gian, không tuyên bố chứng nhận EPCIS.

## Những dữ kiện không thể thay bằng tiêu chuẩn

Phần mềm cho các mục trên đã triển khai và chạy đo. Ba khẳng định vẫn cần dữ kiện thật: truth độc lập ngoài hệ thống, arrival log quá khứ và hai người gán nhãn độc lập. Có importer/schema để đo khi có; không đặt tên source matching thành xác nhận chuyên gia. 48.943 tuần thiếu không được đổi thành zero. Tham chiếu nghiệp vụ giúp ra quy tắc, không tạo ra bằng chứng lịch sử.

## Chạy lại

Kiểm chứng run: **232 hash output**, **72 lượt phát lại xác suất từ checkpoint**, **72 dòng metric** và **144 dòng cost** được tính lại. Chi tiết kiểm tra notebook/dashboard/receipt: `artifacts/limitation_checks/20261215T060127814985Z/validation.json`. Bộ workflow có 62 kiểm thử đạt; notebook 08 chạy đủ 7 ô code; dashboard raw replay khớp 902 SKU của cả bốn họ.

```powershell
.venv/Scripts/python.exe -m src.workflow finish-limitations
$extension = (Get-Content artifacts/limitations_completed/latest.json | ConvertFrom-Json).run_dir
.venv/Scripts/python.exe -m src.workflow verify-limitations --run-dir $extension
.venv/Scripts/python.exe -m streamlit run app/workflow_dashboard.py
```

Toàn bộ từ raw, gồm bốn họ dự báo, RECOVERED serving và bổ sung này:

```powershell
.venv/Scripts/python.exe -m src.workflow run --with-experiments
```

Ghi nhận arrival thực từ bây giờ (chạy lặp sau mỗi snapshot mới):

```powershell
$release = (Get-Content artifacts/completed_project/latest.json | ConvertFrom-Json).run_dir
.venv/Scripts/python.exe -m src.workflow record-arrivals --history "$release/context/history.parquet" --closed-through-week 2025-12-22
```

Khi có lịch sử mới, thay đường dẫn `--history` và tuần chốt. Timestamp collector là lần đầu hệ thống này nhìn thấy dữ liệu, không cam kết thời điểm đầu tiên ở hệ thống doanh nghiệp.
