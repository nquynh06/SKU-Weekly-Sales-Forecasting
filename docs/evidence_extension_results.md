# Source reconciliation, SKU economics, and AccTEMPO-R

> Báo cáo evidence bổ sung gắn với release và lưu riêng theo run. Kết quả AccTEMPO-R là phép đo chẩn đoán, không thay đổi champion. Hướng dẫn hai luồng hiện hành nằm trong [README](../README.md).

**Run AccTEMPO-R hiện hành:** `artifacts/limitations_completed/20261221T054329375109Z`, gắn với release `20261220T172750235291Z`. Xác minh đạt: 48 dòng kết quả probe, 6 dòng tổng hợp layer và nhãn chưa xác minh không đổi. Kết quả phân loại ở các lần thử cũ chỉ còn là lịch sử, không phải phương pháp AccTEMPO-R đang dùng.

Run gốc: `artifacts\limitations_completed\20261215T060127814985Z`. Ngày báo cáo ban đầu: **15/12/2026**.
Đọc song song [ma trận yêu cầu giảng viên](lecturer_requirements_completion.md): đây là phần bổ sung cho các mục từng ghi giới hạn.

| Phần trước đây còn giới hạn | Đã triển khai ở đâu | Cách làm và kết quả thực |
|---|---|---|
| Accuracy chỉ đối chiếu tổng hợp cùng bảng | `src/ingest/source_audit.py` | Nối SalesOrderLineID với InventoryMovements, cộng nhiều movement, kiểm tra SKU và mốc audit. {'MATCH': 553261} dòng bán; 68,317 tuần đối chiếu, lượng khớp 100.00%. Không suy zero từ việc vắng movement. |
| Đối soát tiền và giao hàng | `source_audit.operational_audit` | Tổng Quantity×ActualSellingPrice + phí ship so tổng payment trong horizon, timeline shipment/delivery riêng cho home delivery. Trạng thái: {'MATCH_AT_HORIZON': 307186, 'UNAVAILABLE_AT_HORIZON': 8}. Xuất queue thiếu tham chiếu, chronology âm, orphan và mismatch. |
| Timeliness chưa có số | `source_audit.delay_summary` | Đo order→sale movement/payment/shipment/delivery từ timestamp thật. Phân tách số âm, chưa quan sát, median/p90/p95 và các cửa sổ 1/3/7/14 ngày. Đây là operational latency, không gán thành SLA ingest quá khứ. |
| Kappa source agreement | `source_audit.py` | Source-channel agreement on Train sales tiers: kappa 1.000000. This is agreement between two internally derived channels, not independent reviewers. The old classifier-prediction kappa is historical and excluded from active AccTEMPO-R. |
| Cost chung cho mọi SKU | `source_audit.sku_economics`, `sku_costs.py` | 745 SKU có giá/cost/margin Train hợp lệ và lead time nhận hàng trong Train. Sáu kịch bản; bốn họ mô hình × ba tập đặc trưng, cùng cohort Test có nhãn và định giá được. Lượng quyết định làm tròn lên số nguyên. |
| AccTEMPO status in release | `src/modeling/layered_acctempo.py`, `src/serving/limitation_completion.py`; run `20261221T054329375109Z` | Replaced the auxiliary classification task with AccTEMPO-R: recent-mean and Ridge probes, phases 3/6/9/11 weeks, common Silver observed labels/cohort/reference. Gold M1 is +0.0194 Validation and +0.0208 Test; modest signal, not used to select champion. Six DQ dimensions remain separate. |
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

This result is on the priced and observed-label cohort, not the whole catalog. The AccTEMPO-R probe below compares the data layers on common observed labels using fixed regression probes.

## AccTEMPO-R: probe hồi quy doanh số

**Run:** `artifacts/limitations_completed/20261221T054329375109Z`, gắn với release `20261220T172750235291Z`. Xác minh đạt: 48 dòng kết quả probe, 6 dòng tổng hợp layer và nhãn chưa xác minh không đổi. Đây là phép đo mức phù hợp dữ liệu trước pipeline chính; sáu chiều CLDL vẫn đo riêng và điểm này không chọn champion.

Hai probe cố định gồm recent-mean tối đa bốn tuần quan sát gần nhất và Ridge alpha=10. P1–P4 lần lượt dùng 3, 6, 9 và 11 tuần lịch sử gần nhất. Imputer, scaler và Ridge chỉ fit trên Train. Các lớp dùng cùng target Silver đã quan sát, split, pha và cohort SKU–tuần. Nhãn chưa xác minh giữ NA. Mốc tham chiếu chung là Silver recent-mean trên đúng các khóa đó.

M3 = `1 − MAE(probe/lớp) / MAE(mốc Silver recent-mean)` trong cùng pha, split và khóa. M2 là trung bình hai probe. M1 tổng hợp M2 theo trọng số pha `0,4 / 0,3 / 0,2 / 0,1`. Điểm dương tốt hơn mốc, điểm âm kém hơn. Đây là phép thích ứng hồi quy riêng, không phải công thức AccTEMPO đa lớp gốc.

| Lớp dữ liệu | Validation M1 | Test M1 |
|---|---:|---:|
| Bronze | -0.0160 | -0.0117 |
| Silver | -0.0068 | -0.0027 |
| Gold | **0.0194** | **0.0208** |

Trong hai probe này, Gold tốt hơn mốc Silver khoảng 1,9% trên Validation và 2,1% trên Test. Hiệu ứng còn nhỏ, chưa có khoảng tin cậy và chưa chứng minh lợi ích trên mọi mô hình hoặc dữ liệu tương lai. Pipeline chính vẫn chọn champion bằng MAE/WAPE và quy trình stability sáu origin riêng. Test chỉ để báo cáo hồi cứu.

Chi tiết nằm trong `auxiliary/layers/measured_evidence.csv`, `phase_summary_M2.csv`, `layer_summary_M1.csv`, `forecast_probe_predictions.parquet` và `layer_contract.json` của run.

## Khớp sơ đồ bảy thành phần

1. **Data sources:** thêm Payments/Shipments/PurchaseOrders/Lines/Receipts/Lines làm bằng chứng, giữ snapshot/hash nguồn gốc.
2. **Ingest:** collector ghi nhận thời điểm thực sự nhìn thấy snapshot; nạp lịch sử tách backfill.
3. **Store:** 9 bảng Delta bổ sung có transaction log; nhãn Bronze/Silver/main Gold cũ giữ nguyên.
4. **Process:** cross-source reconciliation, lỗi chronology, Train-only SKU economics; các audit hồi cứu không đi vào feature lịch sử.
5. **Enrich:** the main feature pipeline and AccTEMPO-R are separate; the probe compares Bronze/Silver/Gold on common observed labels and the fixed reference before model selection.
6. **Serve:** cost and evidence/AccTEMPO-R tables are exported as CSV, Parquet, SQLite, and Delta, then verified with hashes.
7. **Business users:** dashboard shows source audit, latency, SKU cost, and AccTEMPO-R; the probe does not replace the main forecast or champion.

## Nguồn và quy ước áp dụng

- [TEMPO-DQ — bản PDF chính trên Aalto, Appendix A/B/C](https://research.aalto.fi/files/238353270/TEMPO-DQ_framework_-_A_Temporal-Ensemble_multi-phase_operational_data_quality_approach_for_early_multi-class_prediction_under_heterogeneous_big_data.pdf), [DOI](https://doi.org/10.1016/j.ipm.2026.105175), [code tác giả](https://github.com/datachain-uit/TEMPO-DQ-Framework): công thức hiệu năng/sanity, các pha và cách tổng hợp. Đã đọc phần phụ lục qua nội dung PDF được lập chỉ mục; endpoint tải trực tiếp trả HTTP 403. Thay task/mask/committee được công khai ở trên.
- [ISM — Inventory Carrying Cost](https://www.ismworld.org/supply-management-news-and-reports/news-publications/inside-supply-management-magazine/blog/2022/2022-01/the-monthly-metric-inventory-carrying-cost/): không có benchmark ICC đồng thuận cho mọi doanh nghiệp. Dải 15/25/35% là sensitivity của dự án, không phải tiêu chuẩn bắt buộc; markdown 0/10% là giả định.
- [APQC — Inventory carrying cost](https://www.apqc.org/resources/benchmarking/open-standards-benchmarking/measures/inventory-carrying-cost-percentage): cấu phần vốn, lưu kho, bảo hiểm, hao hụt/obsolete; dùng giá vốn làm cơ sở và giữ riêng các giả định.
- [MITx CTL — Newsvendor](https://courses.edx.org/assets/courseware/v1/5856cf9a448c4ef63de1915a99f7f644/asset-v1%3AMITx%2BCTL.SC1x_1%2B3T2023%2Btype%40asset%2Bblock/W07_L2_Newsvendor_ANNOTATED.pdf): asymmetric underage/overage cost và critical fractile; quy đổi residual-SKU và horizon ở đây là thiết kế của dự án.
- [GS1 EPCIS 2.0.1](https://ref.gs1.org/standards/epcis/2.0.1/): phân biệt event time/record time; collector theo nguyên tắc tách thời gian, không tuyên bố chứng nhận EPCIS.

## Những dữ kiện không thể thay bằng tiêu chuẩn

Phần mềm cho các mục trên đã triển khai và chạy đo. Ba khẳng định vẫn cần dữ kiện thật: truth độc lập ngoài hệ thống, arrival log quá khứ và hai người gán nhãn độc lập. Có importer/schema để đo khi có; không đặt tên source matching thành xác nhận chuyên gia. 48.943 tuần thiếu không được đổi thành zero. Tham chiếu nghiệp vụ giúp ra quy tắc, không tạo ra bằng chứng lịch sử.

## Kiểm chứng hồ sơ đã lưu

Kiểm chứng run: **232 hash output**, **72 lượt phát lại xác suất từ checkpoint**, **72 dòng metric** và **144 dòng cost** được tính lại. Chi tiết kiểm tra notebook/dashboard/receipt: `artifacts/limitation_checks/20261215T060127814985Z/validation.json`. Bộ workflow có 62 kiểm thử đạt; notebook 08 chạy đủ 7 ô code; dashboard raw replay khớp 902 SKU của cả bốn họ.

Đây là log kiểm chứng của lần chạy giới hạn lịch sử, không phải hướng dẫn vận hành. Để chạy pipeline hiện hành, dùng hai luồng trong [README](../README.md). Các phép đo arrival prospective cần snapshot mới có timestamp quan sát thực; không dùng mốc ngày cố định trong run cũ làm SLA hiện tại.
