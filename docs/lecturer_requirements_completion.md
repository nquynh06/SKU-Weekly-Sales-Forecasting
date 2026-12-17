> Cập nhật bổ sung 15/12/2026: [đối soát nguồn, cost SKU, AccTEMPO phụ và arrival collector](evidence_extension_results.md) đã được triển khai và thực nghiệm; xem bảng kết quả mới tại đây.

# Hoàn thiện đồ án theo yêu cầu giảng viên

> **Cập nhật release 16/12/2026 sau augmentation:** Champion hiện tại là HGB stability, release `artifacts/completed_project/20261216T070814719691Z`; các release trước vẫn được giữ nguyên. Cấu hình `max_iter=220`, `max_leaf_nodes=31`, `learning_rate=0.03`, `l2_regularization=10`, refit 55.102 dòng đến 2025-08-04 trên cùng 190 đặc trưng. Train-only SKU-scale augmentation được áp dụng ở mỗi origin và refit. Stability: HGB mean MAE 2,5048 (SD 0,0562), thắng 5/6; paired bootstrap HGB−TabM −0,0654 [−0,0902, −0,0417]. Test stability MAE 2,4893; refit diagnostic 2,4875, cả hai là hồi cứu vì Test đã được xem trong phân tích trước. Validation một kỳ chọn TabM nhưng không chọn champion; tiêu chí chính là mean MAE qua sáu origin. Verifier: PASSED, 77 hash, online/offline replay, 13 Delta tables, nhãn unknown không đổi. Xem [stability report](../artifacts/model_stability_selection/20261216T060441407830Z/REPORT.md), [refit report](../artifacts/stability_champions/20261216T070544451756Z/report.json), [model selection](../artifacts/completed_project/20261216T070814719691Z/reports/model_selection.json), [hướng dẫn chạy](completed_project_guide.md).

Run completion/champion hiện tại: `20261216T070814719691Z` (HGB stability-selected after augmentation); release TabM/HGB cũ và nguồn full bốn mô hình `20261214T200105032439Z` được giữ như lịch sử. Ngày báo cáo: 16/12/2026.

**Đã khép phần triển khai còn thiếu:** RECOVERED từ raw mới → 190 đặc trưng đóng băng → đủ bốn mô hình → Delta Gold/Serve → dashboard; có chính sách ABC/XYZ, normalized cost/service scenarios, monitoring theo nhóm, retrain có dữ liệu mới và promotion gate riêng. **Không tuyên bố nghiên cứu tiêu chuẩn có thể xác nhận sự kiện quá khứ:** accuracy độc lập, historical arrival, nhãn chuyên gia/zero và chi phí thực tế vẫn cần evidence đúng loại.

[Nguồn và quy tắc áp dụng](business_standards_sources.md) · [Hợp đồng dữ liệu](business_data_contract.md) · [Lệnh chạy](completed_project_guide.md) · [Notebook 07](../notebooks/07_completed_business_workflow.ipynb)

## Bản đối chiếu trực tiếp 8 bước trong rubric

Bảng này tóm tắt phạm vi cơ bản trong ảnh yêu cầu; các bảng chi tiết phía dưới là nơi tra phương pháp, kết quả và artifact của từng mục. Dữ liệu hiện có là dữ liệu bán hàng dạng bảng, chạy batch trên một máy; không tuyên bố đây là hệ thống Big Data phân tán.

| Bước | Yêu cầu của giảng viên | Cách làm và kết quả hiện tại | File chính cần dùng | Trạng thái / giới hạn |
|---|---|---|---|---|
| **1. Xác định bài toán** | Nêu Cho trước – Cần tìm – Đầu vào – Đầu ra – Ràng buộc; phân loại bài toán, người dùng và quyết định được hỗ trợ. | Cho trước bộ **27 file CSV nguồn** dùng làm đầu vào cho một lần chạy; cần dự báo gross units cho SKU ở tuần kế tiếp (H=1); đầu vào là lịch sử SKU-tuần và đặc trưng chỉ biết trước tuần dự báo; đầu ra là dự báo, đánh giá và KPI; ràng buộc là chia thời gian, không dùng thông tin tương lai, giữ nhãn chưa xác minh. Đây là hồi quy chuỗi thời gian có giám sát, dùng mô hình global cho nhiều SKU. | `docs/end_to_end.md` (bảng 5 thành phần); `src/process/features.py`; `configs/end_to_end.json` | **Đã có định nghĩa.** Đây là gross sales, không phải doanh thu thuần hoặc nhu cầu không bị giới hạn bởi tồn kho. |
| **2. Kiến trúc dữ liệu lớn và BI** | Sơ đồ 7 thành phần, công nghệ và lựa chọn Lambda/Kappa/Delta; star schema, ít nhất 3 chiều, KPI và dashboard. | Sơ đồ Sources → Ingest → Store → Process → Enrich → Serve → Business users; chọn Delta vì nguồn là snapshot batch cần version/lineage, không có yêu cầu stream. Star schema có fact sales/forecast/labels và các chiều SKU, tuần, kênh, địa điểm, model. Dashboard hiển thị gross units, doanh thu quan sát được, số SKU, số dòng bán, độ phủ doanh thu và metric mô hình. | `docs/end_to_end.md` (sơ đồ, schema và KPI); `docs/data_relationship_diagram.md`; `src/pipeline/pipeline.py`; `src/serving/completion.py`; `app/workflow_dashboard.py` | **Đã triển khai theo quy mô đồ án.** Delta lưu trên máy; chưa triển khai hoặc đo hiệu năng hệ phân tán. |
| **3. Tìm hiểu và chuẩn bị dữ liệu** | Phân loại nguồn, từ điển; EDA; xử lý theo phát hiện; ground truth; chia theo thời gian và chống leakage. | Snapshot có 27 CSV có cấu trúc; từ điển có 159 trường; EDA workflow có 7 hình và diễn giải. Ground truth có 117.260 SKU-tuần: 68.317 nhãn bán dương, 48.943 tuần chưa xác minh, 0 zero đã xác minh. Chia Train đến 24/03/2025, Validation 31/03–04/08/2025, Test 11/08–22/12/2025. | `docs/eda_data_report.md`; `docs/preprocessing_plan.md`; `docs/ground_truth_evaluation.md`; `src/data/build_ground_truth.py`; `src/process/features.py`; `docs/end_to_end.md` | **Đã có quy trình; ground truth còn provisional.** Tuần không có dòng bán chưa được tự gán 0; 23 SKU có xung đột ngày cần lưu ý. |
| **4. Đo lường và giám sát CLDL** | Sáu chiều: completeness, uniqueness, timeliness, validity, accuracy, consistency; báo cáo theo bảng/phiên bản/thời gian; đo trước/sau bằng cùng thước đo. | Tạo quality measurements theo grain và theo tuần/layer; so sánh trước/sau dùng cùng rule khi có thể; hiển thị numerator, denominator, score và status. Accuracy độc lập, timeliness lịch sử và đồng thuận người gán nhãn vẫn để UNAVAILABLE nếu thiếu evidence. | `src/process/quality.py`; `src/serving/completion.py`; `app/workflow_dashboard.py`; `docs/end_to_end.md`; `docs/lecturer_requirements_completion.md` (bảng chi tiết 4.1–4.3) | **Đã có phép đo và dashboard; một số chiều chỉ là proxy hoặc chưa có evidence độc lập.** Không điền mặc định 100%. |
| **5. Phân tích và làm giàu dữ liệu** | Clustering, outlier; đánh giá 5 tiêu chí và tính hợp lệ nội/ngoại/visual/business; so Raw với Raw+Enriched cùng kịch bản. | MiniBatchKMeans chọn K bằng silhouette trên Train; IsolationForest gắn cờ, không tự xóa peak. Có profile/hình và đối chiếu policy nghiệp vụ; purity/entropy/ARI dùng nhãn volume-bin làm proxy, không phải nhãn chuyên gia. So sánh cùng split/cohort; bộ RECOVERED có 190 cột. | `src/enrich/enrichment.py`; `src/experiments/experiments.py`; `src/modeling/business.py`; `docs/additional_algorithm_criteria.md`; `docs/four_models_results.md` | **Đã chạy;** tính đúng/sai nghiệp vụ từ nhãn độc lập chưa có. Kết quả enrichment là thay đổi trên cùng cohort, không chứng minh causal benefit cho mọi thời kỳ. |
| **6. Mô hình hóa** | Phân loại phương pháp học; ít nhất 3 phương pháp gồm baseline; trình bày theo 5 tiêu chí; tuning và nhật ký. | MA4 là baseline; RF và HGB là supervised tree ensembles; TabM là supervised deep tabular; KMeans/IsolationForest là unsupervised. Có candidate search trên Validation, lưu config, seed, thời gian và model. HGB thuộc họ boosting và là ứng viên được hỗ trợ bởi kết quả retail/tabular; không gọi là SOTA tuyệt đối. | `src/modeling/modeling.py`; `src/modeling/four_models.py`; `configs/end_to_end.json`; `configs/tabm_shared.json`; `docs/four_models_results.md`; `docs/additional_algorithm_criteria.md` | **Đã có ≥3 phương pháp và log.** Kết quả hiện tại không cho phép nói HGB thắng MAE tổng trên Validation; xem phần kết luận mô hình bên dưới. |
| **7. Đánh giá kết quả** | Chọn metric/threshold theo mục tiêu; kịch bản thực nghiệm; so sánh mô hình, ổn định, lỗi và diễn giải nghiệp vụ. | Dùng MAE chính, cùng RMSE/WAPE/bias/coverage; có split thời gian, common cohort, ba seed, lỗi theo SKU/tuần và kịch bản chi phí/shortage. Với recovered common-learned Test (n=12.320), HGB MAE 2,484, TabM 2,602. Validation recovered: TabM 2,443, HGB 2,472. | `docs/four_models_results.md`; `docs/evidence_extension_results.md`; `scripts/run_seed_stability.py`; `scripts/summarize_four_model_errors.py`; `src/modeling/sku_costs.py` | **Đã có so sánh định lượng.** Test lịch sử đã được xem; không gọi là blind holdout. Chi phí trong scenario là chuẩn hóa/giả định, không phải khoản tiết kiệm thực tế. |
| **8. Triển khai, monitoring và demo** | Chỉ số/ngưỡng/tần suất; failure modes và hành động; demo nạp dữ liệu → xử lý → model đã train → kết quả. | Dashboard/CLI dùng model đã lưu; PSI >0,25, tỷ lệ thiếu >20%, MAE tuần >1,25 lần mức Validation là ngưỡng cảnh báo mặc định; theo dõi khi nhận snapshot tuần mới. Demo cùng feature builder, cắt dữ liệu tại tuần chốt, kiểm tra schema/hash và không fit lại khi suy luận. | `src/monitoring/monitoring.py`; `src/monitoring/operations.py`; `src/serving/research_serving.py`; `src/serving/release.py`; `app/workflow_dashboard.py`; `docs/completed_project_guide.md` | **Đã triển khai và kiểm chứng replay.** Monitoring/retrain cần nhãn mới; không tự promote model hoặc tái huấn luyện trên snapshot cũ. |

### Công nghệ theo 7 thành phần

| Thành phần | Công nghệ/đầu ra đang dùng |
|---|---|
| Data sources | 27 CSV nguồn bán hàng, danh mục và vận hành; các nguồn hiện có đều là dữ liệu có cấu trúc. |
| Ingest | Python + pandas để đọc snapshot; manifest/checksum SHA-256 để nhận diện input; kiểm tra schema và đối soát. |
| Store | Delta Lake thật qua `deltalake`/delta-rs và Parquet; `_delta_log` lưu phiên bản. SQLite/CSV phục vụ BI và demo. |
| Process | Python/pandas: làm sạch, quarantine, join, dựng panel SKU-tuần, ground truth, chia thời gian và EDA. |
| Enrich | Python/scikit-learn: đặc trưng lịch sử, MiniBatchKMeans, IsolationForest, hồi phục lịch sử theo prefix; chỉ fit các phép học trên phần được phép. |
| Serve | Mô hình đã lưu `.joblib`, Delta/SQLite star schema, CLI và Streamlit dashboard; suy luận không fit lại. |
| Business users | Người dùng bán hàng/kho/chất lượng dữ liệu xem forecast, KPI, chất lượng, cảnh báo và kịch bản trên Streamlit. |

## Từng gạch đầu dòng sau hoàn thiện

| Mục | Hiện trạng và kết quả | File chính |
|---|---|---|
| 3.1 Phân loại, dictionary, EDA | 27 CSV structured; 159 trường có mô tả/ngữ cảnh và giới hạn nguồn; 7 EDA có nhận định +3 hình thực nghiệm. Ngữ nghĩa chưa có xác nhận chủ nguồn được ghi là assumption. | pipeline.py; eda.py; business_data_contract.md |
| 3.2 Kế hoạch và ground truth | Định nghĩa gross completed units, xử lý bản sao/đơn hủy/lỗi; giữ 48.943 NA. Có evidence schemas và κ cho hai reviewer nếu có; không tạo zero từ quy tắc ABC/XYZ. | clean_transactions.py; build_ground_truth.py; evidence.py; preprocessing_plan.md |
| 3.3 Split và leakage | Cùng Train/Validation/Test, fit đúng prefix; frozen recovery và cached forward-crossfit Train; crop movement tại origin; chặn sửa fitted labels và zero chưa được review. | features.py; recovery.py; research_serving.py; contracts.py |
| 4.1 Sáu chiều | Bộ đo cố định dùng chung panel 117.260 SKU–tuần cho Bronze/Silver/Gold và đo các rule áp dụng được cho 27 bảng nguồn Bronze. Completeness 86,087%; uniqueness/validity 100%; consistency so target với Silver; accuracy so target với InventoryMovements liên kết; timeliness so tuần event mới nhất với cutoff chung. Các giá trị mới nhất được ghi ở report theo run, không huấn luyện lại mô hình. Bronze byte SHA256 27/27. Nguồn tĩnh không có timestamp/FK/domain được ghi NOT_APPLICABLE. Timeliness này là freshness nghiệp vụ, không phải arrival SLA; accuracy là đối chiếu reference nội bộ, không phải audit độc lập. | `scripts/measure_six_dimensions.py`; `artifacts/quality_assessment/<run>/REPORT.md`; `six_dimension_measurements.csv`; `bronze_source_tables.csv`; `src/ingest/source_audit.py`; `src/ingest/arrival_log.py` |
| 4.2 Theo thời gian và phiên bản | Baseline mới có 1.560 dòng sáu chiều/tuần; research Gold thêm 780 dòng/tuần, trạng thái và mẫu số, biểu đồ dashboard, manifest/hash/Delta. | quality.py; completion.py; workflow_dashboard.py |
| 4.3 Trước/sau cùng metric | Uniqueness đầu đơn 99,738%→100%; recovery point/block MAE giảm 5,22%/6,17%; lịch sử gồm estimate tăng 58,26%→72,18%, nhãn thật vẫn 58,26%. | quality_before_after.csv; recovery/summary.csv |
| 5.1 Clustering/outlier | MiniBatchKMeans K=2, silhouette 0,425804; IsolationForest flags giữ làm feature, không tự xóa peaks. | enrichment.py |
| 5.2 Năm tiêu chí | Đã có bảng chính và bảng bổ sung cho recovery, intermittent, ABC/XYZ, quantile calibration, backtest. | end_to_end.md; additional_algorithm_criteria.md |
| 5.3 Internal/external/visual/business | Có silhouette, purity/entropy/ARI, hình, profile và hành động ABC/XYZ theo nguồn SAP. Tham chiếu policy có 323 SKU đủ coverage; ARI=-0.036221, nên không tuyên bố cluster khớp phân khúc nghiệp vụ. Chưa phải nhãn chuyên gia độc lập. | business.py; cluster_business_profiles.csv; cluster_reference_metrics.json |
| 5.4 RAW/Enriched cùng kịch bản | Đủ bốn họ, cùng cohort 10.662 dòng; RF/HGB/TabM cùng X theo case. RECOVERED có 190 cột; metric và cost không chọn lại mô hình từ Test. | four_models.py; business.py |
| 6.1 Phương thức học | RF/HGB/TabM supervised; cluster/outlier unsupervised; MA4 baseline thống kê. Các loại không áp dụng được giải thích, không thêm hình thức. | end_to_end.md; additional_algorithm_criteria.md |
| 6.2 ≥3 phương pháp, tuning, log | Có MA4/RF/HGB/TabM; ngoài tuning validation, stability run khóa lựa chọn theo sáu rolling-origin pre-Test; release HGB phục vụ theo shared 190-feature contract, release TabM cũ còn để so sánh. | modeling.py; tabm_adapter.py; run_time_stable_model_selection.py; completion.py |
| 7.1 Metric và acceptance | MAE/RMSE/WAPE/bias/coverage chính; thêm cost theo SKU trên cùng cohort. AccTEMPO phân loại phụ có 72 dòng evidence: 36 RAW/MEDIAN/MEAN và 36 so sánh Bronze/Silver/Gold; chọn Silver cho task phụ bằng Validation, giữ RECOVERED cho hồi quy khi Validation MAE tốt hơn. | sku_costs.py; auxiliary_classification.py; layered_acctempo.py; evidence_extension_results.md |
| 7.2 Kịch bản và môi trường | Split/config/seed/lock/hash, masking/ablation/zero sensitivity và backtest; bổ sung 36 bộ phân loại phụ có mask/xác suất/checkpoint/curves, notebook 08 tính lại, Delta và SQLite. | limitation_completion.py; notebooks/04–08; requirements-workflow.lock.txt |
| 7.3 Stability, lỗi, giá trị nghiệp vụ | RF/HGB/TabM ba seed; thêm sáu-origin paired SKU-week predictions, weekly bootstrap, 5/6 HGB wins và 1/6 TabM wins; error rows/weekly metrics và business cost/service scenarios cùng mẫu; quantile calibration chỉ Validation. Không ghi thành tiền tiết kiệm thực tế. | run_seed_stability.py; run_time_stable_model_selection.py; summarize_four_model_errors.py; business.py |
| 8.1 Monitoring | PSI/missing/MAE cùng coverage, volume share và MAE theo ABC/XYZ; monitoring request mới giữ pre-refit Validation làm reference; có script weekly. | monitoring.py; operations.py; run_weekly_review.ps1 |
| 8.2 Failure modes/retrain | Chặn schema/duplicate/future/zero/prefix âm/source overwrite/checkpoint sửa; fresh receipt gắn raw hashes và closed week; không retrain snapshot cũ. Candidate tách khỏi champion; gate dùng cùng Validation chưa được prior fit, không dùng Test. | research_serving.py; release.py; tests/test_business_completion.py |
| 8.3 Demo | Raw folder hoặc source uploads → cùng feature builder đóng băng → model saved → đủ bốn forecast. Replay 902 SKU rows, 190 cột khớp artifact; không fit khi demo; ghi request/input hashes. | research_serving.py; workflow_dashboard.py |

### Kết luận mô hình cần trình bày chính xác

HGB là ứng viên phù hợp để trình bày nếu mục tiêu nghiệp vụ nhấn mạnh hạn chế hụt dự báo ở tuần bán cao; nhưng kết quả hiện tại **không chứng minh HGB có MAE tổng thấp nhất trên Validation**:

| Bộ đặc trưng / cohort | HGB MAE | TabM MAE | Diễn giải |
|---|---:|---:|---|
| RESEARCH_RECOVERED, Validation, n=10.934 | 2,472 | **2,443** | TabM thấp hơn 0,029 (khoảng 1,2%). |
| RESEARCH_RECOVERED, Test common-learned, n=12.320 | **2,484** | 2,602 | HGB thấp hơn trên Test lịch sử đã xem. |
| Validation, lượng thực tế 0–5, n=4.597 | 1,700 | **1,501** | TabM tốt hơn nhóm nhỏ; bias HGB là +1,325, tức thường dự báo cao hơn thực tế. |
| Validation, lượng thực tế >20, n=869 | **5,263** | 5,614 | HGB hụt ít hơn nhóm bán cao. |

Một thử nghiệm chẩn đoán đổi HGB từ `squared_error` sang `absolute_error`, giữ nguyên 190 đặc trưng và split: Validation MAE giảm từ 2,472 xuống 2,460; MAE nhóm 0–5 giảm từ 1,700 xuống 1,559. Cấu hình này được khóa theo Validation rồi kiểm tra Test một lần: Test MAE là 2,491, cao hơn HGB hiện tại 2,484; nhóm >20 cũng tăng MAE từ 5,671 lên 5,980. Vì vậy chưa có căn cứ thay HGB đang dùng bằng biến thể này. Thử log-target hoặc tăng trọng số nhóm nhỏ cũng tạo đánh đổi giữa nhóm thấp và cao. Đây là thử nghiệm chẩn đoán tạm; các candidate chưa được thêm vào `configs/end_to_end.json` hoặc lưu thành model artifact.

**Cách kết luận khi bảo vệ:** chọn HGB làm mô hình chính theo tiêu chí đã khóa là mean MAE thấp nhất trên sáu cửa sổ rolling-origin pre-Test; HGB thắng 5/6 cửa sổ, TabM thắng 1/6, và paired weekly bootstrap interval của chênh lệch pooled MAE HGB−TabM không cắt 0 trên các cửa sổ lịch sử. Nêu riêng rằng TabM từng thấp hơn HGB một ít trên Validation đơn lẻ, còn HGB thắng rõ trên sáu cửa sổ. Không tuyên bố HGB thắng mọi tuần hoặc mọi metric; Test 2,4929 là hồi cứu, nên đợi kỳ tương lai mới để xác nhận prospective.

**Cơ sở tài liệu:** M5 là benchmark dự báo bán lẻ dùng để tham khảo các mô hình ML/boosting, không chứng minh một thuật toán thắng trên mọi bộ dữ liệu ([Makridakis et al., 2022](https://doi.org/10.1016/j.ijforecast.2021.11.013)). Benchmark dữ liệu bảng cho thấy mô hình cây vẫn rất cạnh tranh trên cỡ dữ liệu trung bình ([Grinsztajn et al., 2022](https://arxiv.org/abs/2207.08815)); còn bài TabM đánh giá chủ yếu các benchmark tabular, không phải bằng chứng TabM luôn thắng trong SKU-week forecasting ([Gorishniy et al., ICLR 2025](https://arxiv.org/abs/2410.24210)). Vì thế, cách bảo vệ là nêu phương pháp có căn cứ từ tài liệu rồi chứng minh kết quả trên dữ liệu của đồ án.

**Trạng thái release trước đây:** Validation-selected TabM vẫn được giữ trong release `20261215T032433879481Z` làm đối chiếu. Champion đang phục vụ đã được nối vào release mới `20261215T171455969382Z` theo selector sáu-origin; release cũ không bị sửa. HGB là winner theo mean prequential MAE và xác nhận replay đạt. Kết quả Test chỉ hồi cứu, không được dùng làm căn cứ chọn.

## Khớp sơ đồ bảy thành phần

1. **Sources:** 27 CSV, inventory/dictionary và semantic contracts.
2. **Ingest:** snapshot + hashes; request ghi actual processing timestamps tách event time.
3. **Store:** Bronze/Silver/Gold baseline là Delta thật; completion có Delta `gold/recovered_features` và serve/monitoring.
4. **Process:** cleaner/quarantine/join/SKU-week/split/EDA dùng chung.
5. **Enrich:** causal history + clustering/outlier + gap/peer/inventory/frozen recovery.
6. **Serve:** model/context package, star CSV/SQLite/Delta, live four-family forecasts và monitoring.
7. **Business users:** dashboard hiển thị KPI, chất lượng, model, business scenarios, group monitoring, evidence và upload demo.

Nhánh đo chất lượng báo cáo đủ sáu chiều theo bảng/phiên bản và không ép chiều thiếu evidence thành 100%. AccTEMPO được áp dụng cho tác vụ phụ phân loại ba lớp; đã đo riêng qua Bronze/Silver/Gold trên cùng nhãn và cohort. Hồi quy lượng bán chính tiếp tục được đánh giá bằng MAE/WAPE; không gán điểm phân loại sang hồi quy.

## Bằng chứng thực thi

Verification: `{"status": "passed", "sealed_input_runs": 3, "hashes": 76, "online_offline_replay": true, "delta_tables": 13, "unknown_labels_unchanged": true, "evidence_status": {"independent_accuracy": "UNAVAILABLE_NO_INDEPENDENT_EVIDENCE", "timeliness": "UNAVAILABLE_NO_INDEPENDENT_EVIDENCE", "annotation_agreement": "UNAVAILABLE_NO_INDEPENDENT_EVIDENCE"}}`.

| model | rows | features | passed |
|---|---|---|---|
| MA4 | 902 | 190 | True |
| RF | 902 | 190 | True |
| HGB | 902 | 190 | True |
| TabM | 902 | 190 | True |

### Chi phí giả định trên RECOVERED

Quantile calibration khóa từ Validation. Đơn vị chuẩn hóa, Cu/Co giả định; chỉ chấm cùng nhãn Test được biết, không tính các tuần NA thành zero.

| scenario | model | n | normalized_cost_per_labeled_week | shortfall_units | surplus_units |
|---|---|---|---|---|---|
| balanced | MA4 | 10662 | 3.091071 | 17818.000000 | 15139.000000 |
| balanced | RF | 10662 | 2.750485 | 17392.550276 | 11933.119021 |
| balanced | HGB | 10662 | 2.662239 | 16737.269195 | 11647.525862 |
| balanced | TabM | 10662 | 2.800347 | 19491.145850 | 10366.149001 |
| shortage_4x | MA4 | 10662 | 6.003588 | 7473.750000 | 34115.250000 |
| shortage_4x | RF | 10662 | 5.471684 | 6923.767991 | 30644.025316 |
| shortage_4x | HGB | 10662 | 5.237067 | 6477.801774 | 29926.405516 |
| shortage_4x | TabM | 10662 | 5.792576 | 8389.111989 | 28203.994838 |
| shortage_9x | MA4 | 10662 | 8.198556 | 3944.750000 | 51910.250000 |
| shortage_9x | RF | 10662 | 7.487050 | 3683.306232 | 46677.167484 |
| shortage_9x | HGB | 10662 | 7.108406 | 3337.629292 | 45751.159968 |
| shortage_9x | TabM | 10662 | 8.104757 | 4731.766820 | 43827.021544 |

HGB có chi phí Test thấp hơn trong các kịch bản trên; điều này không tự thay mô hình đã chọn bằng Validation. Các mức 90/95/98% là sensitivity theo quantile, không phải chứng nhận fill rate nhu cầu thật.

### Tham chiếu nghiệp vụ và origin

| ABC | XYZ | skus | mean_label_coverage |
|---|---|---|---|
| A | U | 101 | 0.602328 |
| A | X | 15 | 0.976557 |
| A | Y | 201 | 0.978295 |
| A | Z | 7 | 0.970173 |
| B | U | 101 | 0.497008 |
| B | Y | 39 | 0.960552 |
| B | Z | 49 | 0.932945 |
| C | U | 220 | 0.324376 |
| C | Y | 3 | 0.827839 |
| C | Z | 9 | 0.841270 |
| U | U | 157 | 0.000000 |

| origin | model | n | mae | rmse | wape_pct |
|---|---|---|---|---|---|
| 2025-03-24 | MA4 | 2989 | 3.025427 | 4.116101 | 30.952218 |
| 2025-03-24 | RF | 2989 | 2.722888 | 3.663537 | 27.857035 |
| 2025-03-24 | HGB | 2989 | 2.710287 | 3.635367 | 27.728118 |
| 2025-03-24 | TabM | 2989 | 2.621809 | 3.542973 | 26.822931 |
| 2025-08-04 | MA4 | 3100 | 2.949839 | 4.047406 | 30.029226 |
| 2025-08-04 | RF | 3100 | 2.668621 | 3.632702 | 27.166445 |
| 2025-08-04 | HGB | 3100 | 2.654210 | 3.601402 | 27.019744 |
| 2025-08-04 | TabM | 3100 | 2.665861 | 3.693932 | 27.138347 |

Budget TabM ở kiểm tra origin là 10 epoch cố định; không trộn điểm bảng này với tuning full. Cả hai origin và các seed vẫn thuộc dữ liệu lịch sử đã từng khảo sát, không phải blind future validation.

## Phần không thể thay thế bằng nghiên cứu tiêu chuẩn

Evidence hiện tại: `{"independent_accuracy": {"status": "UNAVAILABLE_NO_INDEPENDENT_EVIDENCE", "value": null, "n": 0}, "timeliness": {"status": "UNAVAILABLE_NO_INDEPENDENT_EVIDENCE", "value": null, "n": 0}, "annotation_agreement": {"status": "UNAVAILABLE_NO_INDEPENDENT_EVIDENCE", "value": null, "n": 0}}`.

- Chuẩn nghiệp vụ không chứng minh Quantity của một giao dịch cụ thể đúng hay log đã đầy đủ. Cần chứng từ/audit độc lập nếu muốn đo independent accuracy.
- Chuẩn timestamp không khôi phục thời điểm historical arrival chưa được ghi nhận. Log xử lý mới không được backdate.
- ABC/XYZ là policy reference, không giả chữ ký chuyên gia. Kappa chỉ đo khi có hai reviewer khác nhau và không tự tạo verified zero.
- Chuẩn newsvendor không xác định Cu/Co thật nếu thiếu chính sách tài chính, lead time và dữ liệu demand mất; kết quả là sensitivity định lượng.
- Một blind prospective holdout cần tuần tương lai chưa dùng trong phát triển. Không gọi backtest lịch sử là dữ liệu độc lập mới.

Các cổng evidence và kiểm tra đã có, chạy pipeline không phải chờ human. Khi có evidence đúng schema, tạo run mới và lưu nguyên file/hashes để kiểm toán.

## Kiểm thử sau cùng

`{
  "completion_run": "20261215T032433879481Z",
  "tests_passed": 79,
  "subtests_passed": 5,
  "existing_HGB_smape_warnings": 1,
  "notebook_code_cells_executed": 7,
  "notebook_errors": 0,
  "full_completion_verification": {
    "status": "passed",
    "sealed_input_runs": 3,
    "hashes": 76,
    "online_offline_replay": true,
    "delta_tables": 13,
    "unknown_labels_unchanged": true,
    "evidence_status": {
      "independent_accuracy": "UNAVAILABLE_NO_INDEPENDENT_EVIDENCE",
      "timeliness": "UNAVAILABLE_NO_INDEPENDENT_EVIDENCE",
      "annotation_agreement": "UNAVAILABLE_NO_INDEPENDENT_EVIDENCE"
    }
  },
  "raw_online_offline_feature_columns": 190,
  "raw_online_offline_SKU_rows": 902,
  "dashboard": {
    "status": "passed",
    "tabs": 8,
    "live_raw_replay_rows": 902,
    "families": [
      "MA4",
      "RF",
      "HGB",
      "TabM"
    ],
    "source": "data/raw, staged by actual Streamlit button"
  },
  "unchanged_snapshot_retraining": "observe; new_labeled_rows=0",
  "checks_include": [
    "Windows path normalization",
    "checkpoint/context tampering",
    "source path overlap",
    "negative inventory prefix",
    "future movement cutoff",
    "unrelated evidence",
    "evidence/policy snapshot durability",
    "same cohort costs",
    "new-label retrain guard",
    "unseen Validation promotion gate"
  ]
}`

**Bổ sung đã chạy:** AccTEMPO đo theo Bronze/Silver/Gold trên cùng nhãn/cohort, source-channel κ, operational latency và cost theo SKU: [kết quả và nguồn](evidence_extension_results.md). Không gán các chỉ số này thành xác nhận human/arrival quá khứ.
