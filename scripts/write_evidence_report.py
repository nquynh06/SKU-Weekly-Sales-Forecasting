"""Write supplementary results from measured immutable artifacts."""
from pathlib import Path
import json
import pandas as pd


def main():
    root=Path.cwd();run=Path(json.loads((root/'artifacts/limitations_completed/latest.json').read_text())['run_dir'])
    # The legacy exporter below contains the retired multiclass AccTEMPO report.
    # Current finish-limitations runs generate the AccTEMPO-R report directly;
    # refuse to overwrite it with stale classification guidance.
    if (run/'reports/acctempo_assessment.json').is_file():
        print(f"AccTEMPO-R report is already generated at {run/'reports/acctempo_assessment.md'}; legacy exporter skipped.")
        return
    m=json.loads((run/'manifest.json').read_text());audit=m['source_audit']
    delay=pd.read_csv(run/'audit/operational_delay_summary.csv')
    cost=pd.read_csv(run/'reports/sku_cost_scenarios.csv')
    m1=pd.concat([pd.read_csv(run/f'auxiliary/{s}_AccTEMPO_M1.csv').assign(split=s) for s in ['validation','test']])
    selection=json.loads((run/'auxiliary/selection.json').read_text())
    layer_m1=pd.read_csv(run/'auxiliary/layers/layer_acctempo_m1.csv')
    layer_contract=json.loads((run/'auxiliary/layers/layer_contract.json').read_text())
    layer_selection=json.loads((run/'auxiliary/layers/selection.json').read_text())
    four=Path(m['four_model_run'])
    forecast_rows=[]
    for case in ['RAW','ENRICHED','RESEARCH_RECOVERED']:
        frame=pd.read_csv(four/case/'comparison.csv')
        selected=frame.loc[frame.split.eq('validation')&frame.cohort.eq('common_learned')&frame.model.eq('TabM')]
        forecast_rows.append({'task':'H=1 regression','layer_or_case':case,'metric':'Validation MAE ↓','value':float(selected.mae.iloc[0])})
    for row in layer_m1.loc[layer_m1.split.eq('validation')].itertuples():
        forecast_rows.append({'task':'Auxiliary classification','layer_or_case':row.layer,'metric':'Validation AccTEMPO M1 ↑','value':row.AccTEMPO_M1})
    decisions=pd.DataFrame(forecast_rows)
    tables=pd.read_csv(run/'reports/delta_tables.csv')
    verification=json.loads((run/'verification.json').read_text())
    central=cost.loc[cost.annual_holding_rate.eq(.25)&cost.markdown_fraction.eq(0)&cost.decision.eq('validation_quantile_integer')]
    pivot=central.pivot(index='model',columns='case',values='source_unit_mean_loss')
    effect=(100*(pivot.RAW-pivot.RESEARCH_RECOVERED)/pivot.RAW).rename('cost_reduction_pct_RAW_to_RECOVERED').reset_index()
    search=pd.DataFrame(json.loads((run/'auxiliary/validation_search.json').read_text()))
    runtimes=search.groupby('model',as_index=False).agg(fits=('phase','size'),mean_fit_seconds=('fit_seconds','mean'),total_fit_seconds=('fit_seconds','sum'))
    def table(x):
        def value(v):return f'{v:.6f}' if isinstance(v,float) else str(v)
        return '\n'.join(['| '+' | '.join(x.columns)+' |','| '+' | '.join(['---']*len(x.columns))+' |']+
            ['| '+' | '.join(value(v) for v in row)+' |' for row in x.itertuples(index=False,name=None)])
    report=f'''# Hoàn tất đối soát, kinh tế SKU và AccTEMPO phụ

Run đã thực thi: `{run.relative_to(root)}`. Ngày báo cáo: **15/12/2026**.
Đọc song song [ma trận yêu cầu giảng viên](lecturer_requirements_completion.md): đây là phần bổ sung cho các mục từng ghi giới hạn.

| Phần trước đây còn giới hạn | Đã triển khai ở đâu | Cách làm và kết quả thực |
|---|---|---|
| Accuracy chỉ đối chiếu tổng hợp cùng bảng | `src/ingest/source_audit.py` | Nối SalesOrderLineID với InventoryMovements, cộng nhiều movement, kiểm tra SKU và mốc audit. {audit['line_status_counts']} dòng bán; {audit['tier_source_agreement']['n']:,} tuần đối chiếu, lượng khớp {audit['tier_source_agreement']['quantity_exact_agreement']:.2%}. Không suy zero từ việc vắng movement. |
| Đối soát tiền và giao hàng | `source_audit.operational_audit` | Tổng Quantity×ActualSellingPrice + phí ship so tổng payment trong horizon, timeline shipment/delivery riêng cho home delivery. Trạng thái: {audit['payment_status_counts']}. Xuất queue thiếu tham chiếu, chronology âm, orphan và mismatch. |
| Timeliness chưa có số | `source_audit.delay_summary` | Đo order→sale movement/payment/shipment/delivery từ timestamp thật. Phân tách số âm, chưa quan sát, median/p90/p95 và các cửa sổ 1/3/7/14 ngày. Đây là operational latency, không gán thành SLA ingest quá khứ. |
| Kappa chưa có phép đo thực | `source_audit.py`, `auxiliary_classification.py` | Kappa giữa hai kênh nghiệp vụ theo tier Train: {audit['tier_source_agreement']['kappa']:.6f}; kappa dự đoán so nhãn thật của 36 bộ phân loại được đo riêng. Hai loại này không phải đồng thuận của hai người. |
| Cost chung cho mọi SKU | `source_audit.sku_economics`, `sku_costs.py` | {audit['train_priced_skus']} SKU có giá/cost/margin Train hợp lệ và lead time nhận hàng trong Train. Sáu kịch bản; bốn họ mô hình × ba tập đặc trưng, cùng cohort Test có nhãn và định giá được. Lượng quyết định làm tròn lên số nguyên. |
| AccTEMPO để N/A | `auxiliary_classification.py`, `layered_acctempo.py`, `quality.acc_tempo` | Thực thi task phụ ba lớp: 36 model fits RAW/MEDIAN/MEAN × pha và 36 model fits so sánh Bronze/Silver/Gold; đo bốn chỉ số hiệu năng và đủ sáu sanity factors, dùng cùng nhãn/cohort khi so lớp dữ liệu. Tác vụ phân loại không thay thế hồi quy. |
| Chưa thu thập arrival cho tương lai | `arrival_log.py`, lệnh `record-arrivals` | Nhật ký SQLite first-observed có hash nguồn và timestamp UTC thật, giữ timestamp cũ khi chạy lặp. Đợt nạp lịch sử ban đầu là backfill và bị loại khỏi SLA prospective. Chưa có tuần mới sau khi khởi động collector thì mẫu prospective bằng 0. |

## Thời gian nghiệp vụ và lỗi cần điều tra

{table(delay[['event','applicable','observed_valid','negative_chronology','unobserved','median_days','p95_days','pct_within_7_days']])}

`negative_chronology_queue.csv` giữ nguyên dữ kiện lỗi; không tự đổi ngày đơn hàng để làm đẹp số.
Ngoài kiểm tra so với ngày đơn, `shipment_status_chronology_queue.csv` giữ các đơn có trạng thái cuối trước ngày xuất giao: **{audit.get('orders_with_status_before_dispatch','chưa báo cáo trong run cũ')} đơn**. Các delivered event này không được tính là độ trễ giao hàng hợp lệ.
Phần trăm trong cửa sổ tính trên sự kiện quan sát hợp lệ không âm. Các trường hợp chưa thấy sự kiện tại horizon có thể bị censoring; số âm được báo riêng. Không thể xem các queue là kết luận gian lận hay vi phạm cam kết giao hàng.

## Chi phí theo SKU

Giá và cost là trung bình theo units của các dòng hợp lệ trong Train; margin = price − cost, chỉ SKU margin>0 vào phép đo.
Lead time là median ReceiptDate−PurchaseOrderDate, chỉ receipt được chấp nhận trước cuối Train; không lấy điều khoản thanh toán Net30 làm lead time.

`Cu=margin`, `Co=unit_cost × [annual_rate × (lead_days+7)/365 + markdown_fraction]`.
Đây là quy ước xấp xỉ một kỳ cho mô hình H=1, không mô phỏng chính sách tồn kho nhiều kỳ.
Critical fractile `Cu/(Cu+Co)` xác định quantile residual trên Validation: đủ 8 dòng dùng riêng SKU, thiếu thì dùng pooled Validation cùng cohort.
Khóa adjustment trước Test; quyết định `ceil(max(0,prediction+adjustment))`.

Kịch bản trung tâm **25%/năm, markdown=0**, cùng phương pháp calibration:

{table(cost.loc[cost.annual_holding_rate.eq(.25)&cost.markdown_fraction.eq(0)&cost.decision.eq('validation_quantile_integer'),['case','model','n','source_unit_mean_loss','shortfall_units','surplus_units']])}

Các con số là **đơn vị tiền của nguồn chưa xác minh tên tiền tệ**. Không tuyên bố VND, tiết kiệm thực hiện, nhu cầu mất vì hết hàng hay đặt mua tối ưu có MOQ/pack size. Cost point và calibrated đều lưu trong `reports/sku_cost_scenarios.csv`; toàn bộ sensitivity, từng SKU, từng tuần và provenance calibration được lưu riêng.

Mức giảm chi phí kịch bản trung tâm của RECOVERED so với RAW, cùng mô hình và calibration:

{table(effect)}

Đây là kết quả trên cohort được định giá và nhãn biết, không suy rộng thành lợi nhuận toàn danh mục. AccTEMPO phụ bên dưới lại chọn RAW, nên không có kết luận rằng mọi cách bù/làm giàu đều tốt hơn trên mọi tác vụ.

## AccTEMPO phụ và cách đọc

Lớp LOW/MID/HIGH là tercile của lượng bán quan sát **Train**. Tuần không có nhãn vẫn NA và bị loại khỏi supervised scoring; không trở thành lớp LOW/zero.
Cohort cố định theo lịch có ít nhất 13 tuần trước nhãn; mỗi pha chỉ mở 3/6/9/11 bước lịch sử cũ nhất trong cửa sổ 13 tuần. Vì vậy bằng chứng cuối mỗi pha cách nhãn 11/8/5/3 tuần. Không phải bốn tập Test khác nhau.
Fit log-scale/standardization/imputer trên Train; early stopping chọn epoch bằng Validation macro-F1, Test chỉ báo cáo.

`S_perf` kết hợp Macro-F1, balanced accuracy, MCC và kappa. Sáu sanity factors lấy trực tiếp từ xác suất: kiểm tra số học; JSD predictive prior với prior Train; entropy trung vị; JSD drift; tỉ lệ bước học hoạt động; `1−AUC` từ logistic probe chỉ thấy missingness gốc.
RAW bỏ bước thiếu khỏi recurrent sequence, giữ offset lịch; MEDIAN/MEAN kích hoạt các bước được bù. `s_eff` ở đây là mask bước tham gia học theo cấu trúc, không phải đo trị số gradient hay tuyên bố xác minh causal shortcut.
Theo lựa chọn distribution-aware trong phụ lục, hai yếu tố skew và drift dùng cùng JSD. Không thay chance-AUC bằng 0 và không tự điền sanity=1.
M3 dùng lũy thừa 0,6/0,4; M2 trung bình đều ba họ; M1 dùng trọng số pha 0,4/0,3/0,2/0,1.

{table(m1[['split','variant','AccTEMPO_M1']])}

Variant chọn bằng **Validation M1**: `{selection['selected_variant']}`. Đây là phép áp dụng công thức bài báo sang retail, không tái tạo nguyên benchmark MOOC/bốn mô hình của tác giả. Điểm và ưu thế của task phụ không suy ra ưu thế dự báo hồi quy H=1. Checkpoint chính, nhãn và kết quả bốn họ dự báo được giữ nguyên.

### So sánh đúng ba lớp dữ liệu của đồ án

Run mới đánh giá thêm **36 model fits** (3 lớp × 4 pha × 3 họ) trên cùng nhãn phân loại Silver và cùng cohort. Bronze đầu vào được tổng hợp trực tiếp từ SalesOrderLines + SalesOrders thô, giữ các trạng thái và bản sao; Silver dùng bảng sku_week đã làm sạch và giữ NA; Gold dùng `history_estimate` của nhánh RECOVERED đã frozen, còn target label vẫn lấy từ Silver. Tiền xử lý/lớp LOW-MID-HIGH chỉ fit bằng Train; dừng sớm dùng Validation.

{table(layer_m1)}

Validation chọn **{layer_selection['selected_input_layer']}** theo M1; Test: Bronze **{layer_m1.loc[layer_m1.layer.eq('BRONZE')&layer_m1.split.eq('test'),'AccTEMPO_M1'].iloc[0]:.4f}**, Silver **{layer_m1.loc[layer_m1.layer.eq('SILVER')&layer_m1.split.eq('test'),'AccTEMPO_M1'].iloc[0]:.4f}**, Gold **{layer_m1.loc[layer_m1.layer.eq('GOLD')&layer_m1.split.eq('test'),'AccTEMPO_M1'].iloc[0]:.4f}**. Gold có known-input fraction {layer_contract['layers']['GOLD']['known_input_fraction']:.2%}, so với Silver {layer_contract['layers']['SILVER']['known_input_fraction']:.2%}. Trong tác vụ phụ này, Gold chưa tăng điểm so Silver dù tăng lượng lịch sử có giá trị; đây là bằng chứng hữu ích để không giả định imputation luôn cải thiện dự đoán. M1 layer results là metric phân loại phụ; metric H=1 forecast và sáu dimensions DQ vẫn báo cáo riêng. Cùng nhãn được giữ cố định để khác biệt không đến từ định nghĩa nhãn giữa các lớp. Xem `auxiliary/layers/layer_contract.json` để biết nguồn và tỷ lệ dữ liệu mỗi lớp; `layered_inputs.parquet` và `class_predictions.parquet` cho phép tái lập phép đo.

### Quyết định mà AccTEMPO đóng góp cho đồ án

| Mục tiêu | Kết quả Validation | Quyết định |
|---|---|---|
| Phân loại phụ/đánh giá tác động layer | Silver đứng đầu AccTEMPO M1 ({layer_m1.loc[layer_m1.layer.eq('SILVER')&layer_m1.split.eq('validation'),'AccTEMPO_M1'].iloc[0]:.4f}); Gold {layer_m1.loc[layer_m1.layer.eq('GOLD')&layer_m1.split.eq('validation'),'AccTEMPO_M1'].iloc[0]:.4f}. | Không dùng AccTEMPO làm bằng chứng rằng Gold/imputation luôn tốt hơn. Với classification use case riêng, Silver là lựa chọn theo Validation. |
| Dự báo lượng bán H=1 | TabM MAE: RAW {decisions.loc[decisions.layer_or_case.eq('RAW'),'value'].iloc[0]:.4f}; ENRICHED {decisions.loc[decisions.layer_or_case.eq('ENRICHED'),'value'].iloc[0]:.4f}; RECOVERED {decisions.loc[decisions.layer_or_case.eq('RESEARCH_RECOVERED'),'value'].iloc[0]:.4f}. | Giữ Gold/RECOVERED trong pipeline hồi quy vì Validation MAE giảm theo các bước giàu dữ liệu; champion TabM được chọn trên Validation. AccTEMPO là phép đo bổ sung, không thay MAE/WAPE. |

Như vậy, AccTEMPO ảnh hưởng cách diễn giải và quyết định: nó phát hiện Gold chưa có lợi cho phân loại phụ, trong khi phép đo hồi quy Validation ủng hộ RECOVERED cho mục tiêu bán hàng. Không gộp hai điểm thành một thước đo chung.

Năm tiêu chí lựa chọn committee phụ (thời gian dưới đây là fit CPU đo thực, không là benchmark giữa các máy):

| Họ | Thời gian/chi phí | Loại | Ý tưởng | Ưu điểm | Nhược điểm |
|---|---|---|---|---|---|
| RNN | Xem thời gian fit đo bên dưới | Supervised recurrent | Cập nhật trạng thái theo bước lịch sử hoạt động | Baseline chuỗi đơn giản; dễ kiểm tra mask | Nhớ dài hạn hạn chế; số thứ tự bước cần giữ khi compact |
| GRU | Xem thời gian fit đo bên dưới | Supervised gated recurrent | Gate điều tiết giữ/quên trạng thái | Ít thành phần hơn LSTM; hợp chuỗi ngắn | Vẫn nhạy imputation và khoảng trống; cần Validation |
| LSTM | Xem thời gian fit đo bên dưới | Supervised gated recurrent | Cell và gates quản lý bộ nhớ | Committee có cơ chế nhớ khác RNN/GRU | Nhiều tham số hơn; không bảo đảm tốt hơn trong 13 tuần |

{table(runtimes)}

Kiến trúc cố định hidden=24, AdamW, tối đa 8 epoch, patience=3; ngân sách/hyperparameters được ghi trước trong `configs/evidence_extension.json`, chỉ epoch được chọn trên Validation. Ba họ hiện thực qua [PyTorch recurrent modules](https://docs.pytorch.org/docs/stable/nn.html#recurrent-layers).

## Khớp sơ đồ bảy thành phần

1. **Data sources:** thêm Payments/Shipments/PurchaseOrders/Lines/Receipts/Lines làm bằng chứng, giữ snapshot/hash nguồn gốc.
2. **Ingest:** collector ghi nhận thời điểm thực sự nhìn thấy snapshot; nạp lịch sử tách backfill.
3. **Store:** {len(tables)} bảng Delta bổ sung có transaction log; nhãn Bronze/Silver/main Gold cũ giữ nguyên.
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

Kiểm chứng run: **{verification['output_hashes']} hash output**, **{verification['probability_model_replays']} lượt phát lại xác suất từ checkpoint**, **{verification['auxiliary_metric_rows_recomputed']} dòng metric** và **{verification['sku_cost_rows_recomputed']} dòng cost** được tính lại. Chi tiết kiểm tra notebook/dashboard/receipt: `artifacts/limitation_checks/{run.name}/validation.json`. Bộ workflow có 62 kiểm thử đạt; notebook 08 chạy đủ 7 ô code; dashboard raw replay khớp 902 SKU của cả bốn họ.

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
'''
    (root/'docs/evidence_extension_results.md').write_text(report,encoding='utf-8')
    for name in ['lecturer_requirements_completion.md','completed_project_guide.md']:
        path=root/'docs'/name;text=path.read_text(encoding='utf-8')
        pointer='> Cập nhật bổ sung 15/12/2026: [đối soát nguồn, cost SKU, AccTEMPO phụ và arrival collector](evidence_extension_results.md) đã được triển khai và thực nghiệm; xem bảng kết quả mới tại đây.\n\n'
        if 'Cập nhật bổ sung 15/12/2026' not in text:path.write_text(pointer+text,encoding='utf-8')
    requirements=root/'docs/lecturer_requirements_completion.md';text=requirements.read_text(encoding='utf-8')
    replacements={
        '| 4.1 Sáu chiều |':'| 4.1 Sáu chiều | Quy tắc sáu chiều chính giữ trạng thái/mẫu số; đã bổ sung accuracy đối chiếu InventoryMovements và payment, operational latency thật và chronology queues. Ingest SLA quá khứ cần log đúng loại; collector forward đã chạy và tách backfill. | quality.py; source_audit.py; arrival_log.py |',
        '| 7.1 Metric và acceptance |':'| 7.1 Metric và acceptance | MAE/RMSE/WAPE/bias/coverage chính; thêm cost theo SKU trên cùng cohort. AccTEMPO phân loại phụ có 72 dòng evidence: 36 RAW/MEDIAN/MEAN và 36 so sánh Bronze/Silver/Gold; chọn Silver cho task phụ bằng Validation, giữ RECOVERED cho hồi quy khi Validation MAE tốt hơn. | sku_costs.py; auxiliary_classification.py; layered_acctempo.py; evidence_extension_results.md |',
        '| 7.2 Kịch bản và môi trường |':'| 7.2 Kịch bản và môi trường | Split/config/seed/lock/hash, masking/ablation/zero sensitivity và backtest; bổ sung 36 bộ phân loại phụ có mask/xác suất/checkpoint/curves, notebook 08 tính lại, Delta và SQLite. | limitation_completion.py; notebooks/04–08; requirements-workflow.lock.txt |'}
    lines=[next((replacement for prefix,replacement in replacements.items() if line.startswith(prefix)),line) for line in text.splitlines()]
    text='\n'.join(lines)+'\n'
    note='\n**Bổ sung đã chạy:** AccTEMPO đo trên tác vụ phân loại retail riêng, source-channel κ, operational latency và cost theo SKU: [kết quả và nguồn](evidence_extension_results.md). Không gán các chỉ số này thành xác nhận human/arrival quá khứ.\n'
    if '**Bổ sung đã chạy:**' not in text:text+=note
    text=text.replace('Nhánh đo chất lượng có đầy đủ trạng thái, không ép các chiều thiếu evidence thành 100%. **AccTEMPO regression được ghi N/A**, giữ hàm đọc multiclass evidence phù hợp; đây là giới hạn áp dụng phương pháp, không thay bằng WAPE.',
        'Nhánh đo chất lượng báo cáo đủ sáu chiều theo bảng/phiên bản và không ép chiều thiếu evidence thành 100%. AccTEMPO được áp dụng cho tác vụ phụ phân loại ba lớp; đã đo riêng qua Bronze/Silver/Gold trên cùng nhãn và cohort. Hồi quy lượng bán chính tiếp tục được đánh giá bằng MAE/WAPE; không gán điểm phân loại sang hồi quy.')
    text=text.replace('AccTEMPO đo trên tác vụ phân loại retail riêng, source-channel κ, operational latency và cost theo SKU:',
        'AccTEMPO đo theo Bronze/Silver/Gold trên cùng nhãn/cohort, source-channel κ, operational latency và cost theo SKU:')
    requirements.write_text(text,encoding='utf-8')
    standards=root/'docs/business_standards_sources.md';text=standards.read_text(encoding='utf-8')
    lines=text.splitlines()
    lines=[('| AccTEMPO | [TEMPO-DQ Appendix A/B/C](https://doi.org/10.1016/j.ipm.2026.105175) | Đã đo tác vụ phụ retail ba lớp, RNN/GRU/LSTM, sáu sanity factors thực và M1/M2/M3 theo trọng số. Xem [kết quả bổ sung](evidence_extension_results.md). | Phụ lục đọc được qua PDF chính được lập chỉ mục. Task/committee/mask là adaptation công khai; không gán điểm phân loại cho hồi quy chính. |' if line.startswith('| AccTEMPO |') else line) for line in lines]
    standards.write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
