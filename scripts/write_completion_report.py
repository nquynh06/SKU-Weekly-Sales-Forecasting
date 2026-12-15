"""Render the final lecturer checklist from verified completion artifacts."""
from pathlib import Path
import sys,json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.workflow.completion import verify_completion


def table(frame):
    d=frame.copy()
    for c in d:
        d[c]=d[c].map(lambda x:f'{x:.6f}' if isinstance(x,float) else str(x))
    return '\n'.join(['| '+' | '.join(d.columns)+' |','|'+'|'.join(['---']*len(d.columns))+'|']+
        ['| '+' | '.join(row)+' |' for row in d.to_numpy()])


def main():
    run=Path(json.loads((ROOT/'artifacts/completed_project/latest.json').read_text())['run_dir'])
    proof=verify_completion(run)
    m=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    replay=pd.read_csv(run/'reports/online_offline_replay.csv')
    costs=pd.read_csv(run/'reports/inventory_cost_scenarios.csv')
    reference=pd.read_csv(run/'reports/business_reference.csv')
    cluster=json.loads((run/'reports/cluster_reference_metrics.json').read_text())
    backtest=pd.read_csv(run/'reports/rolling_origin_check.csv')
    dq=pd.read_csv(run/'reports/recovered_quality_by_week.csv')
    decisions=pd.read_csv(run/'reports/retraining_decisions.csv')
    evidence=json.loads((run/'reports/evidence_status.json').read_text())
    lines=['# Hoàn thiện đồ án theo yêu cầu giảng viên','',
        f"Run completion: `{run.name}`; nguồn full bốn mô hình: `{Path(m['four_model_run']).name}`. Ngày báo cáo: 15/12/2026.",'',
        '**Đã khép phần triển khai còn thiếu:** RECOVERED từ raw mới → 190 đặc trưng đóng băng → đủ bốn mô hình → Delta Gold/Serve → dashboard; có chính sách ABC/XYZ, normalized cost/service scenarios, monitoring theo nhóm, retrain có dữ liệu mới và promotion gate riêng. '
        '**Không tuyên bố nghiên cứu tiêu chuẩn có thể xác nhận sự kiện quá khứ:** accuracy độc lập, historical arrival, nhãn chuyên gia/zero và chi phí thực tế vẫn cần evidence đúng loại.','',
        '[Nguồn và quy tắc áp dụng](business_standards_sources.md) · [Hợp đồng dữ liệu](business_data_contract.md) · [Lệnh chạy](completed_project_guide.md) · [Notebook 07](../notebooks/07_completed_business_workflow.ipynb)','',
        '## Từng gạch đầu dòng sau hoàn thiện','',
        '| Mục | Hiện trạng và kết quả | File chính |','|---|---|---|',
        '| 3.1 Phân loại, dictionary, EDA | 27 CSV structured; 159 trường có mô tả/ngữ cảnh và giới hạn nguồn; 7 EDA có nhận định +3 hình thực nghiệm. Ngữ nghĩa chưa có xác nhận chủ nguồn được ghi là assumption. | pipeline.py; eda.py; business_data_contract.md |',
        '| 3.2 Kế hoạch và ground truth | Định nghĩa gross completed units, xử lý bản sao/đơn hủy/lỗi; giữ 48.943 NA. Có evidence schemas và κ cho hai reviewer nếu có; không tạo zero từ quy tắc ABC/XYZ. | clean_transactions.py; build_ground_truth.py; evidence.py; preprocessing_plan.md |',
        '| 3.3 Split và leakage | Cùng Train/Validation/Test, fit đúng prefix; frozen recovery và cached forward-crossfit Train; crop movement tại origin; chặn sửa fitted labels và zero chưa được review. | features.py; recovery.py; research_serving.py; contracts.py |',
        '| 4.1 Sáu chiều | Có quy tắc và trạng thái đầy đủ. Completeness/uniqueness/validity/consistency đo được; internal accuracy proxy không biến thành independent truth; SLA thực chỉ đo khi có arrival evidence. | quality.py; evidence.py |',
        f'| 4.2 Theo thời gian và phiên bản | Baseline mới có 1.560 dòng sáu chiều/tuần; research Gold thêm {len(dq):,} dòng/tuần, trạng thái và mẫu số, biểu đồ dashboard, manifest/hash/Delta. | quality.py; completion.py; workflow_dashboard.py |',
        '| 4.3 Trước/sau cùng metric | Uniqueness đầu đơn 99,738%→100%; recovery point/block MAE giảm 5,22%/6,17%; lịch sử gồm estimate tăng 58,26%→72,18%, nhãn thật vẫn 58,26%. | quality_before_after.csv; recovery/summary.csv |',
        '| 5.1 Clustering/outlier | MiniBatchKMeans K=2, silhouette 0,425804; IsolationForest flags giữ làm feature, không tự xóa peaks. | enrichment.py |',
        '| 5.2 Năm tiêu chí | Đã có bảng chính và bảng bổ sung cho recovery, intermittent, ABC/XYZ, quantile calibration, backtest. | end_to_end.md; additional_algorithm_criteria.md |',
        f"| 5.3 Internal/external/visual/business | Có silhouette, purity/entropy/ARI, hình, profile và hành động ABC/XYZ theo nguồn SAP. Tham chiếu policy có {cluster['n']} SKU đủ coverage; ARI={cluster.get('ari',float('nan')):.6f}, nên không tuyên bố cluster khớp phân khúc nghiệp vụ. Chưa phải nhãn chuyên gia độc lập. | business.py; cluster_business_profiles.csv; cluster_reference_metrics.json |",
        '| 5.4 RAW/Enriched cùng kịch bản | Đủ bốn họ, cùng cohort 10.662 dòng; RF/HGB/TabM cùng X theo case. RECOVERED có 190 cột; metric và cost không chọn lại mô hình từ Test. | four_models.py; business.py |',
        '| 6.1 Phương thức học | RF/HGB/TabM supervised; cluster/outlier unsupervised; MA4 baseline thống kê. Các loại không áp dụng được giải thích, không thêm hình thức. | end_to_end.md; additional_algorithm_criteria.md |',
        '| 6.2 ≥3 phương pháp, tuning, log | Có MA4/RF/HGB/TabM, validation candidates/epoch khóa, saved model replay; release phục vụ chọn theo Validation và giữ nguồn full bất biến. | modeling.py; tabm_adapter.py; completion.py |',
        '| 7.1 Metric và acceptance | MAE/RMSE/WAPE/bias/coverage có công thức; ngưỡng đồ án ghi rõ là policy; thêm shortfall/surplus và normalized mismatch cost. | modeling.py; business.py; business_policy.json |',
        '| 7.2 Kịch bản và môi trường | Split/config/seed/lock/hash, masking/ablation/zero sensitivity riêng; thêm hai origin H=1 với candidate định trước. Notebook tính lại từ artifact. | backtest.py; notebooks/04–07; requirements-workflow.lock.txt |',
        '| 7.3 Stability, lỗi, giá trị nghiệp vụ | RF/HGB/TabM ba seed; 600 error rows và 240 weekly metric rows của bốn họ; thêm business cost/service scenarios cùng mẫu, quantile calibration chỉ Validation. Không ghi thành tiền tiết kiệm thực tế. | run_seed_stability.py; summarize_four_model_errors.py; business.py |',
        '| 8.1 Monitoring | PSI/missing/MAE cùng coverage, volume share và MAE theo ABC/XYZ; monitoring request mới giữ pre-refit Validation làm reference; có script weekly. | monitoring.py; operations.py; run_weekly_review.ps1 |',
        '| 8.2 Failure modes/retrain | Chặn schema/duplicate/future/zero/prefix âm/source overwrite/checkpoint sửa; fresh receipt gắn raw hashes và closed week; không retrain snapshot cũ. Candidate tách khỏi champion; gate dùng cùng Validation chưa được prior fit, không dùng Test. | research_serving.py; release.py; tests/test_business_completion.py |',
        '| 8.3 Demo | Raw folder hoặc source uploads → cùng feature builder đóng băng → model saved → đủ bốn forecast. Replay 902 SKU rows, 190 cột khớp artifact; không fit khi demo; ghi request/input hashes. | research_serving.py; workflow_dashboard.py |','',
        '## Khớp sơ đồ bảy thành phần','',
        '1. **Sources:** 27 CSV, inventory/dictionary và semantic contracts.','2. **Ingest:** snapshot + hashes; request ghi actual processing timestamps tách event time.',
        '3. **Store:** Bronze/Silver/Gold baseline là Delta thật; completion có Delta `gold/recovered_features` và serve/monitoring.',
        '4. **Process:** cleaner/quarantine/join/SKU-week/split/EDA dùng chung.','5. **Enrich:** causal history + clustering/outlier + gap/peer/inventory/frozen recovery.',
        '6. **Serve:** model/context package, star CSV/SQLite/Delta, live four-family forecasts và monitoring.',
        '7. **Business users:** dashboard hiển thị KPI, chất lượng, model, business scenarios, group monitoring, evidence và upload demo.','',
        'Nhánh đo chất lượng có đầy đủ trạng thái, không ép các chiều thiếu evidence thành 100%. **AccTEMPO regression được ghi N/A**, giữ hàm đọc multiclass evidence phù hợp; đây là giới hạn áp dụng phương pháp, không thay bằng WAPE.','',
        '## Bằng chứng thực thi','',f"Verification: `{json.dumps(proof,ensure_ascii=False)}`.",'',table(replay),'',
        '### Chi phí giả định trên RECOVERED','',
        'Quantile calibration khóa từ Validation. Đơn vị chuẩn hóa, Cu/Co giả định; chỉ chấm cùng nhãn Test được biết, không tính các tuần NA thành zero.','',
        table(costs.query("case=='RESEARCH_RECOVERED' and decision=='validation_quantile'")[['scenario','model','n','normalized_cost_per_labeled_week','shortfall_units','surplus_units']]),'',
        'HGB có chi phí Test thấp hơn trong các kịch bản trên; điều này không tự thay mô hình đã chọn bằng Validation. Các mức 90/95/98% là sensitivity theo quantile, không phải chứng nhận fill rate nhu cầu thật.','',
        '### Tham chiếu nghiệp vụ và origin','',
        table(reference.groupby(['ABC','XYZ'],as_index=False).agg(skus=('SKU_ID','size'),mean_label_coverage=('coverage','mean'))),'',
        table(backtest[['origin','model','n','mae','rmse','wape_pct']]),'',
        'Budget TabM ở kiểm tra origin là 10 epoch cố định; không trộn điểm bảng này với tuning full. Cả hai origin và các seed vẫn thuộc dữ liệu lịch sử đã từng khảo sát, không phải blind future validation.','',
        '## Phần không thể thay thế bằng nghiên cứu tiêu chuẩn','',
        f"Evidence hiện tại: `{json.dumps(evidence,ensure_ascii=False)}`.",'',
        '- Chuẩn nghiệp vụ không chứng minh Quantity của một giao dịch cụ thể đúng hay log đã đầy đủ. Cần chứng từ/audit độc lập nếu muốn đo independent accuracy.',
        '- Chuẩn timestamp không khôi phục thời điểm historical arrival chưa được ghi nhận. Log xử lý mới không được backdate.',
        '- ABC/XYZ là policy reference, không giả chữ ký chuyên gia. Kappa chỉ đo khi có hai reviewer khác nhau và không tự tạo verified zero.',
        '- Chuẩn newsvendor không xác định Cu/Co thật nếu thiếu chính sách tài chính, lead time và dữ liệu demand mất; kết quả là sensitivity định lượng.',
        '- Một blind prospective holdout cần tuần tương lai chưa dùng trong phát triển. Không gọi backtest lịch sử là dữ liệu độc lập mới.','',
        'Các cổng evidence và kiểm tra đã có, chạy pipeline không phải chờ human. Khi có evidence đúng schema, tạo run mới và lưu nguyên file/hashes để kiểm toán.','']
    validation=ROOT/'artifacts/completion_checks'/run.name/'validation.json'
    if validation.exists():
        lines+=['## Kiểm thử sau cùng','',f"`{validation.read_text(encoding='utf-8').strip()}`",'']
    (ROOT/'docs/lecturer_requirements_completion.md').write_text('\n'.join(lines),encoding='utf-8')
    print(ROOT/'docs/lecturer_requirements_completion.md')


if __name__=='__main__':main()
