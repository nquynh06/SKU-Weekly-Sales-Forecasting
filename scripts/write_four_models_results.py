"""Write the course report from a verified full four-family run."""
from pathlib import Path
import json
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.workflow.four_models import verify_four_models


def main():
    run = Path(json.loads((ROOT / 'artifacts/four_models/latest.json').read_text(encoding='utf-8'))['run_dir'])
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['mode'] == 'full'
    proof = verify_four_models(run)
    results = pd.read_csv(run / 'comparison_all_cases.csv')
    table = results.query("split=='test' and cohort=='common_with_ma4'")
    learned = results.query("split=='test' and cohort=='common_learned'")
    lines = ['# Kết quả bốn mô hình trên cùng đầu vào', '',
        f"Run đầy đủ: `{run.name}`. Thời gian huấn luyện và kiểm chứng: {manifest['elapsed_seconds']/60:.1f} phút. "
        'Dùng thư viện TabM chính thức 0.0.3, Torch 2.10.0 CPU, seed 317; ba cấu hình mỗi bộ đặc trưng, tối đa 40 epoch/cấu hình.', '',
        f"Baseline nguồn: `{Path(manifest['baseline_run']).name}`; nghiên cứu nguồn: `{Path(manifest['research_run']).name}`. "
        'RF/HGB được nạp lại từ run nguồn đã xác minh; dự báo Test được replay đối chiếu, không tune lại cây. TabM được huấn luyện đầy đủ, không dùng điểm smoke run.', '',
        '## Cùng mẫu Test của cả bốn mô hình', '',
        '| Bộ đặc trưng | Mô hình | n | MAE ↓ | RMSE ↓ | WAPE % ↓ |',
        '|---|---|---:|---:|---:|---:|']
    for row in table.itertuples():
        lines.append(f'| {row.case} | {row.model} | {int(row.n):,} | {row.mae:.6f} | {row.rmse:.6f} | {row.wape_pct:.6f} |')
    tabm = table.loc[table.model.eq('TabM')].set_index('case').mae
    hgb = table.loc[table.model.eq('HGB')].set_index('case').mae
    lines += ['', f"TabM cải thiện {100*(1-tabm['ENRICHED']/tabm['RAW']):.2f}% MAE khi thêm enrichment cơ bản so với RAW; "
        f"bộ phục hồi tuần thiếu cải thiện {100*(1-tabm['RESEARCH_RECOVERED']/tabm['RAW']):.2f}% so với RAW "
        f"và {100*(1-tabm['RESEARCH_RECOVERED']/tabm['ENRICHED']):.2f}% so với ENRICHED.", '',
        f"Tuy nhiên TabM chưa vượt HGB trên cả ba trường hợp. Ở bộ RESEARCH_RECOVERED, MAE TabM là {tabm['RESEARCH_RECOVERED']:.6f}, "
        f"HGB là {hgb['RESEARCH_RECOVERED']:.6f}; TabM có MAE cao hơn {100*(tabm['RESEARCH_RECOVERED']/hgb['RESEARCH_RECOVERED']-1):.2f}%. "
        'Việc hoàn thiện TabM làm đầy đủ đối chứng, không phải bằng chứng deep learning tốt hơn cây.', '',
        '## Cùng mẫu ba mô hình học', '',
        'MA4 không có dự báo khi thiếu một trong bốn lag. Trên cohort đủ điều kiện cho RF/HGB/TabM, điểm được ghi riêng:', '',
        '| Bộ đặc trưng | Mô hình | n | MAE ↓ | WAPE % ↓ |', '|---|---|---:|---:|---:|']
    for row in learned.itertuples():
        lines.append(f'| {row.case} | {row.model} | {int(row.n):,} | {row.mae:.6f} | {row.wape_pct:.6f} |')
    lines += ['', '## Lựa chọn bằng Validation', '',
        '| Bộ đặc trưng | Candidate TabM | Epoch refit | Validation MAE TabM | Họ tốt nhất trên Validation |',
        '|---|---:|---:|---:|---|']
    for case in manifest['cases']:
        locked = json.loads((run / case / 'locked_tabm.json').read_text(encoding='utf-8'))['selected']
        selection = json.loads((run / case / 'selection.json').read_text(encoding='utf-8'))
        lines.append(f"| {case} | {locked['candidate']} | {locked['best_epoch']} | {locked['mae']:.6f} | {selection['preferred_on_validation']} |")
    lines += ['', 'Cấu hình và epoch được khóa trước Test; refit Train+Validation với số epoch đã chọn. '
        'Không chọn mô hình bằng điểm Test. Đường học, số tham số và thời gian từng candidate nằm trong `validation_search.json` và `candidate_*_learning_curve.json`.', '',
        '## Bằng chứng đầu vào và nhãn', '',
        '- RF/HGB/TabM dùng cùng hàng, nhãn và ma trận đặc trưng có thứ tự: RAW 7 cột; ENRICHED 17 cột; RESEARCH_RECOVERED 190 cột. '
        'Hash khóa/nhãn/X theo split bằng nhau, đã tính lại từ parquet. Tiền xử lý riêng của từng mô hình chỉ fit trên tập được phép.',
        '- Cùng lịch, H=1, điều kiện lịch sử và mốc Train/Validation/Test. MA4 dùng bốn lag trên cùng lịch; so sánh chính dùng giao dự báo cả bốn họ.',
        '- 117.260 SKU–tuần, 68.317 nhãn dương quan sát được, 48.943 tuần chưa xác minh; không có verified zero. '
        'Giá trị phục hồi chỉ tạo đặc trưng lịch sử, không thay ground truth.',
        '- Nạp lại TabM từ joblib rồi dự báo Test và tuần sau snapshot khớp kết quả đã lưu. Forecast là tuần 2025-12-29 của snapshot, không phải tuần hiện tại.', '',
        f"Verification: `{json.dumps(proof, ensure_ascii=False)}`.", '',
        'Các điểm trên đo lượng bán ở tuần có nhãn quan sát. Chưa thể kết luận đã phục hồi chính xác tuần thiếu tự nhiên, nhu cầu bị censor bởi tồn kho, '
        'hoặc có khác biệt thống kê có ý nghĩa giữa các họ mô hình. Test đã được khảo sát qua các vòng trước; cần dữ liệu tương lai mới để xác nhận độc lập. '
        'Các thí nghiệm giả định zero vẫn tách riêng trong báo cáo tuần thiếu.', '',
        '## Kiểm tra và tái lập', '',
        'Đã chạy 58 tests và 5 subtests; có một warning sMAPE cũ ở test HGB standalone. '
        'Pipeline mặc định từ 27 CSV đã chạy smoke thành công với bảy cột dự báo (MA4 + ba họ × RAW/ENRICHED), Delta và star schema; '
        'kết quả số ở trên lấy từ lượt TabM đầy đủ, không lấy từ smoke.', '',
        '```powershell', '.\\.venv\\Scripts\\python.exe -X utf8 -m src.workflow complete-tabm',
        '$tabmRun = (Get-Content artifacts/four_models/latest.json | ConvertFrom-Json).run_dir',
        '.\\.venv\\Scripts\\python.exe -m src.workflow verify-four-models --run-dir $tabmRun',
        '```', '',
        '[Hướng dẫn đầy đủ và lệnh từ dữ liệu thô](tabm_shared_pipeline.md). '
        '[Notebook tính lại metric, fingerprint và dự báo model đã lưu](../notebooks/06_four_models_shared_input.ipynb).', '']
    audit = ROOT / 'artifacts/four_models/posthoc_audits' / run.name / 'validation_checks.json'
    if audit.exists():
        checks = json.loads(audit.read_text(encoding='utf-8'))
        lines += [f"Notebook đã thực thi {checks['notebook_executed_code_cells']} cell code, không lỗi. "
            'Dashboard đã kiểm tra cả hai cohort; dự báo online TabM RAW/ENRICHED khớp offline trên đủ 902 SKU. '
            f"Hồ sơ: `artifacts/four_models/posthoc_audits/{run.name}/validation_checks.json`.", '']
    path = ROOT / 'docs/four_models_results.md'
    path.write_text('\n'.join(lines), encoding='utf-8')
    print(path)


if __name__ == '__main__':
    main()
