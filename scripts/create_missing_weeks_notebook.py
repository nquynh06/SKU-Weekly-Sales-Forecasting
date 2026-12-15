"""Create a notebook that recomputes research metrics from immutable run outputs."""
from pathlib import Path
import nbformat as nbf


def main():
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3 (.venv)"}}
    cells = []
    def md(s):
        cells.append(nbf.v4.new_markdown_cell(s))
    def code(s):
        cells.append(nbf.v4.new_code_cell(s))
    md("""# Thí nghiệm tuần thiếu: đo lại từ kết quả thực

Chạy `python -m src.workflow experiment` trước. Notebook chỉ đọc run đã verify;
không train lại, không đổi nhãn hoặc sửa artifact đã đóng checksum.
Ba nhóm tách riêng: nhãn thật, masking/censoring có kiểm soát và zero giả định.""")
    code("""from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from IPython.display import display, Image
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'src/workflow').is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BASE = ROOT/'artifacts/missing_weeks'
RUN = Path(json.loads((BASE/'latest.json').read_text(encoding='utf-8'))['run_dir'])
manifest = json.loads((RUN/'manifest.json').read_text(encoding='utf-8'))
print(RUN)
print('Mode:',manifest['mode'])
print('Validation-selected challenger:',manifest['validation_selected_challenger'])
print('Validation-selected recovery:',manifest['selected_recovery'])""")
    md("""## 1. Kiểm tra tính nguyên vẹn và không thay ground truth

Verify hash đầu ra, bản chia gốc, nhãn trước/sau và thời điểm fit của từng prefix.""")
    code("""from src.workflow.experiments import verify_experiments
display(verify_experiments(RUN))
display(json.loads((RUN/'audit/inventory_audit.json').read_text(encoding='utf-8')))
display(pd.read_csv(RUN/'recovery/availability_before_after.csv'))
display(pd.DataFrame(json.loads((RUN/'recovery/forward_crossfit_folds.json').read_text(encoding='utf-8'))))""")
    md("""## 2. Bù thiếu đo trên nhãn bị che

Phương pháp chọn bằng Validation point/block, trước khi tính kết quả Test.
Censoring mô phỏng là nhiệm vụ riêng, không phải nhãn hết hàng thật.""")
    code("""recovery = pd.read_csv(RUN/'recovery/summary.csv')
display(json.loads((RUN/'recovery/locked_recovery.json').read_text(encoding='utf-8')))
display(recovery)
for pattern in ['points','blocks','censored']:
    display(Image(filename=str(RUN/f'figures/02_recovery_{pattern}.png')))""")
    md("""## 3. Dự báo chính trên nhãn thật

So sánh cùng cohort, ghi rõ MA4 làm giảm giao về các tuần có đủ bốn lag.
Challenger phải chọn bằng Validation, không chọn lại bằng thứ hạng Test.""")
    code("""comparison = pd.read_csv(RUN/'main/comparison.csv')
display(comparison.query("split=='test' and cohort=='common_learned'").sort_values('mae'))
display(comparison.query("split=='test' and cohort=='common_with_ma4'"))
display(pd.read_csv(RUN/'main/paired_effects.csv'))
display(Image(filename=str(RUN/'figures/01_forecast_comparison.png')))""")
    md("""## 4. Tính lại điểm từ dự báo

Các mô hình học dùng chung nhãn test gốc; không đưa nhãn bù hoặc zero giả định vào bảng này.""")
    code("""from src.workflow.modeling import metrics
p = pd.read_csv(RUN/'main/predictions.csv',dtype={'SKU_ID':'string'})
names = [c for c in p if c.startswith(('RF_','HGB_','BASE_'))]
mask = p['split'].eq('test') & p.WeeklyQuantity.notna() & p[names].notna().all(axis=1)
remeasured = pd.DataFrame([{'model':n,**metrics(p.loc[mask,'WeeklyQuantity'],p.loc[mask,n])} for n in names])
expected = comparison.query("split=='test' and cohort=='common_learned'")
left = remeasured.set_index('model').sort_index()
right = expected.set_index('model').sort_index()
np.testing.assert_allclose(left[['n','mae','rmse','wape_pct']],right[['n','mae','rmse','wape_pct']])
display(remeasured)
print('Recomputed observed-label metrics match.')""")
    md("""## 5. Độ ổn định và ảnh hưởng của khoảng trống

Seed được cố định trước chạy. CI bootstrap theo tuần là mô tả, chưa hiệu chỉnh tìm kiếm nhiều variant.""")
    code("""display(pd.read_csv(RUN/'main/seed_stability.csv'))
display(pd.read_csv(RUN/'main/metrics_by_gap.csv'))
display(pd.read_csv(RUN/'main/metrics_by_week.csv').head(24))
display(pd.read_csv(RUN/'main/next_week_forecast.csv').head(20))""")
    md("""### Chẩn đoán bổ sung: MA4 trên lịch sử đã bù

Đây là phép đo sau chạy, không chọn mô hình bằng Test. Trên các dòng vốn đủ bốn lag,
MA4 phải giữ nguyên. Độ phủ có thể tăng trên các dòng từng thiếu lịch sử;
điểm trên quần thể mới không so trực tiếp với điểm MA4 gốc.""")
    code("""features = pd.read_parquet(RUN/'research_features.parquet')
test_features = features.loc[features['split'].eq('test')].copy()
lags = [f'recovered_lag_{i}' for i in [1,2,3,4]]
test_features['MA4_repaired'] = test_features[lags].mean(axis=1).where(test_features[lags].notna().all(axis=1))
known = test_features.WeeklyQuantity.notna()
original = known & test_features.MA4.notna()
repaired = known & test_features.MA4_repaired.notna()
common = original & repaired
np.testing.assert_allclose(test_features.loc[common,'MA4'],test_features.loc[common,'MA4_repaired'])
ma4_diagnostic = pd.DataFrame([
    {'method':'MA4_original','cohort':'own',**metrics(test_features.loc[original,'WeeklyQuantity'],test_features.loc[original,'MA4'])},
    {'method':'MA4_repaired','cohort':'own',**metrics(test_features.loc[repaired,'WeeklyQuantity'],test_features.loc[repaired,'MA4_repaired'])},
    {'method':'MA4_repaired','cohort':'additional_rows',**metrics(test_features.loc[repaired & ~original,'WeeklyQuantity'],test_features.loc[repaired & ~original,'MA4_repaired'])}
])
display(ma4_diagnostic)
print('Known Test labels:',known.sum())""")
    md("""## 6. Zero sensitivity — chỉ là kịch bản giả định

Zero xuất hiện sau lần bán đầu dưới giả định log đủ và tiếp tục hoạt động.
Không được viết trong báo cáo rằng đây là zero đã xác minh hoặc so điểm với bảng nhãn thật.""")
    code("""display(json.loads((RUN/'zero_sensitivity/locked_selection.json').read_text(encoding='utf-8')))
display(pd.read_csv(RUN/'zero_sensitivity/comparison_ASSUMPTION_ONLY.csv'))
display(pd.read_csv(RUN/'zero_sensitivity/occurrence_ASSUMPTION_ONLY.csv'))
display(Image(filename=str(RUN/'figures/03_zero_assumption.png')))""")
    md("""## 7. Xuất bảng đo riêng

Đầu ra notebook nằm ngoài run đã đóng checksum. Xem REPORT.md của run và
docs/missing_weeks_experiments.md để biết nguồn nghiên cứu và giới hạn.""")
    code("""EXPORT = BASE/'notebook_exports'/manifest['run_id']
EXPORT.mkdir(parents=True,exist_ok=True)
remeasured.to_csv(EXPORT/'recomputed_observed_label_metrics.csv',index=False,encoding='utf-8-sig')
ma4_diagnostic.to_csv(EXPORT/'ma4_repaired_coverage_diagnostic.csv',index=False,encoding='utf-8-sig')
print(EXPORT)""")
    nb.cells = cells
    path = Path(__file__).resolve().parents[1]/'notebooks/05_missing_weeks_experiments.ipynb'
    nbf.write(nb,path)
    print(path)


if __name__ == '__main__':
    main()
