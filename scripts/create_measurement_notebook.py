"""Regenerate the reviewable measurement notebook without copying pipeline logic."""
from pathlib import Path

import nbformat as nbf


def main():
    notebook = nbf.v4.new_notebook()
    notebook.metadata = {"kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"}}
    cells = []
    def md(source):
        cells.append(nbf.v4.new_markdown_cell(source))
    def code(source):
        cells.append(nbf.v4.new_code_cell(source))

    md("""# Đo lường workflow end-to-end

Notebook đọc **một lần chạy đã hoàn tất**, không tự train lại hoặc sửa artifact của run.
Chạy `python -m src.workflow run` trước. Đổi `BASE` nếu dùng output khác.
Mọi bảng kết quả được truy về manifest và cùng cohort chấm điểm.""")
    code("""from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from IPython.display import display, Image

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src/workflow').is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BASE = ROOT / 'artifacts/end_to_end'
latest = json.loads((BASE / 'latest.json').read_text(encoding='utf-8'))
RUN = Path(latest['run_dir'])
manifest = json.loads((RUN / 'manifest.json').read_text(encoding='utf-8'))
print(RUN)
print('Mode:', manifest['mode'], '| Status:', manifest['status'])
print('Unknown:', manifest['unknown_rows'], '| Verified zero:', manifest['verified_zero_rows'])
if manifest['mode'] != 'full':
    print('SMOKE RUN: use full mode for the final report.')""")
    md("""## 1. Kiểm tra nguồn và chia dữ liệu

CSV là dữ liệu có cấu trúc. Từ điển ghi kiểu logic, kiểu lưu trữ, NULL và số giá trị phân biệt.
Trường tùy chọn trống chưa chắc là lỗi.""")
    code("""from src.workflow.verify import verify
display(verify(RUN))
display(pd.read_csv(RUN / 'reports/source_inventory.csv'))
display(pd.read_csv(RUN / 'reports/data_dictionary.csv'))
display(pd.read_csv(RUN / 'reports/split_summary.csv'))""")
    md("""## 2. Sáu chiều chất lượng trước và sau

Chỉ so cùng table, grain và rule. Đọc cả numerator/denominator vì loại dữ liệu làm đổi quần thể.
`UNAVAILABLE` không phải 0 hoặc 100%; `PROXY` không chứng minh chính xác ngoài thực tế.""")
    code("""quality = pd.read_csv(RUN / 'reports/quality_measurements.csv')
display(quality)
display(pd.read_csv(RUN / 'reports/quality_before_after.csv'))
weekly = pd.read_csv(RUN / 'reports/quality_by_week.csv', parse_dates=['WeekStart'])
weekly.pivot(index='WeekStart', columns='layer', values='label_coverage').plot(title='Verified label coverage', ylim=(0,1), figsize=(10,3));
display(pd.read_csv(RUN / 'reports/transaction_cleaning_report.csv'))""")
    md("""## 3. EDA và nhận định nghiệp vụ

Các hình được tạo từ dữ liệu của run, không thay lượng bán thiếu bằng zero.""")
    code("""display(pd.read_csv(RUN / 'figures/interpretations.csv'))
for path in sorted((RUN / 'figures').glob('0[1-7]*.png')):
    print(path.name)
    display(Image(filename=str(path)))""")
    md("""## 4. Phân cụm, ngoại lai và đặc trưng làm giàu

Fit Train, transform Validation/Test. Purity/Entropy/ARI dùng volume-bin Train như proxy tham chiếu;
chưa có nhãn cụm độc lập. Ngoại lai được gắn cờ và giữ lại.""")
    code("""display(pd.read_csv(RUN / 'reports/clustering_search.csv'))
display(pd.read_csv(RUN / 'reports/cluster_profiles.csv'))
outliers = pd.read_csv(RUN / 'reports/outliers.csv')
display(outliers.groupby('split').size().rename('outlier_rows'))
display(outliers.head(20))
display(Image(filename=str(RUN / 'figures/09_clusters.png')))""")
    md("""## 5. RAW so với RAW+Enriched

Chọn bằng Validation MAE. Bảng chính dùng giao SKU–tuần có dự báo của cả 5 cột.
Own coverage công bố riêng. Các run mới gồm MA4/RF/HGB/TabM. Delta MAE = enriched − raw; âm là tốt hơn.
CI bootstrap theo tuần phản ánh phụ thuộc giữa SKU cùng tuần, là bằng chứng mô tả trên lịch sử đã được khảo sát.""")
    code("""comparison = pd.read_csv(RUN / 'models/comparison.csv')
main = comparison.query("split == 'test' and cohort == 'common'")
assert main['n'].nunique() == 1 and main['n'].iloc[0] > 0
display(main.sort_values('mae'))
display(comparison.query("split == 'test' and cohort == 'own'"))
display(pd.read_csv(RUN / 'models/enrichment_effect.csv'))
display(pd.DataFrame(json.loads((RUN / 'models/validation_search.json').read_text(encoding='utf-8'))))
display(json.loads((RUN / 'models/locked_selection.json').read_text(encoding='utf-8')))
display(json.loads((RUN / 'reports/acceptance.json').read_text(encoding='utf-8')))""")
    md("""## 6. Tính lại điểm từ dự báo

Không chỉ tin bảng summary: tính lại trên đúng tập Test chung và đối chiếu kết quả.""")
    code("""from src.workflow.modeling import metrics
p = pd.read_csv(RUN / 'models/predictions.csv', dtype={'SKU_ID':'string'}, parse_dates=['WeekStart'])
names = [c for c in p if c == 'MA4' or c.startswith(('RF_', 'HGB_', 'TabM_'))]
test = p.loc[p['split'].eq('test')]
common = test.WeeklyQuantity.notna() & np.isfinite(test[names]).all(axis=1)
remeasured = pd.DataFrame([{'model': n, **metrics(test.loc[common,'WeeklyQuantity'], test.loc[common,n])} for n in names])
display(remeasured)
left = remeasured.set_index('model').sort_index()
right = main.set_index('model').sort_index()
np.testing.assert_allclose(left[['n','mae','rmse','wape_pct']], right[['n','mae','rmse','wape_pct']])
print('Recomputed metrics match.')""")
    md("""## 7. Độ ổn định, sai số, monitoring và BI

PSI, thiếu dữ liệu, MAE tuần là cảnh báo rà soát. PSI biến lịch có thể phản ánh mùa vụ.
Không dùng Test thay champion. Chỉ số timeliness SLA và accuracy thực tế cần nguồn audit bổ sung.""")
    code("""by_week = pd.read_csv(RUN / 'models/metrics_by_week.csv', parse_dates=['WeekStart'])
by_week.pivot(index='WeekStart', columns='model', values='mae').plot(figsize=(11,4), title='Test MAE by week, common cohort');
display(pd.read_csv(RUN / 'models/largest_errors.csv').head(20))
drift = pd.read_csv(RUN / 'reports/drift_by_week.csv')
display(drift.loc[drift.drift_alert | drift.missing_alert])
display(pd.read_csv(RUN / 'reports/performance_monitoring.csv'))
import sqlite3
with sqlite3.connect(RUN / 'serve/warehouse.sqlite') as conn:
    display(pd.read_sql_query('SELECT CategoryName, SUM(gross_units) AS units, SUM(observed_revenue) AS revenue FROM vw_sales_kpi GROUP BY CategoryName ORDER BY units DESC', conn))""")
    md("""## 8. Demo model đã lưu và AccTEMPO

Gọi đúng hàm suy luận của CLI/dashboard, không huấn luyện lại. Tuần dự báo là tuần sau snapshot.
AccTEMPO gốc cần bằng chứng phân loại nhiều lớp; bài toán hồi quy ghi không áp dụng trực tiếp.""")
    code("""import joblib
from threadpoolctl import threadpool_limits
from src.workflow.serving import predict_next
locked = json.loads((RUN / 'models/champion.json').read_text(encoding='utf-8'))
bundle = joblib.load(RUN / 'models' / locked['path'])
history = pd.read_csv(RUN / 'splits/ground_truth.csv', dtype={'SKU_ID':'string'}, parse_dates=['WeekStart'])
with threadpool_limits(limits=bundle['config']['threads']):
    forecast = predict_next(history, bundle)
display(forecast.head(20))
saved = pd.read_csv(RUN / 'serve/next_week_forecast.csv', dtype={'SKU_ID':'string'}, parse_dates=['WeekStart','OriginWeek'])
pd.testing.assert_frame_equal(forecast.reset_index(drop=True), saved, check_dtype=False)
display(json.loads((RUN / 'reports/acctempo_status.json').read_text(encoding='utf-8')))""")
    md("""## 9. Xuất bảng đo riêng

Không sửa run đã đóng checksum. Các bảng đo notebook được xuất riêng; muốn đổi thí nghiệm, tạo run mới.""")
    code("""EXPORT = BASE / 'notebook_exports' / manifest['run_id']
EXPORT.mkdir(parents=True, exist_ok=True)
remeasured.to_csv(EXPORT / 'recomputed_test_metrics.csv', index=False, encoding='utf-8-sig')
forecast.to_csv(EXPORT / 'reloaded_champion_forecast.csv', index=False, encoding='utf-8-sig')
print(EXPORT)""")
    notebook.cells = cells
    path = Path(__file__).resolve().parents[1] / "notebooks/04_end_to_end_measurement.ipynb"
    path.parent.mkdir(exist_ok=True)
    nbf.write(notebook, path)
    print(path)


if __name__ == "__main__":
    main()
