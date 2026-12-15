"""Create a notebook that audits completed artifacts without training or mutating them."""
from pathlib import Path

import nbformat as nbf


def main():
    cells = []
    def md(source):
        cells.append(nbf.v4.new_markdown_cell(source))
    def code(source):
        cells.append(nbf.v4.new_code_cell(source))

    md("""# Bốn mô hình: đầu vào chung và kết quả TabM

Chạy `python -m src.workflow complete-tabm` trước. Notebook chỉ đọc run đã hoàn tất,
tính lại metric và dự báo từ model đã lưu; không tune lại theo Test.
`common_with_ma4` là giao dự báo của cả bốn mô hình. Nhãn thiếu tự nhiên không có ground truth để chấm.""")
    code("""from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
import joblib
from IPython.display import display
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src/workflow').is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUN = Path(json.loads((ROOT / 'artifacts/four_models/latest.json').read_text(encoding='utf-8'))['run_dir'])
manifest = json.loads((RUN / 'manifest.json').read_text(encoding='utf-8'))
assert manifest['status'] == 'completed' and manifest['mode'] == 'full', 'Select a completed full run'
print(RUN)
print('Baseline:', manifest['baseline_run'])
print('Research:', manifest['research_run'])""")
    md("## Kiểm tra checksum, nhãn gốc và fingerprint đầu vào")
    code("""from src.workflow.four_models import verify_four_models, case_comparison
from src.workflow.contracts import shared_input_contract
display(verify_four_models(RUN))
contracts = []
for case in manifest['cases']:
    contract = json.loads((RUN / case / 'shared_input_contract.json').read_text(encoding='utf-8'))
    frame = pd.read_parquet(RUN / case / 'shared_features.parquet')
    columns = contract['variants'][case]['features']
    assert shared_input_contract(frame, {case: columns}) == contract
    for split, models in contract['variants'][case]['splits'].items():
        assert models['RF'] == models['HGB'] == models['TabM']
        for model, values in models.items():
            contracts.append({'case': case, 'split': split, 'model': model, 'features': len(columns), **values})
display(pd.DataFrame(contracts))""")
    md("## Tính lại điểm từ dự báo từng SKU–tuần")
    code("""tables = []
for case in manifest['cases']:
    frame = pd.read_parquet(RUN / case / 'shared_features.parquet')
    p = pd.read_csv(RUN / case / 'predictions.csv', dtype={'SKU_ID': 'string'}, parse_dates=['WeekStart'])
    actual = case_comparison(frame, p)
    saved = pd.read_csv(RUN / case / 'comparison.csv')
    np.testing.assert_allclose(actual[['n', 'mae', 'rmse', 'wape_pct']], saved[['n', 'mae', 'rmse', 'wape_pct']], equal_nan=True)
    actual['case'] = case
    tables.append(actual)
results = pd.concat(tables, ignore_index=True)
test = results.query("split=='test' and cohort=='common_with_ma4'")
assert test.groupby('case').n.nunique().eq(1).all()
display(test[['case', 'model', 'n', 'mae', 'rmse', 'wape_pct']])
display(results.query("split=='test' and cohort=='common_learned'")[['case', 'model', 'n', 'mae', 'wape_pct']])""")
    code("""import matplotlib.pyplot as plt
ax = test.pivot(index='case', columns='model', values='mae').plot.bar(figsize=(10, 4), rot=0)
ax.set_ylabel('MAE, quantity scale; lower is better')
ax.set_title('Four models on the same labeled Test rows')
plt.tight_layout()
plt.show()
tabm = test.query("model=='TabM'").set_index('case').mae
display(pd.DataFrame({'TabM_MAE': tabm, 'delta_vs_RAW': tabm-tabm.loc['RAW'],
                      'improvement_vs_RAW_pct': 100*(1-tabm/tabm.loc['RAW'])}))""")
    md("## Cấu hình khóa bằng Validation và đường học")
    code("""for case in manifest['cases']:
    print(case)
    locked = json.loads((RUN / case / 'locked_tabm.json').read_text(encoding='utf-8'))
    assert locked['test_used_for_selection'] is False
    display(locked)
    display(json.loads((RUN / case / 'selection.json').read_text(encoding='utf-8')))
    for curve in sorted((RUN / case).glob('candidate_*_learning_curve.json')):
        history = pd.DataFrame(json.loads(curve.read_text(encoding='utf-8')))
        ax = history.plot(x='epoch', y='validation_mae', title=f'{case}: {curve.stem}', figsize=(7, 2))
        ax.set_ylabel('Validation MAE')
        plt.show()""")
    md("## Nạp lại TabM và kiểm tra dự báo Test / tuần sau snapshot")
    code("""for case in manifest['cases']:
    bundle = joblib.load(RUN / case / 'TabM.joblib')
    frame = pd.read_parquet(RUN / case / 'shared_features.parquet')
    p = pd.read_csv(RUN / case / 'predictions.csv')
    mask = frame.split.isin(['test', 'future']) & frame.eligible
    prediction = bundle['model'].predict(frame.loc[mask, bundle['features']])
    np.testing.assert_allclose(prediction, p.loc[mask, 'TabM'], rtol=0, atol=1e-10)
    print(case, 'reload passed:', int(mask.sum()), 'rows')
    forecast = pd.read_csv(RUN / case / 'next_week_forecast.csv')
    display(forecast.head())
    print('Forecast coverage:', forecast[['MA4', 'RF', 'HGB', 'TabM']].notna().sum().to_dict())""")
    md("""## Giới hạn kết luận

Các tuần thiếu không có nhãn thật được giữ NA. Điểm là sai số lượng bán **trên nhãn quan sát được**,
không phải độ chính xác nhu cầu tiềm ẩn hay bằng chứng đã điền đúng tuần thiếu.
Chia thời gian và dữ liệu đầu vào thống nhất giúp so sánh công bằng, không bảo đảm TabM vượt HGB.
Test đã được khảo sát từ các vòng trước; cần dữ liệu tương lai mới cho xác nhận độc lập.
Độ phân tán thành viên TabM không phải khoảng dự báo được hiệu chỉnh.""")
    code("""EXPORT = ROOT / 'artifacts/notebook_checks/four_models_tables'
EXPORT.mkdir(parents=True, exist_ok=True)
results.to_csv(EXPORT / 'recomputed_comparison.csv', index=False)
pd.DataFrame(contracts).to_csv(EXPORT / 'input_contract_evidence.csv', index=False)
print('Exported outside immutable run:', EXPORT)""")
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata = {'kernelspec': {'display_name': 'Python 3 (.venv)', 'language': 'python', 'name': 'python3'}}
    path = Path('notebooks/06_four_models_shared_input.ipynb')
    path.parent.mkdir(exist_ok=True)
    nbf.write(notebook, path)
    print(path)


if __name__ == '__main__':
    main()
