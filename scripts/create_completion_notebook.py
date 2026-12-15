"""Generate notebook 07 without duplicating training or changing sealed outputs."""
from pathlib import Path
import nbformat as nbf


def main():
    cells=[]
    def md(text):cells.append(nbf.v4.new_markdown_cell(text))
    def code(text):cells.append(nbf.v4.new_code_cell(text))
    md('''# Kiểm chứng hoàn thiện đồ án và chính sách nghiệp vụ

Chạy `python -m src.workflow complete-project` trước. Notebook chỉ đọc run đã verify,
tính lại chi phí/kịch bản và kiểm tra Delta/forecast. Không tune bằng Test.
Quy ước SAP/MIT/GOV.UK và các giả định được ghi trong `docs/business_standards_sources.md`.''')
    code('''from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from IPython.display import display
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/workflow').exists())
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
RUN=Path(json.loads((ROOT/'artifacts/completed_project/latest.json').read_text())['run_dir'])
manifest=json.loads((RUN/'manifest.json').read_text(encoding='utf-8'))
from src.workflow.completion import verify_completion
display(verify_completion(RUN))
print('Selected on Validation:',manifest['selected_family'])
print('Source four-model release:',manifest['four_model_run'])''')
    md('## Delta Gold/Serve và nhãn nguyên gốc')
    code('''from deltalake import DeltaTable
delta=pd.read_csv(RUN/'reports/delta_tables.csv')
for row in delta.itertuples():
    table=DeltaTable(str(RUN/'lakehouse'/row.layer/row.table))
    assert table.count()==row.rows
display(delta[['layer','table','rows','version']])
history=pd.read_parquet(RUN/'context/history.parquet')
assert history.WeeklyQuantity.isna().sum()==manifest['unknown_labels']
print('Known/unknown labels:',history.WeeklyQuantity.notna().sum(),history.WeeklyQuantity.isna().sum())
display(pd.read_csv(RUN/'reports/online_offline_replay.csv'))
display(pd.read_csv(RUN/'serve/next_week_forecast.csv').head())''')
    md('## ABC/XYZ và tham chiếu clustering — không phải nhãn chuyên gia')
    code('''from src.workflow.business import business_reference,cost_experiments,service_level_experiments
source=Path(manifest['four_model_run'])
source_manifest=json.loads((source/'manifest.json').read_text())
reference=business_reference(history,source_manifest['config']['train_end'],manifest['policy'])
saved=pd.read_csv(RUN/'reports/business_reference.csv',dtype={'SKU_ID':'string'})
assert len(reference)==len(saved)
display(reference.groupby(['ABC','XYZ']).agg(skus=('SKU_ID','size'),coverage=('coverage','mean')))
display(json.loads((RUN/'reports/cluster_reference_metrics.json').read_text()))
display(pd.read_csv(RUN/'reports/cluster_business_profiles.csv').head())''')
    md('## Tính lại chi phí trên cùng mẫu Test, calibration chỉ dùng Validation')
    code('''costs=[]
services=[]
for case in source_manifest['cases']:
    frame=pd.read_parquet(source/case/'shared_features.parquet')
    prediction=pd.read_csv(source/case/'predictions.csv')
    costs.append(cost_experiments(frame,prediction,manifest['policy']).assign(case=case))
    services.append(service_level_experiments(frame,prediction,manifest['policy']).assign(case=case))
costs=pd.concat(costs,ignore_index=True)
services=pd.concat(services,ignore_index=True)
saved=pd.read_csv(RUN/'reports/inventory_cost_scenarios.csv')
np.testing.assert_allclose(costs.normalized_total_cost,saved.normalized_total_cost)
assert costs.groupby(['case','scenario','decision']).n.nunique().eq(1).all()
display(costs.query("case=='RESEARCH_RECOVERED'")[[
    'scenario','model','decision','n','normalized_cost_per_labeled_week','shortfall_units','surplus_units']])
display(services.query("case=='RESEARCH_RECOVERED'"))''')
    code('''import matplotlib.pyplot as plt
selected=costs.query("case=='RESEARCH_RECOVERED' and decision=='validation_quantile'")
selected.pivot(index='scenario',columns='model',values='normalized_cost_per_labeled_week').plot.bar(figsize=(9,4),rot=0)
plt.ylabel('Normalized scenario cost per observed labeled week')
plt.tight_layout()
plt.show()''')
    md('## Monitoring, nhiều origin và trạng thái evidence')
    code('''display(pd.read_csv(RUN/'reports/group_monitoring.csv').head())
display(pd.read_csv(RUN/'reports/retraining_decisions.csv'))
if (RUN/'reports/rolling_origin_check.csv').exists():
    display(pd.read_csv(RUN/'reports/rolling_origin_check.csv'))
display(pd.read_csv(RUN/'reports/recovered_quality_by_week.csv').groupby(['dimension','status']).size())
display(json.loads((RUN/'reports/evidence_status.json').read_text()))
display(json.loads((RUN/'reports/acctempo_status.json').read_text()))''')
    md('''## Kết luận được phép

Chi phí là kịch bản Cu/Co chuẩn hóa, không phải tiền tiết kiệm đã thực hiện. Nhãn thiếu không được chấm;
cycle service/fill rate của demand thật chưa biết. Policy ABC/XYZ là tham chiếu vận hành,
không thay cho external human labels. Independent accuracy, historical arrival SLA và κ chỉ được
báo khi có evidence đúng schema. AccTEMPO không được thay bằng metric hồi quy.
Backtest lịch sử và stability mô tả độ nhạy, không tạo một blind future holdout mới.''')
    code('''EXPORT=ROOT/'artifacts/notebook_checks/completion_tables'
EXPORT.mkdir(parents=True,exist_ok=True)
costs.to_csv(EXPORT/'recomputed_costs.csv',index=False)
services.to_csv(EXPORT/'recomputed_service_scenarios.csv',index=False)
reference.to_csv(EXPORT/'recomputed_business_reference.csv',index=False)
print('Exported outside immutable run:',EXPORT)''')
    nb=nbf.v4.new_notebook(cells=cells)
    nb.metadata={'kernelspec':{'display_name':'Python 3 (.venv)','language':'python','name':'python3'}}
    path=Path('notebooks/07_completed_business_workflow.ipynb');path.parent.mkdir(exist_ok=True)
    nbf.write(nb,path);print(path)


if __name__=='__main__':main()
