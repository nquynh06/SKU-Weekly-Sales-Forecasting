"""Generate notebook 08 to independently recompute the supplementary evidence."""
from pathlib import Path
import nbformat as nbf


def main():
    cells=[]
    def md(value):cells.append(nbf.v4.new_markdown_cell(value))
    def code(value):cells.append(nbf.v4.new_code_cell(value))
    md('''# 08 — Đối soát nguồn, chi phí SKU và AccTEMPO phụ

Chạy `python -m src.workflow finish-limitations` trước. Notebook đọc artifact đã niêm phong,
tính lại các độ đo từ xác suất đã lưu và kiểm tra cohort, nhãn, Delta.
AccTEMPO ở đây thuộc tác vụ phân loại ba mức bán hàng; dự báo hồi quy H=1 được báo cáo riêng.
Nguồn và phần điều chỉnh nghiệp vụ: `docs/evidence_extension_results.md`.''')
    code('''from pathlib import Path
import sys,json
import pandas as pd
import numpy as np
from IPython.display import display
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/workflow').exists())
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
RUN=Path(json.loads((ROOT/'artifacts/limitations_completed/latest.json').read_text())['run_dir'])
manifest=json.loads((RUN/'manifest.json').read_text(encoding='utf-8'))
from src.workflow.limitation_completion import verify_limitations
display(verify_limitations(RUN,replay_models=False))
display(json.loads((RUN/'reports/evidence_interpretation.json').read_text()))''')
    md('## Đối soát hai kênh nguồn và thời gian sự kiện nghiệp vụ')
    code('''display(json.loads((RUN/'audit/source_audit_summary.json').read_text()))
weeks=pd.read_csv(RUN/'audit/sales_movement_week_comparison.csv')
known=weeks.movement_quantity.notna()
assert known.all()
assert np.isclose(weeks.loc[known,'order_quantity'],weeks.loc[known,'movement_quantity']).all()
delays=pd.read_csv(RUN/'audit/operational_delay_summary.csv')
display(delays)
display(pd.read_csv(RUN/'audit/negative_chronology_queue.csv').head(10))
display(pd.read_csv(RUN/'audit/payment_review_queue.csv'))
print('Source agreement is not independent human annotation; event delay is not ingestion SLA.')''')
    md('## Giá/cost/lead time Train và lượng đề xuất nguyên')
    code('''economics=pd.read_csv(RUN/'audit/sku_economics_train.csv')
display(economics[['train_unit_price','train_unit_cost','train_unit_margin','lead_time_days']].describe())
cost=pd.read_csv(RUN/'reports/sku_cost_scenarios.csv')
assert cost.groupby(['scenario','decision']).n.nunique().eq(1).all()
central=cost.query("annual_holding_rate==0.25 and markdown_fraction==0.0 and decision=='validation_quantile_integer'")
display(central[['case','model','n','source_unit_mean_loss','shortfall_units','surplus_units']])
display(pd.read_csv(RUN/'reports/cost_cohorts.json') if False else json.loads((RUN/'reports/cost_cohorts.json').read_text()))
print('Source monetary units; currency is unverified. These are scenarios, not realized savings.')''')
    code('''import matplotlib.pyplot as plt
central.pivot(index='model',columns='case',values='source_unit_mean_loss').plot.bar(figsize=(10,4),rot=0)
plt.ylabel('Scenario cost / known priced SKU-week, source units')
plt.tight_layout()
plt.show()''')
    md('## Phân loại phụ: cùng nhãn/cohort, bốn tiền tố lịch sử và sáu yếu tố đo thực')
    code('''contract=json.loads((RUN/'auxiliary/auxiliary_contract.json').read_text())
display(contract)
evidence=pd.read_csv(RUN/'auxiliary/measured_evidence.csv')
factors=['s_nan','s_maj_jsd','s_ent','s_drift','s_eff','s_leak']
assert np.isfinite(evidence[factors]).all().all()
assert evidence.groupby(['split']).n.nunique().eq(1).all()
display(evidence.query("split=='test'")[['phase','variant','model','n','macro_f1','balanced_accuracy','mcc','kappa']+factors])
display(json.loads((RUN/'auxiliary/selection.json').read_text()))''')
    md('## Tính lại M3 → M2 → M1 bằng trọng số đã khóa')
    code('''from src.workflow.quality import acc_tempo
levels=[]
for split in ['validation','test']:
    m3,m2,m1=acc_tempo(evidence.loc[evidence.split.eq(split)],phase_weights=manifest['policy']['auxiliary']['phase_weights'])
    expected=pd.read_csv(RUN/f'auxiliary/{split}_AccTEMPO_M1.csv')
    np.testing.assert_allclose(m1.sort_values('variant').AccTEMPO_M1,expected.sort_values('variant').AccTEMPO_M1)
    levels.append(m1.assign(split=split))
display(pd.concat(levels,ignore_index=True))
pd.concat(levels).pivot(index='variant',columns='split',values='AccTEMPO_M1').plot.bar(rot=0,figsize=(7,4))
plt.ylabel('Auxiliary AccTEMPO M1')
plt.tight_layout()
plt.show()''')
    md('## So sánh AccTEMPO giữa Bronze, Silver và Gold trên cùng nhãn/mẫu')
    code('''layers=RUN/'auxiliary/layers'
layer_contract=json.loads((layers/'layer_contract.json').read_text())
layer_summary=pd.read_csv(layers/'layer_acctempo_m1.csv')
display(layer_contract)
display(layer_summary.pivot(index='layer',columns='split',values='AccTEMPO_M1'))
pred=pd.read_parquet(layers/'class_predictions.parquet')
assert pred.groupby(['layer','split','phase','model']).size().groupby('split').nunique().eq(1).all()
assert pred.loc[pred.split.eq('test')].groupby(['layer','phase','model']).size().eq(layer_contract['cohorts']['test']['n']).all()
display(pd.read_csv(layers/'measured_evidence.csv').query("split=='test'").groupby('layer')[['macro_f1','balanced_accuracy','mcc','kappa','s_nan','s_maj_jsd','s_ent','s_drift','s_eff','s_leak']].mean())
display(json.loads((layers/'selection.json').read_text()))
forecast=[]
four=Path(manifest['four_model_run'])
for case in ['RAW','ENRICHED','RESEARCH_RECOVERED']:
    scored=pd.read_csv(four/case/'comparison.csv')
    scored=scored.loc[scored.split.eq('validation')&scored.cohort.eq('common_learned')&scored.model.eq('TabM')]
    forecast.append({'decision':'Main H=1 regression','stage':case,'Validation_MAE':float(scored.mae.iloc[0])})
for row in layer_summary.loc[layer_summary.split.eq('validation')].itertuples():
    forecast.append({'decision':'Auxiliary classification','stage':row.layer,'Validation_AccTEMPO_M1':row.AccTEMPO_M1})
display(pd.DataFrame(forecast))
print('Class labels and cohort come from Silver and are identical at every layer. Bronze input retains raw line statuses/duplicates; Gold uses the frozen recovered-history estimate.')''')
    md('## Kho phục vụ và nhãn thiếu nguyên gốc')
    code('''from deltalake import DeltaTable
tables=pd.read_csv(RUN/'reports/delta_tables.csv')
for row in tables.itertuples():assert DeltaTable(str(RUN/'lakehouse'/row.layer/row.table)).count()==row.rows
display(tables[['layer','table','rows','version']])
history=pd.read_parquet(Path(manifest['completed_run'])/'context/history.parquet')
assert history.WeeklyQuantity.isna().sum()==manifest['unknown_labels']
print('Unknown labels retained:',manifest['unknown_labels'])
print('Main forecasting model and sealed predictions unchanged.')''')
    notebook=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
    nbf.write(notebook,Path('notebooks/08_Evidence_SKU_Cost_AccTEMPO.ipynb'))


if __name__=='__main__':main()
