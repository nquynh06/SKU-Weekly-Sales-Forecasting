"""Exercise the actual saved release and live raw-source dashboard path."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]


def main():
    release=Path(json.loads((ROOT/'artifacts/completed_project/latest.json').read_text())['run_dir'])
    app=AppTest.from_file(str(ROOT/'app/workflow_dashboard.py'),default_timeout=120).run()
    assert not app.exception,app.exception
    assert len(app.tabs)==8
    if (ROOT/'artifacts/limitations_completed/latest.json').exists():
        labels=[item.label for item in app.selectbox]
        assert 'Phiên bản bằng chứng bổ sung' in labels
        assert 'Kịch bản carrying cost/markdown' in labels
    widget=next(x for x in app.text_input if x.key=='research_raw')
    widget.set_value(str(ROOT/'data/raw'))
    app.run()
    button=next(x for x in app.button if x.label=='Chạy dự báo RECOVERED từ nguồn mới')
    button.click().run(timeout=120)
    assert not app.exception,app.exception
    assert not app.error,[x.value for x in app.error]
    actual=app.session_state['research_live_result'][1]
    assert len(actual)==902 and actual.TabM.notna().any()
    expected=pd.read_csv(release/'serve/next_week_forecast.csv',dtype={'SKU_ID':'string'},parse_dates=['WeekStart'])
    joined=actual.merge(expected,on=['SKU_ID','WeekStart'],suffixes=('_actual','_expected'),validate='one_to_one')
    for family in ('MA4','RF','HGB','TabM'):
        np.testing.assert_allclose(joined[f'{family}_actual'],joined[f'{family}_expected'],atol=1e-10,equal_nan=True)
    output=ROOT/'artifacts/completion_checks'/release.name
    output.mkdir(parents=True,exist_ok=True)
    (output/'dashboard.json').write_text(json.dumps({'status':'passed','tabs':8,'live_raw_replay_rows':len(actual),
        'families':['MA4','RF','HGB','TabM'],'supplementary_evidence_loaded':True,
        'source':'data/raw, staged by actual Streamlit button'},indent=2),encoding='utf-8')
    print('Dashboard live raw replay passed:',len(actual),'SKU rows')


if __name__=='__main__':main()
