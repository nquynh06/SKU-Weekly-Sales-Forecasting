"""Two-origin H=1 sensitivity with fixed a-priori candidates, not Test tuning."""
import pandas as pd
import numpy as np
from src.workflow.features import TARGET
from src.workflow.modeling import estimator, metrics
from src.workflow.tabm_adapter import tabm_settings


def rolling_origin_check(frame,features,config,weeks=6,tabm_epochs=10):
    rows=[]
    for origin in (pd.Timestamp(config['train_end']),pd.Timestamp(config['validation_end'])):
        fit=frame.WeekStart.le(origin) & frame.eligible & frame[TARGET].notna()
        scope=frame.WeekStart.gt(origin) & frame.WeekStart.le(origin+pd.Timedelta(weeks=weeks))
        output=frame.loc[scope,['WeekStart',TARGET,'MA4']].copy()
        for family,params in [('RF',config['rf_candidates'][0]),('HGB',config['hgb_candidates'][0]),
                              ('TabM',tabm_settings(config)['candidates'][0])]:
            model=estimator(family,params,config)
            if family=='TabM':
                model.fit(frame.loc[fit,features],frame.loc[fit,TARGET],epochs=tabm_epochs)
            else:
                model.fit(frame.loc[fit,features],frame.loc[fit,TARGET])
            output[family]=np.nan
            eligible=frame.loc[scope,'eligible']
            output.loc[eligible,family]=np.maximum(0,model.predict(frame.loc[scope & frame.eligible,features]))
        common=output[TARGET].notna() & output[['MA4','RF','HGB','TabM']].notna().all(axis=1)
        for family in ('MA4','RF','HGB','TabM'):
            rows.append({'origin':origin,'model':family,'horizon':'rolling H=1, prior week observations available',
                'test_weeks':weeks,'fit_rows':int(fit.sum()),'feature_count':len(features),
                'candidate':'fixed first configured candidate; no tuning on these windows',
                'TabM_fixed_epochs':tabm_epochs,**metrics(output.loc[common,TARGET],output.loc[common,family])})
    return pd.DataFrame(rows)
