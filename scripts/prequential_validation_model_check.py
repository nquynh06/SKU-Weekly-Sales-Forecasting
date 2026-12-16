"""Prequential HGB/TabM model selection using only past rolling origins.

Origin 1 selects configurations; locked configurations score origin 2. Origin
2 then selects configurations for origin 3. The final Test split is untouched.
Uses 13 causal RAW+HISTORY features to avoid later-fitted feature transforms.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
BASE=ROOT/"artifacts/end_to_end/20261214T193839853759Z"
FOUR=ROOT/"artifacts/four_models/20261214T200105032439Z"
OUT=ROOT/"artifacts/model_rank_diagnostics/20261215/prequential_validation"
ORIGINS=[("selection_origin_1","2024-06-24","2024-11-04"),
         ("forecast_origin_2","2024-11-04","2025-03-17"),
         ("forecast_origin_3","2025-03-24","2025-08-04")]


def main():
    from src.workflow.features import RAW,HISTORY,KEYS,TARGET,build_features
    from src.workflow.modeling import estimator,metrics
    from src.workflow.io import json_write
    panel=pd.read_csv(BASE/"splits/ground_truth.csv",dtype={"SKU_ID":"string"},parse_dates=["WeekStart"])
    config=json.loads((FOUR/"manifest.json").read_text(encoding="utf-8"))["config"]
    feature_cols=RAW+HISTORY
    hgb_grid=config["hgb_candidates"]
    tabm_grid=config["tabm"]["candidates"]
    best_configs={}; tuning_rows=[]; scored_rows=[]

    def make_frame(train_end,val_end):
        frame=build_features(panel[KEYS+[TARGET,"label_status"]],train_end,val_end)
        fit=frame.split.eq("train")&frame.eligible&frame[TARGET].notna()
        val=frame.split.eq("validation")&frame.eligible&frame[TARGET].notna()
        return frame,fit,val

    def tune(frame,fit,val,origin):
        selected={}
        for family,grid in (("HGB",hgb_grid),("TabM",tabm_grid)):
            rows=[]
            for idx,params in enumerate(grid):
                model=estimator(family,params,config)
                if family=="TabM":
                    model.fit(frame.loc[fit,feature_cols],frame.loc[fit,TARGET],
                        validation_frame=frame.loc[val,feature_cols],validation_y=frame.loc[val,TARGET])
                    best_epoch=model.best_epoch_
                else:
                    model.fit(frame.loc[fit,feature_cols],frame.loc[fit,TARGET])
                    best_epoch=None
                pred=np.maximum(0,model.predict(frame.loc[val,feature_cols]))
                score=metrics(frame.loc[val,TARGET],pred)
                row={"origin":origin,"family":family,"candidate":idx,"params":params,"best_epoch":best_epoch,**score}
                rows.append(row);tuning_rows.append(row)
            selected[family]=min(rows,key=lambda x:(x["mae"],x["candidate"]))
        return selected

    for i,(origin,train_end,val_end) in enumerate(ORIGINS):
        frame,fit,val=make_frame(train_end,val_end)
        if i==0:
            # Tune on the earliest window; its metric is selection-only.
            best_configs[origin]=tune(frame,fit,val,origin)
            continue
        # Configurations are from the immediately preceding, already observed origin.
        prior_origin=ORIGINS[i-1][0]
        locked=best_configs[prior_origin]
        for family in ("HGB","TabM"):
            chosen=locked[family]
            model=estimator(family,chosen["params"],config)
            if family=="TabM":
                model.fit(frame.loc[fit,feature_cols],frame.loc[fit,TARGET],epochs=chosen["best_epoch"])
            else:
                model.fit(frame.loc[fit,feature_cols],frame.loc[fit,TARGET])
            pred=np.maximum(0,model.predict(frame.loc[val,feature_cols]))
            scored_rows.append({"scored_origin":origin,"selected_at_origin":prior_origin,"family":family,
                "train_end":train_end,"validation_start":str(frame.loc[val,"WeekStart"].min().date()),
                "validation_end":val_end,"validation_weeks":int(frame.loc[val,"WeekStart"].nunique()),
                "train_rows":int(fit.sum()),"scored_rows":int(val.sum()),"features":len(feature_cols),
                "selected_params":chosen["params"],"selected_epoch":chosen["best_epoch"],
                **metrics(frame.loc[val,TARGET],pred)})
        print(f"Scored {origin} with configs selected at {prior_origin}",flush=True)
        # This origin has now elapsed, so it may select the next origin's config.
        best_configs[origin]=tune(frame,fit,val,origin)
        print(f"Next-origin configs: HGB MAE={best_configs[origin]['HGB']['mae']:.4f}; TabM MAE={best_configs[origin]['TabM']['mae']:.4f}",flush=True)

    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(tuning_rows).to_json(OUT/"selection_at_each_origin.json",orient="records",indent=2)
    score_table=pd.DataFrame(scored_rows)
    score_table.to_csv(OUT/"prequential_scores.csv",index=False)
    if not score_table.empty:
        piv=score_table.pivot(index="scored_origin",columns="family",values="mae")
        piv["TabM_minus_HGB"]=piv.TabM-piv.HGB
        piv.to_csv(OUT/"rank_by_scored_origin.csv")
        wins={"HGB":int(piv.TabM_minus_HGB.gt(0).sum()),"TabM":int(piv.TabM_minus_HGB.lt(0).sum())}
        averages={f:float(score_table.query("family==@f").mae.mean()) for f in ("HGB","TabM")}
    else:
        wins={"HGB":0,"TabM":0};averages={}
    summary={"status":"completed","test_used":False,"feature_set":"RAW+HISTORY, 13 causal features",
        "origin_1":"tuning only; not counted as out-of-sample result",
        "scored_origins":["forecast_origin_2","forecast_origin_3"],
        "selection_protocol":"Tune at origin i, lock parameters/TabM epochs; refit on all labels known at next origin; score the next 19-week window; retune only after that window becomes historical.",
        "fold_wins":wins,"mean_scored_mae":averages,
        "limitation":"Reduced 13-feature contract. Results are not comparable in absolute value to the main 190-feature model, but provide two prequential ranking checks without using current Test."}
    json_write(OUT/"summary.json",summary)
    md=["# Prequential validation: choose on past, score on next origin","",
        "The first window is used only to select hyperparameters. Those settings forecast the second window; second-window data then selects settings for the third. Test is never used. This is a rolling-origin check on 13 causal `RAW+HISTORY` features, not a replacement for the main 190-feature benchmark.","",
        "| Scored window | Config selected at | HGB MAE | TabM MAE | TabM − HGB |",
        "|---|---|---:|---:|---:|"]
    for row in score_table.itertuples():
        pass
    if not score_table.empty:
        for origin,row in piv.iterrows():
            selected=score_table.loc[score_table.scored_origin.eq(origin),"selected_at_origin"].iloc[0]
            md.append(f"| {origin} | {selected} | {row.HGB:.4f} | {row.TabM:.4f} | {row.TabM_minus_HGB:+.4f} |")
        md += ["",f"Fold wins: HGB {wins['HGB']}, TabM {wins['TabM']}. Mean scored-window MAE: HGB {averages.get('HGB',float('nan')):.4f}, TabM {averages.get('TabM',float('nan')):.4f}."]
    md += ["","Do not compare these MAEs directly with the 190-feature results. This test answers a narrower question: do configurations selected on one historical window hold up on a later window?",""]
    (OUT/"REPORT.md").write_text("\n".join(md),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
