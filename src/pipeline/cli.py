"""Run with: python -m src.workflow --help"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from src.workflow.io import csv_write, json_write


def main():
    parser = argparse.ArgumentParser(description="Seven-component SKU weekly forecasting")
    sub = parser.add_subparsers(dest="command", required=True)
    limitations=sub.add_parser('finish-limitations',help='Measure source corroboration, operational latency, SKU costs and auxiliary AccTEMPO')
    limitations.add_argument('--completed-run',type=Path)
    limitations.add_argument('--output-dir',type=Path,default=Path('artifacts/limitations_completed'))
    limitations.add_argument('--policy',type=Path,default=Path('configs/evidence_extension.json'))
    limitations_verify=sub.add_parser('verify-limitations')
    limitations_verify.add_argument('--run-dir',type=Path,required=True)
    arrival_parser=sub.add_parser('record-arrivals',help='Capture actual forward first-observed snapshot receipts, excluding initial historical backfill')
    arrival_parser.add_argument('--history',type=Path,required=True)
    arrival_parser.add_argument('--closed-through-week',required=True)
    arrival_parser.add_argument('--output-dir',type=Path,default=Path('artifacts/arrival_log'))
    completion_parser=sub.add_parser('complete-project',help='Close RECOVERED Gold/Serve, business scenarios, evidence and monitoring from verified full runs')
    completion_parser.add_argument('--four-model-run',type=Path)
    completion_parser.add_argument('--output-dir',type=Path,default=Path('artifacts/completed_project'))
    completion_parser.add_argument('--policy',type=Path,default=Path('configs/business_policy.json'))
    completion_parser.add_argument('--accuracy-evidence',type=Path)
    completion_parser.add_argument('--arrival-evidence',type=Path)
    completion_parser.add_argument('--annotation-evidence',type=Path)
    completion_parser.add_argument('--skip-backtest',action='store_true',help='Explicitly omit two-origin sensitivity, recorded in output')
    completion_parser.add_argument('--stability-run',type=Path,help='Use a verified multi-origin stability result to select the release family')
    completion_parser.add_argument('--champion-model',type=Path,help='Attach a stability-refit HGB trained on the shared RECOVERED features')
    complete_verify=sub.add_parser('verify-project')
    complete_verify.add_argument('--run-dir',type=Path,required=True)
    research_predict=sub.add_parser('predict-research',help='Live frozen RECOVERED inference from real source tables')
    research_predict.add_argument('--run-dir',type=Path,required=True)
    research_predict.add_argument('--raw-dir',type=Path,required=True)
    research_predict.add_argument('--history',type=Path)
    research_predict.add_argument('--closed-through-week',required=True)
    research_predict.add_argument('--output-dir',type=Path,required=True)
    retrain_parser=sub.add_parser('retrain-project',help='Execute a new chronological release, retaining prior champion and provenance')
    retrain_parser.add_argument('--run-dir',type=Path,required=True)
    retrain_parser.add_argument('--raw-dir',type=Path,required=True)
    retrain_parser.add_argument('--closed-through-week',required=True)
    retrain_parser.add_argument('--output-dir',type=Path,default=Path('artifacts/retraining'))
    retrain_parser.add_argument('--plan-only',action='store_true')
    retrain_parser.add_argument('--if-triggered',action='store_true')
    retrain_parser.add_argument('--monitoring-dir',type=Path,help='Fresh predict-research output, tied to this release/source hashes/closed week')
    run_parser = sub.add_parser("run", help="Execute the complete workflow from one raw CSV snapshot")
    run_parser.add_argument("--config", type=Path, default=Path("configs/end_to_end.json"))
    run_parser.add_argument("--raw-dir", type=Path)
    run_parser.add_argument("--output-dir", type=Path)
    run_parser.add_argument("--quick", action="store_true", help="Smoke test with reduced tuning; not final course results")
    run_parser.add_argument("--with-experiments", action="store_true", help="Retained for compatibility; full runs always include the research suite")
    run_parser.add_argument("--with-stability-selection", action="store_true", default=True,
        help="Full runs always select and release the HGB stability champion (default; flag retained for compatibility)")
    tabm_parser = sub.add_parser("complete-tabm", help="Train official TabM on verified shared baseline/research inputs and compare four families")
    tabm_parser.add_argument("--baseline-run", type=Path)
    tabm_parser.add_argument("--research-run", type=Path)
    tabm_parser.add_argument("--baseline-only", action="store_true", help="Compare RAW/ENRICHED only")
    tabm_parser.add_argument("--config", type=Path, default=Path("configs/tabm_shared.json"))
    tabm_parser.add_argument("--output-dir", type=Path, default=Path("artifacts/four_models"))
    tabm_parser.add_argument("--quick", action="store_true")
    four_verify = sub.add_parser("verify-four-models")
    four_verify.add_argument("--run-dir", type=Path, required=True)
    experiment_parser = sub.add_parser("experiment", help="Missing-week repair, enrichment and intermittent-demand sensitivity experiments")
    experiment_parser.add_argument("--baseline-run", type=Path, help="Defaults to artifacts/end_to_end/latest.json")
    experiment_parser.add_argument("--config", type=Path, default=Path("configs/missing_weeks_experiments.json"))
    experiment_parser.add_argument("--output-dir", type=Path, default=Path("artifacts/missing_weeks"))
    experiment_parser.add_argument("--quick", action="store_true")
    experiment_verify = sub.add_parser("verify-experiment")
    experiment_verify.add_argument("--run-dir", type=Path, required=True)
    verify_parser = sub.add_parser("verify")
    verify_parser.add_argument("--run-dir", type=Path, required=True)
    predict_parser = sub.add_parser("predict", help="Load saved champion and predict H=1 from SKU-week history")
    predict_parser.add_argument("--run-dir", type=Path, required=True)
    predict_inputs = predict_parser.add_mutually_exclusive_group()
    predict_inputs.add_argument("--history", type=Path, help="SKU_ID,WeekStart,WeeklyQuantity; defaults to run ground truth")
    predict_inputs.add_argument("--raw-dir", type=Path, help="Predict from SalesOrders.csv and SalesOrderLines.csv with the same training cleaner")
    predict_parser.add_argument("--closed-through-week", help="Required with --raw-dir: Monday of last fully closed week")
    predict_parser.add_argument("--output", type=Path, required=True)
    acc_parser = sub.add_parser("acctempo", help="Original multiclass AccTEMPO from measured evidence")
    acc_parser.add_argument("--evidence", type=Path, required=True)
    acc_parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        if args.quick:
            args.with_stability_selection = False
            print("Quick mode is a smoke run and does not create a stability-selected release.", flush=True)
        from .pipeline import run
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if args.quick:
            config["rf_candidates"] = [{"n_estimators": 25, "max_depth": 8, "min_samples_leaf": 10}]
            config["hgb_candidates"] = [{"max_iter": 30, "max_leaf_nodes": 15}]
            config["cluster_candidates"] = [2, 3]
            from src.modeling.tabm_adapter import tabm_settings
            config["tabm"] = tabm_settings(config, quick=True)
        raw = (args.raw_dir or Path(config["raw_dir"])).resolve()
        output = (args.output_dir or Path(config["output_dir"])).resolve()
        if raw == output or output.is_relative_to(raw) or raw.is_relative_to(output):
            parser.error("Raw and output directories must be separate and non-nested")
        with threadpool_limits(limits=config["threads"]):
            completed = run(config, output, raw, args.quick)
            if args.with_experiments or args.with_stability_selection:
                from src.workflow.experiments import run_experiments
                settings = json.loads(Path("configs/missing_weeks_experiments.json").read_text(encoding="utf-8"))
                research_completed = run_experiments(completed, Path("artifacts/missing_weeks").resolve(), settings, args.quick)
                from src.modeling.four_models import complete_tabm
                from src.modeling.tabm_adapter import tabm_settings
                four_completed=complete_tabm(completed, research_completed, Path("artifacts/four_models").resolve(), tabm_settings(config), args.quick)
                if not args.quick:
                    from src.serving.completion import complete_project
                    stability_run=None
                    champion_model=None
                    if args.with_stability_selection:
                        subprocess.run([sys.executable,"-X","utf8","scripts/run_time_stable_model_selection.py",
                            "--baseline-run",str(completed),"--research-run",str(research_completed)],check=True)
                        stability_run=Path(json.loads(Path('artifacts/model_stability_selection/latest.json').read_text(encoding='utf-8'))['run_dir'])
                        stability_manifest=json.loads((stability_run/'manifest.json').read_text(encoding='utf-8'))
                        if stability_manifest.get('selected_family')=='HGB':
                            subprocess.run([sys.executable,"-X","utf8","scripts/refit_stability_hgb_on_shared_contract.py",
                                "--four-model-run",str(four_completed),"--stability-run",str(stability_run),
                                "--canonical-hgb",str(research_completed/'main/HGB_RECOVERED.joblib')],check=True)
                            champion_dir=Path(json.loads(Path('artifacts/stability_champions/latest.json').read_text(encoding='utf-8'))['run_dir'])
                            champion_model=champion_dir/'champion.joblib'
                    release=complete_project(four_completed,Path('artifacts/completed_project'),Path('configs/business_policy.json'),
                        stability_run=stability_run,champion_model=champion_model)
                    from src.serving.limitation_completion import finish_limitations
                    finish_limitations(release,Path('artifacts/limitations_completed'),Path('configs/evidence_extension.json'))
                    subprocess.run([sys.executable,"-X","utf8","scripts/measure_six_dimensions.py","--snapshot-layers","--promote-current"],check=True)
                    from src.serving.completion import publish_demo_package
                    publish_demo_package(release,Path('data/serve/current'))
    elif args.command=='finish-limitations':
        from src.serving.limitation_completion import finish_limitations
        release=args.completed_run or Path(json.loads(Path('artifacts/completed_project/latest.json').read_text())['run_dir'])
        with threadpool_limits(limits=2):finish_limitations(release,args.output_dir,args.policy)
    elif args.command=='verify-limitations':
        from src.serving.limitation_completion import verify_limitations
        print(json.dumps(verify_limitations(args.run_dir),indent=2))
    elif args.command=='record-arrivals':
        from src.workflow.arrival_log import record_arrivals
        print(json.dumps(record_arrivals(args.history,args.output_dir,args.closed_through_week),default=str,indent=2))
    elif args.command == 'complete-project':
        from src.workflow.completion import complete_project
        four=args.four_model_run or Path(json.loads(Path('artifacts/four_models/latest.json').read_text())['run_dir'])
        stability=args.stability_run
        champion=args.champion_model
        if stability is None:
            latest_stability=Path('artifacts/model_stability_selection/latest.json')
            if not latest_stability.is_file():
                raise FileNotFoundError('Run the full workflow first so stability selection can choose the release model.')
            stability=Path(json.loads(latest_stability.read_text(encoding='utf-8'))['run_dir'])
        if champion is None:
            latest_champion=Path('artifacts/stability_champions/latest.json')
            if not latest_champion.is_file():
                raise FileNotFoundError('No stability-refit champion exists. Run the full workflow to refit the selected family.')
            champion_dir=Path(json.loads(latest_champion.read_text(encoding='utf-8'))['run_dir'])
            champion=champion_dir/'champion.joblib'
        def evidence(path):
            if path is None:return None
            from src.workflow.io import sha256
            digest=sha256(path)
            data=pd.read_csv(path,dtype={'SKU_ID':'string'},parse_dates=['WeekStart'])
            if digest!=sha256(path):raise ValueError('Evidence changed during loading')
            data.attrs['source_path']=str(path.resolve())
            data.attrs['source_sha256']=digest
            return data
        with threadpool_limits(limits=2):
            complete_project(four.resolve(),args.output_dir,args.policy,evidence(args.accuracy_evidence),
                evidence(args.arrival_evidence),evidence(args.annotation_evidence),not args.skip_backtest,
                stability_run=stability,champion_model=champion)
    elif args.command == 'verify-project':
        from src.workflow.completion import verify_completion
        print(json.dumps(verify_completion(args.run_dir),indent=2))
    elif args.command == 'predict-research':
        from src.workflow.research_serving import predict_research
        history=pd.read_csv(args.history,dtype={'SKU_ID':'string'},parse_dates=['WeekStart']) if args.history else None
        with threadpool_limits(limits=2):
            result=predict_research(args.run_dir,args.raw_dir,args.closed_through_week,args.output_dir,history)
        print(f'Saved {len(result)} live research forecasts to {args.output_dir}')
    elif args.command == 'retrain-project':
        from src.workflow.release import retrain_release
        with threadpool_limits(limits=2):
            retrain_release(args.run_dir,args.raw_dir,args.closed_through_week,args.output_dir,args.plan_only,args.if_triggered,args.monitoring_dir)
    elif args.command == "complete-tabm":
        from src.modeling.four_models import complete_tabm
        settings = json.loads(args.config.read_text(encoding="utf-8"))
        baseline = args.baseline_run or Path(json.loads(Path("artifacts/end_to_end/latest.json").read_text(encoding="utf-8"))["run_dir"])
        research = args.research_run
        if not args.baseline_only and research is None and Path("artifacts/missing_weeks/latest.json").exists():
            research = Path(json.loads(Path("artifacts/missing_weeks/latest.json").read_text(encoding="utf-8"))["run_dir"])
        if args.baseline_only:
            research = None
        with threadpool_limits(limits=2):
            complete_tabm(baseline.resolve(), research.resolve() if research else None, args.output_dir.resolve(), settings, args.quick)
    elif args.command == "verify-four-models":
        from src.modeling.four_models import verify_four_models
        print(json.dumps(verify_four_models(args.run_dir), indent=2))
    elif args.command == "experiment":
        from src.workflow.experiments import run_experiments
        settings = json.loads(args.config.read_text(encoding="utf-8"))
        baseline = args.baseline_run or Path(json.loads(Path("artifacts/end_to_end/latest.json").read_text(encoding="utf-8"))["run_dir"])
        with threadpool_limits(limits=settings["threads"]):
            run_experiments(baseline.resolve(), args.output_dir.resolve(), settings, args.quick)
    elif args.command == "verify-experiment":
        from src.workflow.experiments import verify_experiments
        print(json.dumps(verify_experiments(args.run_dir), indent=2))
    elif args.command == "verify":
        from src.serving.verify import verify
        print(json.dumps(verify(args.run_dir), indent=2))
    elif args.command == "predict":
        from src.workflow.serving import history_from_transactions, predict_next
        locked = json.loads((args.run_dir / "models/champion.json").read_text(encoding="utf-8"))
        bundle = joblib.load(args.run_dir / "models" / locked["path"])
        if args.raw_dir:
            if not args.closed_through_week:
                parser.error("--raw-dir requires --closed-through-week YYYY-MM-DD (Monday)")
            from src.data.clean_transactions import find_csv, load_csv
            history, excluded, report = history_from_transactions(
                load_csv(find_csv(args.raw_dir, "SalesOrders")), load_csv(find_csv(args.raw_dir, "SalesOrderLines")),
                start_week=bundle["config"]["start_week"], end_week=args.closed_through_week,
                sku_universe=bundle.get("sku_universe", ()))
            csv_write(excluded, args.output.with_suffix(".excluded.csv"))
            csv_write(report, args.output.with_suffix(".cleaning.csv"))
        else:
            history = pd.read_csv(args.history or args.run_dir / "splits/ground_truth.csv", dtype={"SKU_ID": "string"}, parse_dates=["WeekStart"])
        with threadpool_limits(limits=bundle["config"]["threads"]):
            result = predict_next(history, bundle)
        csv_write(result, args.output)
        print(f"Saved {len(result)} SKU forecasts to {args.output}")
    else:
        from src.workflow.quality import acc_tempo
        m3, m2, m1 = acc_tempo(pd.read_csv(args.evidence))
        for name, frame in [("m3", m3), ("m2", m2), ("m1", m1)]:
            csv_write(frame, args.output_dir / f"acctempo_{name}.csv")
        json_write(args.output_dir / "method.json", {"alpha": .6, "beta": .4, "weights": "equal phases and models",
            "reference": "https://doi.org/10.1016/j.ipm.2026.105175", "scope": "supplied multiclass evidence"})


if __name__ == "__main__":
    main()
