"""Package the sealed Run A release without retraining."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'demo/results/flow_demo_run_a'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    lineage = json.loads((ROOT/'artifacts/reproducibility/reports/run_A/manifest.json').read_text(encoding='utf-8'))
    ids = lineage['run_ids']
    if DEST.exists():
        raise RuntimeError('Staging destination already exists')
    DEST.mkdir(parents=True)
    def copy(src, rel):
        target = DEST/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
    verified = {}
    for kind in ['end_to_end', 'four_models', 'missing_weeks', 'completed_project']:
        source = ROOT/'artifacts'/kind/ids[kind]
        verified[kind] = json.loads((source/'verification.json').read_text(encoding='utf-8'))['status']
        assert verified[kind] == 'passed', kind
        manifest = json.loads((source/'manifest.json').read_text(encoding='utf-8'))
        if kind == 'completed_project':
            for rel, expected in manifest['output_hashes'].items():
                assert digest(source/rel) == expected, rel
        for f in source.rglob('*'):
            if not f.is_file(): continue
            rel = f.relative_to(source)
            # No raw snapshot, lakehouse or redundant warehouse copy is needed.
            if rel.parts[0] in ['source_snapshot','lakehouse','gold','live_demo']: continue
            if f.suffix not in ['.json','.csv','.md','.png','.parquet','.joblib']: continue
            if f.suffix == '.joblib' and kind != 'completed_project': continue
            if f.suffix == '.parquet' and not (kind == 'completed_project' and rel.parts[0] == 'context'): continue
            copy(f, Path('artifacts')/kind/ids[kind]/rel)
    release = ROOT/'artifacts/completed_project'/ids['completed_project']
    for f in (release/'serve').glob('*.csv'):
        copy(f, Path('data/serve/current/tables')/f.name)
    for f in (release/'models').iterdir():
        copy(f, Path('data/serve/current/model')/f.name)
    meta = dict(status='ready', release_run_id=ids['completed_project'], baseline_run_id=ids['end_to_end'], selected_family='HGB', selection_rule='six-origin pre-Test stability', model_file='RECOVERED.joblib', verification='passed')
    (DEST/'data/serve/current/manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    stability = ROOT/'artifacts/reproducibility/reports/run_A/stability'
    for f in stability.iterdir():
        if f.is_file(): copy(f, Path('stability')/f.name)
    (DEST/'README.md').write_text('# Frozen Run A demo\n\nRelease '+ids['completed_project']+'; seed 317. Model and inference context are copied unchanged from the verified release. Upload seven source CSVs in the app for inference. No retraining is required.\n',encoding='utf-8')
    result = dict(bundle_id='run-A-demo', source_runs=ids, verification=verified, source_commit=lineage['source_commit'], files={str(f.relative_to(DEST)).replace('\\','/'):digest(f) for f in DEST.rglob('*') if f.is_file()})
    (DEST/'manifest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Packaged',len(result['files']),'files into',DEST)

if __name__ == '__main__': main()
