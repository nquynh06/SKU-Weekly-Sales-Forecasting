"""Reload locked experiment outputs. Trusted local artifacts ONLY (pickle executes code)."""
from pathlib import Path
import hashlib,json
import numpy as np
import joblib
import sklearn


def predict_component(path,features):
 path=Path(path)
 bundle=path.parent/'serving_bundle.json'
 if bundle.is_file():
  descriptor=json.loads(bundle.read_text())
  entry=next((row for row in descriptor['files'] if row['name']==path.name),None)
  if entry is None or hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
   raise ValueError('Artifact does not match the trusted bundle manifest')
 artifact=joblib.load(path)
 if artifact.get('versions',{}).get('scikit-learn',sklearn.__version__)!=sklearn.__version__:
  raise ValueError('Artifact sklearn version differs; use original environment or retrain')
 missing=set(artifact['columns'])-set(features.columns)
 if missing:raise ValueError(f'Missing feature columns: {sorted(missing)}')
 values=artifact['model'].predict(features[artifact['columns']])
 if artifact['spec'].get('log_target'):values=np.expm1(values)
 return np.maximum(0,values)


def predict_locked(folder,features,name):
 folder=Path(folder)
 locked=json.loads((folder/'locked_selection.json').read_text())
 if name=='MA3':return features.mean_3.to_numpy(float)
 if name=='naive':return features.lag_1.to_numpy(float)
 rf=locked['selected_by_validation']['RF']
 if name=='RF_bias_calibrated':return predict_component(folder/f'{rf}.joblib',features)*locked['rf_bias_factor']
 if name=='validation_selected_blend':
  weight=locked['blend']['rf_weight'];other=locked['blend']['other']
  return weight*predict_component(folder/f'{rf}.joblib',features)+(1-weight)*predict_component(folder/f'{other}.joblib',features)
 return predict_component(folder/f'{name}.joblib',features)


def write_bundle_manifest(folder):
 folder=Path(folder)
 files=[folder/'locked_selection.json',*sorted(folder.glob('*.joblib'))]
 descriptor={'contract':'positive_only_rf_improvement_v1','warning':'Trusted joblib files only; no finalized ground-truth/zero-week claim',
  'rules':'serve_saved.predict_locked applies inverse-log, nonnegative clip, locked bias and blend rules',
  'files':[{'name':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size} for path in files]}
 (folder/'serving_bundle.json').write_text(json.dumps(descriptor,indent=2))
 return descriptor
