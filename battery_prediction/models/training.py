"""Group-disjoint holdout, training-only CV and explicit artifact metadata."""
from pathlib import Path
import hashlib, json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from battery_prediction.features.engineering import INPUTS, TARGETS, build_preprocessor, engineer

SCHEMA_VERSION = 2

def load_data(path):
    df = pd.read_csv(path)
    required = INPUTS + TARGETS + ['cycle_id']
    missing = set(required)-set(df.columns)
    if missing:
        raise ValueError(f'Missing columns {sorted(missing)}. Regenerate telemetry with the updated generator.')
    if df[required].isna().any().any():
        raise ValueError('Missing telemetry values')
    numeric = [c for c in INPUTS+TARGETS if c != 'load_state']
    if not np.isfinite(df[numeric].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite telemetry values')
    if not (df.soc.between(0,1).all() and (df.current>=.03).all() and (df.capacity_mah>0).all()):
        raise ValueError('Invalid state of charge, current, or capacity')
    return df

def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def split_groups(df, seed=42):
    if df.cycle_id.nunique() < 5:
        raise ValueError('Need at least five discharge groups; generate more data (e.g. --n 1000).')
    tr, te = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(df, groups=df.cycle_id))
    return tr, te

def candidates(seed):
    from xgboost import XGBRegressor
    return {
        'linear': (LinearRegression(), {}),
        'rf': (RandomForestRegressor(random_state=seed,n_jobs=1), {'est__n_estimators':[50,100], 'est__max_depth':[None,8]}),
        'xgb': (XGBRegressor(random_state=seed,n_jobs=1,objective='reg:squarederror',verbosity=0), {'est__n_estimators':[50,100], 'est__max_depth':[3,5]})
    }

def train(data='data/telemetry.csv', out='models', seed=42):
    df = load_data(data); tr, te = split_groups(df,seed)
    training = df.iloc[tr]
    directory = Path(out); directory.mkdir(parents=True,exist_ok=True)
    meta = {'schema_version': SCHEMA_VERSION, 'dataset_sha256':fingerprint(data), 'seed':seed,
            'train_groups':sorted(df.iloc[tr].cycle_id.unique().tolist()),
            'test_groups':sorted(df.iloc[te].cycle_id.unique().tolist()),
            'inputs':INPUTS, 'targets':{}, 'selection_metric':'group_cv_rmse'}
    for target in TARGETS:
        records = {}
        for name,(estimator,grid) in candidates(seed).items():
            pipe = Pipeline([('pre',build_preprocessor()),('est',estimator)])
            search = GridSearchCV(pipe,grid,cv=GroupKFold(n_splits=3), scoring='neg_root_mean_squared_error', n_jobs=1,error_score='raise')
            search.fit(training[INPUTS],training[target],groups=training.cycle_id)
            file = f'{name}_{target}.joblib'
            joblib.dump(search.best_estimator_,directory/file)
            records[name] = {'file':file,'cv_rmse':float(-search.best_score_),'parameters':search.best_params_}
        best = min(records,key=lambda k:records[k]['cv_rmse'])
        meta['targets'][target] = {'best':best,'candidates':records}
    (directory/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return meta

def read_metadata(directory):
    meta = json.loads((Path(directory)/'metadata.json').read_text(encoding='utf-8'))
    if meta.get('schema_version') != SCHEMA_VERSION or meta.get('inputs') != INPUTS:
        raise ValueError('Incompatible model artifacts; retrain using the updated CLI.')
    return meta

def selected_models(directory):
    meta = read_metadata(directory)
    return {target: (entry['best'], joblib.load(Path(directory)/entry['candidates'][entry['best']]['file'])) for target,entry in meta['targets'].items()}

def evaluate(data='data/telemetry.csv', models='models', out='results/metrics/metrics.csv'):
    df = load_data(data); meta = read_metadata(models)
    if fingerprint(data) != meta['dataset_sha256']:
        raise ValueError('Dataset differs from training manifest; use the original CSV or retrain.')
    train_groups, test_groups = set(meta['train_groups']),set(meta['test_groups'])
    if train_groups & test_groups or train_groups | test_groups != set(df.cycle_id):
        raise ValueError('Invalid group split in metadata')
    test = df[df.cycle_id.isin(test_groups)]
    baseline = engineer(test[INPUTS]); rows=[]
    for target,entry in meta['targets'].items():
        preds = {'physics':baseline['power_inst' if target=='power' else 'runtime_physics']}
        for name,record in entry['candidates'].items():
            model = joblib.load(Path(models)/record['file'])
            preds[name] = np.maximum(0,model.predict(test[INPUTS]))
        for name,pred in preds.items():
            y=test[target]
            rows.append(dict(target=target,model=name,selected=name==entry['best'],n=len(y),
                             mae=mean_absolute_error(y,pred),rmse=np.sqrt(mean_squared_error(y,pred)),r2=r2_score(y,pred)))
    metrics=pd.DataFrame(rows); path=Path(out); path.parent.mkdir(parents=True,exist_ok=True)
    metrics.to_csv(path,index=False)
    return metrics
