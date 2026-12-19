"""Reproduce the NOAA-only Alexandria visibility benchmark."""
import argparse
import copy
import csv
import hashlib
import json
import platform
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline_visibility import STATION_FEATURES
from prepare_visibility_data import build_targets, chronological_splits, load_isd

YEARS = tuple(range(2015, 2025))
SEEDS = (17, 42, 73)
ROOT = 'https://noaa-global-hourly-pds.s3.amazonaws.com'
STATION = '62318099999'
LAGS = (1, 2, 3, 6, 12)


def load_station(cache, fetch):
    cache.mkdir(parents=True, exist_ok=True)
    paths, sources = [], []
    cols = ['STATION', 'DATE', 'VIS', 'TMP', 'DEW', 'SLP', 'WND', 'REPORT_TYPE']
    for year in YEARS:
        url = f'{ROOT}/{year}/{STATION}.csv'
        p = cache / f'{year}.csv'
        if not p.exists():
            if not fetch:
                raise FileNotFoundError(f'{p} missing; use --download')
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = response.read()
            p.write_bytes(payload)
        rows = pd.read_csv(p, usecols=cols, dtype=str)
        if rows.empty or not rows.STATION.eq(STATION).all() or not rows.DATE.str.startswith(str(year)).all():
            raise ValueError(f'Unexpected station or year in {p}')
        paths.append(rows)
        sources.append({'url': url, 'rows': len(rows),
                        'sha256': hashlib.sha256(p.read_bytes()).hexdigest()})
    # Reuse the course project's station parser and exact-timestamp aggregation.
    pd.concat(paths, ignore_index=True).to_csv(cache / f'{STATION}.csv', index=False)
    return load_isd(cache), sources


def frame_with_lags(raw):
    frame = build_targets(chronological_splits(raw))
    past = frame.set_index('timestamp_utc')
    features = list(STATION_FEATURES)
    for lag in LAGS:
        keys = frame.timestamp_utc - pd.Timedelta(hours=lag)
        # Exact clock-time lookup, never interpolate from the future.
        for name in STATION_FEATURES:
            alias = f'{name}_lag{lag}'
            frame[alias] = past[name].reindex(keys).to_numpy()
            features.append(alias)
    return frame, features


def ma(y, p):
    return float(np.abs(y - p).mean())


def score(y, pred):
    pred = np.maximum(0., pred)
    err = y - pred
    low = y < 5000
    return {'MAE_m': ma(y, pred), 'RMSE_m': float(np.sqrt(np.square(err).mean())),
            'MAE_under_5km_m': ma(y[low], pred[low]) if low.any() else None}


def dense(x, y, xv, yv, xt, seed):
    pp = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    x, xv, xt = pp.fit_transform(x), pp.transform(xv), pp.transform(xt)
    m, sd = y.mean(), max(1., y.std())
    model = MLPRegressor(hidden_layer_sizes=(64, 32, 16), alpha=.01,
                         batch_size=256, random_state=seed)
    best, best_loss, stale = None, np.inf, 0
    for _ in range(45):
        model.partial_fit(x, (y-m)/sd)
        loss = ma(yv, np.maximum(0, model.predict(xv)*sd+m))
        if loss + 0.01 < best_loss:
            best, best_loss, stale = copy.deepcopy(model), loss, 0
        else:
            stale += 1
            if stale >= 6:
                break
    return np.maximum(0, best.predict(xt)*sd+m)


def run(frame, temporal, horizon, seeds=SEEDS):
    target = f'visibility_{horizon}h_m'
    eligible = frame.dropna(subset=[target, 'visibility_m'])
    train, val, test = [eligible.loc[eligible.split.eq(s)] for s in ('train','validation','test')]
    if min(map(len, (train,val,test))) < 2:
        raise ValueError(f'Insufficient split data at horizon {horizon}')
    y, yv, yt = (f[target].to_numpy(float) for f in (train,val,test))
    out = {'horizon_h': horizon, 'counts': {name: len(f) for name,f in
           zip(('train','validation','test'),(train,val,test))},
           'test_under_1km': int((yt<1000).sum()), 'test_under_5km': int((yt<5000).sum()),
           'test_start':test.timestamp_utc.min().isoformat(), 'test_end':test.timestamp_utc.max().isoformat(),
           'models': {}}
    models=out['models']
    models['persistence']={'metrics':score(yt,test.visibility_m.to_numpy(float))}
    x,xv,xt=(f[temporal] for f in (train,val,test))
    best = None
    for alpha in (.1, 10., 100.):
        model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=alpha)).fit(x,y)
        candidate=(ma(yv,np.maximum(0,model.predict(xv))),alpha,model)
        if best is None or candidate[0]<best[0]:
            best=candidate
    models['ridge_lagged']={'alpha':best[1],'metrics':score(yt,best[2].predict(xt))}
    best = None
    for leaves in (15,31,63):
        model=HistGradientBoostingRegressor(max_leaf_nodes=leaves,max_iter=110,
                                           early_stopping=False,random_state=42).fit(x,y)
        candidate=(ma(yv,np.maximum(0,model.predict(xv))),leaves,model)
        if best is None or candidate[0]<best[0]:
            best=candidate
    models['boosted_lagged']={'leaves':best[1],'metrics':score(yt,best[2].predict(xt))}
    for name,cols in [('mlp_current',STATION_FEATURES),('mlp_lagged',temporal)]:
        runs=[]
        for seed in seeds:
            pred=dense(train[cols],y,val[cols],yv,test[cols],seed)
            runs.append({'seed':seed,**score(yt,pred)})
        summary={}
        for metric in score(yt, yt):
            values=[r[metric] for r in runs if r[metric] is not None]
            summary[metric]={'mean':float(np.mean(values)),'sd':float(np.std(values,ddof=1)) if len(values)>1 else None} if values else None
        models[name]={'per_seed':runs,'summary':summary}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=Path('data/raw/noaa_study'))
    p.add_argument('--output', type=Path, default=Path('results/noaa_study'))
    p.add_argument('--download',action='store_true')
    args=p.parse_args()
    raw, sources=load_station(args.cache,args.download)
    frame, features=frame_with_lags(raw)
    report={'station':STATION,'sources':sources,'seeds':SEEDS,
            'versions':{'python':platform.python_version(),'pandas':pd.__version__,
                        'numpy':np.__version__,'scikit-learn':sklearn.__version__},
            'splits':{s:{'first':g.timestamp_utc.min().isoformat(),
                         'last':g.timestamp_utc.max().isoformat(),'rows':len(g)}
                      for s,g in frame.groupby('split')},
            'experiments':[]}
    args.output.mkdir(parents=True,exist_ok=True)
    for h in (1,3,6):
        report['experiments'].append(run(frame,features,h))
        print(f'{h}h complete',flush=True)
    (args.output/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (args.output/'table.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(['horizon_h','model','MAE_m','seed_SD_m','RMSE_m','RMSE_seed_SD_m','MAE_under_5km_m','under_5km_seed_SD_m','n_test','n_under_5km'])
        for h in report['experiments']:
            for name, m in h['models'].items():
                values=[]
                for k in ('MAE_m','RMSE_m','MAE_under_5km_m'):
                    if 'metrics' in m: values.extend((m['metrics'][k],None))
                    else:
                        item=m['summary'][k] or {}
                        values.extend((item.get('mean'),item.get('sd')))
                writer.writerow([h['horizon_h'],name,*values,h['counts']['test'],h['test_under_5km']])

if __name__=='__main__':
    main()
