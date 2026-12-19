"""Rerun the pinned station study and save out-of-sample diagnostics without changing fitted models.

Usage: python replay_station.py PATH_TO_REPOSITORY PATH_TO_NOAA_CACHE [--download]
The cache holds 2015.csv ... 2024.csv. --download requests missing annual files.
Use a dedicated cache directory. No raw observations are included in the manuscript bundle.
"""
import os
for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"
import sys
import json
import math
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "derived"
OUT.mkdir(exist_ok=True)
reference = json.loads((HERE / "records/metrics.json").read_text())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("repository", type=Path)
parser.add_argument("cache", type=Path)
parser.add_argument("--download", action="store_true")
args = parser.parse_args()
sys.path.insert(0, str(args.repository.resolve() / "src"))
import run_visibility_study as study

start = time.monotonic()
raw, sources = study.load_station(args.cache, args.download)
if sources != reference["sources"]:
    raise RuntimeError("NOAA source version mismatch. Check file digests in records/metrics.json.")
frame, names = study.frame_with_lags(raw)
assert len(frame) == sum(i["rows"] for i in reference["splits"].values())
base_score = study.score
output = {"station": study.STATION, "source_rows":sum(s["rows"] for s in sources),
          "timestamps": len(frame), "experiments": []}
def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x: compare(x[key],y[key])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y): compare(a,b)
    elif isinstance(x,float):
        assert math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-7),(x,y)
    else: assert x==y,(x,y)
def bootstrap(t,y,preds,days,h,rep=5000):
    # All forecasts for the same origin stay paired within a draw.
    # Group UTC dates into nonoverlapping blocks from the first scored day.
    # Only blocks containing scored origins enter the resampling frame.
    date=pd.DatetimeIndex(t).normalize()
    g=((date-date.min()).days//days).to_numpy()
    _, bid=np.unique(g,return_inverse=True)
    k=int(bid.max()+1)
    weights=np.random.default_rng(20261219+100*h+days).multinomial(k,[1/k]*k,size=rep).astype(float)
    n=weights@np.bincount(bid)
    def aggregate(f):
        return weights@np.bincount(bid,weights=f,minlength=k)/n
    def scores(p):
        e=p-y
        return np.stack([aggregate(np.abs(e)), np.sqrt(aggregate(e**2))])
    tree=scores(preds["tree"][0])-scores(preds["persistence"][0])
    lag=np.mean([scores(l)-scores(c) for l,c in zip(preds["lag"],preds["current"])],axis=0)
    return dict(block_days=days, nonempty_blocks=k, resamples=rep,
        tree_minus_persistence_m=np.quantile(tree,[.025,.975],axis=1).T.tolist(),
        lag_minus_current_m=np.quantile(lag,[.025,.975],axis=1).T.tolist())
for r in reference["experiments"]:
    h=r["horizon_h"]
    target=f"visibility_{h}h_m"
    held=frame[frame.split.eq("test")].dropna(subset=[target,"visibility_m"])
    y=held[target].to_numpy(float)
    t=held.timestamp_utc
    pred=[]
    # In the pinned code, score(y,y) requests empty metric names. Ignore those calls.
    def record(yt,yp):
        if yt is not yp:
            assert np.array_equal(y,yt)
            pred.append(np.maximum(0.,np.asarray(yp).copy()))
        return base_score(yt,yp)
    study.score=record
    try: res=study.run(frame,names,h)
    finally: study.score=base_score
    compare(res,r)
    assert len(pred)==9
    p={"persistence":pred[:1],"ridge":pred[1:2],"tree":pred[2:3],"current":pred[3:6],"lag":pred[6:]}
    for (key,group),name in zip(p.items(),["persistence","ridge_lagged","boosted_lagged","mlp_current","mlp_lagged"]):
        for j,a in enumerate(group):
            expected=r["models"][name]
            target_metric=expected["metrics"] if len(group)==1 else expected["per_seed"][j]
            for field,value in base_score(y,a).items():compare(value,target_metric[field])
    now=(p["persistence"][0]<5000)
    then=(y<5000)
    conf=[]
    for title,mask in [("both_ge5",~now & ~then),("fall_below5",~now & then),
                       ("rise_to5",now & ~then),("both_lt5",now & then),("target_lt5",then),
                       ("target_ge5",~then),("all",np.ones(len(y),dtype=bool))]:
        cat={"group":title,"n":int(mask.sum()),"days":int(t[mask].dt.date.nunique()),"mae":{}}
        for key,arr in p.items():
            if not mask.any(): continue
            vals=[float(np.mean(abs(a[mask]-y[mask]))) for a in arr]
            cat["mae"][key]=[float(np.mean(vals)),float(np.std(vals,ddof=1)) if len(vals)>1 else None]
        conf.append(cat)
    assert sum(c["n"] for c in conf[:4])==len(y)
    entry={"h":h,"diagnostic":conf,
           "unchanged":int((p["persistence"][0]==y).sum()),
           "under_5km_share_abs_error":float(np.abs((p["persistence"][0]-y)[then]).sum()/np.abs(p["persistence"][0]-y).sum()),
           "bootstrap":[bootstrap(t,y,p,d,h) for d in (1,7,14)]}
    output["experiments"].append(entry)
    print("Matched all station metrics at", h, "hours", flush=True)
    (OUT/"station_diagnostics.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
print("Seconds for diagnostic rerun:",round(time.monotonic()-start,1))
