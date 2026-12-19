"""Check pinned inputs and report actual coverage after filtering. No network required.
python check_inputs.py PATH_TO_REPOSITORY PATH_TO_NOAA_CACHE PATH_TO_SEQUENCE_CSV_DIR
"""
from pathlib import Path
import json, hashlib, sys
import numpy as np
import pandas as pd

repo,cache,sequence=map(Path,sys.argv[1:4])
sys.path.insert(0,str(repo.resolve()/"src"))
from fetch_sequence_inputs import FILES
from run_visibility_study import frame_with_lags,STATION_FEATURES
from prepare_visibility_data import load_isd

root=Path(__file__).resolve().parent
for name,digest in FILES.items():
    assert hashlib.sha256((sequence/name).read_bytes()).hexdigest()==digest
a=pd.read_csv(sequence/'visibility_hourly.csv',parse_dates=['timestamp_utc'])
a=a.loc[a.timestamp_utc>=pd.Timestamp('2015-01-01',tz='UTC')].sort_values('timestamp_utc')
wave=pd.read_csv(sequence/'waverys_hourly.csv',parse_dates=['timestamp_utc'])
station=load_isd(cache)
assert not a.timestamp_utc.duplicated().any() and not wave.timestamp_utc.duplicated().any()
def coverage(frame):
    return {k:dict(rows=len(g),first=str(g.timestamp_utc.min()),last=str(g.timestamp_utc.max()))
            for k,g in frame.groupby('split')}
def paired_dates(frame):
    out={}
    for h in [1,3,6]:
        col='visibility_%dh_m'%h
        tested=frame.loc[frame.split=='test'].dropna(subset=['visibility_m',col])
        out[h]={'n':len(tested),'target_lt5000':int((tested[col]<5000).sum()),
                'unchanged':int((tested[col]==tested.visibility_m).sum()),
                'common_target_values':tested[col].value_counts().head(6).to_dict(),
                'current_top':tested.visibility_m.value_counts().head(6).to_dict(),
                'target_9900_to_10000':int(tested[col].between(9900,10000).sum())}
    return out
f,names=frame_with_lags(station)
t=wave.timestamp_utc
assert (t.diff().dropna()==pd.Timedelta(hours=3)).all()
wave['split']=np.where(np.arange(len(t))<int(.7*len(t)),'train',np.where(np.arange(len(t))<int(.85*len(t)),'validation','test'))
result=dict(station=coverage(f),station_coverage=paired_dates(f),
            station_missing=station[STATION_FEATURES].isna().mean().to_dict(),
            visibility_sequence=coverage(a),wave=coverage(wave),
            sequences_era5_missing=a[['temperature_c','dew_point_c','dew_point_depression_c','pressure_hpa','cloud_fraction','era5_wind_speed_mps']].isna().mean().to_dict())
print(json.dumps(result,indent=2))
(root/'derived/input_audit.json').write_text(json.dumps(result,indent=2)+'\n')
