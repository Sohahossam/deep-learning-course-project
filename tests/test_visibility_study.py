import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run_visibility_study import STATION_FEATURES, frame_with_lags, run


def fixture(n=420):
    times=pd.date_range('2020-01-01',periods=n,freq='h',tz='UTC')
    rng=np.random.default_rng(11)
    f=pd.DataFrame({'timestamp_utc':times})
    for i,c in enumerate(STATION_FEATURES):
        f[c]=i+3000+900*np.sin(np.arange(n)/8)+rng.normal(0,70,n)
    return f


class StudyTests(unittest.TestCase):
    def test_future_target_cannot_cross_split(self):
        g,_=frame_with_lags(fixture())
        for _,g0 in g.groupby('split'):
            self.assertTrue(g0.tail(6).visibility_6h_m.isna().all())

    def test_lag_is_exact_and_past_only(self):
        f=fixture(30).drop(index=[4])
        g,_=frame_with_lags(f)
        t=f.timestamp_utc.iloc[4]
        row=g.loc[g.timestamp_utc.eq(t)].iloc[0]
        self.assertTrue(np.isnan(row.visibility_m_lag1))
        self.assertEqual(row.visibility_m_lag2,f.loc[3,'visibility_m'])
        self.assertTrue(np.isnan(g.iloc[0].visibility_m_lag1))

    def test_smoke_same_heldout_counts(self):
        f,features=frame_with_lags(fixture())
        r=run(f,features,1,seeds=(17,42))
        self.assertGreater(r['counts']['test'],0)
        self.assertEqual(set(r['models']),{'persistence','ridge_lagged','boosted_lagged','mlp_current','mlp_lagged'})
        self.assertEqual([e['seed'] for e in r['models']['mlp_lagged']['per_seed']],[17,42])
        for m in r['models'].values():
            value=m['metrics']['MAE_m'] if 'metrics' in m else m['summary']['MAE_m']['mean']
            self.assertTrue(np.isfinite(value))

if __name__=='__main__':
    unittest.main()
