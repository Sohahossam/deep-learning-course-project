"""Refit each validation-selected tree with three seeds. No reselection on test data."""
from pathlib import Path
import sys,json
import numpy as np
from run_visibility_study import load_station,frame_with_lags,HistGradientBoostingRegressor,score

def main():
    raw,_=load_station(Path(sys.argv[1]),False)
    df,cols=frame_with_lags(raw)
    records=Path('paper/analysis/records')
    result={}
    for ex in json.loads((records/'metrics.json').read_text())['experiments']:
        h=ex['horizon_h']
        m=ex['models']['boosted_lagged']
        col=f'visibility_{h}h_m'
        cases=df.dropna(subset=[col,'visibility_m'])
        train=cases[cases.split=='train']
        test=cases[cases.split=='test']
        predictions=[]
        result[h]={}
        for seed in [17,42,73]:
            tree=HistGradientBoostingRegressor(max_leaf_nodes=m['leaves'],max_iter=110,early_stopping=False,random_state=seed)
            tree.fit(train[cols],train[col].to_numpy(float))
            y=tree.predict(test[cols])
            predictions.append(y)
            result[h][seed]=score(test[col].to_numpy(float),y)
        result[h]['max_prediction_range_m']=float(np.ptp(predictions,axis=0).max())
        if result[h][42]!=m['metrics']: raise ValueError('Reference mismatch')
    print(json.dumps(result,indent=2))
    (records/'tree_seeds.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
