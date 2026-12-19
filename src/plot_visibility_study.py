"""Render the benchmark figure directly from the saved experiment table."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--results',type=Path,default=Path('results/noaa_study'))
a=p.parse_args()
df=pd.read_csv(a.results/'table.csv')
labels={'persistence':'Persistence','ridge_lagged':'Ridge + lags','boosted_lagged':'Boosted trees + lags',
        'mlp_current':'Deep MLP, current only','mlp_lagged':'Deep MLP + lags'}
colors=['#556776','#367f9e','#075c43','#e38b52','#8f4263']
fig,axes=plt.subplots(1,2,figsize=(9.1,3.9),layout='constrained',sharex=True)
for ax,y,err,title in zip(axes,
     ('MAE_m','MAE_under_5km_m'),('seed_SD_m','under_5km_seed_SD_m'),
     ('All held-out hours','Target visibility below 5 km')):
    for i,(model,label) in enumerate(labels.items()):
        z=df[df.model.eq(model)].sort_values('horizon_h')
        ax.errorbar(np.arange(len(z))+(i-2)*.055,z[y]/1000,yerr=z[err].fillna(0)/1000,
                    label=label,fmt='o-',lw=1.4,capsize=2,color=colors[i])
    ax.set(title=title,xlabel='Forecast horizon (hours)',ylabel='Mean absolute error (km)')
    ax.set_xticks(range(3),[1,3,6])
    ax.grid(axis='y',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
axes[0].legend(frameon=False,fontsize=8)
fig.savefig(a.results/'visibility_mae.pdf',bbox_inches='tight')
fig.savefig(a.results/'visibility_mae.png',dpi=180,bbox_inches='tight')
