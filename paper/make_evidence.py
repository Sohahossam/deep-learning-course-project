"""Build LaTeX result tables and coverage directly from the experiment outputs."""
import csv
import json
from pathlib import Path

here=Path(__file__).resolve().parent
out=here.parent/'results'/'noaa_study'
with (out/'table.csv').open() as f:
    rows=list(csv.DictReader(f))
runs=json.loads((out/'metrics.json').read_text())
by={(r['horizon_h'],r['model']):r for r in rows}
labels={'persistence':'Persistence','ridge_lagged':'Ridge + lags','boosted_lagged':'Boosted trees + lags',
        'mlp_current':'MLP current only','mlp_lagged':'MLP + lags'}

def show(row, metric, sd):
    val=float(row[metric])
    return f"${val:.0f}\\pm{float(row[sd]):.0f}$" if row[sd] else f'{val:.0f}'

lines=[r'\begin{table}[ht]',r'\centering',r'\small',r'\begin{tabular}{llrrr}',r'\toprule',
       r'Horizon & Method & MAE & RMSE & MAE below 5 km \\',r'\midrule']
for h in ('1','3','6'):
    for i,(m,l) in enumerate(labels.items()):
        r=by[h,m]
        entries=[f'{h} h' if i==0 else '',l,show(r,'MAE_m','seed_SD_m'),
                 show(r,'RMSE_m','RMSE_seed_SD_m'),show(r,'MAE_under_5km_m','under_5km_seed_SD_m')]
        lines.append(' & '.join(entries)+r' \\')
    if h!='6':
        lines.append(r'\addlinespace')
lines += [r'\bottomrule',r'\end{tabular}',
          r'\caption{Held-out errors in metres. Lower is better. MLP entries show mean and sample standard deviation across three seeds; other methods are deterministic.}',
          r'\label{tab:results}',r'\end{table}']
(here/'results_table.tex').write_text('\n'.join(lines)+'\n')
s=runs['splits']
hs=runs['experiments']
n='/'.join(f'{h["counts"]["test"]:,}' for h in hs)
low='/'.join(str(h['test_under_5km']) for h in hs)
verylow='/'.join(str(h['test_under_1km']) for h in hs)
coverage=(f'Training, validation, and test contain {s["train"]["rows"]:,}, {s["validation"]["rows"]:,}, '
          f'and {s["test"]["rows"]:,} timestamps before eligibility filtering. The held-out partition begins '
          f'on {s["test"]["first"][:10]}; the last scored origin is {max(h["test_end"] for h in hs)[:10]}. '
          f'The eligible test counts for 1/3/6 hours are {n}; {low} targets are below 5 km and {verylow} below 1 km. '
           'The complete-case rule also requires the row-shift candidate to have the exact target time, so irregular sequences can be excluded.')
(here/'coverage.tex').write_text(coverage+'\n')
winners = []
for h in ('1','3','6'):
    c=[r for r in rows if r['horizon_h']==h]
    winners.append((min(c,key=lambda r:float(r['MAE_m']))['model'],min(c,key=lambda r:float(r['RMSE_m']))['model']))
assert all(p=='persistence' and b=='boosted_lagged' for p,b in winners), 'Update narrative if data/results change.'
(here/'abstract_results.tex').write_text('Persistence had the lowest overall MAE at all horizons and boosted trees had the lowest RMSE. Adding history reduced MLP error on the lower-visibility subset, but did not consistently improve overall MAE. The findings support keeping simple baselines and reporting regime-specific results.\n')
pl=by['6','persistence']; ml=by['6','mlp_lagged']; cur=by['6','mlp_current']; bst=by['6','boosted_lagged']
p=(f'Table~\\ref{{tab:results}} shows that persistence wins overall MAE at every horizon, while boosted trees win RMSE throughout. '
   f'At 6 hours, persistence had an MAE of {float(pl["MAE_m"]):.0f} m, against {float(ml["MAE_m"]):.0f} m for the lagged MLP and {float(bst["MAE_m"]):.0f} m for boosted trees. '
   'RMSE penalizes larger errors more heavily, so these rankings need not agree. Figure~\\ref{fig:mae} shows the shift in ranking in the lower-visibility subset.\n\n'
   f'Adding station history reduced MLP subset MAE at all horizons. At 6 hours it fell from {float(cur["MAE_under_5km_m"]):.0f} m to {float(ml["MAE_under_5km_m"]):.0f} m across {pl["n_under_5km"]} eligible cases, while boosted trees achieved {float(bst["MAE_under_5km_m"]):.0f} m. '
   'At 1 hour the same MLP ablation worsened overall MAE. Forecasts therefore need to be judged against the loss and weather regime that matter to their intended use. The neural model did not establish a clear overall advantage over the simpler comparators.\n')
(here/'analysis.tex').write_text(p)
