"""Summarize the three seed runs and generate the paper's sequence tables."""
import csv
import json
import statistics as st
from pathlib import Path

here=Path(__file__).resolve().parent
out=here.parent/'results'/'sequence'
seeds=(17,42,73)
runs=[json.loads((out/f'seed_{sd}.json').read_text()) for sd in seeds]
assert [r['method']['seed'] for r in runs]==list(seeds)
assert all(r['method']['epochs']==8 and r['method']['tasks']=='both' for r in runs)
models=('lstm','gru')

def stats(values):
    return {'mean':st.mean(values),'sample_sd':st.stdev(values)}

def row_with_metrics(task,h,model,n,events,metrics):
    row={'task':task,'horizon_h':h,'model':model,'test_rows':n,'test_events':events}
    for k,v in metrics.items():
        row[k]=stats(v) if model!='persistence' else {'mean':v[0],'sample_sd':None}
        if model=='persistence':
            assert len(set(v))==1, (task,h,k,v)
    return row

rows=[]
for h in (1,3,6):
    groups=[r['visibility'][str(h)] for r in runs]
    for model in (*models,'persistence'):
        data=[g['models'][model if model!='persistence' else 'gru'] for g in groups]
        n={q['low_visibility']['test_samples'] for q in data}
        ev={q['low_visibility']['test_events'] for q in data}
        assert len(n)==len(ev)==1
        if model=='persistence':
            vals={k:[q['visibility']['persistence'][k] for q in data] for k in ('MAE_m','RMSE_m')}
            vals['low_F1']=[q['low_visibility']['persistence_F1'] for q in data]
        else:
            vals={k:[q['visibility'][k] for q in data] for k in ('MAE_m','RMSE_m')}
            vals['low_F1']=[q['low_visibility']['F1'] for q in data]
            vals['Brier']=[q['low_visibility']['Brier'] for q in data]
        rows.append(row_with_metrics('visibility',h,model,n.pop(),ev.pop(),vals))
for h in (3,6):
    counts={r['waves']['samples']['test'] for r in runs}
    assert len(counts)==1
    for model in (*models,'persistence'):
        data=[r['waves']['models'][model if model!='persistence' else 'gru']['horizons'][f'{h}h'] for r in runs]
        if model=='persistence':
            vals={k:[q['persistence'][key] for q in data] for k,key in [
                ('Hs_MAE_m','significant_wave_height_MAE_m'),
                ('Tm02_MAE_s','mean_wave_period_MAE_s'),
                ('direction_circular_MAE_deg','wind_wave_direction_circular_MAE_deg')]}
        else:
            vals={'Hs_MAE_m':[q['significant_wave_height']['MAE_m'] for q in data],
                  'Tm02_MAE_s':[q['mean_wave_period']['MAE_s'] for q in data],
                  'direction_circular_MAE_deg':[q['wind_wave_direction']['circular_MAE_deg'] for q in data]}
        rows.append(row_with_metrics('waves',h,model,next(iter(counts)),None,vals))

(out/'summary.json').write_text(json.dumps({'seeds':seeds,'rows':rows},indent=2,allow_nan=False)+'\n')
by={(r['task'],r['horizon_h'],r['model']):r for r in rows}

def val(r,k,d):
    r=r[k]
    mu=f"{r['mean']:.{d}f}"
    sd=r['sample_sd']
    return mu if sd is None else rf"${mu}\pm{sd:.{d}f}$"

parts=[]
for task,hs,fields,header,caption in (
    ('visibility',(1,3,6),(('MAE_m',0),('RMSE_m',0),('low_F1',2)),
     r'Horizon & Method & MAE (m) & RMSE (m) & Low-vis. F1 \\',
     'Sequence visibility results, with mean and sample SD for three seeds. F1 is for observed distances below 1,000 m, not confirmed fog.'),
    ('waves',(3,6),(('Hs_MAE_m',3),('Tm02_MAE_s',3),('direction_circular_MAE_deg',1)),
     r'Horizon & Method & Hs (m) & Tm02 (s) & Circle (deg.) \\',
     'Sequence wave MAE for height and period, with circular MAE for direction. Mean and sample SD for three seeds.')):
    parts+= [r'\begin{table}[htbp]',r'\centering\footnotesize',
             rf'\caption{{{caption}}}',rf'\label{{tab:sequence-{task}}}',
             r'\begin{tabular}{llrrr}',r'\toprule',header,r'\midrule']
    for h in hs:
        for i,m in enumerate(('persistence','lstm','gru')):
            r=by[task,h,m]
            parts.append(' & '.join([f'{h} h' if i==0 else '',m.upper() if i else 'Persistence',
                                    *(val(r,k,d) for k,d in fields)])+r' \\')
        if h!=hs[-1]:
            parts.append(r'\addlinespace')
    parts += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
(here/'sequence_tables.tex').write_text('\n'.join(parts)+'\n')

v6=by['visibility',6,'persistence']
best6=min((by['visibility',6,m] for m in models),key=lambda r:r['MAE_m']['mean'])
n='/'.join(str(by['visibility',h,'persistence']['test_rows']) for h in (1,3,6))
events='/'.join(str(by['visibility',h,'persistence']['test_events']) for h in (1,3,6))
win=sum(by['visibility',h,'persistence']['MAE_m']['mean']<=min(by['visibility',h,m]['MAE_m']['mean'] for m in models) for h in (1,3,6))
winterms=[]
for h in (3,6):
    for k,label in [('Hs_MAE_m','height'),('Tm02_MAE_s','period'),('direction_circular_MAE_deg','direction')]:
        winner=min(('persistence','lstm','gru'),key=lambda m:by['waves',h,m][k]['mean'])
        if winner!='persistence':
            winterms.append(f'{h} h {label} ({winner.upper()})')
wsummary=(', '.join(winterms) if winterms else 'none')
x=(f'On the common sequence visibility cohort, persistence had the lowest MAE at {win} of 3 horizons. At 6 hours '
   f'it achieved {v6["MAE_m"]["mean"]:.0f} m; the lower-error recurrent model, {best6["model"].upper()}, achieved '
   f'{best6["MAE_m"]["mean"]:.0f} m. The scored test sizes were {n} and the below-1-km event counts were {events}. '
   'The event metric is therefore descriptive rather than evidence of robust fog classification. The wave outputs are '
   f'evaluated on {by["waves",3,"persistence"]["test_rows"]:,} shared test windows. The cases where a recurrent mean '
   f'error was smaller than persistence are: {wsummary}. See Table~\\ref{{tab:sequence-waves}} for error sizes and seed spread. '
   'We did not perform a significance test and do not treat these outcomes as evidence of a deployed predictor.\n')
(here/'sequence_analysis.tex').write_text(x)
