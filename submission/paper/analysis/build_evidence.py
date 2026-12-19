"""Recompute all reported model aggregates, LaTeX table bodies and vector figures.

Run with Python 3.12, numpy 2.3.5 and matplotlib 3.10.8. No network or raw files needed.
Use replay_station.py first if regenerating the post hoc station diagnostics.
"""
import csv,json,statistics as stat,math
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
HERE=Path(__file__).resolve().parent
R=HERE/"records"
D=HERE/"derived"
T=HERE.parent/"tables"
F=HERE.parent/"figures"
for folder in (D,T,F):folder.mkdir(exist_ok=True)
def load(f):return json.loads(f.read_text())
def check(x,y):
    assert math.isclose(x,y,rel_tol=1.e-10,abs_tol=1.e-10),(x,y)
def estimate(nums):
    return stat.mean(nums),stat.stdev(nums) if len(nums)>1 else None
def latex(pair,prec=0,bold=False):
    v,s=pair
    v=f"{v:,.{prec}f}".replace(",",r"{,}")
    b=(r"\mathbf{"+v+"}") if bold else v
    if s is not None:b+=r"\,\pm\,"+f"{s:.{prec}f}"
    return "$"+b+"$"
def addrow(buf,cols):buf.append(" & ".join(cols)+r" \\")
def gap(buf):buf.append(r"\midrule[.22pt]")
def render(name,buf):(T/name).write_text("\n".join(buf)+"\n")
S=load(R/"metrics.json")
B=load(D/"station_diagnostics.json")["experiments"]
A=load(D/"input_audit.json")
seeds=S["seeds"]
assert seeds==[17,42,73]
rows={(int(i["horizon_h"]),i["model"]):i for i in csv.DictReader((R/"table.csv").open())}
assert len(rows)==15
models=("persistence","ridge_lagged","boosted_lagged","mlp_current","mlp_lagged")
names=("Persistence","Ridge","Boosted trees","MLP, current","MLP, with lags")
measures=("MAE_m","RMSE_m","MAE_under_5km_m")
sdcols=("seed_SD_m","RMSE_seed_SD_m","under_5km_seed_SD_m")
station_table=[];station={};ablation=[]
for i,s in enumerate(S["experiments"]):
    h=s["horizon_h"];n=s["counts"]["test"];l=s["test_under_5km"]
    assert h==B[i]["h"] and n==A["station_coverage"][str(h)]["n"]
    if i:gap(station_table)
    for name in models:
        item=s["models"][name];r=rows[h,name]
        assert int(r["n_test"])==n and int(r["n_under_5km"])==l
        for field,sd in zip(measures,sdcols):
            if "metrics" in item:pair=(item["metrics"][field],None)
            else:
                assert [x["seed"] for x in item["per_seed"]]==seeds
                pair=estimate([x[field] for x in item["per_seed"]])
                check(pair[0],item["summary"][field]["mean"]);check(pair[1],item["summary"][field]["sd"])
            check(pair[0],float(r[field]))
            if pair[1] is not None:check(pair[1],float(r[sd]))
            station[h,name,field]=pair
    for j,name in enumerate(models):
        line=[str(h)+" h" if j==0 else "",names[j]]
        for field in measures:
            winner=min(models,key=lambda nm:station[h,nm,field][0])
            line.append(latex(station[h,name,field],0,name==winner))
        addrow(station_table,line)
    for field in measures:
        raw=[a[field]-b[field] for a,b in zip(s["models"]["mlp_lagged"]["per_seed"],s["models"]["mlp_current"]["per_seed"])]
        ablation.append(dict(h=h,outcome=field,difference_lag_minus_current=raw,mean=stat.mean(raw),sd=stat.stdev(raw)))
render("station.tex",station_table)
(D/"ablation.json").write_text(json.dumps(ablation,indent=2)+"\n")
logs=[load(R/"sequence"/f"seed_{s}.json") for s in seeds]
assert [r["method"]["seed"] for r in logs]==seeds
raw=load(R/"sequence/summary.json")
index={(r["task"],r["horizon_h"],r["model"]):r for r in raw["rows"]}
assert len(index)==15
sequence={};brierref={}
for task,horizons,fields,precisions in [
    ("visibility",[1,3,6],["MAE_m","RMSE_m","low_F1","Brier"],[0,0,2,4]),
    ("waves",[3,6],["Hs_MAE_m","Tm02_MAE_s","direction_circular_MAE_deg"],[3,3,1])]:
    tab=[]
    for i,h in enumerate(horizons):
        if i:gap(tab)
        sn=("persistence","lstm","gru")
        for name in sn:
            ref=index[task,h,name]
            data=[]
            for log in logs:
                arch=name if name!="persistence" else "gru"
                if task=="visibility":
                    v=log[task][str(h)]
                    p=v["models"][arch];q=p["visibility"];f=p["low_visibility"]
                    assert ref["test_rows"]==q["persistence"]["samples"]==f["test_samples"]
                    assert ref["test_events"]==f["test_events"]
                    if name=="persistence":
                        assert q["persistence"]==v["models"]["lstm"]["visibility"]["persistence"]
                        data.append((q["persistence"]["MAE_m"],q["persistence"]["RMSE_m"],f["persistence_F1"]))
                        freq=v["train_low_visibility_events"]/v["samples"]["train"]
                        event=f["test_events"]/f["test_samples"]
                        brierref[h]=dict(training_frequency=freq,test_frequency=event,
                              constant_training_rate_brier=event*(1-freq)**2+(1-event)*freq**2)
                    else:data.append((q["MAE_m"],q["RMSE_m"],f["F1"],f["Brier"]))
                else:
                    q=log["waves"]["models"][arch]["horizons"][f"{h}h"]
                    assert ref["test_rows"]==log["waves"]["samples"]["test"]
                    if name=="persistence":
                        p=q["persistence"]
                        assert p==log["waves"]["models"]["lstm"]["horizons"][f"{h}h"]["persistence"]
                        data.append((p["significant_wave_height_MAE_m"],p["mean_wave_period_MAE_s"],p["wind_wave_direction_circular_MAE_deg"]))
                    else:data.append((q["significant_wave_height"]["MAE_m"],q["mean_wave_period"]["MAE_s"],q["wind_wave_direction"]["circular_MAE_deg"]))
            for field,nums in zip(fields,zip(*data)):
                if name=="persistence":assert len(set(nums))==1
                result=estimate(nums[:1] if name=="persistence" else nums)
                check(result[0],ref[field]["mean"])
                if result[1] is not None:check(result[1],ref[field]["sample_sd"])
                sequence[task,h,name,field]=result
        for j,name in enumerate(sn):
            line=[str(h)+" h" if j==0 else "", "Persistence" if j==0 else name.upper()]
            for key,p in zip(fields,precisions):
                if key=="Brier" and name=="persistence":line.append(r"---");continue
                best=None if key=="Brier" else (max if key=="low_F1" else min)(sn,key=lambda nm:sequence[task,h,nm,key][0])
                line.append(latex(sequence[task,h,name,key],p,best==name))
            addrow(tab,line)
    render(task+".tex",tab)
(D/"brier_reference.json").write_text(json.dumps(brierref,indent=2)+"\n")
print("Confirmed every reported station and sequence mean and sample standard deviation.")
print("Constant training-frequency Brier scores:",brierref)
cross=[]
for label,d in zip([r"$\geq 5$ to $\geq 5$",r"$\geq 5$ to $<5$",r"$<5$ to $\geq 5$",r"$<5$ to $<5$"],B[2]["diagnostic"][:4]):
    addrow(cross,[label,f'{d["n"]:,}',str(d["days"])]+[latex(d["mae"][q]) for q in ("persistence","tree","current","lag")])
render("transitions.tex",cross)
counts=[]
for i,r in enumerate(S["experiments"]):
    h=r["horizon_h"]; c=r["counts"]
    addrow(counts,["Station",f"{h} h",*[f'{c[k]:,}' for k in ("train","validation","test")],f'{r["test_under_5km"]} / {r["test_under_1km"]}'])
gap(counts)
for h in (1,3,6):
    g=logs[0]["visibility"][str(h)];c=g["samples"];m=g["models"]["gru"]["low_visibility"]
    addrow(counts,["Visibility sequence",f"{h} h",f'{c["train"]:,}',f'{c["validation"]:,}',f'{m["test_samples"]:,}',f'--- / {m["test_events"]}'])
gap(counts)
c=logs[0]["waves"]["samples"]
addrow(counts,["Wave sequence","3, 6 h",*[f'{c[k]:,}' for k in ("train","validation","test")],"---"])
render("samples.tex",counts)
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8.3,"pdf.fonttype":42,"axes.linewidth":0.5,
                     "xtick.labelsize":7.8,"ytick.labelsize":8.5,"axes.unicode_minus":True})
ink="#142d45";muted="#445c70";teal="#006E70";rust="#AD481F";grid="#d3dee5"
def neat(ax):
    for side in ['top','bottom','left','right']:ax.spines[side].set_visible(False)
    ax.tick_params(axis="both",length=0,colors=muted,pad=5)
    ax.set_axisbelow(True);ax.grid(axis="x",color=grid,lw=.5)
def save(fig,name):
    fig.savefig(F/(name+".pdf"),format="pdf",metadata={"Creator":"Maritime Guardian AI","CreationDate":None})
    plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(6.32,1.66))
fig.subplots_adjust(left=.057,right=.985,bottom=.19,top=.79,wspace=.32)
for k,(field,title,cl,xlim,ticks) in enumerate([("MAE_m","Mean absolute error (m)",rust,(-46,92),[-40,0,40,80]),
                                              ("RMSE_m","Root mean squared error (m)",teal,(-510,22),[-500,-375,-250,-125,0])]):
    ax=axes[k];neat(ax)
    ax.set_title(title,loc="left",fontsize=9.3,color=ink,fontweight="bold",pad=8)
    ax.set_xticks(ticks);ax.set_xlim(*xlim);ax.set_ylim(-.47,2.47)
    ax.axvline(0,lw=.9,color=ink,ls=(0,(2,1.6)))
    ax.set_yticks([2,1,0],["1 h","3 h","6 h"])
    for i,h in enumerate((1,3,6)):
        lo,hi=B[i]["bootstrap"][1]["tree_minus_persistence_m"][k]
        val=station[h,"boosted_lagged",field][0]-station[h,"persistence",field][0]
        ax.errorbar(val,2-i,xerr=[[val-lo],[hi-val]],fmt='o',color=cl,ms=5.8,mec="white",mew=.75,elinewidth=1.8)
        ax.vlines([lo,hi],2-i-.111,2-i+.111,color=cl,lw=1.0)
        ax.text(val,2-i+.18,f"{val:+.0f}".replace("-","−"),fontsize=7.7,fontweight="bold",ha="center",va="bottom",color=cl)
save(fig,"paired_errors")
fig,axes=plt.subplots(1,2,figsize=(6.32,1.55))
fig.subplots_adjust(left=.052,right=.971,bottom=.19,top=.75,wspace=.34)
for k,(title,cl,xmax,ticks) in enumerate([("Share of scored cases",ink,2.55,[0,1,2]),("Share of total absolute error",teal,27,[0,10,20])]):
    ax=axes[k];neat(ax);ax.set_title(title,loc="left",fontsize=9.3,color=ink,fontweight="bold",pad=9)
    ax.set_ylim(-.43,2.43);ax.set_xlim(0,xmax);ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:.0f}%"))
    ax.set_yticks([2,1,0],["1 h","3 h","6 h"])
    for i,h in enumerate((1,3,6)):
        v=B[i]["diagnostic"][4]["n"]/B[i]["diagnostic"][-1]["n"] if k==0 else B[i]["under_5km_share_abs_error"]
        ax.barh(2-i,100*v,height=.47,color=cl)
        ax.text(v*100+.024*xmax,2-i,format(v, ".2%" if k==0 else ".1%"),va="center",ha="left",fontsize=8.1,fontweight="bold",color=cl)
save(fig,"rare_cases")

# Pool complete transition cells by forecast origin only, weighting by sample counts.
issue={}
for e in B:
    cells={c["group"]:c for c in e["diagnostic"]}
    groups={}
    for label,keys in [('initial_lt5',('rise_to5','both_lt5')),
                       ('initial_ge5',('both_ge5','fall_below5'))]:
        n=sum(cells[k]['n'] for k in keys)
        groups[label]=dict(n=n,mae_m={m:sum(cells[k]['n']*cells[k]['mae'][m][0] for k in keys)/n
                                     for m in cells['all']['mae']})
    for m in cells['all']['mae']:
        check(sum(g['n']*g['mae_m'][m] for g in groups.values())/cells['all']['n'],cells['all']['mae'][m][0])
    issue[e['h']]=groups
(D/'origin_groups.json').write_text(json.dumps(issue,indent=2)+'\n')
