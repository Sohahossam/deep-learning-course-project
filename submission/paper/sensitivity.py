"""Run with Python 3 and NumPy. Optional argument is the project checkout."""
from itertools import product
from math import pi,sin,isclose
import csv,sys
from pathlib import Path
if len(sys.argv)>1:
 sys.path.insert(0,str(Path(sys.argv[1])/'src/physics'))
 from ukc_model import UKCModel
 from vessel_dynamics import VesselDynamics
 from maneuverability_model import ManeuverabilityModel
out=[]
for v,d,h,t in product([5,7,9,11],[23,25,27],[1,2,3,4],[19.8,20.8,21.8]):
 s=.0082*v*v
 a=h/2
 k=d-t-s-a
 stop=(v*.514444)**2/.04
 p=max(abs(1.5*a*sin(pi*i/4+.5)) for i in range(61))
 if len(sys.argv)>1:
  assert all(isclose(x,y,abs_tol=1e-9) for x,y in zip((s,a,k),UKCModel(d,t,v,wave_height=h).calculate_ukc()))
  assert isclose(stop,ManeuverabilityModel(speed_knots=v).stopping_distance())
  motion=VesselDynamics(wave_height=h).simulate()
  for key,val in zip(['roll','pitch','heave'],[3*a,p,a]):assert isclose(max(abs(motion[key])),val)
 out.append([v,d,h,t,round(s,5),a,3*a,round(p,6),round(k,5),round(stop,4)])
with Path(__file__).with_name('sensitivity.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('speed_kn depth_m wave_m draft_m squat_m heave_m roll_deg pitch_deg ukc_m stop_m'.split());w.writerows(out)
print(len(out),sum(x[8]<1 for x in out),sum(x[8]<=0 for x in out),min(x[8] for x in out),max(x[8] for x in out))
for x in out:
 if sum(i!=j for i,j in zip(x,[7,25,2,20.8]))<2:print(x)
print(320*58*20.8*.82,312622*1025,(312e6/1025/312622-1)*100)
table=Path(__file__).parent/'tables'
table.mkdir(exist_ok=True)
with (table/'sensitivity.tex').open('w') as f:
 for v,d,h,t,s,z,a,b,k,l in out:
  changes=[n+f' {y:g}'+u for n,y,o,u in zip(['Speed','Depth','Wave','Draft'],[v,d,h,t],[7,25,2,20.8],[' kn',' m',' m',' m']) if y!=o]
  if len(changes)<=1:print((changes or ['Reference'])[0]+f' & {s:.3f} & {z:.1f} & {a:.2f} & {b:.2f} & {k:.3f} & {l:.1f}'+r'\\',file=f)
