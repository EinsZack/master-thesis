"""Frozen scope/configuration for the thesis evidence matrix."""
from dataclasses import replace
from mfedflas.contracts.specs import Environment,Node,AccessPoint,StepTrialSpec
from mfedflas.experiments.public_mobility import trace
def environment(domain,clients=1,cell_m=250,compute_scale=1.,radio_scale=1.,handover=.3,tick=.02,capacities=None):
 x0,x1,y0,y1=domain
 nx=round((x1-x0)/cell_m);ny=round((y1-y0)/cell_m)
 if abs(nx*cell_m-(x1-x0))>1e-8 or abs(ny*cell_m-(y1-y0))>1e-8:raise ValueError("cell grid must tile domain")
 client_rate,server0,server1=capacities or (2.4e6,60e6,90e6)
 nodes=tuple(Node(f"client:{i}",client_rate*(1.+.25*(i%2))*compute_scale,2*1024**3) for i in range(clients))
 nodes+=(Node("es:0",server0*compute_scale,8*1024**3),Node("es:1",server1*compute_scale,8*1024**3))
 aps=tuple(AccessPoint(f"ap:{i}:{j}",x0+i*cell_m,x0+(i+1)*cell_m,
      (10e6 if (i+j)%2==0 else 7e6)*radio_scale,.5 if (i+j)%2==0 else .4,
      y0+j*cell_m,y0+(j+1)*cell_m) for j in range(ny) for i in range(nx))
 return Environment(nodes,aps,tuple(domain),100e6*radio_scale,handover,tick)
def trial(windows,budget,delay=.01,warm=True,trial_id=None):
 return StepTrialSpec(trial_id or "|".join(w["key"] for w in windows),0.,float(budget),delay,warm,
  tuple(trace(w,i) for i,w in enumerate(windows)))
