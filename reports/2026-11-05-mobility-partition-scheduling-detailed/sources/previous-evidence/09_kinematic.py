"""Causal velocity-conditioned empirical trajectory scenarios, including domain exit.

Training continuations are a labelled training-only library. Prediction accepts an
Observation and never actual future traces. Coordinates/time of evaluated GPS are
never modified; only hypothetical prediction scenarios are translated.
"""
from dataclasses import dataclass
import math
import numpy as np
from mfedflas.contracts.specs import Point,Trace
from mfedflas.mobility.trajectory import position
from mfedflas.mobility.access import access_point
from mfedflas.simulation.observation import observe
TIMES=(0.,1.,2.,4.,8.,12.,20.,30.,45.,60.)

def features(history):
 end=history[-1].time_s
 def velocity(span):
  points=[p for p in history if p.time_s>=end-span]
  if len(points)<2:return (0.,0.)
  t=np.array([p.time_s-end for p in points]);x=np.array([p.position_m for p in points])
  t-=t.mean();den=float(t@t)
  return tuple((t[:,None]*(x-x.mean(axis=0))).sum(axis=0)/den) if den else (0.,0.)
 short=velocity(10.);long=velocity(30.)
 return tuple(float(v) for v in (*short,*long,math.hypot(*short)-math.hypot(*long)))

def constant(observation,horizon,moving):
 traces=[]
 for c in observation.clients:
  v=features(c.history)[:2] if moving else (0.,0.)
  start=c.history[-1].position_m;age=observation.now_s-c.history[-1].time_s
  points=[Point(observation.now_s+t,tuple(start[j]+v[j]*(age+t) for j in (0,1))) for t in (0.,horizon)]
  traces.append(Trace(c.client_id,tuple(points)))
 return ((1.,tuple(traces)),)

@dataclass(frozen=True)
class Library:
 rows:tuple
 mean:tuple
 scale:tuple
 k:int=5
 blend:float=1.
 def forecast(self,observation,horizon):
  if not 0<horizon<=60:raise ValueError("forecast must be bounded by 60s training coverage")
  alternatives=[]
  matrix=np.array([r["features"] for r in self.rows])
  for c in observation.clients:
   f=np.array(features(c.history));d=np.mean(((matrix-f)/np.array(self.scale))**2,axis=1)
   order=np.argsort(d,kind="stable")[:self.k]
   weights=1/(1+d[order]);weights/=weights.sum()
   choices=[];start=np.array(c.history[-1].position_m)
   age=observation.now_s-c.history[-1].time_s
   times=sorted({0.,horizon,*[t for t in TIMES if 0<t<horizon]})
   for idx,weight in zip(order,weights):
    row=self.rows[int(idx)];v=f[:2];rv=np.array(row["features"][:2])
    positions=[]
    for t in times:
     residual=np.array([np.interp(t,TIMES,np.array(row["displacements"])[:,axis]) for axis in (0,1)])-rv*t
     x=start+v*(t+age)+self.blend*residual
     positions.append(Point(observation.now_s+t,tuple(float(a) for a in x)))
    choices.append((float(weight),Trace(c.client_id,tuple(positions))))
   alternatives.append(choices)
  if len(alternatives)==1:
   return tuple((w,(tr,)) for w,tr in alternatives[0])
  # Deterministic stratified joint sampling of product marginals (bounded S=9).
  # Independent per-client permutations avoid imposing a common neighbor rank.
  s=9;rng=np.random.default_rng(613)
  quantiles=[(rng.permutation(s)+.5)/s for _ in alternatives]
  scenarios=[]
  for i in range(s):
   traces=[]
   for c,choices in enumerate(alternatives):
    cum=np.cumsum([w for w,t in choices]);j=min(int(np.searchsorted(cum,quantiles[c][i])),len(choices)-1)
    traces.append(choices[j][1])
   scenarios.append((1/s,tuple(traces)))
  return tuple(scenarios)

def fit(windows,k=5,blend=1.):
 from mfedflas.experiments.public_mobility import trace
 from mfedflas.contracts.specs import StepTrialSpec
 rows=[]
 for w in windows:
  tr=trace(w);o=observe(StepTrialSpec(w["key"],0.,60.,0.,True,(tr,)))
  start=np.array(position(tr,0.))
  rows.append({"key":w["key"],"user":w["user"],"features":features(o.clients[0].history),
    "displacements":[(np.array(position(tr,t))-start).tolist() for t in TIMES]})
 x=np.array([r["features"] for r in rows])
 return Library(tuple(rows),tuple(x.mean(axis=0)),tuple(np.maximum(x.std(axis=0),.5)),k,blend)

def cell(env,x):
 ap=access_point(env,x)
 return ap.ap_id if ap else "outside"

def brier(scenarios,actual,env,time):
 probabilities={}
 for weight,traces in scenarios:
  c=cell(env,position(traces[0],time));probabilities[c]=probabilities.get(c,0)+weight
 target=cell(env,actual)
 return sum((p-int(c==target))**2 for c,p in probabilities.items())+(0 if target in probabilities else 1)
