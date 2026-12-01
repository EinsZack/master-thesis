"""Allocation scoring with the same FIFO/DAG and integration cells as the logged engine.

No event/segment arrays are retained. Computation-only intervals skip unused radio
ticks; radio is sampled at the canonical cell boundary, including decision delay.
This is evaluated against the logged executor, never used to bypass acceptance.
"""
from bisect import bisect_right
import math
from mfedflas.contracts.records import StepResult
from .tasks import build_tasks
from mfedflas.mobility.access import World

def score_tasks(tasks,env,world,policy="score"):
 n=len(tasks);index={t.task_id:i for i,t in enumerate(tasks)}
 if len(index)!=n:raise ValueError("duplicate task")
 deps=[tuple(index[d] for d in t.dependencies) for t in tasks]
 rem=[t.work for t in tasks];done=[False]*n;ready=[math.inf]*n
 rates={node.node_id:node.capacity_flops_per_s for node in env.nodes}
 trial=world.trial;r=trial.release_s;deadline=world.deadline
 now=min(deadline,r+trial.decision_delay_s);start=now
 flops=bytes_=0.;count=0;cache_key=None;radios={}
 while True:
  changed=True
  while changed:
   changed=False
   for i,t in enumerate(tasks):
    if done[i] or not all(done[d] for d in deps[i]):continue
    if ready[i]==math.inf:ready[i]=now
    if rem[i]<=1e-9:
     rem[i]=0.;done[i]=True;count+=1;changed=True
  if count==n or now>=deadline:break
  tick=math.floor((now-r)/env.integration_tick_s+1e-10)
  previous=world.breakpoints[max(0,bisect_right(world.breakpoints,now+1e-12)-1)]
  key=(tick,previous)
  if key!=cache_key:
   cache_key=key
   sample=max(start,r+tick*env.integration_tick_s,previous)
   radios={c:world.radio(c,sample) for c in env.clients}
  active={};ready_radio=False
  for i in sorted(range(n),key=lambda i:(ready[i],i)):
   t=tasks[i]
   if done[i] or not all(done[d] for d in deps[i]):continue
   if ready[i]==math.inf:ready[i]=now
   if t.kind=="compute":resource=t.owner;rate=rates[t.owner]
   elif t.kind=="backbone":resource="backbone";rate=env.backbone_rate_bps/8
   elif t.kind=="radio":resource,rate=radios[t.owner];ready_radio=True
   else:continue
   if rate>0 and resource not in active:active[resource]=(i,rate)
  if not active and not ready_radio:raise ValueError("DAG deadlock")
  next_tick=r+(tick+1)*env.integration_tick_s
  while next_tick<=now+1e-12:next_tick+=env.integration_tick_s
  nxt=bisect_right(world.breakpoints,now+1e-12)
  boundary=world.breakpoints[nxt] if nxt<len(world.breakpoints) else deadline
  completion={i:max(math.nextafter(now,math.inf),now+rem[i]/rate) for i,rate in active.values()}
  stop=min(deadline,boundary,next_tick if ready_radio else math.inf,min(completion.values(),default=math.inf))
  if stop<=now:raise RuntimeError("score clock did not advance")
  for i,rate in active.values():
   work=rem[i] if completion[i]<=stop else min(rem[i],rate*(stop-now))
   rem[i]-=work
   if tasks[i].kind=="compute":flops+=work
   else:bytes_+=work
  now=stop
 completed=count==n
 return StepResult(trial.trial_id,policy,r,deadline,now,now if completed else None,
  "completed" if completed else "deadline_missed",int(completed),flops,bytes_,
  tuple(t.task_id for i,t in enumerate(tasks) if not done[i]))

def score(profile,plan,env,trial,policy="score"):
 return score_tasks(build_tasks(profile,plan,env,trial.warm_model_cache),env,World(env,trial),policy)
