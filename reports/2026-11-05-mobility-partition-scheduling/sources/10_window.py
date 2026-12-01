"""Bounded common-candidate rollout for complete-step deadline success.

Decision information is only historical observations. The true-future reference
is computed outside this module by the experiment driver.
"""
from dataclasses import replace
from itertools import product
import random
from mfedflas.contracts.specs import StepTrialSpec
from mfedflas.contracts.records import Allocation,AllocationPlan
from mfedflas.policies.candidates import compositions,validate_plan
from mfedflas.simulation.tasks import build_tasks
from mfedflas.simulation.scoring import score_tasks
from mfedflas.mobility.access import World

def pool(profile,env,limit=128):
 options=[(p.split_count,c) for p in profile.partitions for c in compositions(p.split_count,len(env.servers)+1)]
 selections=[(o,)*len(env.clients) for o in options]
 count=len(options)**len(env.clients)
 if count<=limit:selections=list(product(options,repeat=len(env.clients)))
 elif len(env.clients)>1:
  rng=random.Random(613)
  seen=set(selections)
  while len(seen)<min(limit,count):
   chosen=tuple(rng.choice(options) for _ in env.clients)
   if chosen not in seen:selections.append(chosen);seen.add(chosen)
 plans=[]
 for selected in selections:
  plan=AllocationPlan(profile.profile_id,tuple(Allocation(c,s,x) for c,(s,x) in zip(env.clients,selected)))
  try:validate_plan(plan,profile,env)
  except ValueError:continue
  plans.append(plan)
 if not plans:raise ValueError("no memory-feasible candidates")
 return tuple(plans)

def result_loss(result,budget):
 # Failed and rejected attempts receive the full public budget, not their earlier
 # termination time. Thus exiting early cannot look faster than success.
 return result.complete_s-result.release_s if result.status=="completed" else budget

def evaluate(plans,profile,env,observation,scenarios,budget,delay=.01,warm=True):
 result=[]
 jobs=[(weight,World(env,StepTrialSpec("forecast",observation.now_s,budget,delay,warm,traces)))
       for weight,traces in scenarios]
 for plan in plans:
  tasks=build_tasks(profile,plan,env,warm);success=loss=work=0.
  for weight,world in jobs:
   r=score_tasks(tasks,env,world)
   success+=weight*(r.status=="completed")
   loss+=weight*result_loss(r,budget)
   work+=weight*(r.executed_flops+8*r.transmitted_bytes)
  result.append({"success_probability":success,"capped_time_s":loss,"work_proxy":work})
 return result
def choose(scores,objective="risk",allowed=None):
 allowed=list(range(len(scores))) if allowed is None else list(allowed)
 if not allowed:raise ValueError("empty ablation candidate set")
 if objective=="risk":
  key=lambda j:(-round(scores[j]["success_probability"],12),round(scores[j]["capped_time_s"],12),j)
 elif objective=="expected":
  key=lambda j:(round(scores[j]["capped_time_s"],12),-scores[j]["success_probability"],j)
 else:raise ValueError("unknown objective")
 return min(allowed,key=key)
