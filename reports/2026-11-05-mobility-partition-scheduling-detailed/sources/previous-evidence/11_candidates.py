"""Small exhaustive counts; deterministic path ordering preserves x_c semantics."""
from itertools import product
from mfedflas.contracts.records import Allocation,AllocationPlan
from mfedflas.contracts.validation import require


def compositions(total,length):
    if length==1:
        yield (total,)
    else:
        for first in range(total+1):
            for tail in compositions(total-first,length-1):yield (first,)+tail


def memory_usage(plan,profile,env):
    require(plan.profile_id==profile.profile_id,'profile version mismatch')
    require(set(a.client_id for a in plan.allocations)==set(env.clients),'allocation client group mismatch')
    usage={n.node_id:0 for n in env.nodes};used=set()
    for a in plan.allocations:
        usage[a.client_id]+=profile.client_state_bytes
        for path,node in zip(profile.partition(a.split_count).paths,a.destinations(env.servers)):
            usage[node]+=path.activation_bytes;used.add(node)
    for node in used:usage[node]+=2*profile.middle_parameters_bytes
    # The coordinator also needs received partials and a reduction workspace,
    # even when no model path is assigned to it. Conservative simultaneous hold.
    partials=sum(len(set(a.destinations(env.servers))) for a in plan.allocations)
    usage[env.servers[0]]+=(partials+1)*profile.middle_parameters_bytes
    return usage


def validate_plan(plan,profile,env):
    usage=memory_usage(plan,profile,env)
    require(all(usage[n.node_id]<=n.memory_bytes for n in env.nodes),'memory reservation exceeded')


def candidates(profile,env,max_candidates=10000):
    options=[[(p.split_count,x) for p in profile.partitions
              for x in compositions(p.split_count,len(env.servers)+1)] for _ in env.clients]
    count=1
    for o in options:count*=len(o)
    require(count<=max_candidates,f'{count} candidates exceed configured cap {max_candidates}')
    for selected in product(*options):
        plan=AllocationPlan(profile.profile_id,tuple(Allocation(c,s,x) for c,(s,x) in zip(env.clients,selected)))
        try:validate_plan(plan,profile,env)
        except ValueError:continue
        yield plan
