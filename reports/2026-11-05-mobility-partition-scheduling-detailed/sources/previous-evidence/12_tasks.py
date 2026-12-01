"""DAG of whole-step work, including a declared coordinator reduction protocol.

Four path messages carry activations/input gradients only. Parameter gradients
are charged separately once per (client, execution node), after local path sum.
Update tasks compute tentative deltas; only step_complete logically commits them.
"""
from dataclasses import dataclass
from mfedflas.policies.candidates import validate_plan


@dataclass(frozen=True)
class Task:
    task_id: str
    kind: str
    owner: str
    work: float
    dependencies: tuple[str,...]
    stage: str


def build_tasks(profile,plan,env,warm_model_cache=True):
    validate_plan(plan,profile,env)
    tasks=[]
    def add(label,kind,owner,work,deps,stage):
        tid=f'{len(tasks):04d}:{label}'
        tasks.append(Task(tid,kind,owner,float(work),tuple(deps),stage));return tid
    def barrier(label,deps):return add(label,'barrier','',0,deps,label)
    def compute(label,node,work,deps):return add(label,'compute',node,work,deps,label)
    def message(label,src,dst,size,deps):
        if src==dst:return barrier(label,deps)
        chain=tuple(deps)
        if src.startswith('client:'):
            chain=(add(label+'/uplink','radio',src,size,chain,label),)
        # One shared half-duplex wired fabric, not a packet-level route model.
        chain=(add(label+'/backbone','backbone','backbone',size,chain,label),)
        if dst.startswith('client:'):
            chain=(add(label+'/downlink','radio',dst,size,chain,label),)
        return chain[0]
    coordinator=env.servers[0];prep=[];holders=set();senders={}
    for allocation in plan.allocations:
        for node in allocation.destinations(env.servers):
            holders.add(node);senders.setdefault(node,allocation.client_id)
    if not warm_model_cache:
        for node in sorted(holders):
            if node.startswith('es:'):
                prep.append(message('prepare/'+node,senders[node],node,profile.middle_parameters_bytes,()))
    prepared=barrier('prepared',prep)
    local_bp=[];contributions=[]
    for allocation in plan.allocations:
        c=allocation.client_id;part=profile.partition(allocation.split_count)
        destinations=allocation.destinations(env.servers)
        prefix=compute(c+'/prefix_fp',c,profile.prefix_fp_flops,(prepared,))
        outputs=[];bp_by_node={}
        for i,(path,node) in enumerate(zip(part.paths,destinations)):
            label=f'{c}/p{i}'
            upload=message(label+'/cut_upload',c,node,path.cut_bytes,(prefix,))
            fp=compute(label+'/middle_fp',node,path.fp_flops,(upload,))
            outputs.append(message(label+'/fusion_return',node,c,path.fusion_bytes,(fp,)))
        tail=compute(c+'/suffix_fp_bp',c,profile.suffix_fp_bp_flops,outputs)
        cut_grads=[]
        for i,(path,node) in enumerate(zip(part.paths,destinations)):
            label=f'{c}/p{i}'
            down=message(label+'/fusion_gradient',c,node,path.fusion_bytes,(tail,))
            bp=compute(label+'/middle_bp',node,path.bp_flops,(down,))
            bp_by_node.setdefault(node,[]).append(bp)
            cut_grads.append(message(label+'/cut_gradient',node,c,path.cut_bytes,(bp,)))
        local_bp.append((c,compute(c+'/prefix_bp',c,profile.prefix_bp_flops,cut_grads)))
        for node,bps in sorted(bp_by_node.items()):
            contributions.append(message(c+'/parameter_sum/'+node,node,coordinator,profile.middle_parameters_bytes,bps))
    # Accumulate all path/node partial gradients, then weight clients equally.
    reduction=compute('shared_gradient_reduce',coordinator,
                      profile.middle_parameters_bytes/(8 if profile.dtype=='float64' else 4)*len(contributions),contributions)
    updates=[]
    for node in sorted(holders):
        broadcast=message('shared_gradient_broadcast/'+node,coordinator,node,profile.middle_parameters_bytes,(reduction,))
        updates.append(compute('middle_update/'+node,node,profile.middle_update_flops,(broadcast,)))
    for c,prefix_bp in local_bp:
        updates.append(compute(c+'/local_update',c,profile.local_update_flops,(prefix_bp,reduction)))
    barrier('step_complete',updates)
    return tuple(tasks)
