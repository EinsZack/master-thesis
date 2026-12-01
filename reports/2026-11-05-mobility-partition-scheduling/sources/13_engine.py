"""Deterministic work-conserving FIFO resources and exact task completions.

Radio rate is frozen within an integration cell; AP/domain crossings are exact.
This hybrid event/tick approximation has an explicit refinement test.
"""
import math
from mfedflas.contracts.records import StepResult


def execute(tasks,env,world,policy='fixed'):
    if not tasks:raise ValueError("empty step DAG")
    trial=world.trial;r=trial.release_s;deadline=world.deadline
    now=min(deadline,r+trial.decision_delay_s)
    if len({t.task_id for t in tasks})!=len(tasks):raise ValueError('duplicate task id')
    ids={t.task_id for t in tasks}
    if any(not set(t.dependencies)<=ids for t in tasks):raise ValueError('unknown dependency')
    remaining={t.task_id:t.work for t in tasks};done=set();ready_at={};events=[];segments=[]
    # Radio sampling cache is independent of task completion order.
    cell=-1;radio_cache={}
    while True:
        # Finish zero-work barriers recursively, even at deadline.
        changed=True
        while changed:
            changed=False
            for t in tasks:
                if t.task_id in done or not set(t.dependencies)<=done:continue
                ready_at.setdefault(t.task_id,now)
                if remaining[t.task_id] <= 1e-9:
                    remaining[t.task_id]=0.;done.add(t.task_id);changed=True
                    events.append({'time_s':now,'task':t.task_id,'event':'completed','stage':t.stage})
        if len(done)==len(tasks) or now>=deadline:break
        # All exact boundaries plus uniform ticks; no unbounded polling loop.
        next_boundary=min([x for x in world.breakpoints if x>now+1e-12]+[deadline])
        tick=math.floor((now-r)/env.integration_tick_s+1e-10)
        next_tick=r+(tick+1)*env.integration_tick_s
        while next_tick<=now+1e-12:next_tick+=env.integration_tick_s
        cell_key=(tick,max([x for x in world.breakpoints if x<=now+1e-12],default=r))
        if cell_key!=cell:
            cell=cell_key
            radio_cache={c:world.radio(c,now) for c in env.clients}
        active={}
        for order,t in sorted(enumerate(tasks),key=lambda it:(ready_at.get(it[1].task_id,math.inf),it[0])):
            if t.task_id in done or not set(t.dependencies)<=done:continue
            ready_at.setdefault(t.task_id,now)
            if t.kind=='compute':resource=t.owner;rate=env.node(t.owner).capacity_flops_per_s
            elif t.kind=='backbone':resource='backbone';rate=env.backbone_rate_bps/8
            elif t.kind=='radio':resource,rate=radio_cache[t.owner]
            elif t.kind=='barrier':continue
            else:raise ValueError(f'unknown task kind {t.kind}')
            if rate>0 and resource not in active:active[resource]=(t,rate)
        if not active and not any(t.kind=='radio' and t.task_id not in done and set(t.dependencies)<=done for t in tasks):
            raise ValueError('DAG deadlock')
        # Schedule completion once, then consume the exact remaining work at
        # that event. Re-subtracting rate*dt can otherwise leave a residue whose
        # duration rounds to zero at the current timestamp.
        completions={t.task_id:max(math.nextafter(now,math.inf), now+remaining[t.task_id]/rate)
                     for t,rate in active.values()}
        stop=min(deadline,next_boundary,next_tick,
                 min(completions.values(),default=math.inf))
        if stop<=now:raise RuntimeError('clock failed to advance')
        for resource,(t,rate) in active.items():
            work=(remaining[t.task_id] if completions[t.task_id]<=stop
                  else min(remaining[t.task_id],rate*(stop-now)))
            remaining[t.task_id]-=work
            segments.append({'start_s':now,'end_s':stop,'task':t.task_id,'stage':t.stage,
                             'resource':resource,'owner':t.owner,'kind':t.kind,'work':work,'rate':rate})
        now=stop
    for client,switches in world.switches.items():
        for start in switches:
            if start<=now:
                events.append({'time_s':start,'event':'handover_start','client':client})
                if start+env.handover_s<=now:
                    events.append({'time_s':start+env.handover_s,'event':'handover_end','client':client})
    complete=len(done)==len(tasks)
    if not complete:
        events.append({'time_s':now,'event':'deadline_missed',
                       'remaining_work':{t.task_id:remaining[t.task_id] for t in tasks if t.task_id not in done}})
    events.sort(key=lambda e:e['time_s'])
    result=StepResult(trial.trial_id,policy,r,deadline,now,now if complete else None,
        'completed' if complete else 'deadline_missed',int(complete),
        sum(s['work'] for s in segments if s['kind']=='compute'),
        sum(s['work'] for s in segments if s['kind'] in ('radio','backbone')),
        tuple(t.task_id for t in tasks if t.task_id not in done))
    return result,events,segments
