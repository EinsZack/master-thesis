"""Non-overlapping intervals/rectangles with exact boundary events and shared AP capacity."""
from .trajectory import position,crossings,first_exit,components


def access_point(env,x):
    values=components(x)
    for ap in env.access_points:
        if not ap.left_m <= values[0] < ap.right_m:
            continue
        if len(values)==1 or ap.bottom_m <= values[1] < ap.top_m:
            return ap
    return None


def wireless_rate(ap,x):
    """Declared synthetic distance-rate model, not a measured radio/channel model."""
    values=components(x)
    normalized=[abs(values[0]-(ap.left_m+ap.right_m)/2)/((ap.right_m-ap.left_m)/2)]
    if len(values)==2:
        normalized.append(abs(values[1]-(ap.bottom_m+ap.top_m)/2)/((ap.top_m-ap.bottom_m)/2))
    distance=min(1.,max(normalized))
    return ap.peak_rate_bps*(1-(1-ap.edge_rate_fraction)*distance)


def access_boundaries(env):
    if len(env.domain_m)==2:
        return tuple(v for ap in env.access_points for v in (ap.left_m,ap.right_m))
    return tuple({(axis,v) for ap in env.access_points
                  for axis,bounds in ((0,(ap.left_m,ap.right_m)),(1,(ap.bottom_m,ap.top_m)))
                  for v in bounds})


class World:
    """Privileged actual environment. Never passed to a prediction or policy API."""
    def __init__(self,env,trial):
        self.env,self.trial=env,trial
        self.traces={t.client_id:t for t in trial.traces}
        if set(self.traces)!=set(env.clients):
            raise ValueError('trial/environment client mismatch')
        r,end=trial.release_s,trial.release_s+trial.budget_s
        self.deadline=min(first_exit(t,env.domain_m,r,end) for t in trial.traces)
        boundaries=access_boundaries(env)
        self.switches={};self.breakpoints={r,self.deadline}
        for trace in trial.traces:
            times=sorted({r,self.deadline,*crossings(trace,boundaries,r,self.deadline),
                          *[p.time_s for p in trace.points if r<p.time_s<self.deadline]})
            changes=[]
            previous=access_point(env,position(trace,r))
            previous=previous.ap_id if previous else None
            for a,b in zip(times,times[1:]):
                ap=access_point(env,position(trace,(a+b)/2));current=ap.ap_id if ap else None
                if current!=previous:
                    if a>r:
                        changes.append(a)
                    previous=current
            self.switches[trace.client_id]=changes
            self.breakpoints.update(times)
            self.breakpoints.update(t+env.handover_s for t in changes if t+env.handover_s<self.deadline)
        self.breakpoints=sorted(self.breakpoints)

    def radio(self,client,time_s):
        trace=self.traces[client]
        for switch in self.switches[client]:
            if switch <= time_s < switch+self.env.handover_s:
                return None,0.
        probe=min(time_s+1e-10,trace.points[-1].time_s)
        ap=access_point(self.env,position(trace,probe))
        if ap is None:
            return None,0.
        return 'radio:'+ap.ap_id,wireless_rate(ap,position(trace,time_s))/8
