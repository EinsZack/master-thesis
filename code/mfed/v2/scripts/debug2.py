import sys, pickle, math, numpy as np
sys.path.insert(0, "/root/projects/mfed/v2")
from mobisched.system import Deployment, SPLITLENET12_CIFAR10 as W, candidates
from mobisched.group import GroupPool
import mobisched.groupsession as G
segs = pickle.load(open("/root/projects/mfed/v2/data/segments.pkl", "rb"))
dep = Deployment(); X = candidates(W, dep.n_es, max_nodes=3); pool = GroupPool(X, W, dep)
gr = [g for g in G.make_groups(segs, "test", dep, 6, 300, 3) if g["mode"] == "car"][1]
gs = G.GroupSession(dep, segs, gr, 300)
orig = pool.group_step
log = []
def wrapped(tracks, alloc, active, t0, **kw):
    e, ok = orig(tracks, alloc, active, t0, **kw)
    if tracks is gs.true: log.append((round(t0, 2), round(float(e[0]), 2), active.astype(int).tolist()))
    return e, ok
pool.group_step = wrapped
r = G.run_group(gs, pool, G.GroupPlanner(pool, "stationary", 30.0), 300)
print(r)
for l in log:
    if l[1] - l[0] > 3: print("SLOW", l)
print(log[:3], log[-3:])
# replay the slow step
pool.group_step = orig
pl = G.GroupPlanner(pool, "stationary", 30.0)
act = np.ones(6, bool)
alloc = pl.decide(gs, 0.0, act, None)
alloc = pl.decide(gs, 26.0, act, alloc)  # approx
t0 = 52.14
for j in range(6):
    one = np.zeros(6, bool); one[j] = True
    e, ok = pool.group_step(gs.true, alloc, one, t0)
    print("alone", j, X[alloc[j]].tolist(), round(float(e[0]), 2), ok[0][j])
e, ok = pool.group_step(gs.true, alloc, act, t0); print("all", e, ok)
tr = gs.true[0]
print("client0 exit", tr.exit, "cap around", tr.cap_at(np.array([52, 52.5, 52.8, 53, 60])), tr.cap[-1])
