import sys, pickle, math, numpy as np
sys.path.insert(0, "/root/projects/mfed/v2")
from mobisched.system import Deployment, SPLITLENET12_CIFAR10 as W, candidates
from mobisched.group import GroupPool
from mobisched.groupsession import make_groups, GroupSession, GroupPlanner
segs = pickle.load(open("/root/projects/mfed/v2/data/segments.pkl", "rb"))
dep = Deployment(); X = candidates(W, dep.n_es, max_nodes=3); pool = GroupPool(X, W, dep)
gr = [g for g in make_groups(segs, "test", dep, 6, 300, 3) if g["mode"] == "car"][1]
gs = GroupSession(dep, segs, gr, 300)
for j, tr in enumerate(gs.true):
    print(j, "exit", tr.exit, "ho", tr.n_handover, "site@0", tr.site[0], "sites", np.unique(tr.site[:int(min(tr.exit,300)/dep.dt)]), "rate mean", tr.rate[:2000].mean())
pl = GroupPlanner(pool, "stationary", 30.0)
active = np.ones(6, bool); t = 0.0; alloc = None
for r in range(12):
    alloc = pl.decide(gs, t, active, alloc)
    print("t", round(t,1), "alloc", [X[a].tolist() for a in alloc])
    for k in range(6):
        if not active.any(): break
        e, ok = pool.group_step(gs.true, alloc, active, t)
        e = float(e[0]); print("   step" if k<2 else "", end="") if False else None; print("   step", round(t,2), "->", round(e,2), ok[0].astype(int))
        active = active & ok[0] & np.array([tr.exit > e for tr in gs.true]); t = e
