import sys, pickle, math, numpy as np
sys.path.insert(0, "/root/projects/mfed/v2")
from mobisched.system import Deployment, SPLITLENET12_CIFAR10 as W, candidates
from mobisched.group import GroupPool
import mobisched.groupsession as G
segs = pickle.load(open("/root/projects/mfed/v2/data/segments.pkl", "rb"))
lib = pickle.load(open("/root/projects/mfed/v2/data/library_train.pkl", "rb"))
dep = Deployment(); X = candidates(W, dep.n_es, max_nodes=3); pool = GroupPool(X, W, dep)
cars = [g for g in G.make_groups(segs, "test", dep, 6, 300, 10) if g["mode"] == "car"]
orig = pool.group_step
for gi in range(4):
    gs = G.GroupSession(dep, segs, cars[gi], 300)
    for kind in ["oracle", "knn"]:
        log = []
        def wrapped(tracks, alloc, active, t0, **kw):
            r = orig(tracks, alloc, active, t0, **kw)
            if tracks is gs.true: log.append((round(t0, 2), round(float(r[0][0]) - t0, 2), int(active.sum()), tuple(int(a) for a in alloc)))
            return r
        pool.group_step = wrapped
        res = G.run_group(gs, pool, G.GroupPlanner(pool, kind, 30.0, lib=lib), 300)
        pool.group_step = orig
        durs = [l[1] for l in log]
        print(gi, kind, res["client_steps"], "steps", len(log), "median dur", np.median(durs), "max", max(durs), "exits", [round(t.exit) for t in gs.true])
        if kind == "knn":
            big = [l for l in log if l[1] > 3]
            for l in big[:3]: print("   slow", l[:3], [X[a].tolist() for a in l[3]])
