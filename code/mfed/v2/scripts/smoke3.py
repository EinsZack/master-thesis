import sys, pickle, time, math, numpy as np
sys.path.insert(0, "/root/projects/mfed/v2")
from mobisched.system import Deployment, SPLITLENET12_CIFAR10 as W, candidates
from mobisched.group import GroupPool
from mobisched.groupsession import make_groups, GroupSession, GroupPlanner, run_group
segs = pickle.load(open("/root/projects/mfed/v2/data/segments.pkl", "rb"))
lib = pickle.load(open("/root/projects/mfed/v2/data/library_train.pkl", "rb"))
dep = Deployment(); X = candidates(W, dep.n_es, max_nodes=3); pool = GroupPool(X, W, dep)
print("K", pool.K)
gr = make_groups(segs, "test", dep, 6, 300, 3)
print({m: sum(g["mode"] == m for g in gr) for m in ("walk", "bike", "bus", "car")})
for g in gr:
    if g["mode"] not in ("car", "walk"): continue
    gs = GroupSession(dep, segs, g, 300)
    print(g["mode"], g["block"], "exits", [round(tr.exit, 1) for tr in gs.true], flush=True)
    for kind, per in [("stationary", math.inf), ("stationary", 30.0), ("knn", 30.0), ("oracle", 30.0)]:
        pl = GroupPlanner(pool, kind, per, lib=lib)
        t = time.perf_counter(); r = run_group(gs, pool, pl, 300)
        print("   %-10s R=%-4g %s  wall %.1fs dec %.2fs" % (kind, per, r, time.perf_counter() - t, np.median(pl.wall)), flush=True)
