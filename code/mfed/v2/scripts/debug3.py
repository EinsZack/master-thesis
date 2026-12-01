import sys, pickle, math, numpy as np
sys.path.insert(0, "/root/projects/mfed/v2")
from mobisched.system import Deployment, SPLITLENET12_CIFAR10 as W, candidates
from mobisched.group import GroupPool
import mobisched.groupsession as G
segs = pickle.load(open("/root/projects/mfed/v2/data/segments.pkl", "rb"))
lib = pickle.load(open("/root/projects/mfed/v2/data/library_train.pkl", "rb"))
dep = Deployment(); X = candidates(W, dep.n_es, max_nodes=3); pool = GroupPool(X, W, dep)
gr = [g for g in G.make_groups(segs, "test", dep, 6, 300, 10) if g["mode"] == "car"][0]
gs = G.GroupSession(dep, segs, gr, 300)
act = np.ones(6, bool)
for kind in ["oracle", "stationary", "knn"]:
    pl = G.GroupPlanner(pool, kind, 30.0, lib=lib)
    a = pl.decide(gs, 0.0, act, None)
    e, ok, own = pool.group_step(gs.true, a, act, 0.0)
    print(kind, [X[i].tolist() for i in a], "true step", e, own.round(2))
    if kind == "knn":
        trs = [gs.tracks(j, 0.0, "knn", 50, lib, 5) for j in range(6)]
        for j in range(6):
            print("  client", j, "true exit", gs.true[j].exit, "scen exits", [round(t.exit, 1) for t in trs[j]],
                  "true pos10", gs.true[j].site[200], "scen site10", [t.site[200] for t in trs[j]])
        for s in range(5):
            tr = [trs[i][s] for i in range(6)]
            e, ok, own = pool.group_step(tr, a, act, 0.0); print("  scen", s, e, ok.astype(int))
