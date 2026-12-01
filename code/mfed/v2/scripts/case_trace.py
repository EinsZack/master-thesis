"""Record per-step allocations for a few groups (for the timeline figure)."""
import sys, json, pickle, math
sys.path.insert(0, "/root/projects/mfed/v2")
import numpy as np
from mobisched.system import Deployment, SPLITLENET12_CIFAR10 as W, candidates
from mobisched.group import GroupPool
from mobisched.groupsession import make_groups, GroupSession, GroupPlanner, run_group, initial_plan
segs = pickle.load(open("/root/projects/mfed/v2/data/segments.pkl", "rb"))
lib = pickle.load(open("/root/projects/mfed/v2/data/library_train.pkl", "rb"))
dep = Deployment(); X = candidates(W, dep.n_es, max_nodes=3); pool = GroupPool(X, W, dep)
groups = make_groups(segs, "test", dep, 6, 300, 60)
gi = int(sys.argv[1])
gs = GroupSession(dep, segs, groups[gi], 300); init = initial_plan(gs, pool)
out = {"group": gi, "mode": groups[gi]["mode"], "X": X.tolist(), "exits": [float(tr.exit) for tr in gs.true], "runs": {}}
out["traj"] = [{"x": (m[0][m[2]:m[2]+301]).tolist(), "y": (m[1][m[2]:m[2]+301]).tolist()} for m in gs.m]
out["block"] = gs.block; out["site"] = dep.site
for label, kind, per, opt in [("fedflas_once", "stationary", math.inf, {}), ("reactive_step", "stationary", 0, {}),
                              ("mfed_hs", "knn", 0, {"gain": True, "T": 10.0}), ("mfed", "cv", 0, {"gain": True, "T": 10.0})]:
    tr = []
    pl = GroupPlanner(pool, kind, per, lib=lib, reconf=0.5, gain_rule=opt.get("gain", False), horizon=opt.get("T", 20.0))
    r = run_group(gs, pool, pl, 300, init=init, trace=tr)
    out["runs"][label] = {"result": r, "trace": tr}
    print(label, r, flush=True)
json.dump(out, open(f"/root/projects/mfed/v2/runs/case_{gi}.json", "w"))
