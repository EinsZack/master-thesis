"""Run group experiments: python run_group_exp.py <name> <json-config>"""
import sys, os, json, pickle, math, time, hashlib
import multiprocessing as mp
import numpy as np
sys.path.insert(0, "/root/projects/mfed/v2")
from dataclasses import replace
from mobisched.system import Deployment, SPLITLENET12_CIFAR10 as W, candidates
from mobisched.group import GroupPool
from mobisched.groupsession import make_groups, GroupSession, GroupPlanner, run_group, initial_plan
INIT = {}

ROOT = "/root/projects/mfed/v2"
name = sys.argv[1]; cfg = json.loads(sys.argv[2])
SEGS = pickle.load(open(f"{ROOT}/data/segments.pkl", "rb"))
LIB = pickle.load(open(f"{ROOT}/data/library_train.pkl", "rb"))
dep_over = cfg.get("deployment", {})
DEP = replace(Deployment(), **{k: (tuple(v) if isinstance(v, list) else v) for k, v in dep_over.items()})
X = candidates(W, DEP.n_es, max_nodes=cfg.get("max_nodes", 3)); POOL = GroupPool(X, W, DEP)
H = cfg.get("horizon", 300); C = cfg.get("clients", 6)
GROUPS = make_groups(SEGS, cfg.get("split", "test"), DEP, C, H, cfg.get("per_mode", 40), modes=tuple(cfg.get("modes", ["walk", "bike", "bus", "car"])), reuse=cfg.get("reuse", 4))
METHODS = cfg["methods"]  # list of [label, kind, period]

def job(arg):
    gi, spec = arg
    label, kind, period = spec[:3]; opt = spec[3] if len(spec) > 3 else {}
    g = GROUPS[gi]
    gs = GroupSession(DEP, SEGS, g, H)
    pl = GroupPlanner(POOL, kind, float(period), lib=LIB, S=cfg.get("S", 5), screen=cfg.get("screen", 64), lead=cfg.get("lead", 3.0),
                      reconf=opt.get("reconf", cfg.get("reconf", 0.5)), gain_rule=opt.get("gain", False), horizon=opt.get("T", 20.0))
    key = (gi,)
    if key not in INIT: INIT[key] = initial_plan(gs, POOL)
    t = time.time(); r = run_group(gs, POOL, pl, H, init=INIT[key])
    r.update({"opt": opt, "group": gi, "mode": g["mode"], "method": label, "kind": kind, "period": float(period),
              "wall_s": time.time() - t, "members": g["members"], "block": g["block"]})
    return r

if __name__ == "__main__":
    out = f"{ROOT}/runs/{name}"; os.makedirs(out, exist_ok=True)
    mp_ = f"{out}/meta.json" if not os.path.exists(f"{out}/meta.json") else f"{out}/meta_{int(time.time())}.json"
    json.dump({"config": cfg, "deployment": DEP.__dict__, "K": int(POOL.K), "groups": len(GROUPS),
               "groups_per_mode": {m: sum(g["mode"] == m for g in GROUPS) for m in set(g["mode"] for g in GROUPS)}},
              open(mp_, "w"), indent=1, default=str)
    tasks = [(gi, m) for gi in range(len(GROUPS)) for m in METHODS]
    tasks.sort(key=lambda a: -1 if a[1][1] == "knn" else 0)  # long jobs first
    done = set()
    if os.path.exists(f"{out}/results.jsonl"):
        for line in open(f"{out}/results.jsonl"):
            r = json.loads(line); done.add((r["group"], r["method"]))
    tasks = [a for a in tasks if (a[0], a[1][0]) not in done]
    print("tasks", len(tasks), "groups", len(GROUPS), flush=True)
    with mp.get_context("fork").Pool(cfg.get("procs", 120)) as p, open(f"{out}/results.jsonl", "a") as f:
        for i, r in enumerate(p.imap_unordered(job, tasks)):
            f.write(json.dumps(r) + "\n"); f.flush()
            if i % 50 == 0: print(i, time.strftime("%H:%M:%S"), flush=True)
    print("done", flush=True)
