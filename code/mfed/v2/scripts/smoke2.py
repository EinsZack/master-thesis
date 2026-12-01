import sys, pickle, time, numpy as np
sys.path.insert(0, "/root/projects/mfed/v2")
from mobisched.system import Deployment, SPLITLENET12_CIFAR10 as W, candidates
from mobisched.step import Pool
from mobisched.session import sample_sessions, Session, Planner, run_session
segs = pickle.load(open("/root/projects/mfed/v2/data/segments.pkl", "rb"))
lib = pickle.load(open("/root/projects/mfed/v2/data/library_train.pkl", "rb"))
dep = Deployment(); X = candidates(W, dep.n_es); pool = Pool(X, W, dep)
ss = [s for s in sample_sessions(segs, "test", 300, 6) if s["mode"] in ("car", "bus")]
for s in ss:
    ses = Session(dep, segs[s["seg"]], s["i0"], 300)
    e = pool.step_end(ses.true, 0.0); b = np.argsort(e)[:3]
    print(s["mode"], "exit", ses.true.exit, "ho", ses.true.n_handover, "best", [(X[i].tolist(), round(e[i], 3)) for i in b], flush=True)
    for per in [0.0, 30.0]:
        for kind in ["stationary", "cv", "knn", "oracle"]:
            pl = Planner(pool, kind, per, lib=lib)
            t = time.perf_counter(); r = run_session(ses, pool, {"type": "plan", "planner": pl})
            print("   R=%g %-10s steps %4d rate %.1f wasted %d dec %d  wall %.1fs (%.3f/dec)" % (per, kind, r["steps"], r["rate_per_min"], r["wasted_steps"], r["decisions"], time.perf_counter() - t, np.median(pl.wall)), flush=True)
