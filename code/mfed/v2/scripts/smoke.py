import sys, pickle, time, numpy as np
sys.path.insert(0, "/root/projects/mfed/v2")
from mobisched.system import Deployment, SPLITLENET12_CIFAR10 as W, candidates, Track
from mobisched.step import Pool
from mobisched.session import sample_sessions, Session, Planner, run_session
segs = pickle.load(open("/root/projects/mfed/v2/data/segments.pkl", "rb"))
dep = Deployment()
X = candidates(W, dep.n_es); print("K", len(X))
pool = Pool(X, W, dep)
ss = sample_sessions(segs, "test", 300, 3)
print(ss)
for s in ss[:12]:
    ses = Session(dep, segs[s["seg"]], s["i0"], 300)
    t = time.perf_counter(); e = pool.step_end(ses.true, 0.0); dt = time.perf_counter() - t
    best = np.argsort(e)[:3]
    print(s["mode"], "exit", ses.true.exit, "ho", ses.true.n_handover, "eval ms %.1f" % (dt * 1e3), "best", [(X[b].tolist(), round(e[b], 3)) for b in best], "worst finite", np.max(e[np.isfinite(e)]))
    for kind in ["stationary", "oracle"]:
        pl = Planner(pool, kind, 0.0)
        t = time.perf_counter(); r = run_session(ses, pool, {"type": "plan", "planner": pl})
        print("  ", kind, r, "wall %.1fs" % (time.perf_counter() - t))
