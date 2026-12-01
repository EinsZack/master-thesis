"""Multi-step training sessions of one mobile terminal inside a service block."""
import hashlib, math, time
import numpy as np
from .system import Track
from . import predict

HIST = 30

def sample_sessions(segments, split, horizon, per_mode, seed="v2"):
    by = {}
    for j, s in enumerate(segments):
        if s["split"] != split or len(s["x"]) < HIST + horizon + 2:
            continue
        by.setdefault(s["mode"], {}).setdefault(s["user"], []).append(j)
    out = []
    for mode, users in sorted(by.items()):
        queues = {u: sorted(js, key=lambda j: hashlib.sha256(f"{seed}{j}".encode()).hexdigest()) for u, js in users.items()}
        picked = []
        while len(picked) < per_mode and any(queues.values()):
            for u in sorted(queues):
                if queues[u] and len(picked) < per_mode:
                    picked.append(queues[u].pop(0))
        for j in picked:
            s = segments[j]; n = len(s["x"])
            h = int(hashlib.sha256(f"{seed}r{j}".encode()).hexdigest(), 16)
            i0 = HIST + h % (n - HIST - horizon - 1)
            out.append({"seg": j, "i0": i0, "mode": mode, "user": s["user"]})
    return out

class Session:
    def __init__(self, dep, seg, i0, horizon):
        self.dep, self.horizon = dep, horizon
        self.X, self.Y = seg["x"].astype(float), seg["y"].astype(float)
        self.i0 = i0
        L = dep.site * dep.block
        self.block = (math.floor(self.X[i0] / L), math.floor(self.Y[i0] / L))
        self.true = Track(dep, self.X[i0:i0 + horizon + 1], self.Y[i0:i0 + horizon + 1], self.block)
        self.end = min(self.true.exit, horizon)

    def history(self, t):
        a = self.i0 + t + np.arange(-HIST, 1)
        idx = np.arange(len(self.X))
        return np.interp(a, idx, self.X), np.interp(a, idx, self.Y)

    def scenario_tracks(self, t, kind, horizon, lib=None):
        """tracks whose time 0 is the decision time t."""
        if kind == "oracle":
            a = self.i0 + t + np.arange(0, horizon + 1); idx = np.arange(len(self.X))
            xs, ys = np.interp(a, idx, self.X), np.interp(a, idx, self.Y)
            return [(1.0, Track(self.dep, xs, ys, self.block))]
        x, y = self.history(t)
        sc = {"stationary": predict.stationary, "cv": predict.constant_velocity}.get(kind)
        sc = sc(x, y, horizon) if sc else lib.scenarios(x, y, horizon)
        return [(w, Track(self.dep, xs, ys, self.block)) for w, xs, ys in sc]


def role_map(dep, role, home):
    """role=(s, x_local, x_home, x_r1, ...) -> absolute allocation given home ES."""
    E = dep.n_es
    others = sorted([e for e in range(E) if e != home], key=lambda e: (dep.hops(np.array(e), np.array(home)), -dep.es_gflops[e], e))
    x = np.zeros(E, int); x[home] = role[2]
    for r, e in zip(role[3:], others):
        x[e] = r
    return np.array([role[0], role[1], *x])


class Planner:
    """Chooses an allocation index from the pool for one decision."""
    def __init__(self, pool, kind, period=0.0, lib=None, horizon=30, delay=0.02, screen=300):
        self.pool, self.kind, self.period, self.lib = pool, kind, period, lib
        self.horizon, self.delay, self.screen = horizon, delay, screen
        self.index = {tuple(r): i for i, r in enumerate(pool.X)}
        self.wall = []

    def decide(self, ses, t):
        w0 = time.perf_counter()
        H = max(self.horizon, int(math.ceil(self.period)) + 1) if self.period > 0 else self.horizon
        tracks = ses.scenario_tracks(t, self.kind, H, self.lib)
        K = self.pool.K
        P = np.zeros(K); L = np.zeros(K)
        cand = np.arange(K)
        if self.period > 0 and self.screen and K > self.screen:
            e0 = np.zeros(K)
            for w, tr in tracks:
                e0 += w * np.minimum(self.pool.step_end(tr, 0.0), H)
            cand = np.argsort(e0, kind="stable")[:self.screen]
        for w, tr in tracks:
            if self.period <= 0:
                e = self.pool.step_end(tr, 0.0)
                ok = e <= min(tr.exit, H)
                P += w * ok; L += w * np.minimum(e, H)
            else:  # number of consecutive steps completed within the period
                tcur = np.zeros(K); cnt = np.zeros(K); first = np.full(K, np.inf)
                lim = min(tr.exit, self.period)
                alive = np.zeros(K, bool); alive[cand] = True; firstpass = True
                while alive.any():
                    idx = np.flatnonzero(alive)
                    e = self.pool.step_end(tr, tcur[idx], idx)
                    if firstpass: first[idx] = e; firstpass = False
                    done = e <= lim
                    cnt[idx[done]] += 1; tcur[idx[done]] = e[done]
                    alive[idx[~done]] = False
                P += w * np.where(alive | True, cnt, 0); L += w * np.minimum(first, H)
            if self.period > 0:
                P[np.setdiff1d(np.arange(K), cand)] = -1
        a = int(np.lexsort((np.arange(K), np.round(L, 9), -np.round(P, 9)))[0])
        self.wall.append(time.perf_counter() - w0)
        return a


def run_session(ses, pool, policy):
    """policy: dict(type='static', a=idx) | dict(type='role', role=...) | dict(type='plan', planner=P)."""
    dep = ses.dep; t = 0.0; steps = 0; wasted = 0.0; next_dec = 0.0; a = None; decisions = 0
    ends = []
    while True:
        d = 0.0
        if policy["type"] == "static":
            a = policy["a"]
        elif policy["type"] == "role":
            home = ses.true.site_at(np.array([t]))[0]
            if home < 0: break
            a = policy["index"][tuple(role_map(dep, policy["role"], home))]
        else:
            pl = policy["planner"]
            if a is None or pl.period <= 0 or t >= next_dec - 1e-9:
                a = pl.decide(ses, t); d = pl.delay; decisions += 1
                next_dec = t + d + pl.period
        e = float(pool.step_end(ses.true, np.array([t + d]), [a])[0])
        if e <= ses.end:
            steps += 1; t = e; ends.append(e)
        else:
            if ses.true.exit <= ses.horizon and e > ses.true.exit:
                wasted += 1
            break
    return {"steps": steps, "service_s": ses.end, "rate_per_min": 60 * steps / ses.end,
            "wasted_steps": wasted, "decisions": decisions, "exit": ses.true.exit <= ses.horizon,
            "handovers": int(ses.true.n_handover)}
