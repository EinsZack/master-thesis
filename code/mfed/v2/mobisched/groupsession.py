"""Group sessions (constructed concurrency) and the round-level planners."""
import hashlib, math, time
import numpy as np
from .system import Track
from . import predict
from .session import HIST

def release_points(segments, split, horizon, every=30):
    out = []
    for j, s in enumerate(segments):
        if s["split"] != split: continue
        n = len(s["x"])
        for i in range(HIST, n - horizon - 62, every):
            out.append((j, i, s["mode"], s["user"], float(s["x"][i]), float(s["y"][i])))
    return out

def make_groups(segments, split, dep, C, horizon, per_mode, seed="g2", modes=("walk", "bike", "bus", "car"), reuse=4):
    """mode-homogeneous groups of C distinct segments whose release lies in the same block."""
    L = dep.site * dep.block
    pts = release_points(segments, split, horizon)
    groups = []
    for mode in modes:
        byblock = {}
        for j, i, m, u, x, y in pts:
            if m != mode: continue
            b = (math.floor(x / L), math.floor(y / L))
            byblock.setdefault(b, {}).setdefault(j, []).append(i)
        cand = []
        for b, segs in sorted(byblock.items()):
            if len(segs) < C: continue
            js = sorted(segs)
            rng = np.random.default_rng(int(hashlib.sha256(f"{seed}{b}".encode()).hexdigest()[:8], 16))
            n_g = min(reuse, max(1, len(js) // C * 2))
            seen = set()
            for g in range(n_g):
                mem = tuple(sorted(rng.choice(js, C, replace=False).tolist()))
                if mem in seen: continue
                seen.add(mem)
                rel = [segs[j][int(rng.integers(len(segs[j])))] for j in mem]
                cand.append({"mode": mode, "block": list(b), "members": [list(m) for m in zip(mem, rel)],
                             "key": hashlib.sha256(f"{seed}{b}{mem}{g}".encode()).hexdigest()})
        cand.sort(key=lambda g: g["key"])
        groups += cand[:per_mode]
    return groups

class GroupSession:
    def __init__(self, dep, segments, group, horizon):
        self.dep, self.horizon, self.block = dep, horizon, tuple(group["block"])
        self.m = []
        for j, i0 in group["members"]:
            s = segments[j]; X, Y = s["x"].astype(float), s["y"].astype(float)
            tr = Track(dep, X[i0:i0 + horizon + 61], Y[i0:i0 + horizon + 61], self.block)
            self.m.append((X, Y, i0, tr))
        self.true = [m[3] for m in self.m]
        self.C = len(self.m)

    def history(self, j, t):
        X, Y, i0, _ = self.m[j]
        a = i0 + t + np.arange(-HIST, 1); idx = np.arange(len(X))
        return np.interp(a, idx, X), np.interp(a, idx, Y)

    def tracks(self, j, t, kind, horizon, lib, S):
        X, Y, i0, _ = self.m[j]
        if kind == "oracle":
            a = i0 + t + np.arange(0, horizon + 1); idx = np.arange(len(X))
            return [Track(self.dep, np.interp(a, idx, X), np.interp(a, idx, Y), self.block)]
        x, y = self.history(j, t)
        if kind == "stationary": sc = predict.stationary(x, y, horizon)
        elif kind == "cv": sc = predict.constant_velocity(x, y, horizon)
        else:
            sc = lib.scenarios(x, y, horizon)
            # S equal-weight draws by stratified inverse-CDF of the neighbour weights
            w = np.array([a[0] for a in sc]); cw = np.cumsum(w)
            rng = np.random.default_rng(int(hashlib.sha256(f"{j}{t:.3f}".encode()).hexdigest()[:8], 16))
            qs = (rng.permutation(S) + 0.5) / S
            sc = [sc[min(int(np.searchsorted(cw, q)), len(sc) - 1)] for q in qs]
        return [Track(self.dep, xs, ys, self.block) for _, xs, ys in sc]


class GroupPlanner:
    def __init__(self, pool, kind, period, lib=None, S=5, offsets=2, passes=2, reconf=0.1, screen=64, lead=3.0,
                 gain_rule=False, horizon=20.0):
        self.pool, self.kind, self.period, self.lib = pool, kind, period, lib
        self.S = S if kind == "knn" else 1
        self.offsets = offsets if (kind not in ("stationary",) and math.isfinite(period) and period > 0) else 1
        self.passes, self.reconf, self.screen, self.lead = passes, reconf, screen, lead
        self.gain_rule, self.T = gain_rule, horizon
        if period == 0 and gain_rule and kind not in ("stationary",):
            self.offsets = offsets  # look-ahead points inside the benefit horizon
        self.wall = []

    def decide(self, gs, t, active, alloc, start=0.0):
        """plan at time t (information up to t) for a round that starts at t+start."""
        w0 = time.process_time()
        R = self.period if (math.isfinite(self.period) and self.period > 0) else (self.T if self.period == 0 else 30.0)
        H = int(math.ceil(R + start)) + 20
        kind = "stationary" if self.kind == "nearest" else self.kind
        trs = [gs.tracks(j, t, kind, H, self.lib, self.S) if active[j] else None for j in range(gs.C)]
        allowed = {}
        if self.kind == "nearest":  # all remote paths on the ES of the currently serving site
            for j in range(gs.C):
                if active[j]:
                    home = gs.true[j].site_at(np.array([t]))[0]
                    xe = self.pool.xe
                    allowed[j] = (self.pool.x0 == 0) & (xe[:, max(home, 0)] == xe.sum(1))
        S = self.S
        offs = [start + R * m / self.offsets for m in range(self.offsets)]
        pool = self.pool
        warm_start = alloc is not None
        alloc = np.array(alloc if alloc is not None else [-1] * gs.C)
        cur0 = alloc.copy()
        # initial allocation: per-terminal best when alone (first scenario, offset 0)
        for j in range(gs.C):
            if active[j] and alloc[j] < 0:
                only = np.zeros(gs.C, bool); only[j] = True
                tr = [trs[i][0] if trs[i] else None for i in range(gs.C)]
                e, ok, own = pool.group_step(tr, np.zeros(gs.C, int), only, 0.0, vary=j, cand=np.arange(pool.K))
                oj = own[:, j] if j not in allowed else np.where(allowed[j], own[:, j], np.inf)
                alloc[j] = int(np.argmin(oj))
        combos = [(s, o) for s in range(S) for o in offs]
        def evaluate(j, cand, s, o):
            tr = [trs[i][s] if trs[i] else None for i in range(gs.C)]
            act = np.array([bool(active[i]) and tr[i].exit > o for i in range(gs.C)])
            if not act[j]:
                return np.zeros(len(cand))
            e, ok, own = pool.group_step(tr, alloc, act, o, vary=j, cand=cand)
            dur = np.maximum(e - o, 1e-6)
            # group client-step rate; own finishing time breaks ties (e.g. predicted exit)
            v = ok.sum(1) / dur + 1e-3 / np.maximum(own[:, j] - o, 1e-6)
            if j in allowed: v = np.where(allowed[j][cand], v, -np.inf)
            return v
        def score(j):
            allc = np.arange(pool.K)
            v0 = evaluate(j, allc, *combos[0])
            if len(combos) == 1 or not self.screen:
                return allc, v0
            cand = np.unique(np.concatenate([np.argsort(-v0, kind="stable")[:self.screen], [alloc[j]]]))
            val = v0[cand].copy()
            for c in combos[1:]:
                val += evaluate(j, cand, *c)
            return cand, val / len(combos)
        for _ in range(self.passes if warm_start is False else 1):
            changed = False
            for j in range(gs.C):
                if not active[j]: continue
                cand, v = score(j); i = int(np.argmax(v)); b = int(cand[i])
                cur = np.flatnonzero(cand == alloc[j])
                if b != alloc[j] and (len(cur) == 0 or v[i] > v[cur[0]] + 1e-12):
                    alloc[j] = b; changed = True
            if not changed: break
        if self.gain_rule and warm_start and np.any(alloc != cur0):
            rn, rc = self._rate(gs, trs, alloc, active, combos), self._rate(gs, trs, cur0, active, combos)
            # switch only if the predicted extra client-steps over the horizon exceed what the
            # reconfiguration pause costs at the new rate
            if (rn - rc) * self.T <= self.reconf * rn:
                alloc = cur0.copy()
        self.wall.append(time.process_time() - w0)
        return alloc

    def _rate(self, gs, trs, alloc, active, combos):
        v = 0.0
        for s, o in combos:
            tr = [trs[i][s] if trs[i] else None for i in range(gs.C)]
            act = np.array([bool(active[i]) and tr[i].exit > o for i in range(gs.C)])
            if not act.any(): continue
            e, ok, own = self.pool.group_step(tr, alloc, act, o)
            v += float(ok[0].sum() / max(e[0] - o, 1e-6)) if np.isfinite(e[0]) else 0.0
        return v / len(combos)


def initial_plan(gs, pool):
    """common starting allocation for every method: snapshot plan at release (t=0)."""
    pl = GroupPlanner(pool, "stationary", math.inf)
    return pl.decide(gs, 0.0, np.array([tr.exit > 0 for tr in gs.true]), None)


def run_group(gs, pool, planner, horizon, init=None, trace=None):
    """All methods start from the same snapshot allocation `init` at t=0.
    Round methods (period R): the plan for the round starting at t_k is computed from the
    information available at t_k - lead and takes effect at the first step boundary at or
    after max(t_k, t_plan + CPU time). Step methods (R=0): a plan is triggered at a step
    boundary with the information at that time and takes effect at the first step
    boundary after its CPU time (non-blocking). Changing allocation costs `reconf` s."""
    C = gs.C; exits = np.array([tr.exit for tr in gs.true]); active = exits > 0; t = 0.0
    alloc = np.array(init if init is not None else initial_plan(gs, pool))
    per = planner.period; lead = planner.lead if per > 0 else 0.0
    next_round = per if (math.isfinite(per) and per > 0) else (0.0 if per == 0 else math.inf)
    pending = None; samples = 0; steps = 0; wasted = 0; decisions = 0; changes = 0; plan_cpu = []
    d = planner.reconf
    while active.any():
        if pending is None and math.isfinite(next_round) and t >= next_round - lead - 1e-9:
            start = max(next_round - t, 0.0) if per > 0 else 0.0
            new = planner.decide(gs, t, active, alloc, start=start); cpu = planner.wall[-1]; plan_cpu.append(cpu)
            decisions += 1
            pending = (new, max(t + start, t + cpu))
            next_round = next_round + per if per > 0 else math.inf
        if pending is not None and t >= pending[1] - 1e-9:
            new = pending[0]; pending = None
            if np.any(new[active] != alloc[active]):
                d += planner.reconf; changes += 1
            alloc = new
            if per == 0: next_round = t
        e, ok, _ = pool.group_step(gs.true, alloc, active, t + d)
        d = 0.0
        e, ok = float(e[0]), ok[0]
        lost = active & ~ok & (exits <= (min(e, horizon) if math.isfinite(e) else horizon))
        if not math.isfinite(e) or e > horizon:
            wasted += int(lost.sum()) if not math.isfinite(e) else 0
            break
        samples += int(ok.sum()); steps += 1; wasted += int(lost.sum())
        if trace is not None:
            trace.append({"t0": t, "t1": e, "alloc": [int(a) for a in alloc], "active": active.tolist(), "ok": ok.tolist(),
                          "site": [int(tr.site_at(np.array([t]))[0]) for tr in gs.true]})
        active = active & ok & (exits > e)
        t = e
        if per == 0 and pending is None: next_round = t
    return {"client_steps": samples, "group_steps": steps, "wasted_client_steps": wasted,
            "decisions": decisions, "reconfigs": changes, "t_end": t,
            "plan_cpu_median": float(np.median(plan_cpu)) if plan_cpu else 0.0,
            "plan_cpu_p95": float(np.percentile(plan_cpu, 95)) if plan_cpu else 0.0,
            "service_s": float(np.sum(np.minimum(exits, horizon)))}
