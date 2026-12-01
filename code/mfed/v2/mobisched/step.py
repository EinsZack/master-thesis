"""Vectorised completion time of one FedFlas training step for K candidate allocations.

The step follows the DAG of chapter 3: forward offload of each remote path over the
shared radio uplink -> wired route to its ES -> FIFO compute on that ES -> wired route
back to the AP currently serving the terminal -> radio downlink (FIFO) -> fusion,
FC forward/backward on the terminal -> backward offload -> ES backward (FIFO, after
its forward queue) -> per-ES parameter-gradient sum sent to a coordinator ES ->
reduce -> broadcast to every node that holds the middle segment (blocking). Local
paths run on the terminal CPU. All routes are evaluated at the time the message is
sent, so an AP/site change during the step re-routes the remaining messages.
"""
import numpy as np

class Pool:
    def __init__(self, X, workload, dep):
        self.X = X; self.K = len(X); self.dep = dep; self.w = workload
        s = X[:, 0]; x = X[:, 1:]
        self.s, self.x0, self.xe = s, x[:, 0], x[:, 1:]
        E = dep.n_es; P = int(self.xe.sum(1).max())
        slot = -np.ones((self.K, P), int)
        for k in range(self.K):
            seq, r = [], 0
            while len(seq) < self.xe[k].sum():
                seq += [e for e in range(E) if self.xe[k, e] > r]; r += 1
            slot[k, :len(seq)] = seq
        self.slot, self.P = slot, P
        g = lambda d: np.array([d[v] for v in s], float)
        self.up, self.ret, self.gd = g(workload.up), g(workload.ret), g(workload.gdown)
        self.fp, self.bp = g(workload.fp) / 1e3, g(workload.bp) / 1e3  # GFLOP
        self.F = np.array(dep.es_gflops)
        self.fc = (workload.fc_fp + workload.fc_bp) / 1e3
        self.pg = workload.params_mib
        self.coord = np.argmax(self.xe, 1)
        self.remote = self.xe.sum(1) > 0
        self.radio_mib = self.xe.sum(1) * (self.up + self.ret + self.gd) + (self.x0 > 0) * 2 * self.pg
        self.gflop = s * (self.fp + self.bp) + self.fc

    def step_end(self, tr, t0, idx=None):
        """completion time on Track tr for candidates idx (default all) starting at t0 (vector)."""
        dep = self.dep
        k = np.arange(self.K) if idx is None else np.asarray(idx)
        n = len(k); t0 = np.broadcast_to(np.asarray(t0, float), (n,)).copy()
        slot = self.slot[k]; up, ret, gd = self.up[k], self.ret[k], self.gd[k]
        fp, bp, x0 = self.fp[k], self.bp[k], self.x0[k]
        Fc = dep.client_gflops; F = self.F
        rows = np.arange(n)
        valid = slot >= 0; es = np.where(valid, slot, 0)
        c0 = tr.cap_at(t0)
        cum = up[:, None] * (np.cumsum(valid, 1))
        u = tr.time_of(c0[:, None] + cum)
        su = tr.site_at(u)
        a = np.where(su >= 0, u + dep.wired(np.maximum(su, 0), es, up[:, None]), np.inf)
        last = np.repeat(t0[:, None], dep.n_es, 1)
        f = np.full(slot.shape, -np.inf)
        for p in range(self.P):
            v = valid[:, p]; e = es[:, p]
            st = np.maximum(a[:, p], last[rows, e]); fin = st + fp / F[e]
            f[:, p] = np.where(v, fin, -np.inf)
            last[rows, e] = np.where(v, fin, last[rows, e])
        sf = tr.site_at(f)
        rr = np.where(valid, np.where(sf >= 0, f + dep.wired(es, np.maximum(sf, 0), ret[:, None]), np.inf), np.inf)
        order = np.sort(rr, 1)
        ptr = np.zeros(n); dmax = t0.copy(); nv = valid.sum(1)
        for p in range(self.P):
            r = order[:, p]; v = p < nv
            vv = np.maximum(tr.cap_at(r), ptr) + ret
            d = tr.time_of(vv)
            ptr = np.where(v, vv, ptr); dmax = np.where(v, np.maximum(dmax, d), dmax)
        fusion = np.maximum(dmax, t0 + x0 * fp / Fc)
        c1 = fusion + self.fc / Fc
        cg = tr.cap_at(c1)[:, None] + gd[:, None] * np.cumsum(valid, 1)
        g = tr.time_of(cg); sg = tr.site_at(g)
        b = np.where(sg >= 0, g + dep.wired(np.maximum(sg, 0), es, gd[:, None]), np.inf)
        H = np.full((n, dep.n_es), -np.inf)
        for p in range(self.P):
            v = valid[:, p]; e = es[:, p]
            st = np.maximum(b[:, p], last[rows, e]); fin = st + bp / F[e]
            last[rows, e] = np.where(v, fin, last[rows, e])
            H[rows, e] = np.where(v, np.maximum(H[rows, e], fin), H[rows, e])
        lb = c1 + x0 * bp / Fc
        coord = self.coord[k]; remote = self.remote[k]
        used = self.xe[k] > 0
        Eidx = np.arange(dep.n_es)[None, :]
        arr = np.where(used, H + dep.wired(Eidx, coord[:, None], self.pg), -np.inf)
        recv = arr.max(1)
        ul = tr.time_of(tr.cap_at(lb) + self.pg); sul = tr.site_at(ul)
        cl = np.where(sul >= 0, ul + dep.wired(np.maximum(sul, 0), coord, self.pg), np.inf)
        recv = np.where(x0 > 0, np.maximum(recv, cl), recv)
        bc = np.where(used, recv[:, None] + dep.wired(coord[:, None], Eidx, self.pg), -np.inf).max(1)
        srv = tr.site_at(recv)
        cd = np.where(srv >= 0, recv + dep.wired(coord, np.maximum(srv, 0), self.pg), np.inf)
        cdl = tr.time_of(tr.cap_at(cd) + self.pg)
        end = np.where(remote, np.maximum(bc, np.where(x0 > 0, cdl, -np.inf)), lb)
        end = np.maximum(end, lb)
        return np.where(np.isnan(end), np.inf, end)
