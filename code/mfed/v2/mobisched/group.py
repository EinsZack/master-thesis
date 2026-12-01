"""Synchronous multi-terminal FedFlas training step on shared edge resources.

Shared resources (FIFO by readiness, stage-synchronous as in the chapter-3 latency
model: each server finishes its forward work before backward work):
  * every ES (compute),
  * every directed inter-site backhaul link (bytes), used whenever a message crosses
    sites; AP->ES of the same site uses the metro link (not a bottleneck).
Own resources: each terminal's radio (uplink and downlink queues), its CPU.
Gradient sharing: per-terminal-per-ES path gradient sums are reduced at one
coordinator ES and broadcast to all ES that executed paths and to terminals that hold
local paths. A terminal whose own part is not finished before it leaves the service
block is dropped from the step and from the group.
group_step is vectorised over K' alternative allocations of terminal `vary`.
"""
import numpy as np

class GroupPool:
    def __init__(self, X, workload, dep):
        self.X = X; self.K = len(X); self.dep = dep
        s = X[:, 0]; self.s = s; self.x0 = X[:, 1]; self.xe = X[:, 2:]
        E = dep.n_es; P = int(self.xe.sum(1).max()); self.P = P
        slot = -np.ones((self.K, P), int)
        for k in range(self.K):
            seq, r = [], 0
            while len(seq) < self.xe[k].sum():
                seq += [e for e in range(E) if self.xe[k, e] > r]; r += 1
            slot[k, :len(seq)] = seq
        self.slot = slot
        g = lambda d: np.array([d[v] for v in s], float)
        self.up, self.ret, self.gd = g(workload.up), g(workload.ret), g(workload.gdown)
        self.fp, self.bp = g(workload.fp) / 1e3, g(workload.bp) / 1e3
        self.fc = (workload.fc_fp + workload.fc_bp) / 1e3
        self.pg = workload.params_mib
        self.F = np.array(dep.es_gflops)
        self.gflop = s * (self.fp + self.bp) + self.fc
        E = dep.n_es
        self.link = -np.ones((E, E), int); c = 0
        for a in range(E):
            for b in range(E):
                if a != b: self.link[a, b] = c; c += 1
        self.n_links = c

    # ---- generic FIFO over resources -------------------------------------------------
    @staticmethod
    def _fifo(A, R, V, D, last):
        """slots with ready time A on resource R (-1: no shared resource, served at once)
        for duration D; returns finish times; `last` (n, n_res) updated in place."""
        n, Q = A.shape; rows = np.arange(n)
        order = np.argsort(np.where(V, A, np.inf), 1, kind="stable")
        out = np.where(V & (R < 0), A + D, np.inf)
        nv = V.sum(1)
        for q in range(Q):
            v = q < nv
            if not v.any(): break
            sl = order[:, q]; r = R[rows, sl]; shared = v & (r >= 0)
            if not shared.any(): continue
            rr = np.maximum(r, 0)
            st = np.maximum(A[rows, sl], last[rows, rr]); fin = st + D[rows, sl]
            ok = shared & np.isfinite(st)
            out[rows, sl] = np.where(ok, fin, out[rows, sl])
            last[rows, rr] = np.where(ok, fin, last[rows, rr])
        return out

    def _cross(self, src, dst, mib, A, V, last):
        """move mib from site src to ES dst for every slot ready at A."""
        dep = self.dep
        same = src == dst
        lk = np.where(same | (src < 0), -1, self.link[np.maximum(src, 0), dst])
        hops = dep.hops(np.maximum(src, 0), dst)
        D = np.where(same, dep.metro_lat + mib / dep.metro_bw, mib / dep.bh_bw)
        fin = self._fifo(np.where(src < 0, np.inf, A), lk, V & (src >= 0), D, last)
        return np.where(same, fin, fin + hops * dep.bh_lat)

    def group_step(self, tracks, alloc, active, t0, vary=None, cand=None):
        """Returns end (K',), ok (K',C), own (K',C) = each terminal's own finishing time."""
        dep = self.dep; C = len(tracks); E = dep.n_es; P = self.P
        n = 1 if cand is None else len(cand); t0 = float(t0)
        ks = [np.full(n, alloc[j]) if (cand is None or j != vary) else np.asarray(cand) for j in range(C)]
        shp = (n, C, P)
        U = np.full(shp, np.inf); SU = -np.ones(shp, int); ES = np.zeros(shp, int); V = np.zeros(shp, bool)
        DF = np.zeros(shp); DB = np.zeros(shp); UPB = np.zeros(shp); RETB = np.zeros(shp); GDB = np.zeros(shp)
        Fc = np.array(dep.client_gflops_list(C))
        for j in range(C):
            if not active[j]: continue
            k = ks[j]; tr = tracks[j]
            slot = self.slot[k]; valid = slot >= 0; es = np.where(valid, slot, 0)
            cum = self.up[k][:, None] * np.cumsum(valid, 1)
            u = tr.time_of(tr.cap_at(np.full(n, t0))[:, None] + cum)
            U[:, j] = np.where(valid, u, np.inf); SU[:, j] = tr.site_at(u); ES[:, j] = es; V[:, j] = valid
            DF[:, j] = self.fp[k][:, None] / self.F[es]; DB[:, j] = self.bp[k][:, None] / self.F[es]
            UPB[:, j] = self.up[k][:, None]; RETB[:, j] = self.ret[k][:, None]; GDB[:, j] = self.gd[k][:, None]
        fl = lambda a: a.reshape(n, -1)
        Vf = fl(V); ESf = fl(ES)
        link_last = np.full((n, self.n_links), t0); es_last = np.full((n, E), t0)
        A = self._cross(fl(SU), ESf, fl(UPB), fl(U), Vf, link_last)                    # uplink backhaul
        f = self._fifo(A, ESf, Vf & np.isfinite(A), fl(DF), es_last)                     # ES forward
        # route back to the site serving the terminal when the result is ready
        SF = np.stack([tracks[j].site_at(f.reshape(shp)[:, j]) if active[j] else -np.ones((n, P), int) for j in range(C)], 1)
        rr = self._cross_back(ESf, fl(SF), fl(RETB), f, Vf, link_last).reshape(shp)
        own = np.full((n, C), np.inf); okc = np.zeros((n, C), bool); c1s = {}; lbs = {}
        G = np.full(shp, np.inf); SG = -np.ones(shp, int)
        for j in range(C):
            if not active[j]: continue
            k = ks[j]; tr = tracks[j]; valid = V[:, j]; x0 = self.x0[k]
            order = np.sort(np.where(valid, rr[:, j], np.inf), 1); nv = valid.sum(1)
            ptr = np.zeros(n); dmax = np.full(n, t0)
            for p in range(P):
                v = p < nv
                if not v.any(): break
                vv = np.maximum(tr.cap_at(order[:, p]), ptr) + self.ret[k]
                d = tr.time_of(vv)
                ptr = np.where(v, vv, ptr); dmax = np.where(v, np.maximum(dmax, d), dmax)
            fusion = np.maximum(dmax, t0 + x0 * self.fp[k] / Fc[j])
            c1 = fusion + self.fc / Fc[j]
            g = tr.time_of(tr.cap_at(c1)[:, None] + self.gd[k][:, None] * np.cumsum(valid, 1))
            G[:, j] = np.where(valid, g, np.inf); SG[:, j] = tr.site_at(g)
            c1s[j] = c1; lbs[j] = c1 + x0 * self.bp[k] / Fc[j]
        B = self._cross(fl(SG), ESf, fl(GDB), fl(G), Vf, link_last)                     # backward offload
        h = self._fifo(B, ESf, Vf & np.isfinite(B), fl(DB), es_last).reshape(shp)        # ES backward
        load = np.zeros((n, E))
        for j in range(C):
            if active[j]: load += self.xe[ks[j]]
        coord = np.argmax(load, 1); usedE = load > 0
        recv = np.full(n, t0); Eidx = np.arange(E)[None, :]
        for j in range(C):
            if not active[j]: continue
            tr = tracks[j]; k = ks[j]; x0 = self.x0[k]; lb = lbs[j]
            hj = np.where(V[:, j], h[:, j], -np.inf)
            contrib = np.full(n, -np.inf)
            for e in range(E):
                he = np.where(ES[:, j] == e, hj, -np.inf).max(1)
                contrib = np.maximum(contrib, np.where(he > -np.inf, he + dep.wired(np.full(n, e), coord, self.pg), -np.inf))
            ul = tr.time_of(tr.cap_at(lb) + self.pg); sul = tr.site_at(ul)
            cl = np.where(sul >= 0, ul + dep.wired(np.maximum(sul, 0), coord, self.pg), np.inf)
            contrib = np.where(x0 > 0, np.maximum(contrib, cl), contrib)
            part = np.maximum(contrib, lb)
            own[:, j] = part
            okc[:, j] = part <= tr.exit
            recv = np.maximum(recv, np.where(okc[:, j], contrib, -np.inf))
        bc = np.where(usedE, recv[:, None] + dep.wired(coord[:, None], Eidx, self.pg), -np.inf).max(1)
        end = np.maximum(bc, recv)
        for j in range(C):
            if not active[j]: continue
            tr = tracks[j]; k = ks[j]; x0 = self.x0[k]
            srv = tr.site_at(recv)
            cd = np.where(srv >= 0, recv + dep.wired(coord, np.maximum(srv, 0), self.pg), np.inf)
            fin = np.maximum(np.where(x0 > 0, tr.time_of(tr.cap_at(cd) + self.pg), lbs[j]), lbs[j])
            okc[:, j] &= fin <= tr.exit
            own[:, j] = np.maximum(own[:, j], fin)
            end = np.maximum(end, np.where(okc[:, j], fin, -np.inf))
        end = np.where(okc.any(1), end, np.inf)
        return end, okc, own

    def _cross_back(self, es, site, mib, A, V, last):
        """ES -> serving site of the terminal (inverse direction of _cross)."""
        dep = self.dep
        same = es == site
        lk = np.where(same | (site < 0), -1, self.link[es, np.maximum(site, 0)])
        hops = dep.hops(es, np.maximum(site, 0))
        D = np.where(same, dep.metro_lat + mib / dep.metro_bw, mib / dep.bh_bw)
        fin = self._fifo(np.where(site < 0, np.inf, A), lk, V & (site >= 0) & np.isfinite(A), D, last)
        return np.where(same, fin, fin + hops * dep.bh_lat)
