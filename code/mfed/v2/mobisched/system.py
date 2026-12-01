"""Edge deployment, workload database and the radio/route state along a trajectory.

Deployment: the plane is tiled by square edge sites of side SITE metres; a service
area ("block") is a BxB group of sites, each with one edge server (ES). Access points
(AP) tile the plane with side CELL metres; every AP is wired to the ES of its own
site by a metro link and reaches the other ES of the block through a backhaul with
per-hop latency. Radio rate decreases with distance to the serving AP centre; an AP
change interrupts the radio for HANDOVER seconds. Leaving the block ends service.
"""
from dataclasses import dataclass, field
import itertools, math
import numpy as np

MiB = 1.0
@dataclass(frozen=True)
class Deployment:
    cell: float = 200.0
    site: float = 1200.0
    block: int = 2
    r_max: float = 60.0          # MiB/s at AP centre (FedFlas range 10-60 MB/s)
    r_min: float = 10.0          # MiB/s at AP corner
    handover: float = 0.10       # s radio interruption per AP change
    metro_bw: float = 119.2      # MiB/s (1 Gb/s) AP -> ES of same site
    metro_lat: float = 0.001
    bh_bw: float = 11.92         # MiB/s (100 Mb/s) inter-site backhaul
    bh_lat: float = 0.005        # s per site hop
    client_gflops: float = 38.0              # FedFlas terminals: 31-45 GFLOPS
    client_spread: tuple = (31.0, 45.0)      # heterogeneous terminals in a group
    es_gflops: tuple = (800.0, 500.0, 600.0, 400.0)  # FedFlas ES: 400-800 GFLOPS
    dt: float = 0.05             # s resolution of radio integration

    @property
    def n_es(self): return self.block * self.block

    def client_gflops_list(self, C):
        if C == 1: return [self.client_gflops]
        a, b = self.client_spread
        return [a + (b - a) * j / (C - 1) for j in range(C)]

    def hops(self, a, b):
        """site-index distance (Manhattan) inside the block; a,b arrays of ES ids."""
        B = self.block
        return np.abs(a % B - b % B) + np.abs(a // B - b // B)

    def wired(self, src_site, es, mib):
        """time to move `mib` from site src_site (ES id of the site) to ES `es`."""
        h = self.hops(src_site, es)
        return np.where(h == 0, self.metro_lat + mib / self.metro_bw, h * self.bh_lat + mib / self.bh_bw)


@dataclass(frozen=True)
class Workload:
    """Per-path quantities of FedFlas' own scheduler database (SplitLeNet12/CIFAR-10).

    Indexed by spatial split s (s x s grid tiles is not implied; s paths). Transfer in MiB,
    compute in MFLOP, all per batch. (s,0..3) transfers: forward offload, forward return,
    backward offload, per-path parameter-gradient; compute: conv FP per path, FC FP,
    FC BP (client totals), conv BP per path.
    """
    name: str
    splits: tuple
    up: dict; ret: dict; gdown: dict; pgrad: dict
    fp: dict; bp: dict
    fc_fp: float; fc_bp: float
    params_mib: float

SPLITLENET12_CIFAR10 = Workload(
    "SplitLeNet12-CIFAR10", (4, 9, 16),
    up={4: 4.23, 9: 2.64, 16: 1.98}, ret={4: 1.125, 9: 0.5, 16: 0.28125},
    gdown={4: 1.125, 9: 0.5, 16: 0.28125}, pgrad={4: 1.0948, 9: 1.0948, 16: 1.0948},
    fp={4: 9424.0, 9: 5268.0, 16: 3654.0}, bp={4: 18848.0, 9: 10536.0, 16: 7308.0},
    fc_fp=455.0, fc_bp=910.0, params_mib=1.0948)


def candidates(workload, n_es, max_nodes=None):
    """All integer allocations x=(x_local, x_es1..x_esE), sum x = s, s in workload.splits."""
    rows = []
    for s in workload.splits:
        for c in itertools.combinations(range(s + n_es), n_es):  # stars and bars
            parts, prev = [], -1
            for b in c:
                parts.append(b - prev - 1); prev = b
            parts.append(s + n_es - prev - 1)
            if max_nodes and sum(p > 0 for p in parts) > max_nodes:
                continue
            rows.append((s, *parts))
    return np.array(rows, dtype=np.int64)


class Track:
    """Radio/route state along one trajectory on a dt grid, relative to its own t=0.

    x,y: positions at 1 s resolution starting at t=0. origin_block fixes the service
    area (the block that contains the position at release); time outside it = no service.
    """
    def __init__(self, dep, x, y, block_xy):
        self.dep = dep
        T = len(x) - 1
        g = np.arange(0, T + 1e-9, dep.dt)
        xs = np.interp(g, np.arange(T + 1), x); ys = np.interp(g, np.arange(T + 1), y)
        bx, by = block_xy
        L = dep.site * dep.block
        inside = (xs >= bx * L) & (xs < (bx + 1) * L) & (ys >= by * L) & (ys < (by + 1) * L)
        ex = np.flatnonzero(~inside)
        self.exit = float(g[ex[0]]) if len(ex) else math.inf
        if len(ex):  # first exit ends service; re-entry does not resume this session
            inside[ex[0]:] = False
        sx = np.floor((xs - bx * L) / dep.site).astype(int); sy = np.floor((ys - by * L) / dep.site).astype(int)
        site = np.where(inside, sy * dep.block + sx, -1)
        ax = np.floor(xs / dep.cell); ay = np.floor(ys / dep.cell)
        ap = ax * 1000003 + ay
        cx = (ax + .5) * dep.cell; cy = (ay + .5) * dep.cell
        d = np.hypot(xs - cx, ys - cy) / (dep.cell / math.sqrt(2))
        rate = dep.r_max - (dep.r_max - dep.r_min) * np.clip(d, 0, 1)
        change = np.flatnonzero(ap[1:] != ap[:-1]) + 1
        out = np.zeros(len(g), bool)
        n_ho = max(1, int(round(dep.handover / dep.dt)))
        for c in change:
            out[c:c + n_ho] = True
        rate = np.where(out | ~inside, 0.0, rate)
        self.g, self.site, self.rate, self.n_handover = g, site, rate, len(change)
        self.cap = np.concatenate([[0.0], np.cumsum(rate[:-1] * dep.dt)])  # MiB delivered by g[i]
        self.T = g[-1]

    def cap_at(self, t):
        return np.interp(t, self.g, self.cap, right=np.inf)

    def time_of(self, v):
        """earliest time at which cumulative capacity reaches v (inf if beyond horizon)."""
        i = np.searchsorted(self.cap, v, side="left")
        i = np.clip(i, 1, len(self.cap) - 1)
        c0, c1 = self.cap[i - 1], self.cap[i]
        t = self.g[i - 1] + np.where(c1 > c0, (v - c0) / np.maximum(c1 - c0, 1e-12), 0.0) * self.dep.dt
        return np.where(v > self.cap[-1], np.inf, np.where(v <= 0, 0.0, t))

    def site_at(self, t):
        i = np.clip(np.round(np.nan_to_num(np.asarray(t, float), nan=0.0, posinf=self.T, neginf=0.0) / self.dep.dt).astype(int), 0, len(self.g) - 1)
        return self.site[i]
