"""Causal trajectory scenarios: heading-frame residual nearest neighbours.

Features are computed from the last 30 s of observed positions only. The library holds
training-user anchors with their next HMAX seconds of displacement expressed in the
heading frame of the anchor. A query takes the k nearest anchors (standardised
features), and each scenario is the query's constant-velocity extrapolation plus the
neighbour's residual w.r.t. its own constant velocity, rotated to the query heading.
"""
import numpy as np
HMAX = 90

def _vel(x, y, span):
    t = np.arange(-span, 1, dtype=float)
    xs, ys = x[-span - 1:], y[-span - 1:]
    tc = t - t.mean(); den = tc @ tc
    return np.array([tc @ (xs - xs.mean()), tc @ (ys - ys.mean())]) / den

def features(x, y):
    """x,y: last 31 positions at 1 s (x[-1] is now)."""
    v10, v30 = _vel(x, y, 10), _vel(x, y, 30)
    sp10 = np.hypot(*v10)
    h = v10 / sp10 if sp10 > 0.3 else (v30 / np.hypot(*v30) if np.hypot(*v30) > 0.3 else np.array([1.0, 0.0]))
    rot = np.array([[h[0], h[1]], [-h[1], h[0]]])  # world -> heading frame
    a30 = rot @ v30
    sp3 = np.hypot(x[-1] - x[-4], y[-1] - y[-4]) / 3
    return np.array([sp10, a30[0], a30[1], sp3]), rot, sp10

class Library:
    def __init__(self, segments, every=10, k=9, lam=1.0, seed=0):
        F, D = [], []
        for s in segments:
            x, y = s["x"].astype(float), s["y"].astype(float)
            for i in range(30, len(x) - HMAX, every):
                f, rot, sp = features(x[i - 30:i + 1], y[i - 30:i + 1])
                d = rot @ np.vstack([x[i + 1:i + HMAX + 1] - x[i], y[i + 1:i + HMAX + 1] - y[i]])
                d[0] -= sp * np.arange(1, HMAX + 1)   # residual to own constant velocity
                F.append(f); D.append(d.T.astype(np.float32))
        self.F = np.array(F, np.float32); self.D = np.array(D)
        self.mu = self.F.mean(0); self.sd = np.maximum(self.F.std(0), 0.5)
        self.Fz = (self.F - self.mu) / self.sd
        self.k, self.lam = k, lam

    def scenarios(self, x, y, horizon):
        """list of (weight, xs, ys) with positions at 0..horizon s relative to now."""
        f, rot, sp = features(x, y)
        d = np.mean(((self.Fz - (f - self.mu) / self.sd)) ** 2, 1)
        idx = np.argpartition(d, self.k)[:self.k]
        w = 1 / (1 + d[idx]); w /= w.sum()
        u = np.arange(0, horizon + 1, dtype=float)
        inv = rot.T
        out = []
        for j, wj in zip(idx, w):
            res = np.vstack([[0, 0], self.D[j][:horizon]]).T
            loc = np.vstack([sp * u, np.zeros_like(u)]) + self.lam * res
            p = inv @ loc
            out.append((float(wj), x[-1] + p[0], y[-1] + p[1]))
        return out

def stationary(x, y, horizon):
    u = np.arange(0, horizon + 1, dtype=float)
    return [(1.0, x[-1] + 0 * u, y[-1] + 0 * u)]

def constant_velocity(x, y, horizon):
    v = _vel(x, y, 10); u = np.arange(0, horizon + 1, dtype=float)
    return [(1.0, x[-1] + v[0] * u, y[-1] + v[1] * u)]
