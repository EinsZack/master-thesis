"""GeoLife 1.3 transport-mode-labelled segments -> 1 s resampled local-metre tracks.

Only the 69 users that published labels.txt are used. Each GPS point inherits the
mode of the label interval that contains it; contiguous runs of one ground mode
(walk/bike/bus/car, car includes taxi) form segments. Gaps > MAX_GAP seconds or
implied speed > MAX_SPEED split segments; no interpolation across a gap.
"""
import zipfile, math, hashlib, json
from datetime import datetime, timezone
import numpy as np

ORIGIN = (39.9, 116.3)
R = 6371008.8
MODES = {"walk": "walk", "bike": "bike", "bus": "bus", "car": "car", "taxi": "car"}
MAX_GAP = 10.0
MAX_SPEED = 45.0
MIN_LEN = 120.0

def _epoch(date, time):
    return datetime.strptime(date + " " + time, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()

def _project(lat, lon):
    lat0 = math.radians(ORIGIN[0])
    x = R * np.radians(lon - ORIGIN[1]) * math.cos(lat0)
    y = R * np.radians(lat - ORIGIN[0])
    return x, y

def _labels(text):
    out = []
    for line in text.strip().splitlines()[1:]:
        a = line.split("\t")
        if len(a) < 3:
            continue
        m = MODES.get(a[2].strip())
        s = datetime.strptime(a[0], "%Y/%m/%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        e = datetime.strptime(a[1], "%Y/%m/%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        out.append((s, e, m))
    return sorted(out)

def extract(zip_path):
    z = zipfile.ZipFile(zip_path)
    names = z.namelist()
    users = sorted({n.split("/")[2] for n in names if n.endswith("labels.txt")})
    segments = []
    for u in users:
        labels = _labels(z.read(f"Geolife Trajectories 1.3/Data/{u}/labels.txt").decode())
        if not labels:
            continue
        ls = np.array([l[0] for l in labels]); le = np.array([l[1] for l in labels])
        lm = [l[2] for l in labels]
        for n in sorted(x for x in names if x.startswith(f"Geolife Trajectories 1.3/Data/{u}/Trajectory/") and x.endswith(".plt")):
            rows = z.read(n).decode().strip().splitlines()[6:]
            if len(rows) < 10:
                continue
            lat = np.array([float(r.split(",")[0]) for r in rows])
            lon = np.array([float(r.split(",")[1]) for r in rows])
            t = np.array([_epoch(r.split(",")[5], r.split(",")[6]) for r in rows])
            k = np.searchsorted(ls, t, side="right") - 1
            mode = np.array([lm[i] if i >= 0 and t[j] <= le[i] else None for j, i in enumerate(k)], dtype=object)
            x, y = _project(lat, lon)
            _split(u, n, t, x, y, mode, segments)
    return segments

def _split(user, name, t, x, y, mode, out):
    start = 0
    def flush(a, b):
        if b - a < 3 or mode[a] is None:
            return
        tt, xx, yy = t[a:b], x[a:b], y[a:b]
        if tt[-1] - tt[0] < MIN_LEN:
            return
        g = np.arange(math.ceil(tt[0]), math.floor(tt[-1]) + 1, 1.0)
        out.append({"user": user, "file": name.split("/")[-1], "mode": mode[a], "t0": float(g[0]),
                    "x": np.interp(g, tt, xx).astype(np.float32), "y": np.interp(g, tt, yy).astype(np.float32)})
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        bad = dt <= 0 or dt > MAX_GAP or math.hypot(x[i] - x[i - 1], y[i] - y[i - 1]) / max(dt, 1e-9) > MAX_SPEED
        if bad or mode[i] != mode[i - 1]:
            flush(start, i); start = i
    flush(start, len(t))

def user_split(user):
    h = int(hashlib.sha256(("v2-split-" + user).encode()).hexdigest(), 16) % 10
    return "train" if h < 6 else ("val" if h < 8 else "test")
