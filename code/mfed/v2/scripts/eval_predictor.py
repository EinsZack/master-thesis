import sys, pickle, numpy as np
sys.path.insert(0, "/root/projects/mfed/v2")
from mobisched import predict
segs = pickle.load(open("/root/projects/mfed/v2/data/segments.pkl", "rb"))
lib = pickle.load(open("/root/projects/mfed/v2/data/library_train.pkl", "rb"))
rng = np.random.default_rng(0)
for mode in ["walk", "bike", "bus", "car"]:
    ss = [s for s in segs if s["split"] == "test" and s["mode"] == mode and len(s["x"]) > 200]
    err = {k: {10: [], 30: []} for k in ("stat", "cv", "knn_mean", "knn_best")}
    for _ in range(1000):
        s = ss[rng.integers(len(ss))]; i = int(rng.integers(30, len(s["x"]) - 31))
        x, y = s["x"][i - 30:i + 1].astype(float), s["y"][i - 30:i + 1].astype(float)
        tx, ty = s["x"][i:i + 31].astype(float), s["y"][i:i + 31].astype(float)
        sc = lib.scenarios(x, y, 30); cv = predict.constant_velocity(x, y, 30)[0]
        for h in (10, 30):
            err["stat"][h].append(np.hypot(x[-1] - tx[h], y[-1] - ty[h]))
            err["cv"][h].append(np.hypot(cv[1][h] - tx[h], cv[2][h] - ty[h]))
            mx = sum(w * a[h] for w, a, b in sc); my = sum(w * b[h] for w, a, b in sc)
            err["knn_mean"][h].append(np.hypot(mx - tx[h], my - ty[h]))
            err["knn_best"][h].append(min(np.hypot(a[h] - tx[h], b[h] - ty[h]) for w, a, b in sc))
    print(mode, {k: {h: (round(float(np.median(v)), 1), round(float(np.mean(v)), 1)) for h, v in d.items()} for k, d in err.items()}, flush=True)
