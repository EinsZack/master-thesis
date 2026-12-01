import sys, json, pickle, collections, numpy as np
sys.path.insert(0, "/root/projects/mfed/v2")
from mobisched.data import extract, user_split
segs = extract("/root/projects/mfed/code/data/mobility/geolife/Geolife_Trajectories_1.3.zip")
for s in segs: s["split"] = user_split(s["user"])
stat = collections.defaultdict(lambda: [0, 0.0, set(), []])
for s in segs:
    k = (s["split"], s["mode"]); v = np.hypot(np.diff(s["x"]), np.diff(s["y"]))
    stat[k][0] += 1; stat[k][1] += len(s["x"]) / 3600; stat[k][2].add(s["user"]); stat[k][3].append(float(np.median(v)))
summary = {f"{a}/{b}": {"segments": v[0], "hours": round(v[1], 2), "users": len(v[2]), "median_speed_mps": round(float(np.median(v[3])), 2)} for (a, b), v in sorted(stat.items())}
print(json.dumps(summary, indent=1))
pickle.dump(segs, open("/root/projects/mfed/v2/data/segments.pkl", "wb"))
json.dump(summary, open("/root/projects/mfed/v2/data/segments_summary.json", "w"), indent=1)
