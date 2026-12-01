import sys, json, collections, numpy as np
name = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else None
rows = [json.loads(l) for l in open(f"/root/projects/mfed/v2/runs/{name}/results.jsonl")]
by = collections.defaultdict(dict)
for r in rows: by[r["group"]][r["method"]] = r
methods = sorted({r["method"] for r in rows})
modes = ["walk", "bike", "bus", "car"]
print("%-16s" % "method", " ".join("%14s" % m for m in modes + ["all"]))
for m in methods:
    cells = []
    for mode in modes + ["all"]:
        gs = [g for g, d in by.items() if m in d and (mode == "all" or d[m]["mode"] == mode) and (ref is None or ref in d)]
        if not gs: cells.append("%14s" % "-"); continue
        if ref:
            v = np.array([by[g][m]["client_steps"] / max(by[g][ref]["client_steps"], 1) for g in gs])
            cells.append("%8.3f(%4d)" % (v.mean(), len(gs)))
        else:
            v = np.array([60 * by[g][m]["client_steps"] / max(by[g][m]["service_s"], 1e-9) for g in gs])
            cells.append("%8.2f(%4d)" % (v.mean(), len(gs)))
    extra = np.mean([by[g][m]["plan_cpu_median"] for g in by if m in by[g]])
    wasted = np.mean([by[g][m]["wasted_client_steps"] for g in by if m in by[g]])
    reconf = np.mean([by[g][m]["reconfigs"] for g in by if m in by[g]])
    print("%-16s" % m, " ".join(cells), " cpu %.2fs wasted %.2f reconf %.1f" % (extra, wasted, reconf))
