import json, collections
rows=[json.loads(l) for l in open("/root/projects/mfed/v2/runs/main_c6/results.jsonl")]
by=collections.defaultdict(dict)
for r in rows: by[r["group"]][r["method"]]=r
c=[]
for g,d in by.items():
    if d["mfed"]["mode"]!="car": continue
    a,b,rx=d["mfed"]["client_steps"],d["fedflas_once"]["client_steps"],d["reactive_step"]["client_steps"]
    c.append((a/b, a/rx, g, a, b, rx, d["mfed"]["service_s"]))
c.sort()
for x in c[len(c)//2-3:len(c)//2+4]: print(x)
