import sys, pickle
sys.path.insert(0, "/root/projects/mfed/v2")
from mobisched.system import Deployment
from mobisched.groupsession import make_groups
segs = pickle.load(open("/root/projects/mfed/v2/data/segments.pkl", "rb"))
for C in (3, 6, 10):
    for split in ("test", "val"):
        g = make_groups(segs, split, Deployment(), C, 300, 1000)
        print(C, split, {m: sum(x["mode"] == m for x in g) for m in ("walk", "bike", "bus", "car")}, flush=True)
