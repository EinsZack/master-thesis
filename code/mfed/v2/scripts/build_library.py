import sys, pickle, time
sys.path.insert(0, "/root/projects/mfed/v2")
from mobisched.predict import Library
segs = pickle.load(open("/root/projects/mfed/v2/data/segments.pkl", "rb"))
t = time.time(); lib = Library([s for s in segs if s["split"] == "train"], every=10)
print("anchors", len(lib.F), "time", time.time() - t, "mu", lib.mu, "sd", lib.sd)
pickle.dump(lib, open("/root/projects/mfed/v2/data/library_train.pkl", "wb"))
