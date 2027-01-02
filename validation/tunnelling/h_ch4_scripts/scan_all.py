import json, warnings; warnings.filterwarnings("ignore")
from catrina import rpmd_reduced as RR
d = json.load(open("hch4_grids.json"))
try:
    d2 = json.load(open("hch4_grids_bend.json"))
    for k, p in d2["coarse"].items():
        if "bend_V" in p: d["coarse"][k]["bend_V"] = p["bend_V"]
except FileNotFoundError:
    pass
import signal
n = [0]
def save(): json.dump(d, open("hch4_grids_bend.json", "w"))
orig = RR._energy_fn
RR.bend_scan(d, log=lambda s: (print(s, flush=True), n.__setitem__(0, n[0] + 1), save() if n[0] % 10 == 0 else None))
save(); print("done")
