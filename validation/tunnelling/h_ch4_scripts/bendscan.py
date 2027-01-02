import json, math, numpy as np, warnings; warnings.filterwarnings("ignore")
from catrina import rpmd_reduced as RR
d = json.load(open("hch4_grids.json")); m = RR.MethylAxial(*d["masses_amu"])
E = RR._energy_fn("mp2", d.get("basis", "6-31g**"))
out = {}
for key in ("1.700,2.800", "2.500,2.100", "4.000,2.100", "6.000,2.100"):
    if key not in d["coarse"]:
        continue
    r1, r2 = map(float, key.split(",")); s = d["coarse"][key]["s"]
    at = m.atoms(r1, r2, s); zB = at[1][1][2]
    row = []
    for th in (0, 10, 20, 30, 45, 60, 90):
        t = math.radians(th); a = [list(x) for x in at]
        a[0] = ("H", (r1 * math.sin(t) * RR.BOHR_A, 0.0, zB - r1 * math.cos(t) * RR.BOHR_A))
        row.append(E([(x[0], tuple(x[1])) for x in a]))
    row = np.array(row) - row[0]
    out[key] = row.tolist(); print(key, (row * 219474.63).round(2).tolist(), flush=True)
json.dump(out, open("bendscan.json", "w"))
