import json, sys, time, numpy as np, warnings; warnings.filterwarnings("ignore")
from catrina import rpmd_reduced as RR
from catrina.rpmd_collinear import rpmd_rate
S = RR.ReducedSurface(json.load(open("hch4_grids.json")))
which, T, nb = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
guess = (1.69, 2.72)
kw = dict(replicas=3, npts=31, chains=48, sweeps=1200, burn=300, ntraj=600, lowT=True)
t = time.time()
if which == "rel":
    r = rpmd_rate(S.c2d, T, nb, guess, -3.0, seed=11, **kw)
elif which == "ad":
    r = rpmd_rate(S.adiabatic_surface(), T, nb, guess, -3.0, seed=11, **kw)
else:
    r = RR.rpmd_rate_4d(S, T, nb, guess, -3.0, seed=11, **kw)
r = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items() if k not in ("profile",)}
r["seconds"] = time.time() - t
json.dump(r, open(f"rp_{which}_{int(T)}_{nb}.json", "w"), indent=1, default=float)
print(which, T, nb, r["K"], r.get("static_rel_error"), r["recrossing"], f"{time.time()-t:.0f}s", flush=True)
