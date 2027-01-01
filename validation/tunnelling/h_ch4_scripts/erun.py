import json, sys, time, numpy as np, warnings; warnings.filterwarnings("ignore")
from catrina import rpmd_reduced as RR
from catrina.rpmd_collinear import exact_numerator, rpmd_rate
S = RR.ReducedSurface(json.load(open("hch4_grids.json")), e_modes=True)
what = sys.argv[1]
t = time.time()
if what == "cap":
    lv = (int(sys.argv[2]), int(sys.argv[3]))
    surf = S.c2d if lv == (-1, -1) else S.adiabatic_surface(lv, zero="classical")
    En = np.concatenate([np.arange(0.008 if lv == (-1, -1) else 0.018, 0.055, 0.00025), np.arange(0.055, 0.1401, 0.002)])
    K, En, Nv, inf = exact_numerator(surf, [300., 500., 1000.], En, dx=0.04, vmax=0.17)
    out = {"levels": list(lv), "K": K, "info": inf}
    name = f"e_cap_{lv[0]}{lv[1]}.json"
else:
    T, nb = float(sys.argv[2]), int(sys.argv[3])
    kw = dict(replicas=3, npts=31, chains=48, sweeps=1200, burn=300, ntraj=600, lowT=True)
    if what == "rel":
        r = rpmd_rate(S.c2d, T, nb, (1.69, 2.72), -3.0, seed=11, **kw)
    else:
        r = RR.rpmd_rate_4d(S, T, nb, (1.69, 2.72), None, seed=11, r1_ref=8.0, tilt=0.5, **kw)
    out = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items() if not k.startswith("profile")}
    name = f"e_rp_{what}_{int(T)}_{nb}.json"
out["seconds"] = time.time() - t
json.dump(out, open(name, "w"), indent=1, default=float)
print(name, out.get("K"), f"{out['seconds']:.0f}s", flush=True)
