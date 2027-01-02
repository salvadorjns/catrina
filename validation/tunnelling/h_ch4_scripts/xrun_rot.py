import json, sys, time, copy, math, numpy as np, warnings; warnings.filterwarnings("ignore")
from catrina import rpmd_reduced as RR
from catrina import rpmd as R
d = json.load(open("hch4_grids_bend.json"))
mode, T, nb = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
if mode == "sep":
    d = copy.deepcopy(d)
    w0 = d["coarse"]["1.700,2.800"]["e_curv"]
    wb = None
    for k in d["coarse"]:
        d["coarse"][k]["e_curv"] = [d["coarse"][k]["e_curv"][0]] + w0[1:]      # bend stays adiabatic as in full
S = RR.ReducedSurface(d, e_explicit=True, bend="scanned-rotor")
t = time.time()
r = RR.rpmd_rate_4d(S, T, nb, (1.69, 2.72), None, seed=11, r1_ref=8.0, tilt=0.5, replicas=3, npts=31, chains=48,
                    sweeps=1200, burn=300, ntraj=600, lowT=True)
out = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items() if not k.startswith("profile")}
if mode == "sep":
    w = np.array(w0)
    out["q_e_rp"] = math.exp(R.log_rp_partition_harmonic(np.diag(np.repeat(w[1:] ** 2, 2)), [1.0] * 6, T, nb))
out["seconds"] = time.time() - t
json.dump(out, open(f"xr_{mode}_{int(T)}_{nb}.json", "w"), indent=1, default=float)
print(mode, T, nb, out["K"], out.get("q_e_rp"), f"{out['seconds']:.0f}s", flush=True)
