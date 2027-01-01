import json, sys, time, copy, math, numpy as np, warnings; warnings.filterwarnings("ignore")
from catrina import rpmd_reduced as RR
from catrina import rpmd as R
d = json.load(open("hch4_grids.json"))
mode, r1ref = sys.argv[1], float(sys.argv[2])
T, nb = float(sys.argv[3]), int(sys.argv[4])
if mode == "sep":
    d = copy.deepcopy(d)
    s0, K0 = d["coarse"]["10.000,2.200"]["s"], d["coarse"]["10.000,2.200"]["K"]
    for k in d["coarse"]:
        d["coarse"][k]["s"], d["coarse"][k]["K"] = s0, K0
S = RR.ReducedSurface(d)
t = time.time()
r = RR.rpmd_rate_4d(S, T, nb, (1.69, 2.72), None, seed=11, r1_ref=r1ref, tilt=float(sys.argv[5]) if len(sys.argv) > 5 else 0.5, replicas=3, npts=31, chains=48, sweeps=1200, burn=300, ntraj=600, lowT=True)
out = {"mode": mode, "r1_ref": r1ref, "T": T, "beads": nb, "K": r["K"], "err": r["static_rel_error"], "kappa": r["recrossing"], "xi": r["xi_reactant"], "s": time.time()-t}
if mode == "sep":
    w = S.spectator_omegas(10.0, 2.2)
    out["q_spec_rp"] = math.exp(R.log_rp_partition_harmonic(np.diag(w**2), [1.0, 1.0], T, nb))
print(json.dumps(out), flush=True)
json.dump(out, open(f"rp4_{mode}_{r1ref}_{int(T)}_{sys.argv[5] if len(sys.argv) > 5 else 0.5}.json", "w"))
