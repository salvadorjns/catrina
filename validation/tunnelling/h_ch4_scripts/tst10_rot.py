import json, math, glob, numpy as np, warnings; warnings.filterwarnings("ignore")
from catrina import rpmd_reduced as RR
from catrina import rpmd as R
d = json.load(open("hch4_grids_bend.json")); S = RR.ReducedSurface(d, e_explicit=True, bend="scanned-rotor")
q, v, w, U = S.saddle((1.69, 2.72)); om = np.sqrt(w[1:] / S.mu)
tst = json.load(open("tst_full.json"))
qv = lambda om, T: float(np.prod(np.exp(-om / (2 * R.KB_AU * T)) / (1 - np.exp(-om / (R.KB_AU * T)))))
out = {"barrier_10d_kcal": v * 627.5095, "saddle_cm1": (np.sign(w) * np.sqrt(abs(w) / S.mu) * 219474.63).tolist(), "rate": {}}
for T, nb in ((1000, 16), (500, 24), (300, 48)):
    f = f"xr_full_{T}_{nb}.json"
    if not glob.glob(f):
        continue
    r = json.load(open(f)); b = 1 / (R.KB_AU * T)
    Kh = math.exp(-b * v) / b * qv(om, T)
    kap = r["K"] / Kh
    t = tst["rate"][str(T)]
    kc = t["k_tst_full_harmonic"] * kap * t["k_rpmd_corrected_cbs_barrier"] / t["k_rpmd_corrected"]
    out["rate"][str(T)] = {"K_rpmd_10d": r["K"], "static_rel_error": r["static_rel_error"], "recrossing": r["recrossing"],
                           "K_htst_10d": Kh, "kappa_10d": kap, "kappa_4d_e_adiabatic": t["kappa_reduced_model"],
                           "k_cbs_barrier_kappa_10d": kc, "ratio_to_experiment": kc / t["k_experiment_sutherland_2001"]}
print(json.dumps(out, indent=1)); json.dump(out, open("tst10_rotor.json", "w"), indent=1)
