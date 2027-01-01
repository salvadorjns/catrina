import json, glob, math, numpy as np, warnings; warnings.filterwarnings("ignore")
from catrina import rpmd_reduced as RR
S = RR.ReducedSurface(json.load(open("hch4_grids.json")))
q2, v2, w2, _ = S.c2d.saddle((1.69, 2.72)); q4, v4, w4, _ = S.saddle((1.69, 2.72))
cm = lambda w: (np.sign(w) * np.sqrt(abs(w) / S.mu) * 219474.6313632).tolist()
A = S.adiabatic_surface(); qa, va, wa, _ = A.saddle((1.69, 2.72))
Ts = ["300.0", "500.0", "1000.0"]
rel = json.load(open("exact_rel_0.04.json"))["K"]; rel32 = json.load(open("exact_rel_0.032.json"))["K"]
lv = {f: json.load(open(f)) for f in sorted(glob.glob("exact_lv_*.json"))}
ad_sum = {T: sum(d["K"][T] for d in lv.values()) for T in rel}
out = {"system": "H + CH4 -> H2 + CH3 along the C3 axis: reduced coordinates (r1 = H-H, r2 = H to the CH3 centre of mass, umbrella d, H3 ring radius rho), all a1 motions; e modes absent",
       "surface": {"method": "UCCSD(T)/6-31G** at UMP2/6-31G** relaxed (d, rho) (CCSD(T)//MP2), frozen C 1s",
                   "fine_grid_points": len(S.r1f) * len(S.r2f), "coarse_relaxation_points": len(S.c1) * len(S.c2),
                   "barrier_kcal": v2 * 627.5095, "reaction_energy_kcal": float((S.Ef[:, -1].min() - S.e_asymptote) * 627.5095),
                   "saddle_bonds_bohr": list(map(float, S.c2d.to_bonds(*q2))), "relaxed_2d_saddle_cm1": cm(w2),
                   "4d_saddle_cm1": cm(w4), "adiabatic_barrier_kcal": va * 627.5095,
                   "spectator_cm1_reactant": (S.spectator_omegas(10.0, S.r2_e) * 219474.63).tolist(),
                   "spectator_cm1_saddle": (S.spectator_omegas(*S.c2d.to_bonds(*q2)) * 219474.63).tolist(),
                   "grids": "validation/tunnelling/hch4_reduced_grids.json",
                   "caveat": "three-fragment corner (r1, r2 >= 8 bohr) relaxed poorly by UHF/UMP2; > 0.14 Eh above reactants, removed from the CAP grid, never reached by RPMD"},
       "K_definition": "2 pi hbar k Q_r (atomic units, per unit length of the mass-scaled reactant coordinate), energy zero at the classical reactant minimum unless stated",
       "exact_relaxed_2d": {"K": rel, "K_dx_0.032": rel32, "cap": json.load(open("exact_rel_0.04.json"))["info"]},
       "exact_adiabatic_2d_by_level": {str(d["levels"]): d["K"] for d in lv.values()},
       "adiabatic_sum": ad_sum,
       "rpmd_relaxed_2d": {}, "rpmd_4d": {}, "checks": {}}
for f in sorted(glob.glob("rp_rel_*.json")):
    d = json.load(open(f)); T = f"{float(f.split('_')[2]):.1f}"
    out["rpmd_relaxed_2d"][T] = {"beads": d["beads"], "K": d["K"], "static_rel_error": d["static_rel_error"], "recrossing": d["recrossing"], "ratio_to_exact": d["K"] / rel[T]}
for f in sorted(glob.glob("rp4_full_*.json")):
    d = json.load(open(f)); T = f"{d['T']:.1f}"
    key = f"{T} K, r1_ref {d['r1_ref']}, tilt {f.split('_')[-1][:-5]}"
    out["rpmd_4d"][key] = {"beads": d["beads"], "K": d["K"], "static_rel_error": d["err"], "recrossing": d["kappa"], "ratio_to_adiabatic_sum": d["K"] / ad_sum[T]}
sep = json.load(open("rp4_sep_8.0_1000_0.5.json"))
out["checks"]["separable_4d"] = {"K_4d": sep["K"], "err": sep["err"], "K_2d_rpmd_times_q_spectators": out["rpmd_relaxed_2d"]["1000.0"]["K"] * sep["q_spec_rp"], "note": "s*, K frozen at their reactant values: K_4D = K_2D * ring-polymer q of the spectators"}
out["checks"]["classical_one_bead_vs_quadrature"] = [json.loads(l) for l in open("cl_final.log") if l.startswith("{")] if glob.glob("cl_final.log") else []
json.dump(out, open("/home/claude/catrina/validation/tunnelling/rpmd_reduced_h_ch4.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("rpmd_relaxed_2d", "rpmd_4d", "adiabatic_sum", "checks")}, indent=1))
