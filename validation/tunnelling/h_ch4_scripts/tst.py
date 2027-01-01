"""Full-dimensional harmonic TST for H + CH4 on the same UCCSD(T)//UMP2/6-31G** data, corrected by the
reduced-model factor kappa = K_RPMD(4D + e) / K_hTST(4D + e)."""
import json, math, glob, numpy as np, warnings; warnings.filterwarnings("ignore")
from catrina import rpmd_reduced as RR
d = json.load(open("hch4_grids.json"))
S = RR.ReducedSurface(d); Se = RR.ReducedSurface(d, e_modes=True)
m = S.model
KB, H, AMU_KG, C_CM = 1.380649e-23, 6.62607015e-34, 1.66053906660e-27, 2.99792458e10
AU_CM = 219474.6313632
# saddle of the 4D surface without the e zero point (full-dimensional stationary point in the a1 subspace)
q4, v4, w4, _ = S.saddle((1.69, 2.72))
r1s, r2s = S.c2d.to_bonds(*q4[:2]); ss = q4[2:] / S.cs
a1_ts = np.sqrt(w4[1:] / S.mu) * AU_CM
e_low = RR._energy_fn("mp2", d["basis"])
e_ts = RR.e_mode_frequencies(m, e_low, r1s, r2s, ss)[0] * AU_CM
# reactant: CH4 at r1 = 10 bohr; a1 from the 4D Hessian (the ~0 mode is the relative translation)
qR = RR.reactant_point(S, 8.0)          # inside the grid: at its edge (10 bohr) the clamped splines spoil FD Hessians
wR = np.linalg.eigvalsh(S.hessian(qR))
a1_R = np.sort(np.sqrt(np.clip(wR, 0, None) / S.mu) * AU_CM)[1:]
e_R = RR.e_mode_frequencies(m, e_low, 10.0, S.r2_e, S.s_star(10.0, S.r2_e))[0] * AU_CM
e_R_ch4 = np.sort(e_R)[1:]                              # the lowest is the H...CH4 bend (relative rotation)
def inertia(atoms):
    X = np.array([p for _, p in atoms]) * 1e-10
    ms = np.array([{"H": RR.M_H, "C": RR.M_C}[a] for a, _ in atoms]) * AMU_KG
    c = (ms[:, None] * X).sum(0) / ms.sum(); Y = X - c
    I = sum(mi * (np.dot(y, y) * np.eye(3) - np.outer(y, y)) for mi, y in zip(ms, Y))
    return np.linalg.eigvalsh(I), ms.sum()
I_ts, M_ts = inertia(m.atoms(r1s, r2s, ss))
ch4 = m.atoms(10.0, S.r2_e, S.s_star(10.0, S.r2_e))[2:]
ch4 = [("H", m.atoms(10.0, S.r2_e, S.s_star(10.0, S.r2_e))[1][1])] + ch4
I_ch4, M_ch4 = inertia(ch4)
def qvib(freqs, T):
    x = np.asarray(freqs) * C_CM * H / (KB * T)
    return float(np.prod(np.exp(-x / 2) / (1 - np.exp(-x))))
def qrot(I, sigma, T):
    return math.sqrt(math.pi) / sigma * np.prod(np.sqrt(8 * math.pi ** 2 * I * KB * T / H ** 2))
def qtr(M, T):
    return (2 * math.pi * M * KB * T / H ** 2) ** 1.5
Vb = v4 * 4.3597447222071e-18
vib_ts = list(a1_ts) + [w for w in e_ts for _ in (0, 1)]
vib_R = list(a1_R) + [w for w in e_R_ch4 for _ in (0, 1)]
out = {"saddle_bonds_bohr": [r1s, r2s], "spectators": ss.tolist(), "barrier_kcal": v4 * 627.5095, "ts_a1_cm1": a1_ts.tolist(), "ts_e_cm1": e_ts.tolist(),
       "ch4_a1_cm1": a1_R.tolist(), "ch4_e_cm1": e_R_ch4.tolist(), "rate": {}}
Vcbs = json.load(open("barrier_cbs.json"))["barrier_kcal"]["CBS(D,T)"]
out["barrier_cbs_dt_kcal"] = Vcbs
exp = lambda T: 6.78e-21 * T ** 3.156 * math.exp(-4406 / T)
for T in (300.0, 500.0, 1000.0):
    Qts = qtr(M_ts, T) * qrot(I_ts, 3, T) * qvib(vib_ts, T) * 2
    QH = qtr(RR.M_H * AMU_KG, T) * 2
    Qch4 = qtr(M_ch4, T) * qrot(I_ch4, 12, T) * qvib(vib_R, T)
    k = KB * T / H * Qts / (QH * Qch4) * math.exp(-Vb / (KB * T)) * 1e6          # cm3 molecule-1 s-1
    beta = 1 / (RR.R.KB_AU * T)
    q4e, v4e, w4e, _ = Se.saddle((1.69, 2.72))
    Khtst = math.exp(-beta * v4e) / beta * qvib(np.sqrt(w4e[1:] / Se.mu) * AU_CM, T)
    f = glob.glob(f"e_rp_4d_{int(T)}_*.json")
    Krp = json.load(open(f[0]))["K"] if f else float("nan")
    kap = Krp / Khtst
    out["rate"][f"{T:.0f}"] = {"k_tst_full_harmonic": k, "kappa_reduced_model": kap, "k_rpmd_corrected": k * kap,
                              "k_experiment_sutherland_2001": exp(T), "ratio_to_experiment": k * kap / exp(T),
                              "k_rpmd_corrected_cbs_barrier": k * kap * math.exp(-(Vcbs - v4 * 627.5095) * 4184 / 6.02214076e23 / (KB * T)),
                              "ratio_cbs_barrier_to_experiment": k * kap * math.exp(-(Vcbs - v4 * 627.5095) * 4184 / 6.02214076e23 / (KB * T)) / exp(T)}
print(json.dumps(out, indent=1))
json.dump(out, open("tst_full.json", "w"), indent=1)
