"""COSMO-SAC activity coefficients from quantum-chemical screening charges (a COSMO-RS model).

1. A conductor-like (C-PCM, eps -> infinity) SCF gives the screening charges q_n on surface segments of area a_n
   (PySCF, with the outlying-charge correction of pyscf.solvent.cosmors) and the cavity volume.
2. Segment charge densities are averaged over a radius r_av (Lin & Sandler, Ind. Eng. Chem. Res. 41, 899 (2002)):
   s_m = sum_n s_n w_mn / sum_n w_mn,  w_mn = r_n^2 r_av^2/(r_n^2 + r_av^2) exp(-d_mn^2/(r_n^2 + r_av^2)).
3. The sigma profile p(s) (area per charge-density bin, 51 bins from -0.025 to 0.025 e/A^2, lever rule).
4. Segment activity coefficients from ln G_S(s_m) = -ln sum_n p_S(s_n)/A_S G_S(s_n) exp(-dW(s_m, s_n)/RT),
   dW = (alpha'/2)(s_m + s_n)^2 + c_hb max(0, s_acc - s_hb) min(0, s_don + s_hb), and
   ln gamma_i = n_i sum_s p_i(s)/A_i [ln G_S(s) - ln G_i(s)] + ln gamma_SG (Staverman-Guggenheim).
Parameters of Lin & Sandler 2002; cavity radii of Klamt (H 1.30, C 2.00, N 1.83, O 1.72, F 1.72, Cl 2.05,
S 2.16, Br 2.16 A). The original parametrization used DMol3 BP/DNP surfaces; here BP86/def2-TZVP with PySCF's
C-PCM surface, so absolute ln gamma values can differ from published COSMO-SAC numbers by a few tenths."""
from __future__ import annotations

import numpy as np

R_KCAL = 0.001987204259
AEFF = 7.5
RAV = 0.81764
ALPHA_P = 16466.72
CHB = 85580.0
SHB = 0.0084
Q0, R0, ZC = 79.53, 66.69, 10.0
KLAMT = {"H": 1.30, "C": 2.00, "N": 1.83, "O": 1.72, "F": 1.72, "Cl": 2.05, "S": 2.16, "Br": 2.16, "I": 2.32}
SIG = np.linspace(-0.025, 0.025, 51)


def cosmo_surface(mol, xc="bp86", basis=None):
    """Screening charges, areas (A^2), segment centres (A) and cavity volume (A^3) of a conductor-like SCF."""
    from pyscf import dft
    from pyscf.data import radii
    from pyscf.solvent import cosmors
    m = mol.copy() if basis is None else mol.copy()
    if basis is not None:
        m.basis = basis
        m.build(False, False)
    mf = dft.RKS(m, xc=xc).PCM()
    mf.with_solvent.method = "C-PCM"
    mf.with_solvent.eps = float("inf")
    tab = radii.VDW.copy()
    from pyscf.data.elements import charge
    for s, r in KLAMT.items():
        tab[charge(s)] = r / radii.BOHR
    mf.with_solvent.radii_table = tab
    mf.with_solvent.vdw_scale = 1.0
    mf.grids.level = 4
    mf.conv_tol = 1e-10
    mf.verbose = 0
    mf.kernel()
    p = cosmors.get_pcm_parameters(mf)
    seg = p["segments"]
    q = np.asarray(seg["charge_corr"], float)
    B = 0.529177210903                                            # PySCF reports bohr units
    a = np.asarray(seg["area"], float) * B * B
    xyz = np.array([seg["x"], seg["y"], seg["z"]], float).T * B
    vol = float(p["pcm_data"]["volume"]) * B ** 3
    return {"q": q, "area": a, "xyz": xyz, "volume": vol, "energy": float(mf.e_tot), "total_charge": float(q.sum())}


def sigma_profile(surf):
    q, a, X = surf["q"], surf["area"], surf["xyz"]
    s = q / a
    r2 = a / np.pi
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    w = (r2[None, :] * RAV ** 2 / (r2[None, :] + RAV ** 2)) * np.exp(-d2 / (r2[None, :] + RAV ** 2))
    sm = (w * s[None, :]).sum(1) / w.sum(1)
    p = np.zeros(len(SIG))
    h = SIG[1] - SIG[0]
    for sv, av in zip(sm, a):
        k = int(np.clip(np.floor((sv - SIG[0]) / h), 0, len(SIG) - 2))
        f = (sv - SIG[k]) / h
        f = min(max(f, 0.0), 1.0)
        p[k] += av * (1 - f)
        p[k + 1] += av * f
    return p


def _dW():
    sm, sn = SIG[:, None], SIG[None, :]
    acc = np.maximum(sm, sn)
    don = np.minimum(sm, sn)
    return ALPHA_P / 2 * (sm + sn) ** 2 + CHB * np.maximum(0, acc - SHB) * np.minimum(0, don + SHB)


def _segment_gamma(pnorm, T, tol=1e-12):
    E = np.exp(-_dW() / (R_KCAL * T))
    lnG = np.zeros(len(SIG))
    for _ in range(5000):
        new = -np.log(E @ (pnorm * np.exp(lnG)))
        new = 0.5 * (new + lnG)
        if np.max(np.abs(new - lnG)) < tol:
            return new
        lnG = new
    raise RuntimeError("COSMO-SAC segment equations did not converge")


def ln_gamma(components, x, T=298.15):
    """components: list of dicts {'p': sigma profile, 'area': A, 'volume': V}; x: mole fractions."""
    x = np.asarray(x, float)
    P = [c["p"] for c in components]
    A = np.array([c["p"].sum() for c in components])
    V = np.array([c["volume"] for c in components])
    pmix = sum(xi * Pi for xi, Pi in zip(x, P)) / np.dot(x, A)
    lnGS = _segment_gamma(pmix, T)
    out = []
    qn, rn = A / Q0, V / R0
    theta = x * qn / np.dot(x, qn)
    phi = x * rn / np.dot(x, rn)
    l = ZC / 2 * (rn - qn) - (rn - 1)
    for i, c in enumerate(components):
        lnGi = _segment_gamma(P[i] / A[i], T)
        res = A[i] / AEFF * np.sum(P[i] / A[i] * (lnGS - lnGi))
        comb = (np.log(phi[i] / x[i]) + ZC / 2 * qn[i] * np.log(theta[i] / phi[i]) + l[i]
                - phi[i] / x[i] * np.dot(x, l)) if x[i] > 0 else 0.0
        out.append(res + comb)
    return np.array(out)


def ln_gamma_inf(solute, solvent, T=298.15, x=1e-8):
    return float(ln_gamma([solute, solvent], [x, 1 - x], T)[0])


def component(mol, xc="bp86", basis="def2-tzvp"):
    s = cosmo_surface(mol, xc, basis)
    return {"p": sigma_profile(s), "area": float(s["area"].sum()), "volume": s["volume"], "surface": s}
