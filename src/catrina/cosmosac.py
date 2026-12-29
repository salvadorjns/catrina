"""COSMO-SAC activity coefficients from quantum-chemical screening charges (a COSMO-RS model).

Two variants, both following the open reference implementation of Bell, Mickoleit, Hsieh, Lin, Vrabec,
Breitkopf & Jaeger, J. Chem. Theory Comput. 16, 2635 (2020) (NIST COSMOSAC, whose sigma-profile construction and
model equations are reproduced here and checked against its published reference values in tests):

* COSMO-SAC 2002 (Lin & Sandler, Ind. Eng. Chem. Res. 41, 899 (2002)): one sigma profile, Mullins averaging
  (``model="2002"``; the functions ``component``/``sigma_profile``/``ln_gamma`` below without model use it);
* COSMO-SAC-dsp (Hsieh, Sandler & Lin, Fluid Phase Equilib. 297, 90 (2010); Hsieh, Lin & Vrabec, Fluid Phase
  Equilib. 367, 109 (2014)): three profiles (non-hydrogen-bonding, OH, OT), temperature-dependent electrostatics,
  separate hydrogen-bond constants, Hsieh averaging (f_decay 3.57) and a dispersion term from atom-type
  parameters (``model="dsp"``). Bell et al. find it markedly more accurate for infinite-dilution activity
  coefficients than the 2002 model.

The 2002 route:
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
    return {"q": q, "area": a, "xyz": xyz, "volume": vol, "energy": float(mf.e_tot), "total_charge": float(q.sum()),
            "atom": np.asarray(seg["atom_index"], int) - 1, "symbols": [m.atom_pure_symbol(i) for i in range(m.natm)],
            "X": m.atom_coords() * B}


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


def ln_gamma(components, x, T=298.15, parts=False):
    """components: list of dicts {'p': sigma profile, 'area': A, 'volume': V} (2002) or three-profile dicts
    from profiles_from_segments/read_sigma_file (dsp); x: mole fractions."""
    if components[0].get("model") == "dsp":
        return ln_gamma_dsp(components, x, T, parts)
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


def component(mol, xc="bp86", basis="def2-tzvp", model="2002"):
    s = cosmo_surface(mol, xc, basis)
    if model == "2002":
        return {"p": sigma_profile(s), "area": float(s["area"].sum()), "volume": s["volume"], "surface": s}
    c = profiles_from_segments(s["symbols"], s["X"], s["xyz"], s["q"], s["area"], s["atom"],
                               float(s["area"].sum()), s["volume"], model="dsp")
    c["surface"] = s
    return c


# ============================================================================== COSMO-SAC-dsp (2010 / 2014)
import json as _json

COV = {"H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
       "Ne": 0.58, "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
       "Br": 1.20, "I": 1.39}
DISP_LIB = {"C(sp3)": 115.7023, "C(sp2)": 117.4650, "C(sp)": 66.0691, "-O-": 95.6184, "=O": -11.0549,
            "N(sp3)": 15.4901, "N(sp2)": 84.6268, "N(sp)": 109.6621, "F": 52.9318, "Cl": 104.2534,
            "H(OH)": 19.3477, "H(NH)": 141.1709, "H(water)": 58.3301}
AEFF10, C_OHOH, C_OTOT, C_OHOT, A_ES, B_ES = 7.25, 4013.78, 932.31, 3016.43, 6525.69, 1.4859e8
R_BELL = 1.38064903e-23 * 6.02214076e23 / 4184.0
SIG3 = np.round(np.arange(-0.025, 0.025 + 1e-4, 0.001), 3)


def _binned(s, a):
    p = np.zeros(51)
    for sv, av in zip(s, a):
        if not (SIG3[0] <= sv <= SIG3[-1]):
            raise ValueError(f"sigma {sv:g} outside the profile grid")
        k = min(int((sv - SIG3[0]) / 0.001), 49)
        wl = (SIG3[k + 1] - sv) / 0.001
        p[k] += av * wl
        p[k + 1] += av * (1 - wl)
    return p


def _bonds(sym, X, i):
    if len(sym) == 2:
        return [1 - i]
    d = np.linalg.norm(X - X[i], axis=1)
    return [j for j in range(len(sym)) if j != i and d[j] < 1.15 * (COV[sym[i]] + COV[sym[j]])]


def atom_classes(sym, X):
    """Hydrogen-bond class (NHB/OH/OT) per atom, dispersion flag and e/k_B of a molecule (X in A)."""
    X = np.asarray(X, float)
    water = sym.count("H") == 2 and sym.count("O") == 1 and len(sym) == 3
    nbs = [[sym[j] for j in _bonds(sym, X, i)] for i in range(len(sym))]
    hb = []
    for s, nb in zip(sym, nbs):
        if s in ("N", "F"):
            hb.append("OT")
        elif s in ("O", "H"):
            t = "NHB"
            if (s == "H" and "O" in nb) or (s == "O" and "H" in nb):
                t = "OH"
            elif s == "O" or (s == "H" and ("F" in nb or "N" in nb)):
                t = "OT"
            hb.append(t)
        else:
            hb.append("NHB")
    tot, n, cooh, invalid = 0.0, 0, False, False
    for i, s in enumerate(sym):
        bl = _bonds(sym, X, i)
        nb = nbs[i]
        p = None
        if s == "C":
            p = {4: DISP_LIB["C(sp3)"], 3: DISP_LIB["C(sp2)"], 2: DISP_LIB["C(sp)"]}.get(len(bl))
            if len(bl) == 3 and nb.count("O") == 2:
                cooh |= any(sym[j] == "O" and sorted(nbs[j]) == ["C", "H"] for j in bl)
        elif s == "N":
            p = {3: DISP_LIB["N(sp3)"], 2: DISP_LIB["N(sp2)"], 1: DISP_LIB["N(sp)"]}[len(bl)]
        elif s == "O":
            p = {2: DISP_LIB["-O-"], 1: DISP_LIB["=O"]}[len(bl)]
        elif s in ("F", "Cl"):
            p = DISP_LIB[s]
        elif s == "H":
            p = (DISP_LIB["H(water)"] if water else DISP_LIB["H(OH)"] if "O" in nb
                 else DISP_LIB["H(NH)"] if "N" in nb else None)
        else:
            invalid = True
        if p is not None:
            tot += p
            n += 1
    ekb = float("nan") if invalid else (tot / n if n else 0.0)
    flag = "NHB"
    if any(s in sym for s in ("O", "N", "F")):
        donor = any(s in ("O", "N", "F") and "H" in nbs[i] for i, s in enumerate(sym))
        flag = "HB-DONOR-ACCEPTOR" if donor else "HB-ACCEPTOR"
    if water:
        flag = "H2O"
    elif cooh:
        flag = "COOH"
    return hb, flag, ekb


def profiles_from_segments(sym, Xat, seg_xyz, seg_q, seg_a, seg_atom, area, volume, model="dsp"):
    """Three sigma profiles (NHB, OH, OT) from surface segments (positions in A, charges e, areas A^2,
    0-based owning atom), Hsieh averaging and the Gaussian hydrogen-bond probability with sigma_0 = 0.007."""
    s = np.asarray(seg_q) / np.asarray(seg_a)
    rn2 = np.asarray(seg_a) / np.pi
    rav2, fdec = 7.25 / np.pi, 3.57
    d2 = ((seg_xyz[:, None, :] - seg_xyz[None, :, :]) ** 2).sum(-1)
    M = np.exp(-fdec * d2 / (rn2[None, :] + rav2)) * rn2[None, :] * rav2 / (rn2[None, :] + rav2)
    sm = (M * s[None, :]).sum(1) / M.sum(1)
    hb, flag, ekb = atom_classes(list(sym), Xat)
    an, hc = np.array(sym)[seg_atom], np.array(hb)[seg_atom]
    m_oh = ((an == "O") & (sm > 0) & (hc == "OH")) | ((an == "H") & (sm < 0) & (hc == "OH"))
    m_ot = (np.isin(an, ["O", "N", "F"]) & (sm > 0) & (hc == "OT")) | ((an == "H") & (sm < 0) & (hc == "OT"))
    m_n = ~(m_oh | m_ot)
    p_n, p_oh, p_ot = (_binned(sm[m], np.asarray(seg_a)[m]) for m in (m_n, m_oh, m_ot))
    P = 1 - np.exp(-SIG3 ** 2 / (2 * 0.007 ** 2))
    p_hb = p_oh + p_ot
    return {"model": "dsp", "p_nhb": p_n + p_hb * (1 - P), "p_oh": p_oh * P, "p_ot": p_ot * P,
            "area": float(area), "volume": float(volume), "disp_flag": flag, "disp_ekB": ekb}


def read_sigma_file(path):
    """A NIST/University-of-Delaware .sigma file (one or three profiles) with its JSON meta line."""
    lines = open(path).read().splitlines()
    meta = _json.loads(lines[0].split("meta:", 1)[1])
    data = np.array([[float(v) for v in l.split()] for l in lines if l.strip() and not l.startswith("#")])
    out = {"area": meta["area [A^2]"], "volume": meta["volume [A^3]"], "name": meta.get("name")}
    if len(data) == 51:
        out.update(model="2002", p=data[:, 1])
    else:
        out.update(model="dsp", p_nhb=data[:51, 1], p_oh=data[51:102, 1], p_ot=data[102:153, 1],
                   disp_flag=meta.get("disp. flag", "NHB"), disp_ekB=meta.get("disp. e/kB [K]", 0.0))
    return out


def _dW_dsp(T):
    sm, sn = SIG3[:, None], SIG3[None, :]
    ces = A_ES + B_ES / (T * T)
    W = np.zeros((153, 153))
    ch = {("OH", "OH"): C_OHOH, ("OT", "OT"): C_OTOT, ("OH", "OT"): C_OHOT, ("OT", "OH"): C_OHOT}
    types = ("NHB", "OH", "OT")
    for i, ti in enumerate(types):
        for j, tj in enumerate(types):
            chb = np.where(sm * sn < 0, ch.get((ti, tj), 0.0), 0.0)
            W[51 * i:51 * i + 51, 51 * j:51 * j + 51] = ces * (sm + sn) ** 2 - chb * (sm - sn) ** 2
    return W


def _gamma_seg(AA, tol=1e-8, max_iter=5000):
    G = np.ones(AA.shape[0])
    for _ in range(max_iter):
        Gn = 1.0 / (AA @ G)
        G = 0.5 * (G + Gn)
        if np.max(np.abs((G - Gn) / G)) < tol:
            return G
    raise RuntimeError("COSMO-SAC-dsp segment equations did not converge")


def _ln_comb(comps, x):
    A = np.array([c["area"] for c in comps])
    V = np.array([c["volume"] for c in comps])
    q, r = A / Q0, V / R0
    l = ZC / 2 * (r - q) - (r - 1)
    out = []
    for i in range(len(comps)):
        phx = r[i] / np.dot(x, r)
        thph = (q[i] / np.dot(x, q)) / phx
        out.append(np.log(phx) + ZC / 2 * q[i] * np.log(thph) + l[i] - phx * np.dot(x, l))
    return np.array(out)


def _ln_disp(comps, x):
    if len(comps) != 2:
        return np.zeros(len(comps))
    pair = {comps[0]["disp_flag"], comps[1]["disp_flag"]}
    neg = [{"H2O", "HB-ACCEPTOR"}, {"H2O", "COOH"}, {"COOH", "NHB"}, {"COOH", "HB-DONOR-ACCEPTOR"}]
    w = -0.27027 if pair in neg else 0.27027
    e0, e1 = comps[0]["disp_ekB"], comps[1]["disp_ekB"]
    A = w * (0.5 * (e0 + e1) - np.sqrt(e0 * e1))
    return np.array([A * x[1] ** 2, A * x[0] ** 2])


def ln_gamma_dsp(comps, x, T=298.15, parts=False):
    x = np.asarray(x, float)
    AA0 = np.exp(-_dW_dsp(T) / (R_BELL * T))
    A = np.array([c["area"] for c in comps])
    P = [np.r_[c["p_nhb"], c["p_oh"], c["p_ot"]] for c in comps]
    pmix = sum(xi * Pi for xi, Pi in zip(x, P)) / np.dot(x, A)
    lnGS = np.log(_gamma_seg(AA0 * pmix[None, :]))
    res = np.array([A[i] / AEFF10 * np.sum(P[i] / A[i] * (lnGS - np.log(_gamma_seg(AA0 * (P[i] / A[i])[None, :]))))
                    for i in range(len(comps))])
    comb, disp = _ln_comb(comps, x), _ln_disp(comps, x)
    tot = res + comb + disp
    return (tot, {"residual": res, "combinatorial": comb, "dispersion": disp}) if parts else tot
