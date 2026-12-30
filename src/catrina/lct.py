"""Large-curvature tunnelling along straight lines (LCT) and microcanonical optimized multidimensional
tunnelling (muOMT) for paths whose potential can be evaluated off the MEP.

LCT (Garrett, Truhlar, Wagner & Truhlar, J. Chem. Phys. 78, 4400 (1983); Fernandez-Ramos & Truhlar, J. Chem.
Theory Comput. 1, 1063 (2005), LCG4; review: Fernandez-Ramos, Ellingson, Garrett & Truhlar, Rev. Comput. Chem. 23,
125 (2007)): for a tunnelling energy E the system tunnels along the straight line joining the reactant-side and
product-side points of the MEP where V_a^G(s0) = V_a^G(s1) = E; the imaginary action is
    theta_LCT(E) = integral_0^L sqrt(2 mu (V_eff(xi) - E)) d xi,   V_eff = V(q(xi)) + sum hbar omega(sbar)/2,
in mass-scaled coordinates (mu = 1 amu), with sbar the MEP point nearest to q(xi) (so V_eff = V_a^G at both ends
and the full potential, not its harmonic expansion, is used where the line cuts the corner). This is the
ground-state, straight-line form (as LCG3/LCG4 without excited-state final channels and without the separate
adiabatic correction of the line ends: here the local zero-point energy plays that role); one-mode systems are the
intended use. muOMT (Liu et al., J. Am. Chem. Soc. 115, 2408 (1993)): at each energy the larger of the SCT and LCT
probabilities, theta_muOMT(E) = min(theta_SCT(E), theta_LCT(E)).
"""
from __future__ import annotations

import math

import numpy as np

from catrina import tunnelling as TN

AMU_ME = 1822.888486


def _prepare(points, sct=None):
    from scipy.interpolate import CubicSpline
    pts = sorted(points, key=lambda p: p["s"])
    s = np.array([p["s"] for p in pts])
    X = np.array([p["x"] for p in pts], float)
    VaG = np.array([p["V"] for p in pts]) + 0.5 * np.array([np.sum(p["omega_au"]) for p in pts])
    zpe = 0.5 * np.array([np.sum(p["omega_au"]) for p in pts])
    return s, X, VaG, zpe, CubicSpline(s, VaG)


def theta_lct(E, points, V, nline=400, gauss=False):
    """Straight-line LCT action at energy E (points need 'x' in mass-scaled bohr with mu = 1 amu)."""
    from scipy.optimize import brentq
    s, X, VaG, zpe, sp = _prepare(points)
    i0 = int(np.argmax(VaG))
    if E >= VaG[i0]:
        return 0.0
    f = lambda x: float(sp(x)) - E                                    # noqa: E731
    try:
        s0 = brentq(f, s[0], s[i0])
        s1 = brentq(f, s[i0], s[-1])
    except ValueError:
        return math.inf
    x0 = np.array([np.interp(s0, s, X[:, k]) for k in range(X.shape[1])])
    x1 = np.array([np.interp(s1, s, X[:, k]) for k in range(X.shape[1])])
    L = float(np.linalg.norm(x1 - x0))
    if L == 0:
        return 0.0
    if gauss:
        u, w = np.polynomial.legendre.leggauss(nline)
        xi, wq = 0.5 * L * (u + 1), 0.5 * L * w
    else:
        xi = np.linspace(0, L, nline)
        wq = np.full(nline, L / (nline - 1))
        wq[0] = wq[-1] = 0.5 * L / (nline - 1)
    Q = x0 + np.outer(xi / L, x1 - x0)
    d = np.linalg.norm(Q[:, None, :] - X[None, :, :], axis=2)
    near = np.argmin(d, axis=1)
    Veff = np.array([float(V(q)) for q in Q]) + zpe[near]
    g = np.sqrt(np.clip(2 * AMU_ME * (Veff - E), 0, None))
    return float(np.sum(wq * g))


def kappas(points, V, temperatures, sct_mueff=None, nE=600, n_lct=None, nline=400, gauss=False):
    """ZCT-free comparison set: kappa_SCT (from the SCT effective mass on the path), kappa_LCT and kappa_muOMT,
    all relative to V_a^G,max (CVT/X convention), on the same energy grid."""
    from scipy.interpolate import CubicSpline
    s, X, VaG, zpe, sp = _prepare(points)
    sf = np.linspace(s[0], s[-1], 2001)
    Vf = sp(sf)
    mf = AMU_ME if sct_mueff is None else np.interp(sf, s, np.asarray(sct_mueff) * AMU_ME)
    V0 = float(Vf.max())
    E0 = max(Vf[0], Vf[-1])
    E = np.linspace(E0, V0, nE)
    th_s = np.array([TN.theta(e, sf, Vf, mf) for e in E])
    if n_lct is None:
        th_l = np.array([theta_lct(e, points, V, nline, gauss) for e in E])
    else:
        # few energies (each line costs nline potential evaluations), cubic interpolation of theta_LCT in E
        from scipy.interpolate import PchipInterpolator
        El = E0 + (V0 - E0) * (1 - np.cos(0.5 * np.pi * np.linspace(0, 1, n_lct)))
        tl = np.array([theta_lct(e, points, V, nline, gauss) for e in El])
        ok = np.isfinite(tl)
        th_l = PchipInterpolator(El[ok], tl[ok])(E)
    th_m = np.minimum(th_s, th_l)
    out = {"E": E.tolist(), "theta_SCT": th_s.tolist(), "theta_LCT": th_l.tolist(),
           "lct_potential_evaluations": int((n_lct or nE) * nline)}
    for name, th in (("SCT", th_s), ("LCT", th_l), ("muOMT", th_m)):
        P = 1.0 / (1.0 + np.exp(np.minimum(2 * th, 700)))
        # above the top: mirror of the SCT probabilities (the LCT paths shrink to the saddle point)
        Pa = 1.0 - 1.0 / (1.0 + np.exp(np.minimum(2 * th_s[::-1], 700)))
        Ea = 2 * V0 - E[::-1]
        out[f"kappa_{name}"] = {}
        for T in temperatures:
            b = 1 / (TN.KB_AU * T)
            k = b * np.trapezoid(P * np.exp(-b * (E - V0)), E) + b * np.trapezoid(Pa * np.exp(-b * (Ea - V0)), Ea)
            out[f"kappa_{name}"][float(T)] = float(k + math.exp(-b * (Ea[-1] - V0)))
    return out
