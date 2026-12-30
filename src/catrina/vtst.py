"""Canonical variational transition-state theory (CVT) along the intrinsic reaction coordinate.

At every point s of the IRC a generalized transition state is the dividing surface orthogonal to the path. Its
vibrations are the 3N-7 frequencies of the projected Hessian (Miller, Handy & Adams, J. Chem. Phys. 72, 99
(1980)): in mass-weighted coordinates P = 1 - (translations, rotations) - g g^T with g the unit gradient (at the
saddle point, where the gradient vanishes, the imaginary normal mode takes its place). The generalized free
energy G_GT(s, T) uses these frequencies, the rotation at the geometry of s, and V(s) (the same thermochemistry
as catrina-rate), and

    k_GT(T, s) = (k_B T / h) exp(-[G_GT(s, T) - G_R(T)] / RT) (c0 for bimolecular),
    k_CVT(T)   = min_s k_GT(T, s)  <=  k_TST(T) = k_GT(T, 0)

(Truhlar & Garrett, Annu. Rev. Phys. Chem. 35, 159 (1984); Bao & Truhlar, Chem. Soc. Rev. 46, 7548 (2017)).
The checks: the projected frequencies at s -> 0 tend to the real frequencies of the saddle point, k_GT(0) is
catrina-rate's conventional TST rate, and k_CVT <= k_TST at every temperature."""
from __future__ import annotations

import math

import numpy as np

from catrina import ts as TS

HARTREE_CM = 219474.6313632
AMU_ME = 1822.888486209


def projected_frequencies(H, x, masses_u, g=None, mode=None):
    """Wavenumbers (cm^-1, imaginary negative) of the Hessian H (3N x 3N, Eh/bohr^2) at x with the rigid motions
    and the path direction (gradient g, or ``mode`` at a stationary point) projected out."""
    x = np.asarray(x, float).reshape(-1)
    m = np.repeat(np.asarray(masses_u, float), 3) * AMU_ME
    sm = np.sqrt(m)
    Hm = H / np.outer(sm, sm)
    T = TS._tr_basis(x, list(range(len(x)))) * sm[:, None]
    cols = [T]
    d = None
    if g is not None and np.linalg.norm(g) > 1e-6:
        d = np.asarray(g, float) / sm
    elif mode is not None:
        d = np.asarray(mode, float) * sm
    if d is not None:
        cols.append(d[:, None])
    Q, _ = np.linalg.qr(np.hstack(cols))
    P = np.eye(len(x)) - Q @ Q.T
    w = np.linalg.eigvalsh(P @ Hm @ P)
    w = w[np.argsort(np.abs(w))][Q.shape[1]:]
    return np.sort(np.array([math.copysign(math.sqrt(abs(v)), v) for v in w]) * HARTREE_CM)


def path_points(irc_result, every=1):
    """IRC points ordered by s (backward branch reversed, the saddle point once)."""
    bw = irc_result["backward"][1:][::-1][::-1][::every][::-1] if every > 1 else irc_result["backward"][1:][::-1]
    fw = irc_result["forward"][:1] + (irc_result["forward"][1:][::every] if every > 1 else irc_result["forward"][1:])
    return bw + fw                                  # the saddle point (s = 0) is always included


def cvt(surface, irc_result, ts_mode, masses_u, reactants, temperatures, multiplicity=1, sigma=1, every=1,
        log=None):
    """Generalized TS free energies and rates along the IRC. reactants: list of catrina-rate states
    (kinetics.load_state dicts). Returns per-point frequencies, V, G(T), and k_TST, k_CVT, s* per temperature."""
    from catrina import kinetics as K
    log = log or (lambda s: None)
    pts = path_points(irc_result, every)
    rows = []
    for p in pts:
        x = np.asarray(p["coords_bohr"], float).reshape(-1)
        H = TS.hessian(surface, x)
        g = surface.gradient(x)
        at_ts = abs(p["s"]) < 1e-12
        f = projected_frequencies(H, x, masses_u, None if at_ts else g, ts_mode if at_ts else None)
        om, km, _ = path_curvature_data(H, np.zeros_like(g) if at_ts else g, x, masses_u, ts_mode)
        gm = float(np.linalg.norm(np.asarray(g) / np.sqrt(np.repeat(np.asarray(masses_u, float), 3))))
        rows.append({"s": p["s"], "V": p["energy"], "freqs": f.tolist(), "coords_bohr": x.reshape(-1, 3).tolist(),
                     "omega_au": om.tolist(), "kappa_m": None if km is None else km.tolist(), "gradient_norm": gm})
        log(f"  s = {p['s']:+.3f}  V = {p['energy']:.8f}  lowest projected {f[:2].round(1).tolist()} cm-1")
    m = len(reactants)
    out = []
    for T in temperatures:
        G_r = sum(K.thermo_of(s, T)["gibbs_free_energy"] for s in reactants)
        kgt = []
        for r in rows:
            st = {"e": r["V"], "freqs": [v for v in r["freqs"] if v > 0], "masses_u": masses_u,
                  "coords_bohr": r["coords_bohr"], "multiplicity": multiplicity, "sigma": sigma}
            G = K.thermo_of(st, T)["gibbs_free_energy"]
            kgt.append(K.eyring(G - G_r, T, m))
        kgt = np.array(kgt)
        i0 = int(np.argmin(np.abs([r["s"] for r in rows])))
        imin = int(np.argmin(kgt))
        out.append({"T": T, "k_tst": float(kgt[i0]), "k_cvt": float(kgt[imin]), "s_star": rows[imin]["s"],
                    "ratio_cvt_tst": float(kgt[imin] / kgt[i0]), "k_gt": kgt.tolist()})
    return {"points": rows, "rates": out}


def main(argv=None):
    """catrina-vtst: canonical variational TST from a catrina-ts JSON with an IRC and catrina-scf (or catrina-ts)
    JSONs of the reactants (with frequencies)."""
    import argparse
    import json
    from pathlib import Path
    from catrina import kinetics as K
    ap = argparse.ArgumentParser(prog="catrina-vtst", description=main.__doc__)
    ap.add_argument("ts_json")
    ap.add_argument("--reactant", action="append", required=True)
    ap.add_argument("--temperatures", default="300,500,1000")
    ap.add_argument("--every", type=int, default=1, help="use every n-th IRC point (the saddle point always)")
    ap.add_argument("--xc", default=None)
    ap.add_argument("--tunnelling", default="", help="zct,sct[,lct]: multidimensional semiclassical tunnelling "
                    "along the IRC (the path should reach the reactant and product regions); lct adds straight-line "
                    "large-curvature tunnelling and muOMT (energies along the lines are computed)")
    ap.add_argument("--lct-energies", type=int, default=30, help="lct: tunnelling energies with explicit lines")
    ap.add_argument("--lct-points", type=int, default=16, help="lct: Gauss-Legendre points per straight line")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    r = json.loads(Path(a.ts_json).read_text())
    if "irc" not in r:
        ap.error("the TS JSON has no IRC: run catrina-ts with --irc N")
    surf = TS.AnalyticSurface(r["symbols"], r["basis"], r["method"], a.xc, r.get("hamiltonian", "nr"))
    reacts = [K.load_state(p) for p in a.reactant]
    x0 = np.array(r["irc"]["forward"][0]["coords_bohr"]).ravel()
    mode = np.array(r["irc"]["forward"][1]["coords_bohr"]).ravel() - x0
    Ts = [float(t) for t in a.temperatures.split(",")]
    irc_used = r["irc"]
    if a.tunnelling:
        # curvature needs the path on the MEP: recompute it with RK4, first step 0.001, step 0.025 amu^1/2 bohr out
        # to the extent of the stored IRC, and take a Hessian every 4th point (0.1 apart) unless --every says so
        ext = {b: max(abs(p["s"]) for p in r["irc"][b]) for b in ("forward", "backward")}
        print(f"  recomputing the IRC for tunnelling (RK4, step 0.025, out to s = {min(ext.values()):.2f})")
        irc_used = TS.irc(surf, x0, mode, r["masses_u"], step=0.025, first_step=0.001, order=4,
                          s_max=min(ext.values()), max_steps=2000, log=print)
        a.every = a.every if a.every > 1 else 4
    res = cvt(surf, irc_used, mode, r["masses_u"], reacts, Ts, every=a.every, log=print)
    from catrina import log_beauty as LB
    print("\n".join(LB.section("Canonical variational TST")))
    print(f"  {'T/K':>8} {'k_TST':>12} {'k_CVT':>12} {'k_CVT/k_TST':>12} {'s* (amu^1/2 bohr)':>18}")
    for row in res["rates"]:
        print(f"  {row['T']:8.1f} {row['k_tst']:12.4e} {row['k_cvt']:12.4e} {row['ratio_cvt_tst']:12.5f} "
              f"{row['s_star']:18.3f}")
    if a.tunnelling:
        tn = tunnelling_kappa(res["points"], Ts, small_curvature="sct" in a.tunnelling.lower())
        res["tunnelling"] = tn
        if "lct" in a.tunnelling.lower() or "omt" in a.tunnelling.lower():
            from catrina import lct as LC
            mw = np.sqrt(np.repeat(np.asarray(r["masses_u"], float), 3))      # mass-scaled to mu = 1 amu
            for pnt in res["points"]:
                pnt["x"] = (np.asarray(pnt["coords_bohr"]).ravel() * mw).tolist()
            print(f"  large-curvature tunnelling: {a.lct_energies} energies x {a.lct_points} points per line "
                  f"({a.lct_energies * a.lct_points} energy evaluations)")
            lc = LC.kappas(res["points"], lambda xq: surf.energy(np.asarray(xq) / mw), Ts,
                           sct_mueff=tn.get("mu_eff_over_mu"), n_lct=a.lct_energies, nline=a.lct_points, gauss=True)
            tn["kappa_LCT"], tn["kappa_muOMT"] = lc["kappa_LCT"], lc["kappa_muOMT"]
        print("\n".join(LB.section("Multidimensional tunnelling along the IRC (ZCT, SCT)")))
        print(f"  V_a^G max {tn['VaG_max']:.8f} Eh, E0 {tn['E0']:.8f} Eh (path ends)")
        print(f"  {'T/K':>8} {'kappa_ZCT':>12} {'kappa_SCT':>12} {'kappa_LCT':>12} {'kappa_muOMT':>12} "
              f"{'k_CVT/SCT':>12}")
        for row in res["rates"]:
            T_ = float(row["T"])
            kz = tn["kappa_ZCT"][T_]
            ks = tn.get("kappa_SCT", {}).get(T_, float("nan"))
            kl = tn.get("kappa_LCT", {}).get(T_, float("nan"))
            ko = tn.get("kappa_muOMT", {}).get(T_, float("nan"))
            row["k_cvt_sct"] = row["k_cvt"] * ks
            if "kappa_muOMT" in tn:
                row["k_cvt_muomt"] = row["k_cvt"] * ko
            print(f"  {row['T']:8.1f} {kz:12.4f} {ks:12.4f} {kl:12.4f} {ko:12.4f} {row['k_cvt_sct']:12.4e}")
    p = Path(a.json) if a.json else Path(Path(a.ts_json).stem + "_vtst.json")
    p.write_text(json.dumps(res, default=float))
    print(f"written: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ------------------------------------------------------------------------------- multidimensional tunnelling
def path_curvature_data(H, g, x, masses_u, mode=None):
    """Generalized normal modes and reaction-path curvature at one IRC point, in coordinates mass-scaled to
    mu = 1 amu (s in amu^1/2 bohr as the IRC). Returns (omega_au array of the transverse modes, curvature
    components kappa_m (1/(amu^1/2 bohr)), |kappa|). kappa_m = -L_m^T F G / |G|^2 (Page & McIver, J. Chem. Phys.
    88, 922 (1988)); at the saddle point (G = 0) the curvature is not computed here (None)."""
    x = np.asarray(x, float).reshape(-1)
    m = np.repeat(np.asarray(masses_u, float), 3)
    sm = np.sqrt(m)
    F = H / np.outer(sm, sm)                         # Eh / (amu bohr^2)
    G = np.asarray(g, float) / sm
    Tb = TS._tr_basis(x, list(range(len(x)))) * sm[:, None]
    Q, _ = np.linalg.qr(Tb)
    P = np.eye(len(x)) - Q @ Q.T
    d = G if np.linalg.norm(G) > 1e-8 else (np.asarray(mode, float) * sm if mode is not None else None)
    if d is not None:
        d = P @ d
        d /= np.linalg.norm(d)
        P = P - np.outer(d, d)
    w, L = np.linalg.eigh(P @ F @ P)
    keep = w > 1e-10
    L, w = L[:, keep], w[keep]
    omega = np.sqrt(w / AMU_ME)                      # atomic units
    if np.linalg.norm(G) < 1e-8:
        return omega, None, None
    kap = -(L.T @ F @ G) / (G @ G)
    return omega, kap, float(np.linalg.norm(kap))


def tunnelling_kappa(points, temperatures, small_curvature=True, E0=None, nfine=2001):
    """ZCT and SCT transmission coefficients from IRC points that carry 's' (amu^1/2 bohr), 'V' (Eh),
    'omega_au' (transverse modes) and, for SCT, 'kappa_m' (curvature components; None at the saddle point,
    interpolated). V_a^G = V + sum hbar w/2; mu = 1 amu; SCT: centrifugal-dominant small-curvature mass
    mu_eff = mu min(1, exp(-2 a - a^2 + (dt/ds)^2)), a = |kappa| tbar, tbar = [sum_m (kappa_m/kappa)^2 t_m^-4]^-1/4,
    t_m = (hbar/(mu w_m))^1/2 (Skodje, Truhlar & Garrett 1981; Liu et al., J. Am. Chem. Soc. 115, 2408 (1993),
    eq. 14; Bao & Truhlar 2017). The same expression, written tbar = [sum_m (B_mF / t_m^2)^2]^-1/4 kappa^1/2 with the
    derivative of the combined tbar, is the one Pilgrim implements (Ferro-Costas & Fernandez-Ramos, MIT licence,
    src/common/sct.py); test_vtst checks the identity. E0 defaults to
    the higher end of V_a^G on the computed path, so the path must reach the reactant and product regions."""
    from scipy.interpolate import CubicSpline
    from catrina import tunnelling as TN
    pts = sorted(points, key=lambda p: p["s"])
    s = np.array([p["s"] for p in pts]) * math.sqrt(AMU_ME) / math.sqrt(AMU_ME)     # bohr in mu = 1 amu units
    nmode = min(len(p["omega_au"]) for p in pts)
    W = np.array([np.sort(p["omega_au"])[::-1][:nmode] for p in pts])
    VaG = np.array([p["V"] for p in pts]) + 0.5 * np.array([np.sum(p["omega_au"]) for p in pts])
    mu = AMU_ME
    res = {"s": s.tolist(), "VaG": VaG.tolist()}
    mueff = np.full(len(s), mu)
    if small_curvature:
        abar, tbar = [], []
        gmax = max(p.get("gradient_norm", 1.0) for p in pts)
        for p in pts:
            k = p.get("kappa_m")
            # saddle point, or flat regions near the minima where |G| is too small for -L F G/|G|^2 to be reliable
            # (the steepest-descent path itself is ill-defined there): interpolated from the reliable points
            if k is None or p.get("gradient_norm", 1.0) < 0.02 * gmax:
                abar.append(np.nan)
                tbar.append(np.nan)
                continue
            k = np.asarray(k, float)
            om = np.asarray(p["omega_au"], float)
            n = min(len(k), len(om))
            k, om = k[:n], om[:n]
            kk = np.linalg.norm(k)
            tm = np.sqrt(1.0 / (mu * om))
            tb = (np.sum((k / kk) ** 2 * tm ** -4)) ** -0.25 if kk > 0 else 0.0
            tbar.append(tb)
            abar.append(kk * tb)
        abar, tbar = np.array(abar), np.array(tbar)
        good = np.isfinite(abar)
        abar = np.interp(s, s[good], abar[good])             # constant beyond the last reliable point
        tbar = np.interp(s, s[good], tbar[good])
        dt = np.gradient(tbar, s)
        mueff = mu * np.minimum(1.0, np.exp(-2 * abar - abar ** 2 + dt ** 2))
        res["mu_eff_over_mu"] = (mueff / mu).tolist()
    sf = np.linspace(s[0], s[-1], nfine)
    Vf = CubicSpline(s, VaG)(sf)
    mf = np.interp(sf, s, mueff)
    E0 = max(Vf[0], Vf[-1]) if E0 is None else E0
    res["kappa_ZCT"] = {float(T): TN.kappa_semiclassical(sf, Vf, mu, T, E0=E0) for T in temperatures}
    if small_curvature:
        res["kappa_SCT"] = {float(T): TN.kappa_semiclassical(sf, Vf, mf, T, E0=E0) for T in temperatures}
    res["VaG_max"] = float(np.max(Vf))
    res["E0"] = float(E0)
    return res
