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
        rows.append({"s": p["s"], "V": p["energy"], "freqs": f.tolist(), "coords_bohr": x.reshape(-1, 3).tolist()})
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
    res = cvt(surf, r["irc"], mode, r["masses_u"], reacts, Ts, every=a.every, log=print)
    from catrina import log_beauty as LB
    print("\n".join(LB.section("Canonical variational TST")))
    print(f"  {'T/K':>8} {'k_TST':>12} {'k_CVT':>12} {'k_CVT/k_TST':>12} {'s* (amu^1/2 bohr)':>18}")
    for row in res["rates"]:
        print(f"  {row['T']:8.1f} {row['k_tst']:12.4e} {row['k_cvt']:12.4e} {row['ratio_cvt_tst']:12.5f} "
              f"{row['s_star']:18.3f}")
    p = Path(a.json) if a.json else Path(Path(a.ts_json).stem + "_vtst.json")
    p.write_text(json.dumps(res, default=float))
    print(f"written: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
