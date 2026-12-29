"""Double-ended growing-string method (GSM) for minimum-energy paths and transition states.

Peters, Heyden, Bell & Chakraborty, J. Chem. Phys. 120, 7877 (2004); Zimmerman, J. Chem. Theory Comput. 9, 3043
(2013). Two string fragments grow from the reactant and the product: at each growth step a node is added to each
fragment one arc-length increment towards the other fragment's frontier, and the frontier nodes are relaxed
only perpendicular to the local tangent. When the fragments meet, the whole string is reparametrized to equal
arc lengths and relaxed perpendicular to the path, with the highest node climbing (its force along the tangent
reversed: Henkelman, Uberuaga & Jonsson 2000). The climbing node converges to the saddle point; for molecules
P-RFO (catrina.ts) then polishes it and the Hessian certifies it.

Unlike NEB the string is not filled with images from the start: nodes are created where the path actually goes,
so fewer gradients are spent far from the reaction valley."""
from __future__ import annotations

import numpy as np


def _tangent(X, i):
    if i == 0:
        t = X[1] - X[0]
    elif i == len(X) - 1:
        t = X[-1] - X[-2]
    else:
        t = X[i + 1] - X[i - 1]
    return t / np.linalg.norm(t)


def _reparam(X):
    """Equal arc-length redistribution of the nodes along the piecewise-linear string."""
    seg = np.linalg.norm(np.diff(X, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    target = np.linspace(0, s[-1], len(X))
    out = [X[0]]
    for t in target[1:-1]:
        k = int(np.searchsorted(s, t) - 1)
        k = min(max(k, 0), len(X) - 2)
        f = (t - s[k]) / seg[k]
        out.append(X[k] + f * (X[k + 1] - X[k]))
    out.append(X[-1])
    return np.array(out)


def _perp_relax(surface, x, t, steps=3, step=0.05, gtol=1e-3, maxstep=0.2):
    """A few steepest-descent steps with the gradient projected perpendicular to t (adaptive step)."""
    e = surface.energy(x)
    g = surface.gradient(x)
    for _ in range(steps):
        gp = g - (g @ t) * t
        if np.max(np.abs(gp)) < gtol:
            break
        d = -step * gp
        n = np.linalg.norm(d)
        if n > maxstep:
            d *= maxstep / n
        xn = x + d
        en = surface.energy(xn)
        if en < e:
            x, e, g = xn, en, surface.gradient(xn)
            step *= 1.2
        else:
            step *= 0.5
    return x, e, g


def grow(surface, xa, xb, nodes=11, perp_steps=4, step=0.05, log=None):
    """Grow the string from both ends until it has ``nodes`` nodes (including the end points)."""
    log = log or (lambda s: None)
    xa, xb = np.asarray(xa, float).ravel(), np.asarray(xb, float).ravel()
    total = np.linalg.norm(xb - xa)
    ds = total / (nodes - 1)
    left, right = [xa], [xb]
    ncalls = 0
    while len(left) + len(right) < nodes:
        for side in ("left", "right"):
            if len(left) + len(right) >= nodes:
                break
            frag, other = (left, right) if side == "left" else (right, left)
            d = other[-1] - frag[-1]
            if np.linalg.norm(d) < 1e-8:
                break
            t = d / np.linalg.norm(d)
            gap = np.linalg.norm(d)
            nleft = nodes - len(left) - len(right) + 1
            xn = frag[-1] + t * gap / nleft
            xn, e, g = _perp_relax(surface, xn, t, perp_steps, step)
            ncalls += perp_steps
            frag.append(xn)
        log(f"  GSM growth: {len(left) + len(right)} nodes")
    X = np.array(left + right[::-1])
    return X


def optimize_string(surface, X, max_iter=300, step=0.05, ftol=5e-4, climb=True, log=None):
    """Relax the full string perpendicular to the path (equal arc lengths), highest node climbing."""
    log = log or (lambda s: None)
    X = _reparam(np.array(X, float))
    n = len(X)
    E = np.array([surface.energy(x) for x in X])
    hist = []
    for it in range(1, max_iter + 1):
        imax = int(np.argmax(E[1:-1]) + 1)
        fmax = 0.0
        Xn = X.copy()
        for i in range(1, n - 1):
            g = surface.gradient(X[i])
            t = _tangent(X, i)
            if climb and i == imax and it > 5:
                f = -(g - 2 * (g @ t) * t)                         # climbing: uphill along t, downhill across
            else:
                f = -(g - (g @ t) * t)
            fmax = max(fmax, float(np.max(np.abs(f))))
            d = step * f
            nd = np.linalg.norm(d)
            if nd > 0.1:
                d *= 0.1 / nd
            Xn[i] = X[i] + d
        if climb and it > 5:
            keep = Xn[imax].copy()
            X = _reparam(Xn)
            X[imax] = keep                                       # the climbing node is not reparametrized
        else:
            X = _reparam(Xn)
        E = np.array([surface.energy(x) for x in X])
        hist.append((float(E.max()), fmax))
        if it % 20 == 0:
            log(f"  GSM string {it:4d}: E_max = {E.max():.8f}  max |F_perp| = {fmax:.2e}")
        if fmax < ftol and it > 6:
            break
    imax = int(np.argmax(E[1:-1]) + 1)
    return {"nodes": X, "energies": E, "climbing_node": imax, "ts_guess": X[imax], "iterations": it,
            "converged": fmax < ftol, "history": hist}


class MullerBrown:
    """Mueller-Brown model surface (Theor. Chim. Acta 53, 75 (1979)), energy and analytic gradient."""
    A = np.array([-200.0, -100.0, -170.0, 15.0])
    a = np.array([-1.0, -1.0, -6.5, 0.7])
    b = np.array([0.0, 0.0, 11.0, 0.6])
    c = np.array([-10.0, -10.0, -6.5, 0.7])
    x0 = np.array([1.0, 0.0, -0.5, -1.0])
    y0 = np.array([0.0, 0.5, 1.5, 1.0])

    def __init__(self):
        self.calls = 0

    def _t(self, p):
        dx, dy = p[0] - self.x0, p[1] - self.y0
        return dx, dy, self.A * np.exp(self.a * dx * dx + self.b * dx * dy + self.c * dy * dy)

    def energy(self, p):
        self.calls += 1
        return float(self._t(p)[2].sum())

    def gradient(self, p):
        dx, dy, t = self._t(p)
        return np.array([np.sum(t * (2 * self.a * dx + self.b * dy)), np.sum(t * (self.b * dx + 2 * self.c * dy))])


def main(argv=None):
    """catrina-gsm reactant.xyz product.xyz: growing string, climbing node, P-RFO polish and frequencies."""
    import argparse
    import json
    from pathlib import Path
    from catrina import ts as TS
    from catrina.geometry import masses as _masses
    ap = argparse.ArgumentParser(prog="catrina-gsm", description=main.__doc__)
    ap.add_argument("reactant")
    ap.add_argument("product")
    ap.add_argument("--method", default="rhf", choices=("rhf", "uhf", "rks", "uks"))
    ap.add_argument("--xc", default="pbe0")
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--spin", type=int, default=0)
    ap.add_argument("--nodes", type=int, default=11)
    ap.add_argument("--step", type=float, default=0.5, help="string step (bohr^2/Eh times the force)")
    ap.add_argument("--max-iter", type=int, default=400)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)

    def read(p):
        L = Path(p).read_text().split("\n")
        n = int(L[0].split()[0])
        rows = [l.split() for l in L[2:2 + n]]
        return [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows]) / 0.529177210903
    sa, xa = read(a.reactant)
    sb, xb = read(a.product)
    if sa != sb:
        ap.error("reactant and product must list the same atoms in the same order")
    xb = TS.kabsch_align(xa, xb)
    surf = TS.AnalyticSurface(sa, a.basis, a.method, a.xc, charge=a.charge, spin=a.spin)
    X = grow(surf, xa.ravel(), np.asarray(xb).ravel(), nodes=a.nodes, step=a.step, log=print)
    r = optimize_string(surf, X, max_iter=a.max_iter, step=a.step, ftol=2e-3, log=print)
    p = TS.prfo(surf, r["ts_guess"], mode=0)
    x = p["coords_bohr"].ravel()
    from pyscf import gto
    mol = gto.M(atom=[(s, tuple(v)) for s, v in zip(sa, x.reshape(-1, 3))], unit="Bohr", basis=a.basis,
                charge=a.charge, spin=a.spin, verbose=0)
    m = _masses(mol)
    f, _ = TS.frequencies(TS.hessian(surf, x), x, m, surf.active)
    nimag = int(np.sum(f < -20))
    res = {"string_energies": r["energies"].tolist(), "string_converged": r["converged"],
           "ts_energy": p["energy"], "ts_coords_bohr": x.reshape(-1, 3).tolist(), "frequencies_cm1": f.tolist(),
           "n_imaginary": nimag, "is_transition_state": bool(p["converged"] and nimag == 1),
           "barrier_kcal": (p["energy"] - r["energies"][0]) * 627.509474, "gradient_calls": surf.calls}
    print(f"catrina-gsm: TS E = {p['energy']:.10f} Eh, {nimag} imaginary frequency"
          f"{'' if nimag == 1 else ' (not a first-order saddle point)'}, barrier {res['barrier_kcal']:.2f} kcal/mol")
    out = Path(a.json) if a.json else Path(Path(a.reactant).stem + "_gsm.json")
    out.write_text(json.dumps(res))
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
