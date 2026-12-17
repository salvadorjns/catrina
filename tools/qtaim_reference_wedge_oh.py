#!/usr/bin/env python3
"""Independent reference population of the central atom of an octahedral (Oh) molecule.

The central atom M of an ML6 molecule with the ligands on the +-x, +-y, +-z axes owns,
besides its bulk, thin fins along the six diagonal mirror planes (x = +-y, x = +-z,
y = +-z): no ligand-ligand bond path separates two neighbouring ligand basins, so M does,
and the boundary radius of a ray from M is unbounded on those planes and rises steeply
over decades of angular distance from them.  Fixed angular rules sample such an
integrand badly.  This program integrates N(M) over the Oh-irreducible wedge
z >= x >= y >= 0 (1/48 of the sphere), where the only mirror plane with a fin is
x = z, using coordinates aligned with it:

    u(phi, e) = (cos e sin phi, sin e, cos e cos phi),  0 <= phi <= pi/4,
    0 <= e <= atan(sin phi),  dOmega = cos e de dphi,

phi = pi/4 being the plane x = z.  The phi grid is logarithmic in d = pi/4 - phi from
--dmin to --dlog (the integrand rises over decades of d towards the plane) and uniform
beyond; e uses Gauss-Legendre.  On every ray the first M -> ligand crossing is located by
a coarse radial ladder and bisection, each point labelled by steepest ascent
(qtaim_reference_promega.assign); the radial integral to the crossing uses Gauss-Legendre
panels.  The phi integral uses a natural cubic spline of g(d) d in ln d through all rows
(g grows like ln d near the plane, so g d is smooth in ln d; a trapezoid rule in ln d is
biased by ~h^2/12 = 2 % there), plus the trapezoid rule on [0, dmin].  The same integral
with every other row is printed as a conservative error indicator.

It shares no code with qtaim_soc.py; PySCF evaluates the density.  It checks the Oh
symmetry of the density about M before integrating.

    python3 qtaim_reference_wedge_oh.py rdhf.chk --dm4 dhf_dm_4c.npy --out wedge.json

SF6 (DCB, x2c-SVPall): see README_reference_tools.md.
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qtaim_reference_promega as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chk")
    ap.add_argument("--dm4", required=True)
    ap.add_argument("--c", type=float, default=137.0359895)
    ap.add_argument("--center", type=int, default=0)
    ap.add_argument("--rmax", type=float, default=6.0, help="largest crossing radius searched (bohr)")
    ap.add_argument("--rcap", type=float, default=0.3, help="capture radius around each nucleus (bohr)")
    ap.add_argument("--dmin", type=float, default=1e-5)
    ap.add_argument("--dlog", type=float, default=0.25, help="end of the logarithmic part of the d grid")
    ap.add_argument("--nlog", type=int, default=21, help="rows of the logarithmic part (ratio 1.66 by default)")
    ap.add_argument("--nuni", type=int, default=40, help="uniform intervals from --dlog to pi/4")
    ap.add_argument("--ne", type=int, default=12)
    ap.add_argument("--bis-tol", type=float, default=2e-5)
    ap.add_argument("--out", default="wedge_oh.json")
    a = ap.parse_args()
    from pyscf.lib import chkfile
    mol = chkfile.load_mol(a.chk)
    dens = R.Density(mol, np.load(a.dm4), a.c)
    nuc = mol.atom_coords()
    O = nuc[a.center]
    rcap = np.full(len(nuc), a.rcap)

    # Oh symmetry of the density about the centre (all 48 signed permutations)
    rng = np.random.default_rng(11)
    P0 = rng.normal(scale=1.5, size=(24, 3))
    ops = [(p, s) for p in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)]
    ref = dens.rho_grad(O + P0, deriv=0)[0]
    dev = 0.0
    for p, s in ops:
        img = P0[:, list(p)] * np.asarray(s)
        dev = max(dev, float(np.max(np.abs(dens.rho_grad(O + img, deriv=0)[0] - ref) / np.maximum(ref, 1e-12))))
    print(f"Oh symmetry check: max relative deviation of rho over the 48 operations {dev:.2e}", flush=True)
    if dev > 1e-6:
        sys.exit("density is not Oh-symmetric about the centre (ligands on the axes?)")

    chunks = [np.arange(1.0, 2.6001, 0.05)] + [np.array(x) for x in ([2.8, 3.0, 3.3, 3.6, 4.0, 4.5, 5.0, 5.5, 6.0],)]
    chunks = [c[c <= a.rmax] for c in chunks if np.any(c <= a.rmax)]

    def labels(P):
        out = np.zeros(len(P), int)
        rho = dens.rho_grad(P, deriv=0)[0]
        live = rho > 1e-11            # far tail: the previous (central) label is kept
        if live.any():
            out[live] = R.assign(dens, P[live], nuc, rcap)
        return out

    def crossing(U):
        n = len(U)
        lo = np.full(n, np.nan); hi = np.full(n, np.nan); prev = np.full(n, 0.9)
        todo = np.arange(n)
        for lad in chunks:
            if not len(todo):
                break
            P = (O[None, None, :] + lad[None, :, None] * U[todo][:, None, :]).reshape(-1, 3)
            lab = labels(P).reshape(len(todo), len(lad))
            keep = []
            for k, i in enumerate(todo):
                f = np.nonzero(lab[k] != a.center)[0]
                if len(f):
                    lo[i] = lad[f[0] - 1] if f[0] > 0 else prev[i]
                    hi[i] = lad[f[0]]
                else:
                    prev[i] = lad[-1]; keep.append(i)
            todo = np.array(keep, int)
        act = np.isfinite(lo)
        while np.any(act):
            idx = np.nonzero(act)[0]
            mid = 0.5 * (lo[idx] + hi[idx])
            s = labels(O + mid[:, None] * U[idx]) == a.center
            lo[idx[s]] = mid[s]; hi[idx[~s]] = mid[~s]
            act = act & ((hi - lo) > np.where(lo < 3.0, a.bis_tol, 10 * a.bis_tol))
        t = 0.5 * (lo + hi)
        t[~np.isfinite(t)] = a.rmax
        return t

    gx, gw = np.polynomial.legendre.leggauss(16)
    edges = np.concatenate([[0.0], np.geomspace(1e-5, 0.05, 25), np.arange(0.06, 1.0, 0.02),
                            np.arange(1.0, 4.0, 0.05), np.arange(4.0, a.rmax + 1e-9, 0.25)])

    def radial(U, t):
        P = []; W = []; ray = []
        for i in range(len(U)):
            e = np.unique(np.concatenate([edges[edges < t[i]], [t[i]]]))
            mid = 0.5 * (e[1:] + e[:-1]); half = 0.5 * (e[1:] - e[:-1])
            r = (mid[:, None] + half[:, None] * gx[None]).ravel()
            P.append(O + r[:, None] * U[i][None]); W.append((half[:, None] * gw[None]).ravel() * r * r)
            ray.append(np.full(len(r), i))
        P = np.concatenate(P); W = np.concatenate(W); ray = np.concatenate(ray)
        return np.bincount(ray, weights=W * dens.rho_grad(P, deriv=0)[0], minlength=len(U))

    dlog = np.concatenate([[0.0], np.geomspace(a.dmin, a.dlog, a.nlog)])
    duni = np.linspace(a.dlog, np.pi / 4, a.nuni + 1)[1:]
    rows = []
    t0 = time.time()
    ex, ew = np.polynomial.legendre.leggauss(a.ne)
    for d in np.concatenate([dlog, duni]):
        phi = np.pi / 4 - d
        emax = np.arctan(np.sin(phi)) if phi > 0 else 0.0
        if emax <= 0.0:
            rows.append({"d": float(d), "g": 0.0}); continue
        e = 0.5 * emax * (ex + 1); we = 0.5 * emax * ew
        U = np.stack([np.cos(e) * np.sin(phi), np.sin(e), np.cos(e) * np.cos(phi)], 1)
        t = crossing(U); f = radial(U, t)
        g = float(np.sum(we * np.cos(e) * f))
        rows.append({"d": float(d), "g": g, "t": t.tolist(), "f": f.tolist()})
        print(f"d={d:.3e} g={g:.8f} t=[{t.min():.3f},{t.max():.3f}] {time.time() - t0:.0f}s", flush=True)
    from scipy.interpolate import CubicSpline
    d = np.array([r["d"] for r in rows]); g = np.array([r["g"] for r in rows])
    o = np.argsort(d); d = d[o]; g = g[o]

    def integral(dd, gg):
        x = np.log(dd[1:]); y = gg[1:] * dd[1:]
        return float(CubicSpline(x, y, bc_type="natural").integrate(x[0], x[-1])) + 0.5 * (gg[0] + gg[1]) * dd[1]

    N = 48.0 * integral(d, g)
    keep = np.unique(np.concatenate([[0], np.arange(1, len(d), 2), [len(d) - 1]]))
    N2 = 48.0 * integral(d[keep], g[keep])
    print(f"N(centre) = {N:.7f}  (every other row: {N2:.7f}; difference {N - N2:+.1e} e)")
    json.dump({"N_center": N, "N_center_every_other_row": N2, "center": a.center,
               "symmetry_max_rel_dev": dev, "rows": rows, "settings": vars(a)}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
