#!/usr/bin/env python3
"""Independent QTAIM reference integrator (PROMEGA-style, no IAS mesh).

Purpose: an implementation that shares *no* code with qtaim_soc.py, used to
validate its atomic populations.  Everything is evaluated directly with PySCF
AO primitives:

* 4c density  rho = rho_L + (1/2c)^2 rho_S  (PySCF r_numint convention; LS
  blocks do not contribute to the charge density), or a scalar NR density.
* Basin of a point = attractor reached by steepest ascent of rho (adaptive
  Dormand-Prince RK45 on the normalized gradient field), terminated inside a
  conservative capture sphere around each attractor (--attractors gives the NCP
  positions of a run, needed when an attractor lies away from its nucleus).
* Per atom: Lebedev angular grid; along every ray the basin label is sampled on
  a radial ladder, every label change is bracketed and bisected to 1e-6 bohr
  (several crossings per ray allowed, as in AIMAll's Promega 5th-order method), and rho r^2 is
  integrated with composite Gauss-Legendre over the intervals that belong to
  the atom, out to R_max (rho < 1e-16 there).

This is the textbook definition of the QTAIM partition (zero-flux surfaces as
separatrices of the gradient field); it is slow but it cannot be confused by a
truncated or under-resolved IAS mesh.
"""
import argparse
import os
import json
import time

import numpy as np
from pyscf import lib
from pyscf.dft import gen_grid, numint, r_numint
from pyscf.lib import chkfile


class Density:
    def __init__(self, mol, dm, c=None):
        self.mol = mol
        dm = np.asarray(dm)
        self.four_c = dm.shape[0] == 2 * mol.nao_2c()
        self.two_c = (not self.four_c) and dm.shape[0] == mol.nao_2c()
        if c is not None:
            lib.param.LIGHT_SPEED = float(c)
        self.dm = dm
        self.nevals = 0

    def rho_grad(self, X, deriv=1):
        X = np.asarray(X, float)
        out = np.zeros((4 if deriv else 1, len(X)))
        for p0 in range(0, len(X), 4000):
            x = X[p0:p0 + 4000]
            self.nevals += len(x)
            if self.four_c or self.two_c:
                ao = r_numint.eval_ao(self.mol, x, deriv=deriv, with_s=self.four_c)
                r = r_numint.eval_rho(self.mol, ao, self.dm, xctype='GGA' if deriv else 'LDA', hermi=1)
                r = np.asarray(r).real
                out[:, p0:p0 + 4000] = r[0] if deriv else r[0][None]
            else:
                ao = numint.eval_ao(self.mol, x, deriv=deriv)
                r = numint.eval_rho(self.mol, ao, self.dm, xctype='GGA' if deriv else 'LDA', hermi=1)
                out[:, p0:p0 + 4000] = r if deriv else r[None]
        return out


# Dormand-Prince 5(4) tableau
_A = [[], [1/5], [3/40, 9/40], [44/45, -56/15, 32/9],
      [19372/6561, -25360/2187, 64448/6561, -212/729],
      [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656],
      [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84]]
_B5 = np.array([35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0])
_B4 = np.array([5179/57600, 0, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40])


def assign(dens, X, nuclei, rcap, tol=None, hmax=0.5, max_len=60.0):
    """Label of the attractor reached by steepest ascent from each point."""
    tol = float(os.environ.get("QREF_TOL", "1e-6")) if tol is None else tol
    X = np.array(X, float)
    n = len(X)
    lab = np.full(n, -1, int)
    h = np.full(n, 0.05)
    s = np.zeros(n)
    act = np.arange(n)

    def captured(P):
        d = np.linalg.norm(P[:, None, :] - nuclei[None], axis=2)
        k = np.argmin(d - rcap[None], axis=1)
        return np.where(d[np.arange(len(P)), k] < rcap[k], k, -1), d.min(axis=1)

    c0, _ = captured(X)
    lab[c0 >= 0] = c0[c0 >= 0]
    act = act[c0 < 0]

    def f(P):
        g = dens.rho_grad(P)[1:].T
        nrm = np.linalg.norm(g, axis=1)
        nrm[nrm == 0] = 1.0
        return g / nrm[:, None]

    it = 0
    max_it = int(os.environ.get("QREF_MAXIT", "4000"))
    while len(act) and it < max_it:
        it += 1
        P = X[act]; hh = h[act]
        K = [f(P)]
        for i in range(1, 7):
            inc = sum(_A[i][j] * K[j] for j in range(i))
            K.append(f(P + hh[:, None] * inc))
        y5 = P + hh[:, None] * sum(_B5[j] * K[j] for j in range(7))
        y4 = P + hh[:, None] * sum(_B4[j] * K[j] for j in range(7))
        err = np.linalg.norm(y5 - y4, axis=1)
        ok = err <= tol
        fac = 0.9 * (tol / np.maximum(err, 1e-16)) ** 0.2
        h[act] = np.clip(hh * np.clip(fac, 0.2, 5.0), 1e-5, hmax)
        acc = act[ok]
        X[acc] = y5[ok]
        s[acc] += hh[ok]
        cap, _ = captured(X[acc])
        lab[acc[cap >= 0]] = cap[cap >= 0]
        dead = acc[(cap < 0) & (s[acc] > max_len)]
        lab[dead] = -2
        act = act[lab[act] == -1]
    lab[act] = -3  # stalled on a stable manifold of a saddle (point lies on the IAS to tolerance)
    return lab


def gl_segments(r0, r1, breaks, npts):
    xs, ws = [], []
    gx, gw = np.polynomial.legendre.leggauss(npts)
    edges = [r0] + [b for b in breaks if r0 < b < r1] + [r1]
    for a, b in zip(edges[:-1], edges[1:]):
        xs.append(0.5 * (b - a) * gx + 0.5 * (b + a)); ws.append(0.5 * (b - a) * gw)
    return np.concatenate(xs), np.concatenate(ws)


def integrate_atom(dens, A, nuclei, rcap, nang, rmax, ladder, bis_tol, log, origins=None):
    # rays start at the nucleus (origins); paths are captured at the attractors (nuclei)
    O = (nuclei if origins is None else origins)[A]
    ang = gen_grid.MakeAngularGrid(nang)
    U, W = ang[:, :3], ang[:, 3] * 4 * np.pi
    nd = len(U)
    nlad = len(ladder)
    P = (O[None, None, :] + ladder[None, :, None] * U[:, None, :]).reshape(-1, 3)
    t0 = time.time()
    # far-tail points (rho < 1e-14: PySCF drops Gaussian primitives beyond its exponent
    # cutoff there, so the gradient field is not smooth and paths stall) are not traced:
    # they inherit the label of the previous ladder point, which changes the populations
    # by far less than 1e-10 e
    rho_l = dens.rho_grad(P, deriv=0)[0]
    tail = rho_l < 1e-14
    lab = np.full(len(P), -1, int)
    lab[~tail] = assign(dens, P[~tail], nuclei, rcap)
    lab = lab.reshape(nd, nlad); tail = tail.reshape(nd, nlad)
    for i in range(nd):
        for k in range(nlad):
            if tail[i, k]:
                lab[i, k] = A if k == 0 else lab[i, k - 1]
    if (lab < 0).any():
        raise RuntimeError(f"unassigned ladder points atom {A}: {(lab<0).sum()}")
    # bracket every label change along each ray (own-atom membership only)
    brackets = []
    for i in range(nd):
        mine = lab[i] == A
        for k in range(nlad - 1):
            if mine[k] != mine[k + 1]:
                brackets.append((i, k))
    lo = np.array([ladder[k] for _, k in brackets]); hi = np.array([ladder[k + 1] for _, k in brackets])
    rays = np.array([i for i, _ in brackets], int)
    inside_lo = np.array([lab[i, k] == A for i, k in brackets], bool)
    while len(rays) and np.max(hi - lo) > bis_tol:
        mid = 0.5 * (lo + hi)
        lm = assign(dens, O[None] + mid[:, None] * U[rays], nuclei, rcap)
        same = (lm == A) == inside_lo
        lo = np.where(same, mid, lo); hi = np.where(same, hi, mid)
    rcross = 0.5 * (lo + hi)
    # build per-ray membership intervals
    nopen = 0; ncross = np.zeros(nd, int)
    radial_breaks = [0.1, 0.3, 0.7, 1.5, 3.0, 5.0, 8.0, 12.0, 18.0]
    allX, allW = [], []
    for i in range(nd):
        sel = np.where(rays == i)[0]
        cr = np.sort(rcross[sel]) if len(sel) else np.array([])
        ncross[i] = len(cr)
        # membership at r=0+ is the own atom (inside capture sphere)
        edges = [0.0] + cr.tolist() + [rmax]
        for j in range(len(edges) - 1):
            if j % 2 == 0 and edges[j + 1] > edges[j]:
                r, w = gl_segments(edges[j], edges[j + 1], radial_breaks, 24)
                allX.append(O[None] + r[:, None] * U[i][None]); allW.append(w * r * r * W[i])
        if len(cr) == 0:
            nopen += 1
    X = np.concatenate(allX); Wt = np.concatenate(allW)
    rho = dens.rho_grad(X, deriv=0)[0]
    N = float(np.dot(Wt, rho))
    log(f"atom {A}: N={N:.8f} rays={nd} open={nopen} crossings_hist={np.bincount(ncross).tolist()} "
        f"bisections={len(rays)} wall={time.time()-t0:.1f}s")
    return N, {"open_rays": int(nopen), "crossing_hist": np.bincount(ncross).tolist(),
               "rcross_min": float(rcross.min()) if len(rcross) else None,
               "rcross_max": float(rcross.max()) if len(rcross) else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chk", help="PySCF chk with the molecule (mol) [and scf/mo_coeff for --nr]")
    ap.add_argument("--dm4", help="4c density matrix .npy (DHF spinor basis)")
    ap.add_argument("--nr", action="store_true", help="use the scalar NR density from chk MOs")
    ap.add_argument("--c", type=float, default=137.0359895)
    ap.add_argument("--nang", type=int, default=974)
    ap.add_argument("--rmax", type=float, default=20.0)
    ap.add_argument("--bis-tol", type=float, default=1e-6)
    ap.add_argument("--out", default=None)
    ap.add_argument("--rcap", type=float, default=None,
                    help="capture radius (bohr) for every nucleus; default 0.2 x nearest-neighbour distance")
    ap.add_argument("--atoms", default=None, help="comma-separated 0-based atom indices to integrate (default: all)")
    ap.add_argument("--attractors", default=None,
                    help="critical_points.json of a run: capture at the nuclear attractor CPs (NCPs), "
                         "which can lie away from the nucleus (e.g. H in H3O+); rays still start at the nuclei")
    a = ap.parse_args()
    mol = chkfile.load_mol(a.chk)
    if a.nr:
        scf = chkfile.load(a.chk, "scf")
        C = np.asarray(scf["mo_coeff"]); occ = np.asarray(scf["mo_occ"])
        dm = (C * occ) @ C.T
    else:
        dm = np.load(a.dm4)
    dens = Density(mol, dm, a.c)
    nuclei = mol.atom_coords()
    origins = nuclei.copy()
    if a.attractors:
        cps = json.load(open(a.attractors))
        ncp = {int(c["atoms"][0]): np.asarray(c["position"], float) for c in cps
               if c.get("cp_type") == "NCP" and c.get("atoms")}
        nuclei = np.array([ncp.get(A, origins[A]) for A in range(mol.natm)])
        print("attractor offsets from nuclei (bohr):", np.round(np.linalg.norm(nuclei - origins, axis=1), 4).tolist(), flush=True)
        # non-nuclear attractors (NCP records numbered beyond the nuclei) are pseudo-atoms:
        # capture centres and ray origins at the maximum itself
        extra = [ncp[k] for k in sorted(ncp) if k >= mol.natm]
        if extra:
            nuclei = np.vstack([nuclei, np.asarray(extra)])
            origins = np.vstack([origins, np.asarray(extra)])
            print(f"non-nuclear attractors: {len(extra)} at", np.round(np.asarray(extra), 4).tolist(), flush=True)
    nat = len(nuclei)
    dnn = np.linalg.norm(nuclei[:, None] - nuclei[None], axis=2) + np.eye(nat) * 1e9
    # capture radius: 0.3 x (half the shortest internuclear distance scaled by
    # covalent-size ratio is unnecessary) -> 0.25 of nearest-neighbour distance,
    # validated below by checking every capture-sphere sample ascends home.
    rcap = 0.2 * dnn.min(axis=1)
    if a.rcap is not None:
        rcap = np.full(nat, float(a.rcap))
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    # validate capture spheres
    ang = gen_grid.MakeAngularGrid(110)[:, :3]
    for A in range(nat):
        P = nuclei[A] + 1.02 * rcap[A] * ang
        lab = assign(dens, P, nuclei, rcap * 0.5)
        assert np.all(lab == A), f"capture sphere of atom {A} not inside its basin"
    log(f"capture radii validated: {np.round(rcap,4).tolist()}")
    ladder = np.concatenate([np.linspace(0.05, 1.0, 8)[1:], np.geomspace(1.0, a.rmax, 22)[1:]])
    ladder = ladder[ladder > rcap.min()]
    res = {}
    Ntot = 0.0
    todo = range(nat) if not a.atoms else [int(x) for x in a.atoms.split(",")]
    for A in todo:
        lad = ladder[ladder > rcap[A] * 1.01]
        N, meta = integrate_atom(dens, A, nuclei, rcap, a.nang, a.rmax, lad, a.bis_tol, log, origins=origins)
        Z = float(mol.atom_charge(A)) if A < mol.natm else 0.0
        res[str(A)] = {"symbol": mol.atom_pure_symbol(A) if A < mol.natm else "NNA", "N": N, "q": Z - N, **meta}
        Ntot += N
    log(f"sum N = {Ntot:.8f} (nelec={mol.nelectron}) density evals={dens.nevals}")
    for k, v in res.items():
        print(f"  {v['symbol']}{int(k)+1}: N={v['N']:.6f} q={v['q']:+.6f}")
    if a.out:
        json.dump({"atoms": res, "sum_N": Ntot, "nang": a.nang, "rmax": a.rmax,
                   "density": "NR" if a.nr else "4c"}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
