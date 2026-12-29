"""The complete AIMAll (AIMQB/AIMSum) property set for diatomic molecules, from any CATRINA state.

For a homonuclear dimer the interatomic (zero-flux) surface is the mid-plane by symmetry, so every basin and
surface integral of the QTAIM atoms can be done without a numerical search of the surface: the basins are the two
half spaces of a prolate-spheroidal grid whose coordinate surface eta = 0 is that plane (catrina.bonding), the
interatomic surface is integrated on a polar grid of the plane, and the isodensity surfaces are found ray by ray
in prolate coordinates. This module adds, to the bond analysis of catrina.bonding, everything else that AIMAll
prints in its .sum/.sumviz file, with the same names and definitions (atomic units):

critical points (each CP)
    Rho, GradRho, Hessian eigensystem, DelSqRho, ellipticity, V, G, K, L, Vnuc, Ven = -rho Vnuc, Vrep = V - Ven,
    DelSqV, DelSqVen, DelSqVrep, DelSqG, DelSqK, the stress tensor eigensystem, -DivStress (Ehrenfest force
    density), ESP, ESPe, ESPn;
atoms
    q, N, L, K, G, K_Scaled = K E(Mol)/K(Mol), Mu_Intra, Mu_Bond = q(A|B)(R_A - R_BCP), Mu, q(A|B), traceless
    quadrupole tensor and its eigensystem, radial moments R-2..R+2, radial distortion moments GR-2..GR+2,
    Ven(A,B) and Fen(A,B), Vnn(A,B) and Fnn(A,B), Vn(A,B) and Fn(A,B) (Feynman forces), basin-integrated Ehrenfest
    force EhF(A) and basin virial Vb(A), surface-integrated EhFs(A) and surface virial Vs(A), V(A) = -K(A) - G(A),
    virial-based energies T(A), Ven(A), VenO(A);
interatomic surface
    areas above rho = 0.0004, 0.001, 0.002 and N_IAS, G_IAS, K_IAS, L_IAS, DelSqRho_IAS, V_IAS;
isodensity surfaces (0.0004, 0.001, 0.002)
    Area_IDS(A) and every ESP statistic of AIMAll on each atom's part, Area(A), Vol(A), N(Vol(A)), %N(Vol(A)).

Every field is evaluated analytically from the (natural) spinors in the common four-component layout, so the same
code serves nonrelativistic, scalar and spin-orbit X2C/DKH (with picture change) and Dirac states: the kinetic
energy densities and the stress tensor are the Schroedinger forms summed over all four components (G = 1/2 sum
n |grad psi|^2, K = -1/2 Re sum n psi^dagger lap psi, sigma = 1/4 grad grad rho - sum n Re grad psi^dagger grad psi),
as in the rest of CATRINA; for a four-component state they are the nonrelativistic definitions applied to the
relativistic density, not the Dirac stress tensor. Derivatives up to the fourth order of the orbitals are analytic
(PySCF AO derivatives up to order 4; the fifth AO derivative that the small component needs for DelSqK at a
critical point is a central difference of the analytic fourth).

Built-in checks (printed and stored): N(A) + N(B) = N; L(A) ~ 0; EhF(A) (basin) = EhFs(A) (surface) by Gauss's
theorem; Vb(A) + Vs(A) = V(A) from the two independent routes; the zero flux of grad rho through the mid-plane
(it fails for states that break the inversion symmetry, and then the mid-plane is not the interatomic surface).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from catrina.bonding import BOHR_A, _frame, prolate_grid

THRESHOLDS = (0.0004, 0.001, 0.002)


# ------------------------------------------------------------------------------------------------ derivatives
def _deriv_index(d):
    """Multi-index (nx, ny, nz) -> component of PySCF's eval_ao(deriv=d) (Cartesian derivatives in the order
    0; x y z; xx xy xz yy yz zz; ...)."""
    out, k = {}, 0
    for l in range(d + 1):
        for comb in itertools.combinations_with_replacement(range(3), l):
            out[(comb.count(0), comb.count(1), comb.count(2))] = k
            k += 1
    return out


def ao_derivatives(mol, Q, d, h=2e-4):
    """{(nx, ny, nz): (p, n)} of the scalar AOs for nx + ny + nz <= d (d <= 5; order 5 by central differences of
    the analytic order 4)."""
    from pyscf.dft import numint
    Q = np.asarray(Q, float).reshape(-1, 3)
    da = min(d, 4)
    a = numint.eval_ao(mol, Q, deriv=da)
    if da == 0:
        a = a[None]
    idx = _deriv_index(da)
    out = {m: a[i] for m, i in idx.items()}
    if d == 5:
        shifted = {}
        for j in range(3):
            e = np.zeros(3); e[j] = h
            ap = numint.eval_ao(mol, Q + e, deriv=4); am = numint.eval_ao(mol, Q - e, deriv=4)
            shifted[j] = (ap, am)
        for m in _deriv_index(5):
            if sum(m) != 5:
                continue
            j = next(k for k in range(3) if m[k] > 0)
            lower = list(m); lower[j] -= 1
            i = idx[tuple(lower)]
            ap, am = shifted[j]
            out[m] = (ap[i] - am[i]) / (2 * h)
    return out


def _add(m, j, n=1):
    m = list(m); m[j] += n
    return tuple(m)


class Spinors:
    """Values and Cartesian derivatives of four-component (natural) spinors given in the common layout
    [L_alpha, L_beta, S_alpha, S_beta] with RKB small components chi_S = -i/(2c) (sigma . grad) chi_L."""

    def __init__(self, mol, C4, occ):
        from catrina.electronic_state import _light
        self.mol, self.occ = mol, np.asarray(occ, float)
        n = mol.nao_nr()
        C4 = np.asarray(C4, complex)
        self.CLa, self.CLb, self.CSa, self.CSb = C4[:n], C4[n:2 * n], C4[2 * n:3 * n], C4[3 * n:]
        self.small = bool(np.abs(C4[2 * n:]).max() > 0) if C4.shape[0] > 2 * n else False
        self.c = _light()
        # real and imaginary parts kept apart: a real AO block times a complex matrix is two real products
        # (dgemm) instead of a complex one on a complex copy of the AO block (zgemm, 4x the work)
        self._parts = {}
        for nm in ("CLa", "CLb"):
            M = getattr(self, nm)
            self._parts[nm] = (np.ascontiguousarray(M.real), np.ascontiguousarray(M.imag) if np.abs(M.imag).max() > 0
                               else None)

    def _mm(self, chi, nm):
        r, i = self._parts[nm]
        return chi @ r if i is None else (chi @ r) + 1j * (chi @ i)

    def values(self, Q, order):
        """{multi-index: (p, 4, k)} for every derivative of total order <= ``order``."""
        A = ao_derivatives(self.mol, Q, order + (1 if self.small else 0))
        out = {}
        f = -1j / (2 * self.c)
        for m in (k for k in A if sum(k) <= order):
            chi = A[m]
            p, k = chi.shape[0], self.CLa.shape[1]
            real = (not self.small) and self._parts["CLa"][1] is None and self._parts["CLb"][1] is None
            v = np.zeros((p, 4, k), float if real else complex)          # real orbitals: real arithmetic
            v[:, 0] = self._mm(chi, "CLa")
            v[:, 1] = self._mm(chi, "CLb")
            if self.small:
                px, py, pz = (f * A[_add(m, j)] for j in range(3))
                v[:, 2] = pz @ self.CSa + (px - 1j * py) @ self.CSb
                v[:, 3] = (px + 1j * py) @ self.CSa - pz @ self.CSb
            out[m] = v
        return out


def _ip(a, b, n):
    """Re sum_k n_k sum_rows conj(a) b  ->  (p,): real arithmetic (no conjugated copy, BLAS for the k sum)."""
    if not np.iscomplexobj(a) and not np.iscomplexobj(b):
        x = a * b
    elif a is b:
        x = a.real * a.real + a.imag * a.imag
    else:
        x = a.real * b.real + a.imag * b.imag
    return x.sum(axis=1) @ n


E3 = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]


def _m(*axes):
    c = [0, 0, 0]
    for a in axes:
        c[a] += 1
    return tuple(c)


def fields(S: Spinors, Q, order=2):
    """Scalar fields of the density at the points Q.

    order 1: rho, grad, G; order 2: + hessian, laplacian, K, stress tensor; order 3: + Ehrenfest force density
    -div(sigma) and grad(lap rho); order 4: + DelSqG, DelSqK (and so DelSq of rho twice, V, Ven, Vrep)."""
    v = S.values(Q, order)
    if not S.small:                                   # the small-component rows are zero: drop them
        v = {k_: x[:, :2] for k_, x in v.items()}
    n = S.occ
    psi = v[(0, 0, 0)]
    out = {"rho": _ip(psi, psi, n)}
    if order == 0:
        return out
    d1 = [v[E3[i]] for i in range(3)]
    out["grad"] = np.stack([2 * _ip(psi, d1[i], n) for i in range(3)], axis=1)
    T = np.zeros((len(psi), 3, 3))
    for i in range(3):
        for j in range(i, 3):
            T[:, i, j] = T[:, j, i] = _ip(d1[i], d1[j], n)
    out["G"] = 0.5 * np.trace(T, axis1=1, axis2=2)
    if order < 2:
        return out
    d2 = {(i, j): v[_m(i, j)] for i in range(3) for j in range(3)}
    H = np.zeros_like(T)
    for i in range(3):
        for j in range(i, 3):
            H[:, i, j] = H[:, j, i] = 2 * (T[:, i, j] + _ip(psi, d2[i, j], n))
    lap = np.trace(H, axis1=1, axis2=2)
    out.update(hessian=H, laplacian=lap, K=out["G"] - lap / 4, stress=H / 4 - T)
    if order < 3:
        return out
    d3 = {(i, j, k): v[_m(i, j, k)] for i in range(3) for j in range(3) for k in range(3)}
    glap = np.zeros((len(psi), 3))
    divT = np.zeros((len(psi), 3))
    for j in range(3):
        for i in range(3):
            glap[:, j] += 2 * (2 * _ip(d1[i], d2[i, j], n) + _ip(d1[j], d2[i, i], n) + _ip(psi, d3[i, i, j], n))
            divT[:, j] += _ip(d2[i, i], d1[j], n) + _ip(d1[i], d2[i, j], n)
    div_sigma = glap / 4 - divT
    out.update(grad_laplacian=glap, ehrenfest_density=-div_sigma)
    if order < 4:
        return out
    lapG = np.zeros(len(psi))
    for i in range(3):
        for j in range(3):
            lapG += _ip(d2[i, j], d2[i, j], n) + _ip(d1[i], d3[i, j, j], n)
    L = sum(d2[i, i] for i in range(3))
    Lj = [sum(d3[i, i, j] for i in range(3)) for j in range(3)]
    L2 = sum(v[_m(i, i, j, j)] for i in range(3) for j in range(3))
    lapK = -0.5 * (_ip(L, L, n) + 2 * sum(_ip(d1[j], Lj[j], n) for j in range(3)) + _ip(psi, L2, n))
    out.update(DelSqG=lapG, DelSqK=lapK, DelSqDelSqRho=-4 * (lapK - lapG))
    return out


# ------------------------------------------------------------------------------------------------ nuclei, ESP
def nuclear_potential(mol, Q, skip=None):
    Q = np.asarray(Q, float).reshape(-1, 3)
    V = np.zeros(len(Q)); gV = np.zeros((len(Q), 3))
    for a in range(mol.natm):
        if a == skip:
            continue
        d = Q - mol.atom_coord(a)
        r = np.linalg.norm(d, axis=1)
        Z = mol.atom_charge(a)
        V += Z / r
        gV -= Z * d / r[:, None] ** 3
    return V, gV


def electronic_potential(mol, S: Spinors, Q, block=512):
    """ESPe(r) = -int rho(r')/|r - r'| of the spinors (large and RKB small components)."""
    from catrina.engine.density_descriptors import electrostatic_potential
    n = mol.nao_nr()
    C = np.vstack([S.CLa, S.CLb, S.CSa, S.CSb]) * np.sqrt(S.occ)[None, :]
    dm4 = C @ C.conj().T
    if not S.small:
        dm = dm4[:n, :n] + dm4[n:2 * n, n:2 * n]
        return electrostatic_potential(mol, Q, dm=dm.real, block=block, electronic_only=True)
    return electrostatic_potential(mol, Q, dm4=dm4, c=S.c, block=block, electronic_only=True)


def find_nacp(S: Spinors, R, tol=1e-12, max_iter=40):
    """The maximum of rho next to a nucleus (with Gaussian functions it is displaced from the nucleus by the
    other atoms' tails): Newton iterations on grad rho = 0 with the analytic Hessian, starting at the nucleus."""
    x = np.asarray(R, float).copy()
    for _ in range(max_iter):
        f = fields(S, x[None], order=2)
        dx = -np.linalg.solve(f["hessian"][0], f["grad"][0])
        if np.linalg.norm(dx) > 0.05:
            dx *= 0.05 / np.linalg.norm(dx)
        x = x + dx
        if np.linalg.norm(dx) < tol:
            break
    return x


def cp_properties(mol, S: Spinors, x, nucleus=None):
    """AIMAll's list of properties at one critical point x (bohr); nucleus = index of the atom of a NACP."""
    f = fields(S, np.asarray(x, float)[None], order=4)
    g = {k: (v[0] if np.ndim(v) else v) for k, v in f.items()}
    H = g["hessian"]
    w, U = np.linalg.eigh(H)
    sw, sU = np.linalg.eigh(g["stress"])
    lap = float(g["laplacian"])
    G = float(g["G"]); K = float(g["K"])
    V = lap / 4 - 2 * G
    at_nucleus = min(np.linalg.norm(np.asarray(x, float) - mol.atom_coord(a)) for a in range(mol.natm)) < 1e-12
    Vnuc, gVnuc = nuclear_potential(mol, np.asarray(x, float) + (1e-12 if at_nucleus else 0.0))
    Vnuc, gVnuc = float(Vnuc[0]), gVnuc[0]
    rho = float(g["rho"])
    Ven = -rho * Vnuc
    DelSqV = float(-g["DelSqK"] - g["DelSqG"])
    DelSqVen = float(-(lap * Vnuc + 2 * g["grad"] @ gVnuc))
    ESPe = float(electronic_potential(mol, S, np.asarray(x, float)[None])[0])
    ESPn = float(nuclear_potential(mol, x, skip=nucleus)[0][0])
    return {"Rho": rho, "GradRho": g["grad"].tolist(), "HessRho_EigVals": w.tolist(),
            "HessRho_EigVecs": U.T.tolist(), "DelSqRho": lap,
            "Bond Ellipticity": (float(w[0] / w[1] - 1) if abs(w[1]) > 1e-300 and w[1] < 0 < w[2] else None),
            "V": V, "G": G, "K": K, "L": K - G, "Vnuc": Vnuc, "Ven": Ven, "Vrep": V - Ven,
            "DelSqV": DelSqV, "DelSqVen": DelSqVen, "DelSqVrep": DelSqV - DelSqVen,
            "DelSqG": float(g["DelSqG"]), "DelSqK": float(g["DelSqK"]),
            "Stress_EigVals": sw.tolist(), "Stress_EigVecs": sU.T.tolist(),
            "-DivStress": g["ehrenfest_density"].tolist(), "ESP": ESPe + ESPn, "ESPe": ESPe, "ESPn": ESPn,
            "nucleus_excluded_from_ESPn": nucleus}


# ------------------------------------------------------------------------------------------------ basins
def basin_integrals(mol, S: Spinors, i, j, E_mol=None, block=3000, ehrenfest=False, feynman=False, **grid):
    """Every basin integral of the two atoms of the homonuclear pair (i, j) on the prolate grid; returns a dict
    per atom (keys 'A' = atom i in the half space of RA, 'B' = atom j). The Ehrenfest force density needs the
    third derivatives of the orbitals and a finer grid near the nuclei, so it is computed only when asked for
    (ehrenfest=True); the Feynman forces likewise (feynman=True)."""
    grid = {"nxi": 200, "neta": 160, "nphi": 24, **grid} if ehrenfest else {"nxi": 110, "neta": 96, "nphi": 24, **grid}
    RA, RB = mol.atom_coord(i), mol.atom_coord(j)
    P, W, sgn = prolate_grid(RA, RB, **grid)
    acc = {s: {} for s in (-1, 1)}
    nuc = {-1: i, 1: j}
    others = list(range(mol.natm))

    def put(s, key, val):
        acc[s][key] = acc[s].get(key, 0.0) + val
    for i0 in range(0, len(P), block):
        Q, w, sg = P[i0:i0 + block], W[i0:i0 + block], sgn[i0:i0 + block]
        f = fields(S, Q, order=3 if ehrenfest else 2)
        rho, grad, G, K, lap = f["rho"], f["grad"], f["G"], f["K"], f["laplacian"]
        ehr = f.get("ehrenfest_density")
        for s in (-1, 1):
            m = sg == s
            if not m.any():
                continue
            ww = w[m]; q = Q[m]; r_ = rho[m]
            R = mol.atom_coord(nuc[s])
            d = q - R
            rr = np.linalg.norm(d, axis=1)
            dot = np.einsum("pk,pk->p", d, grad[m])
            put(s, "N", ww @ r_)
            put(s, "L", -0.25 * ww @ lap[m])
            put(s, "K", ww @ K[m]); put(s, "G", ww @ G[m])
            put(s, "M1", -(ww * r_) @ d)                                  # -int (r - R_A) rho : Mu_Intra
            put(s, "M2", np.einsum("p,pi,pj->ij", ww * r_, d, d, optimize=True))
            for k_ in (-2, -1, 0, 1, 2):
                put(s, f"R{k_:+d}", ww @ (r_ * rr ** k_))
                put(s, f"GR{k_:+d}", ww @ (dot * rr ** k_))
            if ehrenfest:
                put(s, "EhF", ww @ ehr[m])
                put(s, "Vb", -(ww @ np.einsum("pk,pk->p", q, -ehr[m])))   # Vb = -<r . DivStress>
            for b in others:
                Rb = mol.atom_coord(b); Zb = mol.atom_charge(b)
                db = q - Rb
                rb = np.linalg.norm(db, axis=1)
                put(s, f"Ven{b}", -Zb * (ww @ (r_ / rb)))
                if feynman:
                    put(s, f"Fen{b}", Zb * ((ww * r_ / rb ** 3) @ db))
    out = {}
    for s, key in ((-1, "A"), (1, "B")):
        a = acc[s]
        ia = nuc[s]
        Z = mol.atom_charge(ia)
        M2 = a["M2"]
        Qt = -(3 * M2 - np.eye(3) * np.trace(M2))
        V = -a["K"] - a["G"]
        d = {"atom": ia, "N": a["N"], "q": Z - a["N"], "L": a["L"], "K": a["K"], "G": a["G"],
             "Mu_Intra": a["M1"], "Q": Qt, "R": {k_: a[f"R{k_:+d}"] for k_ in (-2, -1, 0, 1, 2)},
             "GR": {k_: a[f"GR{k_:+d}"] for k_ in (-2, -1, 0, 1, 2)}, "EhF": a.get("EhF"), "Vb": a.get("Vb"),
             "V": V, "Vs": V - a["Vb"] if ehrenfest else None, "T": a["K"],
             "Ven_to": {b: a[f"Ven{b}"] for b in others},
             "Fen_on": {b: a[f"Fen{b}"] for b in others} if feynman else None}
        d["Ven"] = sum(d["Ven_to"].values())
        d["VenO"] = d["Ven_to"][ia]
        out[key] = d
    Kmol = out["A"]["K"] + out["B"]["K"]
    for d in out.values():
        d["K_Scaled"] = d["K"] * E_mol / Kmol if E_mol is not None else None
    out["grid_points"] = int(len(P))
    return out


# ------------------------------------------------------------------------------------------------ IAS (mid-plane)
def _plane_frame(RA, RB):
    c, u, e1, e2 = _frame(RA, RB)
    return c, u, e1, e2


def _outer_root(fun, rmax, n=260, lo=1e-3):
    """Outermost r in (0, rmax] with fun(r) = 0 (fun > 0 inside); 0 if none."""
    r = np.geomspace(lo, rmax, n)
    v = fun(r)
    pos = np.where(v > 0)[0]
    if not len(pos):
        return 0.0
    k = pos[-1]
    if k == len(r) - 1:
        return float(r[-1])
    a, b = r[k], r[k + 1]
    for _ in range(50):
        m = 0.5 * (a + b)
        if fun(np.array([m]))[0] > 0:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


def _rho_batch(S, pts, chunk=8192):
    """rho at many points in a few large blocks (one AO evaluation per block, not per point)."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    out = np.empty(len(pts))
    for i0 in range(0, len(pts), chunk):
        out[i0:i0 + chunk] = fields(S, pts[i0:i0 + chunk], order=0)["rho"]
    return out


def _outer_roots_rays(rho_at, rmax, thresholds, n=160, lo=1e-6, iters=50):
    """_outer_root for every ray and every threshold at once: rho_at(r) takes r of shape (nray, m) and returns
    rho at those points (nray, m). Same scan (n log-spaced radii in [lo, rmax]) and the same 50 bisection steps
    as _outer_root, but each step is one batched evaluation over all rays instead of one call per ray and
    step (328 000 single-point evaluations for the IDS of N2/cc-pVTZ, 99 s, before)."""
    r = np.geomspace(lo, rmax, n)
    nray = rho_at.nray
    v0 = rho_at(np.broadcast_to(r, (nray, n)))
    out = {}
    for thr in thresholds:
        v = v0 - thr
        pos = v > 0
        has = pos.any(axis=1)
        k = np.where(has, n - 1 - np.argmax(pos[:, ::-1], axis=1), 0)
        res = np.zeros(nray)
        last = has & (k == n - 1)
        res[last] = r[-1]
        mid = has & (k < n - 1)
        if mid.any():
            a = r[k[mid]].copy()
            b = r[np.minimum(k[mid] + 1, n - 1)].copy()
            sel = np.where(mid)[0]
            for _ in range(iters):
                m = 0.5 * (a + b)
                f = rho_at(m[:, None], rays=sel)[:, 0] - thr
                a = np.where(f > 0, m, a)
                b = np.where(f > 0, b, m)
            res[mid] = 0.5 * (a + b)
        out[thr] = res
    return out


def ias_properties(mol, S: Spinors, RA, RB, nr=72, nphi=48, L=2.5, areas=True):
    """Integrals over the mid-plane (the IAS of a homonuclear dimer) and the areas above the AIMAll thresholds;
    also the surface-integrated Ehrenfest force and surface virial of atom A (normal toward B) and the flux of
    grad rho through the plane (zero for a true zero-flux surface)."""
    c, u, e1, e2 = _plane_frame(np.asarray(RA, float), np.asarray(RB, float))
    x, wx = np.polynomial.legendre.leggauss(nr)
    t = 0.5 * (x + 1)
    r = L * t / (1 - t)
    wr = 0.5 * wx * L / (1 - t) ** 2 * r
    phi = 2 * np.pi * np.arange(nphi) / nphi
    R, PH = np.meshgrid(r, phi, indexing="ij")
    Wt = (wr[:, None] * np.ones_like(PH)) * (2 * np.pi / nphi)
    pts = c + (R * np.cos(PH)).reshape(-1)[:, None] * e1 + (R * np.sin(PH)).reshape(-1)[:, None] * e2
    w = Wt.reshape(-1)
    f = fields(S, pts, order=2)
    rho, lap, G, K = f["rho"], f["laplacian"], f["G"], f["K"]
    sig_n = np.einsum("pij,j->pi", f["stress"], u, optimize=True)
    out = {"N_IAS": w @ rho, "G_IAS": w @ G, "K_IAS": w @ K, "L_IAS": -0.25 * (w @ lap), "DelSqRho_IAS": w @ lap,
           "V_IAS": w @ (lap / 4 - 2 * G),
           "EhFs_A": -(w @ sig_n), "Vs_A": w @ np.einsum("pk,pk->p", pts, sig_n),
           "flux_grad_rho": float(w @ (f["grad"] @ u)), "max_abs_normal_gradient": float(np.max(np.abs(f["grad"] @ u))),
           "plane_points": int(len(pts))}
    if not areas:
        return out
    areas = {}
    D = np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2         # one ray per phi in the plane

    class _RhoPlane:
        nray = len(phi)

        def __call__(self, rr, rays=None):
            d_ = D if rays is None else D[rays]
            rr = np.asarray(rr, float)
            return _rho_batch(S, c + rr[..., None] * d_[:, None, :]).reshape(rr.shape)
    roots = _outer_roots_rays(_RhoPlane(), 30.0, THRESHOLDS, n=260, lo=1e-3)
    for thr in THRESHOLDS:
        rt = roots[thr]
        areas[thr] = float(0.5 * np.sum(rt ** 2) * (2 * np.pi / nphi))
    out["Area_IAS"] = areas
    return out


# ------------------------------------------------------------------------------------------------ IDS (isosurfaces)
def ids_properties(mol, S: Spinors, i, j, ntheta=32, nphi=32, nxi=20):
    """Each atom's part of the 0.0004/0.001/0.002 isodensity surfaces: area, ESP statistics, volume and electrons
    inside (rays at fixed prolate eta, phi; the isosurface point is the outermost root of rho - threshold)."""
    RA, RB = mol.atom_coord(i), mol.atom_coord(j)
    c, u, e1, e2 = _frame(RA, RB)
    a = 0.5 * np.linalg.norm(RB - RA)
    th = np.linspace(0, 0.5 * np.pi, ntheta + 1)                     # eta = cos(theta): theta = 0 on the axis
    ph = 2 * np.pi * np.arange(nphi) / nphi

    def point(xi, eta, p, s):
        rc = a * np.sqrt(np.maximum((xi ** 2 - 1) * (1 - eta ** 2), 0))
        return c + (a * xi * s * eta)[..., None] * u + (rc * np.cos(p))[..., None] * e1 + (rc * np.sin(p))[..., None] * e2
    from catrina.bonding import prolate_grid as _pg  # noqa: F401  (same coordinates)
    gx, gw = np.polynomial.legendre.leggauss(nxi)
    res = {}
    ETA_r = (np.cos(th)[:, None] * np.ones((1, nphi))).ravel()
    PHI_r = (np.ones((ntheta + 1, 1)) * ph[None, :]).ravel()
    for s, key, ia in ((-1, "A", i), (1, "B", j)):
        per = {}

        class _RhoRays:                                        # rho on the rays (eta, phi) at radial xi - 1
            nray = len(ETA_r)

            def __call__(self, xm, rays=None, s=s):
                e_ = ETA_r if rays is None else ETA_r[rays]
                p_ = PHI_r if rays is None else PHI_r[rays]
                xm = np.asarray(xm, float)
                E = np.broadcast_to(e_[:, None], xm.shape)
                Pp = np.broadcast_to(p_[:, None], xm.shape)
                return _rho_batch(S, point(1.0 + xm, E, Pp, s)).reshape(xm.shape)
        roots = _outer_roots_rays(_RhoRays(), 60.0 / a, THRESHOLDS, n=160, lo=1e-6)
        for thr in THRESHOLDS:
            XI = 1.0 + roots[thr].reshape(ntheta + 1, nphi)
            XI[0, 1:] = XI[0, 0]                               # the axis ray (theta = 0) is one ray
            ETA = np.cos(th)[:, None] * np.ones((1, nphi))
            PHI = np.ones((ntheta + 1, 1)) * ph[None, :]
            X = point(XI, ETA, PHI, s)                                  # (ntheta+1, nphi, 3)
            esp_e = electronic_potential(mol, S, X.reshape(-1, 3)).reshape(XI.shape)
            esp = esp_e + nuclear_potential(mol, X.reshape(-1, 3))[0].reshape(XI.shape)
            A_tot = 0.0; vals = []; areas = []
            for jt in range(ntheta):
                for kp in range(nphi):
                    k2 = (kp + 1) % nphi
                    for tri in ((X[jt, kp], X[jt + 1, kp], X[jt + 1, k2], esp[jt, kp], esp[jt + 1, kp], esp[jt + 1, k2]),
                                (X[jt, kp], X[jt + 1, k2], X[jt, k2], esp[jt, kp], esp[jt + 1, k2], esp[jt, k2])):
                        ar = 0.5 * np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
                        if ar > 0:
                            areas.append(ar); vals.append((tri[3] + tri[4] + tri[5]) / 3)
            areas = np.array(areas); vals = np.array(vals)
            A_tot = float(areas.sum())
            avg = float(areas @ vals / A_tot)
            pos, neg = vals > 0, vals < 0

            def stats(mask):
                if not mask.any():
                    return {"area": 0.0, "int": 0.0, "min": None, "max": None, "avg": None, "mad": None, "var": None,
                            "int_sq": 0.0}
                ar_, v_ = areas[mask], vals[mask]
                A_ = float(ar_.sum()); av = float(ar_ @ v_ / A_)
                return {"area": A_, "int": float(ar_ @ v_), "min": float(v_.min()), "max": float(v_.max()), "avg": av,
                        "mad": float(ar_ @ np.abs(v_ - av) / A_), "var": float(ar_ @ (v_ - av) ** 2 / A_),
                        "int_sq": float(ar_ @ v_ ** 2)}
            # volume and electrons inside (per ray, eta from the theta midpoints)
            tm = 0.5 * (th[:-1] + th[1:])
            dth = th[1] - th[0]
            vol = 0.0; nin = 0.0
            Q_all, W_all = [], []
            for jt, t_ in enumerate(tm):
                eta = math.cos(t_)
                deta = math.sin(t_) * dth
                for kp, p_ in enumerate(ph):
                    xt = 0.25 * (XI[jt, kp] + XI[jt + 1, kp] + XI[jt, (kp + 1) % nphi] + XI[jt + 1, (kp + 1) % nphi])
                    vol += a ** 3 * ((xt ** 3 - 1) / 3 - eta ** 2 * (xt - 1)) * deta * (2 * np.pi / nphi)
                    # electrons: Gauss-Legendre in log(xi - 1) on (1e-7, xt - 1]
                    lo = 1e-7
                    if xt - 1 <= lo:
                        continue
                    tt = 0.5 * (gx + 1)
                    lg0, lg1 = math.log(lo), math.log(xt - 1)
                    xm = np.exp(lg0 + (lg1 - lg0) * tt)
                    wxi = 0.5 * gw * (lg1 - lg0) * xm
                    xi = 1 + xm
                    Q_all.append(point(xi, np.full_like(xi, eta), np.full_like(xi, p_), s))
                    W_all.append(wxi * a ** 3 * (xi ** 2 - eta ** 2) * deta * (2 * np.pi / nphi))
            if Q_all:                                          # every ray's quadrature points in one batch
                nin = float(np.concatenate(W_all) @ _rho_batch(S, np.concatenate(Q_all)))
            per[thr] = {"Area_IDS": A_tot, "ESP_Int": float(areas @ vals), "ESP_Max": float(vals.max()),
                        "ESP_Min": float(vals.min()), "ESP_Avg": avg, "ESP_MAD": float(areas @ np.abs(vals - avg) / A_tot),
                        "ESP_Var": float(areas @ (vals - avg) ** 2 / A_tot), "|ESP|_Int": float(areas @ np.abs(vals)),
                        "ESP*ESP_Int": float(areas @ vals ** 2), "positive": stats(pos), "negative": stats(neg),
                        "Vol": float(vol), "N_Vol": float(nin)}
        res[key] = per
    return res


# ------------------------------------------------------------------------------------------------ driver
AIM_OPTIONS = {
    "ehrenfest": "basin- and surface-integrated Ehrenfest forces and basin/surface virials (3rd derivatives, fine grid)",
    "feynman": "Feynman (electrostatic) forces and energies between atoms and nuclei",
    "ias": "interatomic-surface areas (0.0004/0.001/0.002) and integrals",
    "ids": "isodensity surfaces 0.0004/0.001/0.002: areas, ESP statistics, volumes and populations",
}


def analyse(mol, C4, occ, i=0, j=1, E_mol=None, bcp=None, iqa=None, log=None, ids=None, grid=None, options=None):
    """The AIMAll property set of the homonuclear pair (i, j). Returns a JSON-ready dict.

    Always: every critical-point property and the atomic properties (charges, L, K, G, K_Scaled, dipoles,
    quadrupoles, radial and distortion moments, virial-based T, Ven, VenO). The expensive blocks are optional,
    as in AIMAll's AIMQB options: ``options`` is a set from AIM_OPTIONS ("ehrenfest", "feynman", "ias", "ids") or
    {"all"}; IQA is given ready (``iqa``, from catrina.iqa) when it was asked for."""
    opts = set(options or ())
    if ids:
        opts.add("ids")
    if "all" in opts:
        opts = set(AIM_OPTIONS)
    log = log or (lambda s: None)
    if mol.atom_charge(i) != mol.atom_charge(j):
        raise NotImplementedError("the complete QTAIM property set of catrina-scf is for homonuclear dimers (exact "
                                  "mid-plane interatomic surface); heteronuclear molecules go through catrina-engine")
    S = Spinors(mol, C4, occ)
    RA, RB = mol.atom_coord(i), mol.atom_coord(j)
    labels = [mol.atom_pure_symbol(k) + str(k + 1) for k in (i, j)]
    out = {"atoms": labels, "R_bohr": float(np.linalg.norm(RB - RA)), "coordinates_bohr": [RA.tolist(), RB.tolist()],
           "Z": [int(mol.atom_charge(i)), int(mol.atom_charge(j))], "E_mol": E_mol,
           "definitions": "AIMAll (AIMQB/AIMSum) names and definitions; Schroedinger-form kinetic and stress "
                          "densities summed over the four components; point nuclei in Vnuc/Ven/ESPn/Feynman forces"}
    cps = []
    for k, ia in enumerate((i, j)):
        xn = find_nacp(S, mol.atom_coord(ia))
        cp = cp_properties(mol, S, xn, nucleus=ia)
        cp["Rho at Nucleus"] = float(fields(S, mol.atom_coord(ia)[None], order=0)["rho"][0])
        cp["distance_to_nucleus"] = float(np.linalg.norm(xn - mol.atom_coord(ia)))
        cps.append({"type": "(3,-3) NACP", "atom": labels[k], "coords": xn.tolist(), **cp})
    if bcp is not None:
        cps.append({"type": "(3,-1) BCP", "atoms": labels, "coords": list(map(float, bcp)),
                    **cp_properties(mol, S, np.asarray(bcp, float))})
    out["critical_points"] = cps
    out["options"] = sorted(opts)
    log("QTAIM atoms: basin integrals on the prolate-spheroidal grid ...")
    B = basin_integrals(mol, S, i, j, E_mol=E_mol, ehrenfest="ehrenfest" in opts, feynman="feynman" in opts,
                        **(grid or {}))
    ias = None
    if opts & {"ias", "ehrenfest"}:
        log("QTAIM atoms: interatomic surface (mid-plane) ...")
        ias = ias_properties(mol, S, RA, RB, areas="ias" in opts)
        out["ias"] = ias
    # bond contributions (one bond in a diatomic: q(A|B) = q(A)) and the bond dipole q(A|B) (R_A - R_BCP)
    xb = np.asarray(bcp, float) if bcp is not None else 0.5 * (RA + RB)
    atoms = []
    for key, ia, jb in (("A", i, j), ("B", j, i)):
        d = B[key]
        mub = d["q"] * (mol.atom_coord(ia) - xb)
        Q = d["Q"]
        w, V = np.linalg.eigh(Q)
        Vnn = {b: (mol.atom_charge(ia) * mol.atom_charge(b) / np.linalg.norm(mol.atom_coord(ia) - mol.atom_coord(b))
                   if b != ia else 0.0) for b in range(mol.natm)}
        Fnn = {b: (mol.atom_charge(ia) * mol.atom_charge(b) * (mol.atom_coord(b) - mol.atom_coord(ia))
                   / np.linalg.norm(mol.atom_coord(ia) - mol.atom_coord(b)) ** 3 if b != ia else np.zeros(3))
               for b in range(mol.natm)}
        if d["Fen_on"] is None:
            d["Fen_on"] = {}
        atoms.append({"label": labels[0 if key == "A" else 1], "N": d["N"], "q": d["q"], "L": d["L"], "K": d["K"],
                      "G": d["G"], "K_Scaled": d["K_Scaled"], "Mu_Intra": d["Mu_Intra"].tolist(),
                      "Mu_Bond": mub.tolist(), "Mu": (d["Mu_Intra"] + mub).tolist(), "q(A|B)": d["q"],
                      "Q": Q.tolist(), "Q_eigvals": w.tolist(), "Q_eigvecs": V.T.tolist(),
                      "R-2": d["R"][-2], "R-1": d["R"][-1], "R0": d["R"][0], "R+1": d["R"][1], "R+2": d["R"][2],
                      "GR-2": d["GR"][-2], "GR-1": d["GR"][-1], "GR0": d["GR"][0], "GR+1": d["GR"][1],
                      "GR+2": d["GR"][2], "T": d["T"], "Ven": d["Ven"], "VenO": d["VenO"],
                      "Ven(A,B)": {labels[0 if b == i else 1]: d["Ven_to"][b] for b in (i, j)},
                      "V": d["V"]})
        if "feynman" in opts:
            atoms[-1].update({
                "Fen(A,B)": {labels[0 if b == i else 1]: d["Fen_on"][b].tolist() for b in (i, j)},
                "Vnn(A,B)": {labels[0 if b == i else 1]: Vnn[b] for b in (i, j)},
                "Fnn(A,B)": {labels[0 if b == i else 1]: Fnn[b].tolist() for b in (i, j)},
                "Vn(A,B)": {labels[0 if b == i else 1]: d["Ven_to"][b] + Vnn[b] for b in (i, j)},
                "Fn(A,B)": {labels[0 if b == i else 1]: (d["Fen_on"][b] + Fnn[b]).tolist() for b in (i, j)}})
        if "ehrenfest" in opts:
            atoms[-1].update({"EhF": d["EhF"].tolist(), "Vb": d["Vb"], "Vs": d["Vs"]})
    out["atoms_properties"] = atoms
    out["checks"] = {"N_total": atoms[0]["N"] + atoms[1]["N"], "N_exact": int(mol.nelectron),
                     "L_A": atoms[0]["L"], "L_B": atoms[1]["L"], "grid_points": B["grid_points"]}
    if ias is not None:
        out["checks"]["zero_flux_mid_plane"] = ias["max_abs_normal_gradient"]
    if "ehrenfest" in opts:
        # surface route (normal of A toward B; B by symmetry of the plane with the opposite normal)
        atoms[0]["EhFs"] = ias["EhFs_A"].tolist(); atoms[0]["Vs_surface"] = float(ias["Vs_A"])
        atoms[1]["EhFs"] = (-ias["EhFs_A"]).tolist(); atoms[1]["Vs_surface"] = float(-ias["Vs_A"])
        for a_ in atoms:
            a_["Vb_surface"] = a_["V"] - a_["Vs_surface"]
        out["checks"]["EhF_basin_minus_surface_A"] = float(np.linalg.norm(np.array(atoms[0]["EhF"]) -
                                                                         np.array(atoms[0]["EhFs"])))
        out["checks"]["Vs_basin_minus_surface_A"] = float(atoms[0]["Vs"] - atoms[0]["Vs_surface"])
    if "ids" in opts:
        log("QTAIM atoms: isodensity surfaces 0.0004/0.001/0.002 (areas, ESP statistics, volumes) ...")
        out["ids"] = ids_properties(mol, S, i, j)
    if iqa is not None:
        out["iqa"] = iqa_block(iqa, (i, j))
    return out


def iqa_block(res, pair):
    """IQA (and the derived virial-free quantities) of catrina.iqa for the two atoms of the pair."""
    i, j = pair
    lab = res.labels
    d = {"partition": res.partition, "method": res.method, "E_IQA_total": res.E_iqa, "E_ref": res.E_ref, "atoms": {}}
    for a in (i, j):
        b = j if a == i else i
        Vne_mol = float(res.Vne[:, a].sum())      # nucleus a with all electrons
        Ven_mol = float(res.Vne[a, :].sum())      # electrons of a with all nuclei
        VeeC_AA, VeeX_AA = float(res.Vcl[a, a]), float(res.Vxc[a, a])
        VeeC_AB, VeeX_AB = float(res.Vcl[a, b]), float(res.Vxc[a, b])
        Vnn = float(res.Vnn[a, b])
        d["atoms"][lab[a]] = {
            "T": float(res.T[a]), "Vne(A,Mol)/2": Vne_mol / 2, "Ven(A,Mol)/2": Ven_mol / 2,
            "Vee(A,A)": VeeC_AA + VeeX_AA, "VeeC(A,A)": VeeC_AA, "VeeX(A,A)": VeeX_AA,
            "Vee(A,A')/2": (VeeC_AB + VeeX_AB) / 2, "VeeC(A,A')/2": VeeC_AB / 2, "VeeX(A,A')/2": VeeX_AB / 2,
            "Vnn(A,Mol)/2": Vnn / 2, "Vne(A,A)": float(res.Vne[a, a]),
            "E_IQA": float(res.T[a] + Vne_mol / 2 + Ven_mol / 2 + VeeC_AA + VeeX_AA + (VeeC_AB + VeeX_AB) / 2 + Vnn / 2),
            "E_IQA_Intra": float(res.E_self[a])}
    d["E_IQA_Inter(A,B)"] = float(res.E_int[i, j])
    d["Vne(A,B)"] = float(res.Vne[j, i]); d["Ven(A,B)"] = float(res.Vne[i, j])
    d["VeeC(A,B)"] = float(res.Vcl[i, j]); d["VeeX(A,B)"] = float(res.Vxc[i, j]); d["Vnn(A,B)"] = float(res.Vnn[i, j])
    return d


# ------------------------------------------------------------------------------------------------ AIMAll-style text
def _E(x):
    try:
        return f"{float(x): .10E}"
    except Exception:
        return "               NA"


def _hdr(title, defs, cols, width=None):
    L = [title, "-" * len(title)] + [f"  {d}" for d in defs]
    w = width or max(len(cols), 60)
    return L + ["-" * w, cols, "-" * w]


def _notreq(title, flag):
    return [title, "-" * len(title), f"  Not requested (add {flag}).", ""]


def write_sum(res, path, partition=None, program="CATRINA", version="1.0"):
    """The properties of ``analyse`` as an AIMAll-style summary (.sum layout) of the diatomic molecule.
    partition: the N/LI/DI of catrina.bonding (exact mid-plane) for the population blocks."""
    A = res["atoms_properties"]
    lab = [a["label"] for a in A]
    L = [f"{program} {version} -- QTAIM summary of a diatomic molecule (AIMAll .sum layout and definitions)",
         "Interatomic surface: the mid-plane (exact for a homonuclear dimer). Densities in the common four-component",
         "layout; kinetic-energy and stress densities in the Schroedinger form summed over the components; point",
         "nuclei in Vnuc, Ven, ESPn and the Feynman forces.", ""]
    L += ["Nuclear Charges and Cartesian Coordinates:", "-" * 79,
          "Atom      Charge                X                  Y                  Z", "-" * 79]
    for k in range(2):
        x = res["coordinates_bohr"][k]
        L.append(f"{lab[k]:<9s} {res['Z'][k]:4.1f}          {_E(x[0])}  {_E(x[1])}  {_E(x[2])}")
    L += ["", f"Molecular energy E(Mol) = {_E(res['E_mol'])}", ""]
    L += _hdr("Some Atomic Properties:", [
        "q(A) = Net Charge of Atom A", "L(A) = Lagrangian of Atom A = -(1/4) Times Atomic Integral of the Laplacian",
        "K(A) = Electronic Kinetic Energy of Atom A (Hamiltonian Form)",
        "K_Scaled(A) = K(A) * E(Mol)/K(Mol) = Approximation to Virial-Based Total Energy of Atom A.",
        "|Mu_Intra(A)| = Magnitude of Intraatomic Dipole Moment of Atom A"],
        "Atom A          q(A)              L(A)              K(A)          K_Scaled(A)      |Mu_Intra(A)|", 98)
    for a in A:
        L.append(f"{a['label']:<9s}{_E(a['q'])} {_E(a['L'])} {_E(a['K'])} {_E(a['K_Scaled'])} "
                 f"{_E(np.linalg.norm(a['Mu_Intra']))}")
    L.append("-" * 98)
    L.append(f"{'Total':<9s}{_E(A[0]['q'] + A[1]['q'])} {_E(A[0]['L'] + A[1]['L'])} {_E(A[0]['K'] + A[1]['K'])} "
             f"{_E((A[0]['K_Scaled'] or 0) + (A[1]['K_Scaled'] or 0))}")
    L.append("")
    L += ["Electron Density Critical Point Analysis of Molecular Structure:", "-" * 63]
    for n_, cp in enumerate(res["critical_points"], 1):
        x = cp["coords"]
        who = cp.get("atom") or " ".join(cp.get("atoms", []))
        L += [f"CP# {n_:<6d} Coords = {x[0]: .14E} {x[1]: .14E} {x[2]: .14E}", f"           Type = {cp['type']} {who}"]
        L.append(f"           Rho = {_E(cp['Rho'])}" + (f"     Rho at Nucleus = {_E(cp['Rho at Nucleus'])}"
                                                           if "Rho at Nucleus" in cp else ""))
        L.append("           GradRho = " + " ".join(_E(g) for g in cp["GradRho"]))
        L.append("           HessRho_EigVals = " + " ".join(_E(g) for g in cp["HessRho_EigVals"]))
        for m, vec in enumerate(cp["HessRho_EigVecs"], 1):
            L.append(f"           HessRho_EigVec{m} = " + " ".join(_E(g) for g in vec))
        L.append(f"           DelSqRho = {_E(cp['DelSqRho'])}")
        L.append(f"           Bond Ellipticity = {_E(cp['Bond Ellipticity']) if cp['Bond Ellipticity'] is not None else 'NA'}")
        for k in ("V", "G", "K", "L", "Vnuc", "Ven", "Vrep", "DelSqV", "DelSqVen", "DelSqVrep", "DelSqG", "DelSqK"):
            L.append(f"           {k} = {_E(cp[k])}")
        L.append("           Stress_EigVals = " + " ".join(_E(g) for g in cp["Stress_EigVals"]))
        for m, vec in enumerate(cp["Stress_EigVecs"], 1):
            L.append(f"           Stress_EigVec{m} = " + " ".join(_E(g) for g in vec))
        L.append("           -DivStress = " + " ".join(_E(g) for g in cp["-DivStress"]))
        for k in ("ESP", "ESPe", "ESPn"):
            L.append(f"           {k} = {_E(cp[k])}" + ("   (own nucleus excluded)" if k == "ESPn" and cp.get("nucleus_excluded_from_ESPn") is not None else ""))
        L.append("")
    L += _hdr("Virial-Based Atomic Energy Components:", [
        "Ee(A) = -T(A)  (virial-based; additive when the molecular virial theorem holds)",
        "T(A) = Electronic Kinetic Energy of Atom A (Hamiltonian Form)",
        "Ven(A) = Attraction Energy Between Electron Density Distribution of Atom A and Nuclei of Molecule",
        "VenO(A) = Attraction Energy Between Electron Density Distribution of Atom A and Nucleus of Atom A"],
        "Atom A         Ee(A)              T(A)             Ven(A)           VenO(A)", 80)
    for a in A:
        L.append(f"{a['label']:<9s}{_E(-a['T'])} {_E(a['T'])} {_E(a['Ven'])} {_E(a['VenO'])}")
    L.append("")
    if res.get("iqa"):
        q = res["iqa"]
        L += _hdr("IQA Atomic Energy Components:", [f"partition: {q['partition']}; {q['method']}",
                  "E_IQA(A) = T(A) + Vne(A,Mol)/2 + Ven(A,Mol)/2 + Vee(A) + Vnn(A,Mol)/2"],
                  "Atom A        E_IQA(A)            T(A)          Vne(A,Mol)/2      Ven(A,Mol)/2         Vee(A)         Vnn(A,Mol)/2        VeeC(A)           VeeX(A)", 152)
        for k, a in q["atoms"].items():
            vee = a["Vee(A,A)"] + a["Vee(A,A')/2"]
            veec = a["VeeC(A,A)"] + a["VeeC(A,A')/2"]
            veex = a["VeeX(A,A)"] + a["VeeX(A,A')/2"]
            L.append(f"{k:<9s}" + " ".join(_E(x) for x in (a["E_IQA"], a["T"], a["Vne(A,Mol)/2"], a["Ven(A,Mol)/2"],
                                                          vee, a["Vnn(A,Mol)/2"], veec, veex)))
        L += ["", "IQA Diatomic \"Interaction\" Energy Components:", "-" * 44,
              f"  E_IQA_Inter(A,B) = {_E(q['E_IQA_Inter(A,B)'])}   Vne(A,B) = {_E(q['Vne(A,B)'])}   Ven(A,B) = {_E(q['Ven(A,B)'])}",
              f"  VeeC(A,B) = {_E(q['VeeC(A,B)'])}   VeeX(A,B) = {_E(q['VeeX(A,B)'])}   Vnn(A,B) = {_E(q['Vnn(A,B)'])}", ""]
    else:
        L += ["IQA Atomic Energy Components:", "-" * 28,
              "  Not computed in this run (catrina-scf --iqa qtaim for nonrelativistic rhf/uhf/rks/uks states;",
              "  four-component DHF: catrina-scf --method dhf --iqa; other relativistic states have no IQA).", ""]
    if partition:
        NA_, NB_ = partition["N_A"], partition["N_B"]
        LI = [partition["LI_A"], partition["LI_B"]]
        DI = partition["DI"]
        N = [NA_, NB_]
        L += _hdr("Atomic Electron Populations, Localization and Delocalization Data:", [
            "N(A) = Average Number of Electrons in Atom A", "LI(A) = Electron Localization Index of Atom A",
            "%Loc(A) = 100 * LI(A) / N(A)", "DI(A,A')/2 = N(A) - LI(A)", "%Deloc(A,A') = 100 * (DI(A,A')/2) / N(A)"],
            "Atom A          N(A)             LI(A)            %Loc(A)          DI(A,A')/2       %Deloc(A,A')", 98)
        for k in range(2):
            L.append(f"{lab[k]:<9s}{_E(N[k])} {_E(LI[k])} {_E(100 * LI[k] / N[k])} {_E(N[k] - LI[k])} "
                     f"{_E(100 * (N[k] - LI[k]) / N[k])}")
        L.append("")
        L += _hdr("Atomic Electron Pair Contributions:", ["D2(A,A) = (1/2)[N(A) * N(A) - LI(A)]",
                  "D2(A,A') = (1/2)[N(A) * N(A') - DI(A,A') / 2]", "D2(A,Mol) = D2(A,A) + D2(A,A')"],
                  "Atom A         D2(A,A)          D2(A,A')         D2(A,Mol)", 62)
        for k in range(2):
            d2aa = 0.5 * (N[k] * N[k] - LI[k]); d2ab = 0.5 * (N[k] * N[1 - k] - DI / 2)
            L.append(f"{lab[k]:<9s}{_E(d2aa)} {_E(d2ab)} {_E(d2aa + d2ab)}")
        L += ["", "Diatomic Electron Pair Contributions and Delocalization Data:", "-" * 60,
              "Atom A    Atom B       2*D2(A,B)          DI(A,B)          %Deloc(A,B)       %Deloc(B,A)",
              f"{lab[0]:<9s} {lab[1]:<9s}{_E(N[0] * N[1] - DI / 2)} {_E(DI)} {_E(100 * DI / 2 / N[0])} {_E(100 * DI / 2 / N[1])}",
              ""]
    if "feynman" not in res.get("options", []):
        L += _notreq("Feynman forces and electrostatic interaction energies between atoms and nuclei:",
                     "--aim-feynman, or --aim-all")
    for title, key in () if "feynman" not in res.get("options", []) else (("Atomic Contributions to Electrostatic Interaction Energies Between Total Charge Distribution "
                        "and Nuclei and to Total Electrostatic (Feynman) Forces on Nuclei:", "n"),
                       ("Atomic Contributions to Electrostatic Interaction Energies Between Electron Density "
                        "Distribution and Nuclei and to Electrostatic Forces on Nuclei by the Electron Density:", "en"),
                       ("Atomic Contributions to Electrostatic Interaction Energies Between Nuclear Charge "
                        "Distribution and Nuclei and to Electrostatic Forces on Nuclei by the Nuclear Charge:", "nn")):
        L += [title, "-" * 77,
              f"Atom A    Atom B         V{key}(A,B)          F{key}X(A,B)          F{key}Y(A,B)          F{key}Z(A,B)",
              "-" * 90]
        V_ = {"n": "Vn(A,B)", "en": "Ven(A,B)", "nn": "Vnn(A,B)"}[key]
        F_ = {"n": "Fn(A,B)", "en": "Fen(A,B)", "nn": "Fnn(A,B)"}[key]
        for b in lab:
            tot_v, tot_f = 0.0, np.zeros(3)
            for a in A:
                f = np.array(a[F_][b]); v = a[V_][b]
                tot_v += v; tot_f += f
                L.append(f"{a['label']:<9s} {b:<9s}{_E(v)} {_E(f[0])} {_E(f[1])} {_E(f[2])}")
            L.append(f"{'Total':<9s} {b:<9s}{_E(tot_v)} {_E(tot_f[0])} {_E(tot_f[1])} {_E(tot_f[2])}")
        L.append("")
    ias = res.get("ias")
    if not ias or "Area_IAS" not in ias:
        L += _notreq("Areas and Some Properties of Interatomic Surfaces:", "--aim-ias, or --aim-all")
    else:
      L += ["Areas of Interatomic Surfaces:", "-" * 29,
          "Atom A    Atom B     Area_IAS(A|B),0.0004     Area_IAS(A|B),0.001     Area_IAS(A|B),0.002",
          f"{lab[0]:<9s} {lab[1]:<9s} {_E(ias['Area_IAS'][0.0004])}       {_E(ias['Area_IAS'][0.001])}      "
          f"{_E(ias['Area_IAS'][0.002])}", ""]
      L += ["Some Properties of Interatomic Surfaces:", "-" * 39,
          "Atom A    Atom B       N_IAS(A|B)        G_IAS(A|B)        K_IAS(A|B)        L_IAS(A|B)     DelSqRho_IAS(A|B)    V_IAS(A|B)",
          f"{lab[0]:<9s} {lab[1]:<9s}" + " ".join(_E(ias[k]) for k in ("N_IAS", "G_IAS", "K_IAS", "L_IAS", "DelSqRho_IAS", "V_IAS")),
          ""]
    if not res.get("ids"):
        L += _notreq("IsoDensity Surface Data, Atomic Surface Area and Volume Data:", "--aim-ids, or --aim-all")
    if res.get("ids"):
        L += ["IsoDensity Surface Data:", "-" * 23, "  IDS = IsoDensity Surface; ESP statistics on each atom's part", ""]
        for thr in THRESHOLDS:
            L += [f"{thr:g} IsoDensity Surface:", "-" * 134,
                  "Atom A       Area_IDS(A)     ESP_Int_IDS(A)    ESP_Max_IDS(A)    ESP_Min_IDS(A)    ESP_Avg_IDS(A)    ESP_MAD_IDS(A)    ESP_Var_IDS(A)",
                  "-" * 134]
            for k, key in enumerate(("A", "B")):
                d = res["ids"][key][thr]
                L.append(f"{lab[k]:<9s}" + " ".join(_E(d[x]) for x in ("Area_IDS", "ESP_Int", "ESP_Max", "ESP_Min", "ESP_Avg", "ESP_MAD", "ESP_Var")))
            L.append("")
            L += ["Atom A     |ESP|_Int_IDS(A)  ESP*ESP_Int_IDS(A)  Area_ESP+_IDS(A)  ESP+_Int_IDS(A)  Area_ESP-_IDS(A)  ESP-_Int_IDS(A)"]
            for k, key in enumerate(("A", "B")):
                d = res["ids"][key][thr]
                L.append(f"{lab[k]:<9s}" + " ".join(_E(x) for x in (d["|ESP|_Int"], d["ESP*ESP_Int"], d["positive"]["area"],
                                                                     d["positive"]["int"], d["negative"]["area"], d["negative"]["int"])))
            L.append("")
        L += ["Atomic Surface Area and Volume Data:", "-" * 35,
              "  Area(A) = Area_IAS(A|Total) + Area_IDS(A); Vol(A) inside the IASs and the isodensity surface", ""]
        for thr in THRESHOLDS:
            L += [f"IASs and {thr:g} IsoDensity Surface:", "-" * 98,
                  "Atom A         Area(A)           Vol(A)          N(Vol(A))      N(Vol(A))/Vol(A)     %N(Vol(A))", "-" * 98]
            for k, key in enumerate(("A", "B")):
                d = res["ids"][key][thr]
                a_ias = ias["Area_IAS"][thr] if ias and "Area_IAS" in ias else 0.0
                L.append(f"{lab[k]:<9s}" + " ".join(_E(x) for x in (d["Area_IDS"] + a_ias, d["Vol"], d["N_Vol"],
                                                                     d["N_Vol"] / d["Vol"], 100 * d["N_Vol"] / A[k]["N"])))
            L.append("")
    L += _hdr("Bond Contributions to Atomic Net Charges:", ["q(A|B) = Contribution of Bond Between Atom A and Atom B to q(A)",
              "(a diatomic has one bond: q(A|B) = q(A))"], "Atom A    Atom B         q(A|B)            q(A)*             q(A)", 72)
    for k in range(2):
        a = A[k]
        L.append(f"{lab[k]:<9s} {lab[1 - k]:<9s}{_E(a['q(A|B)'])} {_E(a['q(A|B)'])} {_E(a['q'])}")
    L.append("")
    L += ["Atomic Dipole Moments:", "-" * 21, "  Mu_Intra(A) = Intraatomic Dipole Moment Contribution of Atom A",
          "  Mu_Bond(A) = Bonding Dipole Moment Contribution of Atom A = q(A|B) (R_A - R_BCP)",
          "  Mu(A) = Mu_Intra(A) + Mu_Bond(A)", ""]
    for c_, ax in enumerate("XYZ"):
        L += [f"Atom A     Mu_Intra_{ax}(A)     Mu_Bond_{ax}(A)        Mu_{ax}(A)", "-" * 61]
        tot = np.zeros(3)
        for a in A:
            v = (a["Mu_Intra"][c_], a["Mu_Bond"][c_], a["Mu"][c_]); tot += v
            L.append(f"{a['label']:<9s}" + " ".join(_E(x) for x in v))
        L += ["-" * 61, f"{'Total':<9s}" + " ".join(_E(x) for x in tot), ""]
    L += ["Atomic Traceless Quadrupole Moment Tensors:", "-" * 42,
          "  Q(A): origin at the nucleus of A; Q_XX(A) = -[3<Rho*x*x>(A) - <Rho*r*r>(A)], Q_XY(A) = -3<Rho*x*y>(A)",
          "Atom A        Q_XX(A)           Q_XY(A)           Q_XZ(A)           Q_YY(A)           Q_YZ(A)           Q_ZZ(A)"]
    for a in A:
        Q = np.array(a["Q"])
        L.append(f"{a['label']:<9s}" + " ".join(_E(x) for x in (Q[0, 0], Q[0, 1], Q[0, 2], Q[1, 1], Q[1, 2], Q[2, 2])))
    L += ["", "Eigenvalues and Eigenvectors of Atomic Traceless Quadrupole Moment Tensors:", "-" * 74,
          "Atom A        n        Q_EigVal_n(A)    Q_EigVec_n_X(A)   Q_EigVec_n_Y(A)   Q_EigVec_n_Z(A)"]
    for a in A:
        for n_ in range(3):
            v = a["Q_eigvecs"][n_]
            L.append(f"{a['label']:<12s} {n_ + 1:>2d}   {_E(a['Q_eigvals'][n_])} {_E(v[0])} {_E(v[1])} {_E(v[2])}")
    L += ["", "Atomic Radial Moments:", "-" * 21,
          "Atom A         R-2(A)            R-1(A)            R0(A)             R+1(A)            R+2(A)"]
    for a in A:
        L.append(f"{a['label']:<9s}" + " ".join(_E(a[k]) for k in ("R-2", "R-1", "R0", "R+1", "R+2")))
    L += ["", "Atomic Radial Distortion Moments:", "-" * 32, "  Dot = x*(dRho/dx) + y*(dRho/dy) + z*(dRho/dz) (origin at the nucleus)",
          "Atom A        GR-2(A)           GR-1(A)            GR0(A)           GR+1(A)           GR+2(A)"]
    for a in A:
        L.append(f"{a['label']:<9s}" + " ".join(_E(a[k]) for k in ("GR-2", "GR-1", "GR0", "GR+1", "GR+2")))
    L += [""]
    if "ehrenfest" not in res.get("options", []):
        L += _notreq("Atomic Ehrenfest Forces and Basin and Surface Electronic Virial Energies:", "--aim-ehrenfest, or --aim-all")
    else:
      L += ["Atomic Basin-Integrated Ehrenfest Forces and Basin and Surface Electronic Virial Energies:", "-" * 89,
            "  EhF(A) = -basin integral of div(stress); Vb(A) = -<r . DivStress>(A); Vs(A) = V(A) - Vb(A);",
            "  V(A) = -K(A) - G(A)  (r from the origin of the coordinates)",
            "Atom A        EhF_X(A)          EhF_Y(A)          EhF_Z(A)           Vb(A)             Vs(A)             V(A)"]
      for a in A:
          L.append(f"{a['label']:<9s}" + " ".join(_E(x) for x in (*a["EhF"], a["Vb"], a["Vs"], a["V"])))
      L += ["", "Atomic Surface-Integrated Ehrenfest Forces and Basin and Surface Electronic Virial Energies:", "-" * 91,
            "  EhFs(A) = -flux of the stress tensor through the IAS; Vs(A) = surface virial; Vb(A) = V(A) - Vs(A)",
            "Atom A       EhFs_X(A)         EhFs_Y(A)         EhFs_Z(A)           Vb(A)             Vs(A)             V(A)"]
      for a in A:
          L.append(f"{a['label']:<9s}" + " ".join(_E(x) for x in (*a["EhFs"], a["Vb_surface"], a["Vs_surface"], a["V"])))
      L += ["", "Bond Contributions to Atomic Basin-Integrated Ehrenfest Forces:", "-" * 62,
            "  (a diatomic has one bond: EhF(A|B) = EhF(A))", ""]
    ch = res["checks"]
    L += ["Checks:", "-" * 7, f"  N(A) + N(B) = {ch['N_total']:.8f} (exact {ch['N_exact']})",
          f"  L(A) = {ch['L_A']:.3e}   L(B) = {ch['L_B']:.3e}"]
    if "EhF_basin_minus_surface_A" in ch:
        L += [f"  |EhF(A) basin - EhFs(A) surface| = {ch['EhF_basin_minus_surface_A']:.3e}",
              f"  Vs(A) basin route - surface route = {ch['Vs_basin_minus_surface_A']:.3e}"]
    if "zero_flux_mid_plane" in ch:
        L.append(f"  max |grad rho . n| on the mid-plane = {ch['zero_flux_mid_plane']:.3e} (zero-flux surface)")
    L += [f"  computed blocks: {', '.join(res.get('options') or ['critical points and atomic properties only'])}", ""]
    from pathlib import Path
    Path(path).write_text("\n".join(L) + "\n")
    return path
