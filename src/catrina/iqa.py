"""Interacting quantum atoms (IQA), nonrelativistic.

Blanco, Martin Pendas & Francisco, J. Chem. Theory Comput. 1, 1096 (2005); Martin Pendas, Blanco & Francisco,
J. Chem. Theory Comput. 2, 90 (2006). The total energy of a nonrelativistic (Schroedinger-Coulomb) state is
split exactly into atomic self energies and pair interaction energies using the one- and two-particle density
matrices and atomic weight functions w_A(r) with sum_A w_A = 1:

    E = sum_A E_self^A + sum_{A<B} E_int^AB
    E_self^A = T^A + V_ne^AA + V_ee^AA
    E_int^AB = V_nn^AB + V_ne^AB + V_ne^BA + V_cl^AB + V_xc^AB

    T^A      = 1/2 int w_A sum_pq D_pq grad phi_p . grad phi_q             (gradient form; L_A = -1/4 int w_A lap rho)
    V_ne^AB  = int w_A rho v_B                                              (electrons of A, nucleus B)
    V_ee^AB  = int int w_A(1) w_B(2) rho_2(1,2) / r12   (A != B),   V_ee^AA = 1/2 (same with w_A w_A)

Partitions: 'qtaim' (zero-flux basins; every grid point is assigned to the nucleus its gradient path of rho
ascends to) and 'becke' (fuzzy Becke cells). Wave functions:

* determinants (RHF/UHF): V_cl from rho, exchange from the occupied orbitals of each spin;
* Kohn-Sham (RKS/UKS, LDA/GGA/meta-GGA and global hybrids): the "amalgamated" scheme of Maxwell, Martin Pendas
  & Popelier, Phys. Chem. Chem. Phys. 18, 20986 (2016): interatomic V_xc^AB = exact exchange of the KS orbitals,
  intra-atomic V_xc^AA = int w_A e_xc^DFA + a0 (V_x^AA + 1/2 sum_B V_x^AB) - 1/2 sum_B V_x^AB, so that the terms
  add up to E_xc exactly (a0 = fraction of exact exchange). The pair terms are a model, not the exact xc;
* correlated wave functions: spin-traced 1-RDM and 2-RDM in an orthonormal orbital basis (PySCF convention,
  E = sum h_pq D_pq + 1/2 sum (pq|rs) G_pqrs + E_nn), e.g. FCI, CASCI/CASSCF, CCSD (Lambda, unrelaxed) or MP2.

The two-electron terms need the Coulomb potential of densities truncated to one atom. It is obtained with Becke's
multicentre Poisson solver (A. D. Becke and R. M. Dickson, J. Chem. Phys. 89, 2993 (1988)): the source is split
into Becke cells, each cell is expanded in real spherical harmonics around its nucleus, and the radial equations
are integrated with cubic splines in Becke's mapped radial variable.

Checks reported with every result: closure E_IQA - E_reference; populations sum to N; L_A (zero for exact QTAIM
basins); and the row sums sum_B V_cl^AB and sum_B V_x^AB compared with the same quantities evaluated with the
analytic Coulomb potential of the full density (PySCF int1e_grids), which is independent of the Poisson solver.

Relativistic IQA: four-component Dirac-Hartree-Fock states (iqa_dirac). X2C/DKH/ZORA are refused: their
one-electron operators are not local, so no atomic partition follows from w_A alone.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import os
import numpy as np

GRID_PRESETS = {           # radial points (first row / beyond), Lebedev points, lmax of the Poisson expansion
    "coarse": (75, 100, 302, 12),
    "normal": (100, 130, 434, 16),
    "fine": (130, 170, 590, 20),
}


# ------------------------------------------------------------------------------------- spherical harmonics
def real_sph_harm(lmax, dirs, chunk=16384):
    """Orthonormal real spherical harmonics (see _real_sph_harm_block), evaluated in blocks of points: the
    recurrences hold (lmax+1)(lmax+2)/2 Legendre arrays, which for a whole molecular grid would be several times
    the output (measured: +1 GB transient for 103 000 points at lmax 16)."""
    dirs = np.asarray(dirs, float)
    if len(dirs) <= chunk:
        return _real_sph_harm_block(lmax, dirs)
    out = np.empty((len(dirs), (lmax + 1) ** 2))
    for i in range(0, len(dirs), chunk):
        out[i:i + chunk] = _real_sph_harm_block(lmax, dirs[i:i + chunk])
    return out


def _real_sph_harm_block(lmax, dirs):
    """Orthonormal real spherical harmonics Y_lm(dirs) for l <= lmax; dirs (n, 3) unit vectors -> (n, (lmax+1)^2).
    Fully normalized associated Legendre recurrences (vectorized over the points): the same functions as the
    SciPy sph_harm_y form below (real_sph_harm_scipy) to round-off, about ten times faster."""
    d = np.asarray(dirs, float)
    ct = np.clip(d[:, 2], -1.0, 1.0)
    st = np.sqrt(np.maximum(0.0, 1.0 - ct * ct))
    phi = np.arctan2(d[:, 1], d[:, 0])
    n = len(d)
    P = {}
    pmm = np.full(n, 1.0 / np.sqrt(4 * np.pi))
    for m in range(lmax + 1):
        if m > 0:
            pmm = np.sqrt((2 * m + 1) / (2.0 * m)) * st * pmm
        P[(m, m)] = pmm
        if m + 1 <= lmax:
            P[(m + 1, m)] = np.sqrt(2 * m + 3.0) * ct * pmm
        for l in range(m + 2, lmax + 1):
            a_ = np.sqrt((4.0 * l * l - 1) / (l * l - m * m))
            b_ = np.sqrt(((l - 1.0) ** 2 - m * m) / (4.0 * (l - 1) ** 2 - 1))
            P[(l, m)] = a_ * (ct * P[(l - 1, m)] - b_ * P[(l - 2, m)])
    cosm = [np.cos(m * phi) for m in range(lmax + 1)]
    sinm = [np.sin(m * phi) for m in range(lmax + 1)]
    out = np.empty((n, (lmax + 1) ** 2))
    k = 0
    r2 = np.sqrt(2.0)
    for l in range(lmax + 1):
        for m in range(-l, l + 1):
            if m == 0:
                out[:, k] = P[(l, 0)]
            elif m > 0:
                out[:, k] = r2 * P[(l, m)] * cosm[m]
            else:
                out[:, k] = r2 * P[(l, -m)] * sinm[-m]
            k += 1
    return out


def real_sph_harm_scipy(lmax, dirs):
    """Reference form of real_sph_harm through SciPy's complex harmonics (kept for the tests)."""
    from scipy.special import sph_harm_y
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    theta = np.arccos(np.clip(z, -1.0, 1.0))
    phi = np.arctan2(y, x)
    out = np.empty((len(dirs), (lmax + 1) ** 2))
    k = 0
    for l in range(lmax + 1):
        for m in range(-l, l + 1):
            Y = sph_harm_y(l, abs(m), theta, phi)
            if m == 0:
                out[:, k] = Y.real
            elif m > 0:
                out[:, k] = np.sqrt(2.0) * (-1) ** m * Y.real
            else:
                out[:, k] = np.sqrt(2.0) * (-1) ** m * Y.imag
            k += 1
    return out


_NB = {}


def _interp_kernel():
    """numba kernel: V[g, s] += sum_lm Y[g, lm] * sum_k w[g, k] U[i0[g] + k, lm, s] (Lagrange interpolation of
    the radial solutions and the angular sum fused, threads over the grid points), or None without numba."""
    if "k" in _NB:
        return _NB["k"]
    try:
        import numba

        @numba.njit(parallel=True, cache=True, fastmath=True)
        def k(V, Y, W, I0, U, far, tail, rq, lv):
            ng = V.shape[0]
            order = W.shape[1]
            nlm = U.shape[1]
            ns = U.shape[2]
            for g in numba.prange(ng):
                if far[g]:
                    for lm in range(nlm):
                        f = Y[g, lm] / rq[g] ** (lv[lm] + 1)
                        for s in range(ns):
                            V[g, s] += f * tail[lm, s]
                else:
                    i0 = I0[g]
                    for lm in range(nlm):
                        y = Y[g, lm]
                        for kk in range(order):
                            c = y * W[g, kk]
                            for s in range(ns):                  # contiguous in s: vectorized
                                V[g, s] += c * U[i0 + kk, lm, s]
        _NB["k"] = k
    except Exception:
        _NB["k"] = None
    return _NB["k"]


def _lagrange_weights(xnodes, xq, order=6):
    """Dense form of _lagrange_matrix: first node index i0 (len(xq),) and weights (len(xq), order)."""
    n = len(xnodes)
    order = min(order, n)
    i0 = np.clip(np.searchsorted(xnodes, xq) - order // 2, 0, n - order)
    W = np.empty((len(xq), order))
    for k in range(order):
        Lk = np.ones_like(xq)
        xk = xnodes[i0 + k]
        for j in range(order):
            if j != k:
                xj = xnodes[i0 + j]
                Lk = Lk * (xq - xj) / (xk - xj)
        W[:, k] = Lk
    return i0.astype(np.int64), W


def _lagrange_matrix(xnodes, xq, order=6):
    """Sparse Lagrange interpolation matrix (len(xq), len(xnodes)); xnodes ascending."""
    from scipy.sparse import csr_matrix
    n = len(xnodes)
    order = min(order, n)
    i0 = np.clip(np.searchsorted(xnodes, xq) - order // 2, 0, n - order)
    rows, cols, vals = [], [], []
    for k in range(order):
        Lk = np.ones_like(xq)
        xk = xnodes[i0 + k]
        for j in range(order):
            if j != k:
                xj = xnodes[i0 + j]
                Lk = Lk * (xq - xj) / (xk - xj)
        rows.append(np.arange(len(xq))); cols.append(i0 + k); vals.append(Lk)
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(xq), n))


def _interval_weights(N, m=8):
    """(N-1, N) weights of int_{k}^{k+1} y(t) dt on a unit-spaced grid t = 0..N-1 (local m-point Lagrange
    polynomials, sixth to eighth order); cumulative integrals are cumsums of the rows applied to y."""
    W = np.zeros((N - 1, N))
    m = min(m, N)
    q = 1.0 / np.arange(1, m + 1)
    for j in range(N - 1):
        s0 = int(np.clip(j - m // 2 + 1, 0, N - m))
        xs = np.arange(s0, s0 + m) - j                        # interval is [0, 1]
        V = np.vander(xs.astype(float), m, increasing=True)  # V[k, p] = x_k^p
        W[j, s0:s0 + m] = q @ np.linalg.inv(V)
    return W


# --------------------------------------------------------------------------------------- molecular grid
class MolecularGrid:
    """Atom-centred radial x Lebedev grid with Becke cell weights, structured for the multicentre Poisson solver.

    Radial quadrature: Becke's mapping r = rm (1 + x) / (1 - x) with Gauss-Chebyshev (second kind) nodes in x,
    rm = Bragg radius (half of it for atoms other than H), A. D. Becke, J. Chem. Phys. 88, 2547 (1988)."""

    def __init__(self, mol, level="normal"):
        from pyscf.dft import radi, LebedevGrid
        self.mol = mol
        self.level = level
        nrad1, nrad2, nang, lmax = GRID_PRESETS[level]
        self.lmax = lmax
        self.cache_geometry = True
        self.nlm = (lmax + 1) ** 2
        ang = LebedevGrid.MakeAngularGrid(nang)
        self.dirs = ang[:, :3]
        self.wang = ang[:, 3] * 4 * np.pi
        self.Yang = real_sph_harm(lmax, self.dirs)                         # (nang, nlm)
        self.lvals = np.concatenate([[l] * (2 * l + 1) for l in range(lmax + 1)])
        X = mol.atom_coords()
        self.centers = X
        self.atoms = []
        coords, wq, owner = [], [], []
        for a in range(mol.natm):
            Z = mol.atom_charge(a)
            n = nrad1 if Z <= 2 else nrad2
            rm = radi.BRAGG_RADII[Z] * (1.0 if Z == 1 else 0.5)
            i = np.arange(1, n + 1)
            x = np.cos(i * np.pi / (n + 1))
            wx = np.pi / (n + 1) * np.sin(i * np.pi / (n + 1)) ** 2 / np.sqrt(1 - x ** 2)
            order = np.argsort(x)                                          # ascending x = ascending r
            x, wx = x[order], wx[order]
            r = rm * (1 + x) / (1 - x)
            drdx = 2 * rm / (1 - x) ** 2
            wr = wx * drdx * r ** 2
            self.atoms.append({"x": x, "r": r, "drdx": drdx, "rm": rm, "n": n, "h": np.pi / (n + 1),
                               "sin": np.sqrt(1 - x ** 2), "Wint": _interval_weights(n + 2),
                               "start": sum(len(c) for c in coords)})
            pts = X[a] + r[:, None, None] * self.dirs[None, :, :]
            coords.append(pts.reshape(-1, 3))
            wq.append((wr[:, None] * self.wang[None, :]).ravel())
            owner.append(np.full(n * nang, a))
        self.coords = np.concatenate(coords)
        self.owner = np.concatenate(owner)
        from catrina.chemical_indices import becke_weights
        self.cell = becke_weights(mol, self.coords) if mol.natm > 1 else np.ones((len(self.coords), 1))
        self.pown = self.cell[np.arange(len(self.coords)), self.owner]
        self.weights = np.concatenate(wq) * self.pown
        self.nang = nang
        self._Ycache = {}
        self._Mcache = {}
        self.cache = mol.natm * len(self.coords) * self.nlm * 8 < 1.5e9     # keep Y_lm of all centres in memory

    def __len__(self):
        return len(self.coords)

    def block(self, a):
        s = self.atoms[a]["start"]
        return slice(s, s + self.atoms[a]["n"] * self.nang)

    def _geometry(self, c, sl=None):
        """Y_lm of the directions of the points (all, or the slice sl, never cached) from centre c and the radial
        interpolation matrix."""
        if sl is not None or c not in self._Ycache:
            d = (self.coords if sl is None else self.coords[sl]) - self.centers[c]
            r = np.linalg.norm(d, axis=1)
            dirs = d / np.where(r > 0, r, 1.0)[:, None]
            Y = real_sph_harm(self.lmax, dirs)
            at = self.atoms[c]
            xq = (r - at["rm"]) / (r + at["rm"])
            tq = (np.pi - np.arccos(np.clip(xq, -1, 1))) / at["h"]          # nodes at t = 1..n
            tn = np.clip(tq, 1.0, float(at["n"]))
            if _interp_kernel() is not None:
                M = _lagrange_weights(np.arange(1.0, at["n"] + 1), tn, order=8)
            else:
                M = _lagrange_matrix(np.arange(1.0, at["n"] + 1), tn, order=8)
            if sl is not None or not self.cache_geometry:     # recomputed per call: slower, bounded memory
                return Y, (M, r)
            self._Ycache[c] = Y
            self._Mcache[c] = (M, r)
        return self._Ycache[c], self._Mcache[c]

    def geometry_cache_mb(self):
        """Memory of the cached Y_lm and interpolation weights of all centres (MB)."""
        ng = len(self.coords)
        return len(self.centers) * ng * ((self.lmax + 1) ** 2 * 8.0 + 8 * 16.0) / 2 ** 20

    # ------------------------------------------------------------------------------------- Poisson solver
    def potential(self, f, chunk=64):
        """Coulomb potential  V(r_g) = int f(r') / |r_g - r'| dr'  of grid functions f (ng,) or (ng, ns)."""
        f = np.asarray(f, float)
        one = f.ndim == 1
        F = f[:, None] if one else f
        V = np.zeros_like(F)
        for s0 in range(0, F.shape[1], chunk):
            Fs = F[:, s0:s0 + chunk]
            ns = Fs.shape[1]
            for c, at in enumerate(self.atoms):
                n = at["n"]
                fc = (Fs[self.block(c)] * self.pown[self.block(c), None]).reshape(n, self.nang, ns)
                flm = np.einsum("ras,a,al->rls", fc, self.wang, self.Yang, optimize=True)   # (n, nlm, ns)
                r, x, drdx = at["r"], at["x"], at["drdx"]
                # radial integrals in t, theta = pi - h t (the Chebyshev nodes are uniform in theta; t = 0 is
                # r = 0, t = n + 1 is r = infinity); local high-order quadrature keeps the round-off of
                # s^(1-l) f_lm near the nucleus local
                jac = (at["h"] * at["sin"] * drdx)[:, None, None]
                Wint = at["Wint"]
                U = np.empty_like(flm)
                for l in range(self.lmax + 1):
                    sl = slice(l * l, (l + 1) ** 2)
                    z = np.zeros((1,) + flm[:, sl, :].shape[1:])
                    g_in = np.concatenate([z, flm[:, sl, :] * (r ** (l + 2))[:, None, None] * jac, z])
                    g_out = np.concatenate([z, flm[:, sl, :] * (r ** (1 - l))[:, None, None] * jac, z])
                    c_in = np.concatenate([z, np.cumsum(np.tensordot(Wint, g_in, axes=(1, 0)), axis=0)])
                    # outer integral accumulated from infinity inwards: s^(1-l) f_lm is huge (round-off and
                    # aliasing) close to the nucleus, and a difference of two cumulative sums would cancel it badly
                    iv = np.tensordot(Wint, g_out, axes=(1, 0))                   # interval integrals
                    c_out = np.concatenate([np.cumsum(iv[::-1], axis=0)[::-1], z])  # int_{t_k}^{end}
                    inner = c_in[1:-1] * r[:, None, None] ** (-l - 1)
                    outer = c_out[1:-1]
                    # |int_0^r s^(l+2) f ds| / r^(l+1) <= max|f| r^2 / (l+3): clamps round-off blow-up at small r
                    bound = np.abs(flm[:, sl, :]).max(axis=0)[None] * (r ** 2 / (l + 3))[:, None, None]
                    inner = np.clip(inner, -bound, bound)
                    U[:, sl, :] = 4 * np.pi / (2 * l + 1) * (inner + outer * r[:, None, None] ** l)
                Uf = U.reshape(n, self.nlm * ns)
                tail = (U[-1] * (r[-1] ** (self.lvals + 1))[:, None])                # (nlm, ns)
                npts = len(self.coords)
                # cached geometry: one pass over all points; otherwise Y_lm and the interpolation weights are
                # rebuilt for blocks of points, so only one block of them is ever held
                pblocks = [None] if self.cache_geometry else \
                    [slice(p0, min(npts, p0 + 16384)) for p0 in range(0, npts, 16384)]
                for pb in pblocks:
                    Y, (M, rq) = self._geometry(c, pb)
                    off = 0 if pb is None else pb.start
                    far = rq > r[-1]
                    ng = len(rq)
                    if isinstance(M, tuple):                   # numba: fused interpolation + angular sum
                        Vs = np.ascontiguousarray(V[off:off + ng, s0:s0 + ns])
                        _interp_kernel()(Vs, np.ascontiguousarray(Y), M[1], M[0], np.ascontiguousarray(U), far,
                                         np.ascontiguousarray(tail), rq, self.lvals.astype(np.int64))
                        V[off:off + ng, s0:s0 + ns] = Vs
                        continue
                    # all (l, m) at once: one sparse product with nlm*ns right-hand sides per block of grid
                    # points, then a batched dot over lm
                    rows = max(256, int(2.0e7 // max(1, self.nlm * ns)))
                    for g0 in range(0, ng, rows):
                        g1 = min(ng, g0 + rows)
                        Ug = np.asarray(M[g0:g1] @ Uf).reshape(g1 - g0, self.nlm, ns)
                        fb = far[g0:g1]
                        if fb.any():
                            Ug[fb] = tail[None] / rq[g0:g1][fb][:, None, None] ** (self.lvals + 1)[None, :, None]
                        V[off + g0:off + g1, s0:s0 + ns] += np.matmul(Y[g0:g1, None, :], Ug)[:, 0, :]
                    del Y, M
                if not self.cache:
                    self.clear()
        return V[:, 0] if one else V

    def clear(self):
        self._Ycache.clear()
        self._Mcache.clear()


# ---------------------------------------------------------------------------------------- partitions
def _rho_grad(mol, dm, pts):
    from pyscf.dft import numint
    ao = numint.eval_ao(mol, pts, deriv=1)
    rho = numint.eval_rho(mol, ao, dm, xctype="GGA")
    return rho[0], rho[1:4].T


def qtaim_weights(mol, dm, grid, max_steps=600, log=None):
    """Binary QTAIM basin weights (ng, natm): each grid point is assigned to the nucleus its gradient path of
    rho ascends to (normalized-gradient midpoint steps, beta spheres checked by tracing their surface points).
    Points with rho < 1e-14 are assigned to the nearest nucleus scaled by its Bragg radius (no contribution)."""
    from pyscf.dft import radi
    X = mol.atom_coords()
    natm = mol.natm
    if natm == 1:
        return np.ones((len(grid), 1)), {"unassigned": 0, "fallback": 0, "beta_radius": [0.0]}
    D = np.linalg.norm(X[:, None] - X[None], axis=2) + np.eye(natm) * 1e9
    beta = 0.3 * D.min(axis=1)

    def ascend(P, allow_fallback=True):
        lab = np.full(len(P), -1)
        P = P.copy()
        for _ in range(max_steps):
            act = np.where(lab < 0)[0]
            if not len(act):
                break
            d = np.linalg.norm(P[act, None] - X[None], axis=2)
            inside = d < beta[None]
            hit = inside.any(axis=1)
            lab[act[hit]] = np.argmax(inside[hit], axis=1)
            act = act[~hit]
            if not len(act):
                break
            dn = d[~hit].min(axis=1)
            h = np.clip(0.2 * dn, 0.02, 0.8)[:, None]
            _, g = _rho_grad(mol, dm, P[act])
            gn = g / np.maximum(np.linalg.norm(g, axis=1), 1e-300)[:, None]
            _, g2 = _rho_grad(mol, dm, P[act] + 0.5 * h * gn)
            g2n = g2 / np.maximum(np.linalg.norm(g2, axis=1), 1e-300)[:, None]
            P[act] += h * g2n
        left = lab < 0
        nfb = int(left.sum())
        if nfb:
            d = np.linalg.norm(P[left, None] - X[None], axis=2)
            lab[left] = np.argmin(d, axis=1)
        return lab, nfb

    # beta spheres: every surface point must ascend to its own nucleus
    from pyscf.dft import LebedevGrid
    sph = LebedevGrid.MakeAngularGrid(26)[:, :3]
    for a in range(natm):
        for _ in range(8):
            lab, _ = ascend(X[a] + beta[a] * 1.001 * sph)
            if np.all(lab == a):
                break
            beta[a] *= 0.8
    P = grid.coords
    rho, _ = _rho_grad(mol, dm, P)
    lab = np.full(len(P), -1)
    dist = np.linalg.norm(P[:, None] - X[None], axis=2)
    inb = dist < beta[None]
    hit = inb.any(axis=1)
    lab[hit] = np.argmax(inb[hit], axis=1)
    tiny = (~hit) & (rho < 1e-14)
    rb = np.array([radi.BRAGG_RADII[mol.atom_charge(a)] for a in range(natm)])
    lab[tiny] = np.argmin(dist[tiny] / rb[None], axis=1)
    todo = np.where(lab < 0)[0]
    t0 = time.time()
    from catrina import mpi_tasks as _M
    sl = _M.chunk(len(todo))                    # MPI: each rank traces a contiguous slice of the points
    lab_t, nfb = ascend(P[todo[sl]])
    lab_t = _M.allgather_slices(lab_t.astype(np.int64), len(todo))
    nfb = int(_M.allreduce(np.array([nfb], np.int64))[0])
    lab[todo] = lab_t
    W = np.zeros((len(P), natm))
    W[np.arange(len(P)), lab] = 1.0
    info = {"traced_points": int(len(todo)), "fallback_nearest_nucleus": nfb, "negligible_density_points": int(tiny.sum()),
            "beta_radius_bohr": beta.tolist(), "seconds": round(time.time() - t0, 1)}
    if log:
        log(f"IQA/QTAIM: {len(todo)} grid points traced to their attractors in {info['seconds']} s "
            f"({nfb} without an attractor -> nearest nucleus)")
    return W, info


# ---------------------------------------------------------------------------------------------- driver
@dataclass
class IQAResult:
    labels: list
    partition: str
    method: str
    N: np.ndarray
    T: np.ndarray
    L: np.ndarray
    Vne: np.ndarray            # [A, B]: electrons of A with nucleus B
    Vnn: np.ndarray
    Vcl: np.ndarray            # symmetric; diagonal = intra-atomic (with the 1/2)
    Vxc: np.ndarray
    E_self: np.ndarray
    E_int: np.ndarray
    E_iqa: float
    E_ref: float
    DI: np.ndarray
    Vx_exact: np.ndarray | None = None
    checks: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    @property
    def closure_error(self):
        return self.E_iqa - self.E_ref

    def to_dict(self):
        n = len(self.labels)
        pairs = {f"{self.labels[a]}-{self.labels[b]}": {
            "E_int": float(self.E_int[a, b]), "V_nn": float(self.Vnn[a, b]),
            "V_ne(A,nucB)": float(self.Vne[a, b]), "V_ne(B,nucA)": float(self.Vne[b, a]),
            "V_cl": float(self.Vcl[a, b]), "V_xc": float(self.Vxc[a, b]), "DI": float(self.DI[a, b])}
            for a in range(n) for b in range(a + 1, n)}
        atoms = {self.labels[a]: {
            "N": float(self.N[a]), "q": float(self.info["Z"][a] - self.N[a]), "T": float(self.T[a]),
            "L": float(self.L[a]), "V_ne_own": float(self.Vne[a, a]), "V_cl_intra": float(self.Vcl[a, a]),
            "V_xc_intra": float(self.Vxc[a, a]), "E_self": float(self.E_self[a])} for a in range(n)}
        d = {"partition": self.partition, "method": self.method, "atoms": atoms, "pairs": pairs,
             "E_IQA": self.E_iqa, "E_reference": self.E_ref, "closure_error": self.closure_error,
             "checks": self.checks, "info": self.info, "units": "Hartree",
             "convention": "E = sum_A E_self^A + sum_{A<B} E_int^AB; T in gradient form; L_A = -1/4 int w_A lap rho"}
        if self.Vx_exact is not None:
            d["exact_exchange_of_KS_orbitals"] = self.Vx_exact.tolist()
        return d


def _pair_blocks(npair, ng, budget_mb=None):
    """Slices of the orbital pairs whose grid arrays (about eight of size ng x block in the exchange and 2-RDM
    loops) fit in budget_mb (default CATRINA_IQA_BLOCK_MB or 400 MB): the pair densities are never all held."""
    import os
    mb = float(budget_mb or os.environ.get("CATRINA_IQA_BLOCK_MB", 400))
    nb = int(max(1, min(npair, mb * 2 ** 20 / (8.0 * 8 * max(ng, 1)))))
    return [slice(i, min(i + nb, npair)) for i in range(0, npair, nb)]


def _nuclear_potential(mol, coords, b):
    """Potential of nucleus b (point or Gaussian model of mol) at the points: -Z erf(sqrt(zeta) r)/r."""
    from scipy.special import erf
    from pyscf.gto import mole
    r = np.linalg.norm(coords - mol.atom_coord(b), axis=1)
    Z = mol.atom_charge(b)
    zeta = mol._env[mol._atm[b, mole.PTR_ZETA]]
    if zeta > 0:
        return -Z * erf(np.sqrt(zeta) * r) / r
    return -Z / r


def _analytic_potential_rows(mol, coords, weights, dms, block=2000):
    """For AO matrices dms (k, nao, nao) return the potentials  sum_mn D_mn <m| 1/|r-r_g| |n>  at the points."""
    out = np.zeros((len(dms), len(coords)))
    for i in range(0, len(coords), block):
        v = mol.intor("int1e_grids", grids=coords[i:i + block])          # (g, nao, nao)
        out[:, i:i + block] = np.einsum("gmn,kmn->kg", v, dms, optimize=True)
    return out



def iqa_memory_mb(grid, nmo, block_mb=None, cache=True):
    """Working memory of one IQA run above the SCF (MB): the cached Y_lm / interpolation weights of all centres,
    the pair-density blocks, and per grid point the Y_lm of one centre, the AO values, basin weights, nuclear and
    basin potentials. Measured on H2O/6-31G coarse (75 500 points, cache on): 514 MB with 25 MB blocks and 589 MB
    with 100 MB blocks; this estimate gives 579 and 669 MB (it errs upwards)."""
    block = float(block_mb or os.environ.get("CATRINA_IQA_BLOCK_MB", 400))
    ng = len(grid)
    nao = grid.mol.nao if hasattr(grid, "mol") else nmo
    natm = len(grid.centers)
    per_point = (grid.lmax + 1) ** 2 + 10 * nao + 16 * natm + 50
    return (grid.geometry_cache_mb() if cache else 0.0) + 1.2 * block + ng * 8.0 * per_point / 2 ** 20


def _iqa_admission(grid, nmo, log):
    """Fit the run in the budget before it starts: smaller pair-density blocks first, then no geometry cache
    (both slower, same numbers), and only then the usual admission refusal with a suggestion."""
    from catrina import memguard
    used = memguard.tree_rss_mb()[0] or 0.0
    caps = [b - used for b in (memguard.budget_mb()[0],) if b]
    avail = memguard.available_mb()
    if avail:
        caps.append(avail - memguard.floor_mb(memguard.total_mb() or avail))
    if not caps:
        return
    have = 0.85 * min(caps)
    need = iqa_memory_mb(grid, nmo)
    if need <= have:
        return
    for block, cache in ((100, True), (50, True), (50, False), (25, False)):
        need = iqa_memory_mb(grid, nmo, block, cache)
        if need <= have:
            os.environ["CATRINA_IQA_BLOCK_MB"] = str(block)
            grid.cache_geometry = cache
            log(f"IQA memory: blocks of {block} MB" + ("" if cache else ", geometry recomputed per centre")
                + f" to fit {need:.0f} MB in the {have:.0f} MB left")
            return
    os.environ["CATRINA_IQA_BLOCK_MB"] = "25"
    grid.cache_geometry = False
    memguard.admit("IQA (QTAIM grid, pair densities)", need, have,
                   advice="a coarser grid (--iqa-level coarse) or a smaller basis", log=log)

def iqa(mol, *, mo_coeff=None, mo_occ=None, xc=None, rdm1=None, rdm2=None, orbitals=None, e_ref=None,
        partition="qtaim", level="normal", method="", hamiltonian="nr", log=print, checks=True):
    """IQA of a nonrelativistic state.

    Determinant / Kohn-Sham: mo_coeff (nao, nmo) or (2, nao, nmo) and mo_occ; xc = functional name for KS.
    Correlated: orbitals (nao, n) orthonormal, rdm1 (n, n) and rdm2 (n, n, n, n) spin traced, PySCF convention.
    e_ref: the energy of the same state (closure check)."""
    from pyscf.dft import numint
    from catrina import mpi_tasks as _M
    if hamiltonian != "nr":
        raise NotImplementedError("iqa() partitions nonrelativistic states; four-component Dirac-Coulomb DHF states "
                                  "go through iqa_dirac() (catrina-scf --method dhf --iqa). X2C/DKH/ZORA, DKS, "
                                  "Gaunt/Breit and correlated relativistic densities have no IQA in CATRINA")
    if mol.has_ecp():
        raise NotImplementedError("IQA needs an all-electron basis (no ECP)")
    if log is None:
        log = lambda *_: None                                                  # noqa: E731
    t_start = time.time()
    labels = [f"{mol.atom_pure_symbol(a)}{a + 1}" for a in range(mol.natm)]
    natm = mol.natm
    grid = MolecularGrid(mol, level)
    ng = len(grid)
    _iqa_admission(grid, orbitals.shape[1] if orbitals is not None else np.asarray(mo_coeff).shape[-1], log)
    W = grid.weights
    correlated = rdm2 is not None
    if correlated:
        C = np.asarray(orbitals)
        D1 = np.asarray(rdm1)
        dm_ao = C @ D1 @ C.T
    else:
        mc = np.asarray(mo_coeff)
        mocc = np.asarray(mo_occ)
        if mc.ndim == 2:            # restricted: spin orbitals of both spins share the spatial orbitals
            occ_sets = [mc[:, mocc > 0] * np.sqrt(mocc[mocc > 0] / 2.0)] * 2
        else:
            occ_sets = [mc[s][:, mocc[s] > 0] * np.sqrt(mocc[s][mocc[s] > 0]) for s in range(2)]
        dm_spin = [o @ o.T for o in occ_sets]
        dm_ao = dm_spin[0] + dm_spin[1]
    # density, kinetic density and Laplacian in blocks of points: the second-derivative AO array (10 ng nao) is
    # never held whole (ethylene/cc-pVDZ normal grid: 1.3 GB whole, a few tens of MB per block)
    nao_ = mol.nao
    ao0 = np.empty((ng, nao_))
    rho, tau2, lap_rho = np.empty(ng), np.empty(ng), np.empty(ng)
    step = max(512, int(float(os.environ.get("CATRINA_IQA_BLOCK_MB", 400)) * 2 ** 20 / (4 * 10 * 8 * nao_)))
    for g0 in range(0, ng, step):
        sl = slice(g0, min(ng, g0 + step))
        ao = numint.eval_ao(mol, grid.coords[sl], deriv=2)
        a0 = ao[0]
        ao0[sl] = a0
        rho[sl] = np.einsum("gm,mn,gn->g", a0, dm_ao, a0, optimize=True)
        t2 = np.einsum("xgm,mn,xgn->g", ao[1:4], dm_ao, ao[1:4], optimize=True)      # sum n |grad phi|^2
        tau2[sl] = t2
        lap_ao = ao[4] + ao[7] + ao[9]
        lap_rho[sl] = 2 * t2 + 2 * np.einsum("gm,mn,gn->g", lap_ao, dm_ao, a0, optimize=True)
        del ao, lap_ao
    # ----- partition
    if partition == "qtaim":
        Wat, pinfo = qtaim_weights(mol, dm_ao, grid, log=log)
    elif partition == "becke":
        Wat, pinfo = grid.cell.copy(), {"note": "Becke cells (k = 3, no size adjustment)"}
    else:
        raise ValueError("partition: 'qtaim' or 'becke'")
    Z = np.array([mol.atom_charge(a) for a in range(natm)], float)
    N = Wat.T @ (W * rho)
    T = 0.5 * Wat.T @ (W * tau2)
    L = -0.25 * Wat.T @ (W * lap_rho)
    vnuc = np.array([_nuclear_potential(mol, grid.coords, b) for b in range(natm)])      # (B, g)
    Vne = np.einsum("ga,bg->ab", Wat * (W * rho)[:, None], vnuc, optimize=True)
    Vnn = np.zeros((natm, natm))
    X = mol.atom_coords()
    for a in range(natm):
        for b in range(natm):
            if a != b:
                Vnn[a, b] = Z[a] * Z[b] / np.linalg.norm(X[a] - X[b])
    # ----- classical Coulomb
    t0 = time.time()
    own = list(_M.mine(natm))                                                 # MPI: basins split between ranks
    U = np.zeros((ng, natm))
    if own:
        U[:, own] = grid.potential(Wat[:, own] * rho[:, None])               # (g, B)
    U = _M.allreduce(U)
    Mcl = np.einsum("ga,gb->ab", Wat * (W * rho)[:, None], U, optimize=True)               # unhalved
    # M^AB and M^BA are equal analytically; their difference measures the Poisson error of truncated sources,
    # and the symmetric mean keeps sum_AB M^AB (which is exact by linearity) unchanged
    chk = {"classical_pair_asymmetry_max_abs": float(np.max(np.abs(Mcl - Mcl.T)))}
    Vcl = 0.5 * (Mcl + Mcl.T)
    Vcl[np.diag_indices(natm)] *= 0.5
    if checks:
        vh = _analytic_potential_rows(mol, grid.coords, W, dm_ao[None])[0]
        rows = Wat.T @ (W * rho * vh)
        chk["classical_row_sums_poisson_vs_analytic_max_abs"] = float(np.max(np.abs(Mcl.sum(axis=1) - rows)))
        from pyscf import scf as _scf
        J = _scf.hf.get_jk(mol, dm_ao, with_k=False)[0]
        chk["J_poisson_minus_analytic"] = float(0.5 * Mcl.sum() - 0.5 * np.einsum("mn,mn", dm_ao, J))
    chk["electron_count_error"] = float(N.sum() - mol.nelectron)
    log(f"IQA: classical Coulomb by multicentre Poisson ({ng} points, lmax {grid.lmax}) in {time.time() - t0:.1f} s")
    # ----- exchange-correlation
    Vx_exact = None
    exc_atoms = None
    if not correlated:
        Mx = np.zeros((natm, natm))
        DI = np.zeros((natm, natm))
        rows_x = np.zeros(natm)
        for s, o in enumerate(occ_sets):
            if o.shape[1] == 0:
                continue
            phi = ao0 @ o                                                      # (g, nocc)
            n = phi.shape[1]
            iu = np.triu_indices(n)
            npair_s = len(iu[0])
            fac = np.where(iu[0] == iu[1], 1.0, 2.0)
            WW = Wat * W[:, None]
            Sat = np.zeros((natm, npair_s))
            if checks:
                odm = lambda q: np.einsum("mq,nq->qmn", o[:, iu[0][q]], o[:, iu[1][q]])        # noqa: E731
            # orbital pairs in blocks of bounded memory; MPI: the blocks are split between ranks
            for blk, q in enumerate(_pair_blocks(npair_s, ng)):
                if blk % _M.size() != _M.rank():
                    continue
                pair = phi[:, iu[0][q]] * phi[:, iu[1][q]]                     # (g, nblock)
                Sat[:, q] = WW.T @ pair                                        # atomic overlaps of the pairs
                for b in range(natm):
                    u = grid.potential(Wat[:, b:b + 1] * pair)
                    Mx[:, b] -= WW.T @ ((pair * u) @ fac[q])
                if checks:
                    K = _analytic_potential_rows(mol, grid.coords, W, odm(q))  # (nblock, g)
                    rows_x -= WW.T @ ((pair * K.T) @ fac[q])
            Sat = _M.allreduce(Sat)
            DI += 2.0 * np.einsum("ap,bp,p->ab", Sat, Sat, fac, optimize=True)
        Mx = _M.allreduce(Mx)
        if checks:
            rows_x = _M.allreduce(rows_x)
        chk["exchange_pair_asymmetry_max_abs"] = float(np.max(np.abs(Mx - Mx.T)))
        Vx = 0.5 * (Mx + Mx.T)
        Vx[np.diag_indices(natm)] *= 0.5
        DI_full = DI.copy()
        if checks:
            chk["exchange_row_sums_poisson_vs_analytic_max_abs"] = float(np.max(np.abs(Mx.sum(axis=1) - rows_x)))
        if xc:
            ni = numint.NumInt()
            omega, alpha, hyb = ni.rsh_and_hybrid_coeff(xc, spin=mol.spin)
            if omega != 0:
                raise NotImplementedError("IQA: range-separated functionals are not supported (pair partition of "
                                          "the long-range exchange is not implemented)")
            if ni.libxc.is_nlc(xc):
                raise NotImplementedError("IQA: nonlocal (VV10) correlation is not supported")
            xctype = ni._xc_type(xc)
            ao_x = numint.eval_ao(mol, grid.coords, deriv={"LDA": 0, "GGA": 1, "MGGA": 2}.get(xctype, 0))
            if xctype == "HF":
                exc_dens = np.zeros(ng)
            else:
                rs = [ni.eval_rho(mol, ao_x, dm_spin[s], xctype=xctype) for s in range(2)]
                exc = ni.eval_xc(xc, (rs[0], rs[1]), spin=1, deriv=0)[0]
                rho_t = rs[0][0] + rs[1][0] if xctype != "LDA" else rs[0] + rs[1]
                exc_dens = exc * rho_t
            exc_atoms = Wat.T @ (W * exc_dens)
            Vx_exact = Vx.copy()
            Vxc = Vx.copy()                                                    # interatomic: exact KS exchange
            for a in range(natm):
                inter = sum(Vx[a, b] for b in range(natm) if b != a)
                Vxc[a, a] = exc_atoms[a] + hyb * (Vx[a, a] + 0.5 * inter) - 0.5 * inter
            method = method or f"KS ({xc}), amalgamated xc partition"
        else:
            Vxc = Vx
            method = method or "Hartree-Fock determinant"
    else:
        Cg = ao0 @ C                                                           # (g, n) orbitals on the grid
        n = C.shape[1]
        iu = np.triu_indices(n)
        npair = len(iu[0])
        fac = np.where(iu[0] == iu[1], 1.0, 2.0)
        G = np.asarray(rdm2)
        # (pq|rs) is symmetric in p<->q and r<->s, so only the symmetrized 2-RDM contributes; fold it onto p<=q, r<=s
        Gs = 0.25 * (G + G.transpose(1, 0, 2, 3) + G.transpose(0, 1, 3, 2) + G.transpose(1, 0, 3, 2))
        Gp = Gs[iu[0], iu[1]][:, iu[0], iu[1]] * (fac[:, None] * fac[None, :])
        del Gs
        WW = Wat * W[:, None]
        blocks = _pair_blocks(npair, ng)
        pblk = lambda q: Cg[:, iu[0][q]] * Cg[:, iu[1][q]]                     # noqa: E731  (g, nblock)
        Mee = np.zeros((natm, natm))
        Sat = np.zeros((natm, npair))
        rows = np.zeros(natm)
        # M^AB = sum_g w_A(g) sum_rs Y_rs(g) u^B_rs(g), Y_rs = sum_pq pair_pq G_pq,rs, u^B = potential of w_B pair;
        # pair blocks of bounded memory, the blocks split between MPI ranks
        for blk, c in enumerate(blocks):
            if blk % _M.size() != _M.rank():
                continue
            pc = pblk(c)
            Sat[:, c] = WW.T @ pc
            Y = np.zeros_like(pc)
            for q in blocks:
                Y += pblk(q) @ Gp[q, c]
            for b in range(natm):
                u = grid.potential(Wat[:, b:b + 1] * pc)
                Mee[:, b] += WW.T @ np.sum(Y * u, axis=1)
            if checks:
                # row sums against the analytic potential of each orbital pair
                dms = np.einsum("mq,nq->qmn", C[:, iu[0][c]], C[:, iu[1][c]])
                K = _analytic_potential_rows(mol, grid.coords, W, dms)         # (nblock, g)
                rows += WW.T @ np.sum(Y * K.T, axis=1)
        Mee, Sat, rows = _M.allreduce(Mee), _M.allreduce(Sat), _M.allreduce(rows)
        chk["two_electron_pair_asymmetry_max_abs"] = float(np.max(np.abs(Mee - Mee.T)))
        Vee = 0.5 * (Mee + Mee.T)
        Vee[np.diag_indices(natm)] *= 0.5
        Vxc = Vee - Vcl
        # DI(A,B) = -2 int int w_A w_B rho_xc = 2 (N_A N_B - sum G S^A S^B)  (A != B); diagonal = 2 * the A,A analogue
        pairS = np.einsum("ap,pq,bq->ab", Sat, Gp, Sat, optimize=True)
        DI_full = 2.0 * (np.outer(N, N) - pairS)
        if checks:
            chk["two_electron_row_sums_poisson_vs_analytic_max_abs"] = float(np.max(np.abs(Mee.sum(axis=1) - rows)))
        method = method or "correlated (1-RDM, 2-RDM)"
    E_self = T + np.diag(Vne) + np.diag(Vcl) + np.diag(Vxc)
    E_int = np.zeros((natm, natm))
    for a in range(natm):
        for b in range(natm):
            if a != b:
                E_int[a, b] = Vnn[a, b] + Vne[a, b] + Vne[b, a] + Vcl[a, b] + Vxc[a, b]
    E_iqa = float(E_self.sum() + E_int[np.triu_indices(natm, 1)].sum())
    chk["L_max_abs"] = float(np.max(np.abs(L)))
    if checks:
        from pyscf import gto as _g
        chk["T_grid_minus_analytic"] = float(T.sum() - np.einsum("mn,mn", dm_ao, mol.intor("int1e_kin")))
        chk["Vne_grid_minus_analytic"] = float(Vne.sum() - np.einsum("mn,mn", dm_ao, mol.intor("int1e_nuc")))
    info = {"Z": Z.tolist(), "grid_points": ng, "grid_level": level, "lmax": grid.lmax, "partition_info": pinfo,
            "seconds": round(time.time() - t_start, 1), "mpi_ranks": _M.size()}
    if exc_atoms is not None:
        info["atomic_exc_DFA"] = exc_atoms.tolist()
        info["xc_partition"] = ("amalgamated (Maxwell, Martin Pendas & Popelier 2016): V_xc^AB = exact exchange of the "
                                "KS orbitals; V_xc^AA closes the functional's E_xc")
    res = IQAResult(labels, partition, method, N, T, L, Vne, Vnn, Vcl, Vxc, E_self, E_int, E_iqa,
                    float(e_ref) if e_ref is not None else float("nan"), DI_full, Vx_exact, chk, info)
    grid.clear()
    if log:
        log(f"IQA ({partition}, {method}): E_IQA = {E_iqa:.8f} Eh"
            + (f", reference {e_ref:.8f} Eh, closure error {E_iqa - e_ref:+.2e} Eh" if e_ref is not None else ""))
    return res


def iqa_from_scf(mol, result, partition="qtaim", level="normal", log=print):
    """IQA of a CATRINA NativeSCF result (rhf, uhf, rks, uks; nonrelativistic)."""
    if result.method not in ("rhf", "uhf", "rks", "uks"):
        raise NotImplementedError("IQA: rhf, uhf, rks or uks states (generalized/spinor states are not supported)")
    xc = result.xc if result.method in ("rks", "uks") else None
    return iqa(mol, mo_coeff=result.mo_coeff, mo_occ=result.mo_occ, xc=xc, e_ref=result.e_tot, partition=partition,
               level=level, hamiltonian=result.hamiltonian, log=log)


def iqa_correlated(mol, mf, method="ccsd", partition="qtaim", level="normal", ncas=None, nelecas=None, log=print):
    """IQA of a correlated wave function built on a PySCF RHF object mf: 'fci', 'ccsd', 'mp2' or 'casscf'
    (ncas, nelecas). Returns (IQAResult, E_correlated)."""
    from pyscf import fci, cc, mp, mcscf, ao2mo
    C = mf.mo_coeff
    n = C.shape[1]
    if method == "fci":
        solver = fci.FCI(mf)
        e, civec = solver.kernel()
        d1, d2 = solver.make_rdm12(civec, n, mol.nelectron)
    elif method == "ccsd":
        m = cc.CCSD(mf)
        m.conv_tol = 1e-10
        m.kernel()
        m.solve_lambda()
        d1, d2 = m.make_rdm1(), m.make_rdm2()
        e = m.e_tot
    elif method == "mp2":
        m = mp.MP2(mf)
        m.kernel()
        d1, d2 = m.make_rdm1(), m.make_rdm2()
        e = m.e_tot
        log("note: MP2 unrelaxed RDMs do not reproduce E(MP2) exactly; the closure is checked against the "
            "RDM energy")
        h1 = C.T @ mf.get_hcore() @ C
        eri = ao2mo.restore(1, ao2mo.kernel(mol, C), n)
        e = float(np.einsum("pq,pq", h1, d1) + 0.5 * np.einsum("pqrs,pqrs", eri, d2) + mol.energy_nuc())
    elif method == "casscf":
        m = mcscf.CASSCF(mf, ncas, nelecas)
        m.conv_tol = 1e-10
        m.kernel()
        d1, d2 = mcscf.addons.make_rdm12(m)
        C = m.mo_coeff
        e = m.e_tot
    else:
        raise ValueError("method: fci, ccsd, mp2 or casscf")
    r = iqa(mol, orbitals=C, rdm1=d1, rdm2=d2, e_ref=e, partition=partition, level=level,
            method=f"{method.upper()} (spin-traced RDMs)", log=log)
    return r, e


def format_table(res):
    """Plain-text report of an IQA result (Hartree and kcal/mol for interactions)."""
    H2K = 627.5094740631
    lines = [f"IQA ({res.partition}; {res.method})",
             f"{'atom':>6} {'N':>10} {'q':>9} {'T':>14} {'L':>10} {'E_self':>16}"]
    for a, lab in enumerate(res.labels):
        lines.append(f"{lab:>6} {res.N[a]:10.5f} {res.info['Z'][a] - res.N[a]:+9.5f} {res.T[a]:14.6f} "
                     f"{res.L[a]:10.2e} {res.E_self[a]:16.8f}")
    lines.append(f"{'pair':>8} {'E_int':>14} {'kcal/mol':>10} {'V_cl':>12} {'V_xc':>12} {'DI':>8}")
    n = len(res.labels)
    for a in range(n):
        for b in range(a + 1, n):
            lines.append(f"{res.labels[a] + '-' + res.labels[b]:>8} {res.E_int[a, b]:14.6f} "
                         f"{res.E_int[a, b] * H2K:10.2f} {res.Vcl[a, b]:12.6f} {res.Vxc[a, b]:12.6f} {res.DI[a, b]:8.4f}")
    lines.append(f"E_IQA = {res.E_iqa:.8f} Eh; reference {res.E_ref:.8f} Eh; closure error {res.closure_error:+.2e} Eh")
    return "\n".join(lines)


# ================================================================================ four-component (Dirac-Coulomb)
def iqa_dirac(mol, dirac, partition="becke", level="normal", log=print, checks=True):
    """IQA of a Dirac-Hartree-Fock state (Dirac-Coulomb Hamiltonian, no-pair, (SS|SS) included).

    The four-component energy E = sum_i <psi_i| c alpha.p + (beta - 1) c^2 + V_ne |psi_i> + J - K + E_nn
    is split with atomic weights w_A exactly as in the nonrelativistic case, every operator being local except
    alpha.p, whose energy density t(r) = c Re[psi_L^+ (sigma.p) psi_S + psi_S^+ (sigma.p) psi_L] is used (like
    the gradient form of the kinetic energy, any such density integrates to the same total):

        T_D^A  = int w_A t                      (kinetic-coupling energy of atom A)
        M^A    = -2 c^2 int w_A rho_S           (rest-mass term of the small components)
        V_ne^AB, V_cl^AB as before with rho = rho_L + rho_S
        V_x^AB = -sum_ij int int w_A(1) w_B(2) rho_ij(1) rho_ji(2) / r12, rho_ij = psi_i^+ psi_j (4 components)

    The relativistic self energy is E_self^A = T_D^A + M^A + V_ne^AA + V_cl^AA + V_x^AA; in the limit c -> inf
    T_D + M tends to the nonrelativistic kinetic energy of each atom (checked in the tests), and the terms add up
    to the DHF energy (closure). Partitions: 'becke' (fuzzy cells) or 'qtaim' (zero-flux basins of the
    large-component density, which coincide with those of the four-component density to within the
    relativistic change of the density gradients - small for light atoms)."""
    from catrina.aim_dimer import Spinors
    from catrina.bonding import occupied_orbitals_4c
    t_start = time.time()
    C4, occ, _ = occupied_orbitals_4c(mol, {"dirac": dirac}, None)
    sp = Spinors(mol, C4, occ)
    c = sp.c
    natm = mol.natm
    labels = [f"{mol.atom_pure_symbol(a)}{a + 1}" for a in range(natm)]
    grid = MolecularGrid(mol, level)
    W = grid.weights
    ng = len(grid)
    nk = C4.shape[1]
    psi = np.empty((ng, 4, nk), complex)
    dpsi = np.empty((3, ng, 4, nk), complex)
    for i0 in range(0, ng, 2000):
        v = sp.values(grid.coords[i0:i0 + 2000], 1)
        psi[i0:i0 + 2000] = v[(0, 0, 0)]
        for x, key in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
            dpsi[x, i0:i0 + 2000] = v[key]
    rho_L = np.einsum("gck,gck->g", psi[:, :2].conj(), psi[:, :2]).real
    rho_S = np.einsum("gck,gck->g", psi[:, 2:].conj(), psi[:, 2:]).real
    rho = rho_L + rho_S

    # sigma . p = -i sigma . grad;  (sigma.grad f)_up = dz f_up + (dx - i dy) f_dn,  _dn = (dx + i dy) f_up - dz f_dn
    def sdot(c0, c1):
        up = dpsi[2][:, c0] + dpsi[0][:, c1] - 1j * dpsi[1][:, c1]
        dn = dpsi[0][:, c0] + 1j * dpsi[1][:, c0] - dpsi[2][:, c1]
        return -1j * up, -1j * dn
    pS_up, pS_dn = sdot(2, 3)                                # sigma.p psi_S
    pL_up, pL_dn = sdot(0, 1)                                # sigma.p psi_L
    t = c * np.real(np.einsum("gk,gk->g", psi[:, 0].conj(), pS_up) + np.einsum("gk,gk->g", psi[:, 1].conj(), pS_dn)
                    + np.einsum("gk,gk->g", psi[:, 2].conj(), pL_up) + np.einsum("gk,gk->g", psi[:, 3].conj(), pL_dn))
    del dpsi
    if partition == "becke":
        Wat, pinfo = grid.cell.copy(), {"note": "Becke cells (k = 3, no size adjustment)"}
    elif partition == "qtaim":
        n = mol.nao_nr()
        D4 = (C4 * occ) @ C4.conj().T
        dmL = np.real(D4[:n, :n] + D4[n:2 * n, n:2 * n])
        Wat, pinfo = qtaim_weights(mol, dmL, grid, log=log)
        pinfo["note"] = "zero-flux basins of the large-component density"
    else:
        raise ValueError("partition: 'qtaim' or 'becke'")
    Z = np.array([mol.atom_charge(a) for a in range(natm)], float)
    N = Wat.T @ (W * rho)
    TD = Wat.T @ (W * t)
    Mrest = -2 * c * c * (Wat.T @ (W * rho_S))
    vnuc = np.array([_nuclear_potential(mol, grid.coords, b) for b in range(natm)])
    Vne = np.einsum("ga,bg->ab", Wat * (W * rho)[:, None], vnuc, optimize=True)
    X = mol.atom_coords()
    Vnn = np.zeros((natm, natm))
    for a in range(natm):
        for b in range(natm):
            if a != b:
                Vnn[a, b] = Z[a] * Z[b] / np.linalg.norm(X[a] - X[b])
    U = grid.potential(Wat * rho[:, None])
    Mcl = np.einsum("ga,gb->ab", Wat * (W * rho)[:, None], U, optimize=True)
    chk = {"classical_pair_asymmetry_max_abs": float(np.max(np.abs(Mcl - Mcl.T)))}
    Vcl = 0.5 * (Mcl + Mcl.T)
    Vcl[np.diag_indices(natm)] *= 0.5
    # exchange: real and imaginary parts of the spinor pair densities psi_i^+ psi_j (i <= j) as real sources
    iu = np.triu_indices(nk)
    pc = np.einsum("gci,gcj->gij", psi.conj(), psi)[:, iu[0], iu[1]]          # (g, npair) complex
    fac = np.where(iu[0] == iu[1], 1.0, 2.0)
    pairs = np.hstack([pc.real, pc.imag])
    facs = np.concatenate([fac, fac])
    Mx = np.zeros((natm, natm))
    for b in range(natm):
        u = grid.potential(Wat[:, b:b + 1] * pairs)
        Mx[:, b] -= np.einsum("ga,gp,p->a", Wat * W[:, None], pairs * u, facs, optimize=True)
    chk["exchange_pair_asymmetry_max_abs"] = float(np.max(np.abs(Mx - Mx.T)))
    Vx = 0.5 * (Mx + Mx.T)
    Vx[np.diag_indices(natm)] *= 0.5
    E_self = TD + Mrest + np.diag(Vne) + np.diag(Vcl) + np.diag(Vx)
    E_int = np.zeros((natm, natm))
    for a in range(natm):
        for b in range(natm):
            if a != b:
                E_int[a, b] = Vnn[a, b] + Vne[a, b] + Vne[b, a] + Vcl[a, b] + Vx[a, b]
    E_iqa = float(E_self.sum() + E_int[np.triu_indices(natm, 1)].sum())
    et = getattr(dirac, "energy_terms", {}) or {}
    if checks and et:
        chk["one_electron_grid_minus_scf"] = float(TD.sum() + Mrest.sum() + Vne.sum() - et.get("one_electron", np.nan))
        chk["coulomb_grid_minus_scf"] = float(0.5 * Mcl.sum() - et.get("coulomb", np.nan))
        chk["exchange_grid_minus_scf"] = float(0.5 * Mx.sum() - et.get("exchange", np.nan))
    chk["electron_count_error"] = float(N.sum() - mol.nelectron)
    e_ref = float(dirac.e_tot) if hasattr(dirac, "e_tot") else float("nan")
    info = {"Z": Z.tolist(), "grid_points": ng, "grid_level": level, "partition_info": pinfo,
            "kinetic_coupling": TD.tolist(), "rest_mass_small": Mrest.tolist(),
            "small_component_population": (Wat.T @ (W * rho_S)).tolist(), "seconds": round(time.time() - t_start, 1)}
    res = IQAResult(labels, partition, "Dirac-Hartree-Fock (Dirac-Coulomb)", N, TD + Mrest, np.zeros(natm), Vne,
                    Vnn, Vcl, Vx, E_self, E_int, E_iqa, e_ref, np.zeros((natm, natm)), Vx, chk, info)
    grid.clear()
    if log:
        log(f"IQA ({partition}, 4c DHF): E_IQA = {E_iqa:.8f} Eh, reference {e_ref:.8f} Eh, closure error "
            f"{E_iqa - e_ref:+.2e} Eh")
    return res
