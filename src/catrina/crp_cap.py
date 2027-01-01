"""Exact cumulative reaction probability with complex absorbing potentials (Seideman & Miller) on a 2D grid.

N(E) = 4 Tr[ eps_r G(E)^+ eps_p G(E) ],   G(E) = (E + i eps - H)^-1,   eps = eps_r + eps_p >= 0,

with eps_r, eps_p absorbing potentials at the ends of the reactant and product valleys (Seideman & Miller,
J. Chem. Phys. 96, 4412 (1992); 97, 2499 (1992)). The Hamiltonian -1/(2 m) laplacian + V on a uniform grid of
mass-scaled coordinates (one mass), the Laplacian by central finite differences of order 8 in each direction
(banded, so one sparse LU per energy serves every column), and the trace over the grid points where eps_r > 0:
N = 4 sum_j eps_r,j |(eps_p^1/2 G eps_r^1/2)|^2 summed. Unlike catrina.crp (Numerov along one rectilinear
coordinate with separable ends) this works in any geometry, e.g. the L-shaped valleys of A + BC -> AB + C.

The absorbers are the quartic ramps eps(s) = A ((s - s0)/(s1 - s0))^4 over the last part of each valley; results
must be checked for independence of A and of the ramp length (done in the tests and the validation).
"""
from __future__ import annotations

import numpy as np

# central finite-difference coefficients of the second derivative, order 8 (offsets 0..4)
_D2 = np.array([-205.0 / 72, 8.0 / 5, -1.0 / 5, 8.0 / 315, -1.0 / 560])


def laplacian_1d(n, h):
    from scipy import sparse
    diags, offs = [], []
    for k, c in enumerate(_D2):
        if k == 0:
            diags.append(np.full(n, c)); offs.append(0)
        else:
            diags += [np.full(n - k, c), np.full(n - k, c)]
            offs += [k, -k]
    return sparse.diags(diags, offs, shape=(n, n), format="csr") / (h * h)


_C_TF = 2.62205755429212                      # Manolopoulos' constant c


def transmission_free(s, e_min, mass):
    """Manolopoulos' transmission-free absorbing potential (J. Chem. Phys. 117, 9552 (2002)) as the positive
    function eps(s) of the distance s >= 0 into the absorber (measured in the coordinate with the given mass):
    eps = E_min f(y), y = 2 delta k_min s, delta = c / (4 pi), f(y) = 4/(c - y)^2 + 4/(c + y)^2 - 8/c^2. Its length
    is s_max = c / (2 delta k_min) = 2 pi / k_min (it diverges there: the grid ends just before), and it reflects
    less than ~1 % for every kinetic energy above E_min."""
    c = _C_TF
    kmin = np.sqrt(2.0 * mass * e_min)
    delta = c / (4 * np.pi)
    y = 2 * delta * kmin * np.clip(np.asarray(s, float), 0.0, None)
    y = np.minimum(y, 0.999 * c)
    f = 4.0 / (c - y) ** 2 + 4.0 / (c + y) ** 2 - 8.0 / c ** 2
    return np.where(np.asarray(s) > 0, e_min * f, 0.0)


def transmission_free_length(e_min, mass):
    return 2 * np.pi / np.sqrt(2.0 * mass * e_min)


def quartic_ramp(s, s0, s1, A):
    """A ((s - s0)/(s1 - s0))^4 for s > s0 (0 before); s1 is the grid edge."""
    t = np.clip((s - s0) / (s1 - s0), 0.0, None)
    return A * t ** 4


class CAP2D:
    def __init__(self, V, mass, x, y, eps_r, eps_p, mask=None):
        """V, eps_r, eps_p: functions of (X, Y) (meshgrid, indexing 'ij') or arrays on the grid; mask: grid points
        kept (True) — points outside (e.g. where V is far above every energy) are dropped (Dirichlet)."""
        from scipy import sparse
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        X, Y = np.meshgrid(self.x, self.y, indexing="ij")
        ev = lambda f: f(X, Y) if callable(f) else np.asarray(f, float)              # noqa: E731
        Vg, er, ep = ev(V), ev(eps_r), ev(eps_p)
        keep = np.ones(X.shape, bool) if mask is None else np.asarray(mask, bool)
        self.keep = keep.ravel()
        hx, hy = self.x[1] - self.x[0], self.y[1] - self.y[0]
        Lx, Ly = laplacian_1d(len(self.x), hx), laplacian_1d(len(self.y), hy)
        lap = sparse.kron(Lx, sparse.identity(len(self.y))) + sparse.kron(sparse.identity(len(self.x)), Ly)
        H = -lap / (2.0 * mass) + sparse.diags(Vg.ravel())
        idx = np.flatnonzero(self.keep)
        self.H = H.tocsr()[idx][:, idx].tocsc()
        self.er, self.ep = er.ravel()[idx], ep.ravel()[idx]
        self.n = len(idx)

    def N(self, E, rank=None, tol=1e-6, seed=7):
        """N(E) = 4 ||eps_p^1/2 G eps_r^1/2||_F^2. The operator has numerical rank about the number of open
        channels (its singular values squared are the reaction eigenprobabilities, the rest decays fast), so the
        norm is taken on a randomized range (Halko, Martinsson & Tropp, SIAM Rev. 53, 217 (2011)) with one power
        iteration, enlarged geometrically (by max(16, k/2) vectors) until it changes by less than tol (relative);
        rank=-1: all columns. Growing by a fixed 16 made the cost quadratic in the rank when the absorber held
        many points (13 450 for H + CH4 on a 0.04 bohr grid: more than 10 min per energy)."""
        from scipy import sparse
        from scipy.sparse.linalg import splu
        A = (sparse.identity(self.n, format="csc") * E + 1j * sparse.diags(self.er + self.ep) - self.H).tocsc()
        lu = splu(A)
        rcols = np.flatnonzero(self.er > 0)
        sr, sp = np.sqrt(self.er[rcols]), np.sqrt(self.ep)

        def M(X):                                  # eps_p^1/2 G eps_r^1/2 on vectors over the eps_r points
            B = np.zeros((self.n, X.shape[1]), complex)
            B[rcols] = sr[:, None] * X
            return sp[:, None] * lu.solve(B)

        def MH(Y):                                 # its adjoint: A is complex symmetric, G^+ y = conj(G conj(y))
            Z = np.conj(lu.solve(np.conj(sp[:, None] * Y)))
            return sr[:, None] * Z[rcols]
        if rank == -1:
            tot = 0.0
            for c0 in range(0, len(rcols), 256):
                Xe = np.zeros((len(rcols), min(256, len(rcols) - c0)))
                Xe[c0 + np.arange(Xe.shape[1]), np.arange(Xe.shape[1])] = 1.0
                tot += float(np.sum(np.abs(M(Xe)) ** 2))
            return 4.0 * tot
        rng = np.random.default_rng(seed)
        k = int(rank or 16)
        Om = rng.standard_normal((len(rcols), k)) + 1j * rng.standard_normal((len(rcols), k))
        old = None
        kmax = max(16, min(len(rcols), int(1.5e9 / (self.n * 16 * 4))))   # about 1.5 GB of work vectors
        while True:
            Y = M(Om)
            Y = M(MH(Y))                           # one power iteration
            Qm, _ = np.linalg.qr(Y)
            val = float(np.sum(np.abs(MH(Qm)) ** 2))
            if rank is not None or (old is not None and abs(val - old) <= tol * max(val, 1e-300)) \
                    or k >= len(rcols):
                return 4.0 * val
            if k >= kmax:
                import warnings
                warnings.warn(f"crp_cap.N: rank {k} reached the memory limit before converging at E = {E} "
                              "(overlapping absorbers or a dissociative region below the energy?)")
                return 4.0 * val
            old = val
            dk = min(max(16, k // 2), len(rcols) - k, max(kmax - k, 1))
            more = rng.standard_normal((len(rcols), dk)) + 1j * rng.standard_normal((len(rcols), dk))
            Om = np.hstack([Om, more])
            k += dk

    def thermal_numerator(self, T_list, energies, kb=3.166811563e-6, e_ref=None):
        """K(T) = integral N(E) exp(-beta E) dE on the given energy grid (trapezoid)."""
        E = np.asarray(energies, float)
        Nv = np.array([self.N(e) for e in E])
        out = {}
        for T in T_list:
            beta = 1.0 / (kb * T)
            out[float(T)] = float(np.trapezoid(Nv * np.exp(-beta * E), E))
        return out, E, Nv
