"""Electron-sharing, multicenter and aromaticity indices, the source function and the quantum stress tensor
(the ingredients of next-generation QTAIM) for CATRINA's states: real closed-shell, unrestricted and generalized
two-component spinor densities.

Atomic overlap matrices (AOM). For an atomic weight function w_A (QTAIM basins from the engine, or fuzzy atoms:
Becke cells or Hirshfeld weights computed here),  (S_A)_mu,nu = int w_A phi_mu phi_nu  in the AO basis; for
spinors the matrices are spin-block diagonal. With the spin-orbital AO density D (D = blockdiag(P/2, P/2) for a
closed-shell density P) and M_A = D S_A:

    N_A = Tr M_A,   LI(A) = Tr M_A M_A,   DI(A,B) = 2 Re Tr M_A M_B        (single determinant, idempotent D)
    I_ring(A_1..A_n) = 2^(n-2) Re Tr(M_A1 M_A2 ... M_An)                      (Giambiagi et al. 2000; Bultinck 2005)
    MCI = 1/(2n) sum over the n! orderings of I_ring                         (Bultinck, Ponec & Van Damme 2005)

(2^(n-2) on spin-orbitals equals the usual 2^(n-1) on doubly occupied spatial orbitals; for n = 2, I_ring = DI/2).
PDI: mean DI of the para pairs of a six-membered ring (Poater et al. 2003). FLU (Matito, Duran & Sola 2005):
FLU = 1/n sum_bonds [ (V_B/V_A)^a (DI_AB - DI_ref)/DI_ref ]^2, V_A = sum_B DI_AB, a = +1 if V_B > V_A else -1.
HOMA (Kruszewski & Krygowski 1972; Krygowski 1993): 1 - (1/n) sum alpha_XY (R_opt,XY - R_i)^2.

Source function (Bader & Gatti 1998):  SF_A(r0) = -1/(4 pi) int w_A(r) lap rho(r) / |r - r0| dr,  sum_A SF_A = rho(r0).

Stress tensor (Bader 1980), sigma_ij(r) = 1/4 [(d_i d_j + d'_i d'_j) - (d_i d'_j + d'_i d_j)] gamma(r, r')|_{r'=r}, whose
trace is the potential energy density V(r) = 1/4 lap rho - 2G. Next-generation QTAIM descriptors at a bond
critical point (Jenkins and co-workers): the stress-tensor eigenvalues, the stiffness S_sigma = |l1|/|l3| and
the stress ellipticity e_sigma = |l1|/|l2| - 1 (eigenvalues ordered l1 <= l2 <= l3).
"""
from __future__ import annotations

import itertools

import numpy as np

HOMA_PARAMETERS = {            # alpha (A^-2), R_opt (A); Krygowski, J. Chem. Inf. Comput. Sci. 33, 70 (1993)
    ("C", "C"): (257.7, 1.388), ("C", "N"): (93.52, 1.334), ("N", "N"): (130.33, 1.309),
    ("C", "O"): (157.38, 1.265), ("C", "S"): (94.09, 1.677), ("N", "O"): (57.21, 1.248),
}


# ------------------------------------------------------------------------------------------- atomic weights
def _grid(mol, level=4, extra_points=None):
    """Becke-partitioned integration grid of the molecule; extra_points add ghost centres (their own atomic
    grids), which makes integrands singular at those points (source function) accurate."""
    from pyscf import gto
    from pyscf.dft import gen_grid
    m = mol
    if extra_points is not None:
        atoms = [(mol.atom_symbol(i), mol.atom_coord(i)) for i in range(mol.natm)]
        atoms += [("ghost-H", p) for p in np.atleast_2d(extra_points)]
        m = gto.M(atom=atoms, basis="sto-3g", unit="Bohr", charge=mol.charge + len(np.atleast_2d(extra_points)) * 0,
                  spin=None, verbose=0)
    g = gen_grid.Grids(m)
    g.level = level
    g.build()
    return g.coords, g.weights


def becke_weights(mol, coords, k=3):
    """Becke cell functions of the atoms at the points (no atomic-size adjustment)."""
    X = mol.atom_coords()
    d = np.linalg.norm(coords[:, None, :] - X[None, :, :], axis=2)      # (g, A)
    P = np.ones((len(coords), mol.natm))
    for a in range(mol.natm):
        for b in range(mol.natm):
            if a == b:
                continue
            mu = (d[:, a] - d[:, b]) / np.linalg.norm(X[a] - X[b])
            for _ in range(k):
                mu = 1.5 * mu - 0.5 * mu ** 3
            P[:, a] *= 0.5 * (1 - mu)
    return P / P.sum(axis=1, keepdims=True)


def hirshfeld_weights(mol, coords):
    from catrina.engine import density_descriptors as dd
    return dd.hirshfeld_weights(mol, coords, deriv=False)[0].T


def fuzzy_aoms(mol, partition="becke", level=4, spinor=False):
    """Atomic overlap matrices S_A (AO basis; spin-block diagonal when spinor=True) of fuzzy atoms."""
    from pyscf.dft import numint
    coords, w = _grid(mol, level)
    W = becke_weights(mol, coords) if partition == "becke" else hirshfeld_weights(mol, coords)
    ao = numint.eval_ao(mol, coords)
    out = []
    for a in range(mol.natm):
        S = (ao * (w * W[:, a])[:, None]).T @ ao
        if spinor:
            n = S.shape[0]
            Z = np.zeros((2 * n, 2 * n))
            Z[:n, :n] = S; Z[n:, n:] = S
            S = Z
        out.append(S)
    return out


def _so(dm, nao):
    dm = np.asarray(dm)
    if dm.ndim == 3:
        D = np.zeros((2 * nao, 2 * nao), dtype=dm.dtype)
        D[:nao, :nao] = dm[0]; D[nao:, nao:] = dm[1]
        return D
    if dm.shape[0] == 2 * nao:
        return dm
    D = np.zeros((2 * nao, 2 * nao), dtype=dm.dtype)
    D[:nao, :nao] = dm / 2; D[nao:, nao:] = dm / 2
    return D


# ------------------------------------------------------------------------------------------- indices
class SharingIndices:
    """LI, DI and multicenter indices from AOMs (AO basis) and a single-determinant density."""

    def __init__(self, mol, dm, aoms):
        n = mol.nao_nr()
        self.D = _so(dm, n)
        S = [np.asarray(s) for s in aoms]
        if S[0].shape[0] == n:
            S = [np.kron(np.eye(2), s) for s in S]
        self.M = [self.D @ s for s in S]
        self.natm = len(S)

    def populations(self):
        return np.array([np.real(np.trace(M)) for M in self.M])

    def li(self):
        return np.array([np.real(np.trace(M @ M)) for M in self.M])

    def di(self):
        n = self.natm
        out = np.zeros((n, n))
        for a in range(n):
            for b in range(a + 1, n):
                out[a, b] = out[b, a] = 2 * np.real(np.trace(self.M[a] @ self.M[b]))
        return out

    def iring(self, ring):
        P = self.M[ring[0]]
        for a in ring[1:]:
            P = P @ self.M[a]
        return 2.0 ** (len(ring) - 2) * float(np.real(np.trace(P)))

    def mci(self, ring):
        """(1/2n) sum over all n! orderings; the cyclic rotations are equal, so (n-1)! orderings with the first
        atom fixed are evaluated and multiplied by n."""
        n = len(ring)
        first, rest = ring[0], list(ring[1:])
        tot = sum(self.iring([first] + list(p)) for p in itertools.permutations(rest))
        return n * tot / (2 * n)

    def pdi(self, ring6):
        if len(ring6) != 6:
            raise ValueError("PDI is defined for six-membered rings")
        D = self.di()
        return float(np.mean([D[ring6[k], ring6[k + 3]] for k in range(3)]))

    def flu(self, ring, di_ref):
        """di_ref: dict {(sym_a, sym_b): reference DI} (same partition and method), e.g. benzene C-C."""
        raise_ = None
        D = self.di()
        V = D.sum(axis=1)
        n = len(ring)
        s = 0.0
        for k in range(n):
            a, b = ring[k], ring[(k + 1) % n]
            ref = di_ref.get(self._key(a, b))
            if ref is None:
                raise_ = self._key(a, b)
                break
            al = 1.0 if V[b] > V[a] else -1.0
            s += ((V[b] / V[a]) ** al * (D[a, b] - ref) / ref) ** 2
        if raise_ is not None:
            raise KeyError(f"no FLU reference DI for bond {raise_}")
        return s / n

    def _key(self, a, b):
        return tuple(sorted((self.symbols[a], self.symbols[b]))) if hasattr(self, "symbols") else (a, b)


def sharing_indices(mol, dm, aoms):
    s = SharingIndices(mol, dm, aoms)
    s.symbols = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    return s


def homa(mol, ring):
    """HOMA of a ring (atom indices in order) from the geometry."""
    from pyscf.data.nist import BOHR
    X = mol.atom_coords() * BOHR
    n = len(ring)
    s = 0.0
    for k in range(n):
        a, b = ring[k], ring[(k + 1) % n]
        key = tuple(sorted((mol.atom_pure_symbol(a), mol.atom_pure_symbol(b))))
        if key not in HOMA_PARAMETERS:
            raise KeyError(f"no HOMA parameters for {key}")
        al, ropt = HOMA_PARAMETERS[key]
        s += al * (ropt - np.linalg.norm(X[a] - X[b])) ** 2
    return 1.0 - s / n


# ------------------------------------------------------------------------------------------- local functions
def _scalar_density_matrix(mol, dm):
    """Real spin-summed AO density (n x n) for gamma(r, r') of a closed-shell, UHF or GHF density."""
    n = mol.nao_nr()
    dm = np.asarray(dm)
    if dm.ndim == 3:
        return np.real(dm[0] + dm[1])
    if dm.shape[0] == 2 * n:
        return np.real(dm[:n, :n] + dm[n:, n:])
    return np.real(dm)


def laplacian_rho(mol, dm, coords):
    from pyscf.dft import numint
    P = _scalar_density_matrix(mol, dm)
    ao = numint.eval_ao(mol, coords, deriv=2)
    phi, d1 = ao[0], ao[1:4]
    lap = ao[4] + ao[7] + ao[9]                                # xx, yy, zz
    Pp = phi @ P
    return 2 * np.einsum("gi,gi->g", Pp, lap) + 2 * sum(np.einsum("gi,gi->g", d1[k] @ P, d1[k]) for k in range(3))


def source_function(mol, dm, r0, partition="becke", level=5):
    """Atomic source contributions SF_A(r0) (fuzzy atoms) and rho(r0); sum_A SF_A = rho(r0) up to quadrature."""
    from pyscf.dft import numint
    r0 = np.asarray(r0, float)
    coords, w = _grid(mol, level, extra_points=r0)
    W = becke_weights(mol, coords) if partition == "becke" else hirshfeld_weights(mol, coords)
    L = laplacian_rho(mol, dm, coords)
    dist = np.linalg.norm(coords - r0, axis=1)
    ok = dist > 1e-12
    f = np.zeros_like(L)
    f[ok] = -L[ok] / (4 * np.pi * dist[ok]) * w[ok]
    SF = np.array([np.sum(f * W[:, a]) for a in range(mol.natm)])
    P = _scalar_density_matrix(mol, dm)
    ao0 = numint.eval_ao(mol, r0[None, :])
    rho = float(np.einsum("gi,ij,gj->g", ao0, P, ao0, optimize=True)[0])
    return SF, rho


def stress_tensor(mol, dm, coords):
    """Quantum stress tensor sigma(r) (n_points, 3, 3) of the spin-summed density; Tr sigma = V(r)."""
    from pyscf.dft import numint
    P = _scalar_density_matrix(mol, dm)
    ao = numint.eval_ao(mol, np.atleast_2d(coords), deriv=2)
    phi, d1 = ao[0], ao[1:4]
    idx = {(0, 0): 4, (0, 1): 5, (0, 2): 6, (1, 1): 7, (1, 2): 8, (2, 2): 9}
    out = np.zeros((phi.shape[0], 3, 3))
    Pp = phi @ P
    for i in range(3):
        for j in range(i, 3):
            dij = ao[idx[(i, j)]]
            t = 2 * np.einsum("gi,gi->g", Pp, dij) - 2 * np.einsum("gi,gi->g", d1[i] @ P, d1[j])
            out[:, i, j] = out[:, j, i] = 0.25 * t
    return out


def ng_qtaim_descriptors(mol, dm, point):
    """Stress-tensor eigenvalues, eigenvectors, stiffness and ellipticity at a point (normally a BCP)."""
    s = stress_tensor(mol, dm, np.asarray(point, float)[None, :])[0]
    w, v = np.linalg.eigh(s)
    return {"eigenvalues": w, "eigenvectors": v, "stiffness": float(abs(w[0]) / abs(w[2])),
            "ellipticity": float(abs(w[0]) / abs(w[1]) - 1.0), "trace_V": float(np.trace(s))}
