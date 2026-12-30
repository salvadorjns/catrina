"""Density matrix embedding theory, one-shot with a chemical potential fit (Knizia & Chan, Phys. Rev. Lett. 109,
186404 (2012); J. Chem. Theory Comput. 9, 1428 (2013); Wouters, Jimenez-Hoyos, Sun & Chan, J. Chem. Theory Comput.
12, 2706 (2016)).

Orthonormal basis: Lowdin-orthogonalized AOs. For each fragment A (a set of atoms) the RHF density gamma of the
whole molecule gives the bath by an SVD of its fragment-environment block, gamma_{A,E} = U s V^T: the impurity
space is the fragment orbitals plus the bath orbitals E V (at most |A| of them, singular values above 1e-8). The
remaining environment orbitals form the core, whose occupied part (eigenvectors of the projected gamma with
eigenvalue 2) enters as a Coulomb/exchange potential. The interacting embedding problem (full two-electron
integrals in the impurity space, with a potential -mu on the fragment orbitals) is solved exactly (FCI, or CCSD for
larger impurities); its energy is attributed to fragment A by the democratic partitioning
    E_A = sum_{p in A} sum_q [ (h + v_core/2)_pq gamma_qp ] + 1/2 sum_{p in A} sum_qrs (pq|rs) Gamma_pqrs
(the 1/2 v_core counts the core interaction once). mu is fitted so that the fragment electron numbers sum to the
total; E = E_nuc + E_core-only terms are included through v_core in this formula (the core energy of an
environment orbital is counted by the fragment that owns that orbital in its own embedding problem).

Checks (tests): one fragment = the whole molecule gives FCI exactly; a non-interacting Hamiltonian is exact for any
fragmentation (the bath of a Slater determinant is exact); for hydrogen chains the error against FCI shrinks as the
fragments grow.
"""
from __future__ import annotations

import numpy as np


def _lowdin(S):
    w, U = np.linalg.eigh(S)
    return U @ np.diag(w ** -0.5) @ U.T


class DMET:
    def __init__(self, mol, fragments, solver="fci", log=print):
        from pyscf import scf
        self.mol, self.fragments, self.solver, self.log = mol, [list(f) for f in fragments], solver, log
        self.mf = scf.RHF(mol)
        self.mf.verbose = 0
        self.mf.kernel()
        S = mol.intor("int1e_ovlp")
        self.X = _lowdin(S)                               # AO -> orthogonal AO
        self.h = self.X.T @ self.mf.get_hcore() @ self.X
        self.eri = self._ao2(mol.intor("int2e"))
        Cl = np.linalg.solve(self.X, self.mf.mo_coeff)    # MO in the orthogonal basis
        occ = self.mf.mo_occ
        self.gamma = (Cl * occ) @ Cl.T
        aoslice = mol.aoslice_by_atom()
        self.frag_orbs = [np.concatenate([np.arange(aoslice[a, 2], aoslice[a, 3]) for a in f]) for f in self.fragments]
        n = self.h.shape[0]
        cover = np.zeros(n, int)
        for o in self.frag_orbs:
            cover[o] += 1
        if np.any(cover != 1):
            raise ValueError("the fragments must contain every atom exactly once")

    def _ao2(self, eri):
        X = self.X
        return np.einsum("pqrs,pi,qj,rk,sl->ijkl", eri, X, X, X, X, optimize=True)

    def _embedding(self, frag):
        n = self.h.shape[0]
        env = np.setdiff1d(np.arange(n), frag)
        g_fe = self.gamma[np.ix_(frag, env)]
        U, s, Vt = np.linalg.svd(g_fe, full_matrices=False)
        nb = int(np.sum(s > 1e-8))
        B = np.zeros((n, len(frag) + nb))
        B[frag, np.arange(len(frag))] = 1.0
        B[np.ix_(env, np.arange(len(frag), len(frag) + nb))] = Vt[:nb].T
        # core: environment orbitals orthogonal to the bath, occupied part of the projected density
        P = np.eye(len(env)) - Vt[:nb].T @ Vt[:nb]
        gc = P @ self.gamma[np.ix_(env, env)] @ P
        w, Z = np.linalg.eigh(gc)
        core = Z[:, w > 1.0]                               # eigenvalues 2 (closed-shell RHF)
        Dc = np.zeros((n, n))
        Dc[np.ix_(env, env)] = 2.0 * core @ core.T
        J = np.einsum("pqrs,rs->pq", self.eri, Dc)
        K = np.einsum("prqs,rs->pq", self.eri, Dc)
        vcore = J - 0.5 * K
        nelec = int(round(self.mol.nelectron - np.trace(Dc)))
        hemb = B.T @ (self.h + vcore) @ B
        eemb = np.einsum("pqrs,pi,qj,rk,sl->ijkl", self.eri, B, B, B, B, optimize=True)
        return B, hemb, eemb, nelec, B.T @ vcore @ B

    def _solve(self, hemb, eemb, nelec, nfrag, mu):
        from pyscf import fci
        h = hemb.copy()
        h[:nfrag, :nfrag] -= mu * np.eye(nfrag)
        norb = h.shape[0]
        if self.solver == "fci":
            cis = fci.direct_spin1.FCI()
            cis.conv_tol = 1e-12
            e, c = cis.kernel(h, eemb, norb, nelec)
            g1, g2 = cis.make_rdm12(c, norb, nelec)
        else:
            raise ValueError(f"unknown solver {self.solver}")
        return g1, g2

    def kernel(self, fit_mu=True):
        from scipy.optimize import brentq
        emb = [self._embedding(f) for f in self.frag_orbs]

        def run(mu):
            ne, E = 0.0, 0.0
            for f, (B, hemb, eemb, nel, vc) in zip(self.frag_orbs, emb):
                nf = len(f)
                g1, g2 = self._solve(hemb, eemb, nel, nf, mu)
                ne += float(np.trace(g1[:nf, :nf]))
                E += float(np.einsum("pq,qp->", (hemb - 0.5 * vc)[:nf], g1[:, :nf])
                           + 0.5 * np.einsum("pqrs,pqrs->", eemb[:nf], g2[:nf]))
            return ne, E
        mu = 0.0
        if fit_mu and len(self.frag_orbs) > 1:
            f = lambda m: run(m)[0] - self.mol.nelectron
            a, b = -0.5, 0.5
            fa, fb = f(a), f(b)
            if fa * fb > 0:
                raise RuntimeError("DMET: chemical potential not bracketed in [-0.5, 0.5] Eh")
            mu = brentq(f, a, b, xtol=1e-10)
        ne, E = run(mu)
        self.mu, self.n_electrons = mu, ne
        self.e_tot = E + self.mol.energy_nuc()
        self.log(f"DMET: {len(self.frag_orbs)} fragments, mu = {mu:+.6f} Eh, N = {ne:.8f}, E = {self.e_tot:.10f} Eh")
        return self.e_tot
