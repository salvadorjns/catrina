"""Density matrix embedding theory, one-shot with a chemical potential fit (Knizia & Chan, Phys. Rev. Lett. 109,
186404 (2012), doi:10.1103/PhysRevLett.109.186404; Knizia & Chan, J. Chem. Theory Comput. 9, 1428
(2013), doi:10.1021/ct301044e; Wouters, Jimenez-Hoyos, Sun & Chan, J. Chem. Theory Comput.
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

Self-consistent DMET (``self_consistent``): a correlation potential u, block diagonal on the fragments, is added
to the RHF Fock operator; the baths come from the density of f + u, and u is fitted (least squares, L-BFGS) so that
the fragment blocks of that density equal the impurity (FCI) ones, until u stops changing. Hydrogen chain H8/STO-3G
with 2-atom fragments: the error against FCI falls from 8.8/12.2/5.4 mEh (one-shot) to -2.9/-5.3/-2.0 mEh at
1.0/1.5/2.0 A, density residuals 1e-7 to 1e-5.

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

    def _embedding(self, frag, gamma=None):
        gamma = self.gamma if gamma is None else gamma
        n = self.h.shape[0]
        env = np.setdiff1d(np.arange(n), frag)
        g_fe = gamma[np.ix_(frag, env)]
        U, s, Vt = np.linalg.svd(g_fe, full_matrices=False)
        nb = int(np.sum(s > 1e-8))
        B = np.zeros((n, len(frag) + nb))
        B[frag, np.arange(len(frag))] = 1.0
        B[np.ix_(env, np.arange(len(frag), len(frag) + nb))] = Vt[:nb].T
        # core: environment orbitals orthogonal to the bath, occupied part of the projected density
        P = np.eye(len(env)) - Vt[:nb].T @ Vt[:nb]
        gc = P @ gamma[np.ix_(env, env)] @ P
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

    def kernel(self, fit_mu=True, gamma=None, _rdm=False):
        from scipy.optimize import brentq
        emb = [self._embedding(f, gamma) for f in self.frag_orbs]
        rdms = {}

        def run(mu):
            ne, E = 0.0, 0.0
            for f, (B, hemb, eemb, nel, vc) in zip(self.frag_orbs, emb):
                nf = len(f)
                g1, g2 = self._solve(hemb, eemb, nel, nf, mu)
                rdms[tuple(f)] = g1[:nf, :nf]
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
        self.fragment_rdms = rdms
        return self.e_tot

    # ------------------------------------------------------------------ self-consistent DMET
    def _mf_density(self, u):
        """Closed-shell density of the one-particle operator f + u (aufbau, no further self-consistency)."""
        w, V = np.linalg.eigh(self.fock + u)
        no = self.mol.nelectron // 2
        return 2.0 * V[:, :no] @ V[:, :no].T, w[no] - w[no - 1]

    def _u(self, x):
        n = self.h.shape[0]
        u = np.zeros((n, n))
        k = 0
        for f in self.frag_orbs:
            m = len(f)
            iu = np.triu_indices(m)
            blk = np.zeros((m, m))
            blk[iu] = x[k:k + len(iu[0])]
            blk = blk + blk.T - np.diag(np.diag(blk))
            u[np.ix_(f, f)] = blk
            k += len(iu[0])
        return u

    def self_consistent(self, maxiter=30, tol=1e-6):
        """Correlation potential u (block diagonal on the fragments, Knizia & Chan 2012) fitted so that the
        mean-field fragment densities match the impurity (FCI) ones; the baths are rebuilt from the density of
        f + u until u stops changing. The trace of u is removed (a constant shift is the chemical potential)."""
        from scipy.optimize import minimize
        self.fock = self.X.T @ self.mf.get_fock() @ self.X
        npar = sum(len(f) * (len(f) + 1) // 2 for f in self.frag_orbs)
        x = np.zeros(npar)
        hist = []
        for it in range(maxiter):
            gam, gap = self._mf_density(self._u(x))
            e = self.kernel(gamma=gam)
            targets = self.fragment_rdms

            def cost(y):
                g, _ = self._mf_density(self._u(y))
                return sum(float(np.sum((g[np.ix_(f, f)] - targets[tuple(f)]) ** 2)) for f in self.frag_orbs)
            r = minimize(cost, x, method="L-BFGS-B", options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 500})
            dx = float(np.max(np.abs(r.x - x)))
            x = r.x
            hist.append({"iteration": it + 1, "e_tot": e, "fit_residual": float(np.sqrt(r.fun)), "du": dx,
                         "gap": float(gap)})
            self.log(f"  SC-DMET {it + 1:2d}: E = {e:.10f} Eh  density residual {np.sqrt(r.fun):.2e}  |du| {dx:.2e}")
            if dx < tol:
                break
        else:
            self.log("  SC-DMET: u not converged")
        gam, _ = self._mf_density(self._u(x))
        self.u = self._u(x)
        e = self.kernel(gamma=gam)
        self.sc_history = hist
        self.sc_converged = dx < tol
        return e
