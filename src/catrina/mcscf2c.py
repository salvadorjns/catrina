"""CASSCF, RASSCF and GASSCF for CATRINA's own generalized (two-component) spinor states: NR, DKH, sfX2C,
X2C-1e (spin-orbit), ZORA, SNSO and Fermi/Uehling nuclei, from the GHF reference of catrina.scf_native.

The wave function is a Kramers-unrestricted GAS-CI expansion (catrina.engine.gasci; Olsen 2000, Fleig,
Olsen & Visscher 2003) in an active spinor space, with inactive (doubly... i.e. fully occupied) spinors folded
in. The orbitals are optimized with the quasi-Newton driver and the generalized orbital gradient of
catrina.engine.mcscf4c,
    G = (gamma h - h gamma)^T - W + V,  W_pa = sum (aq|rs) Gamma_pqrs,  V_bq = sum (pb|rs) Gamma_pqrs,
with the two-component one-electron operator and the Coulomb interaction (pivoted Cholesky vectors, threshold
1e-12). Non-redundant rotations: inactive-active, inactive-virtual, active-virtual and, for RAS/GAS, the
rotations between different active subspaces (rotations within one subspace leave the energy invariant).

GAS specification ``spaces``: list of (n_spinors, min_accumulated_electrons, max_accumulated_electrons) over the
active spinors, in orbital order. RAS(n1, n2, n3; max_holes, max_particles) is
[(n1, ne1 - max_holes, ne1), (n2, ..., ...), (n3, nact_el, nact_el)] with cumulative bounds (see ``ras_spaces``).
"""
from __future__ import annotations

import numpy as np

from catrina.engine import correlated as _c
from catrina.engine import gasci
from catrina.engine.mcscf4c import CASSCF4c


def ras_spaces(n1, n2, n3, nel, max_holes, max_particles):
    """GAS bounds of a RAS(n1, n2, n3) expansion with nel active electrons (RAS1 initially full)."""
    ne1 = min(n1, nel)
    return [(n1, max(0, ne1 - max_holes), ne1),
            (n2, max(0, nel - max_particles), nel),
            (n3, nel, nel)]


class GASSCF(CASSCF4c):
    def __init__(self, mol, ncore, ncas, necas, spaces=None, hamiltonian="nr", nroots=1, weights=None,
                 scf=None, nuclear_model=None, cd_tau=1e-12, conv=1e-11, log=print):
        from catrina import integrals_lowrank as lr
        from catrina.scf_native import NativeSCF, one_electron
        self.mol, self.log = mol, log
        if scf is None:
            s = NativeSCF(mol, "ghf", hamiltonian, conv=conv, nuclear_model=nuclear_model)
            res = s.kernel()
            if not res.converged:
                raise RuntimeError("GHF reference did not converge")
        else:
            s, res = scf
        self.scf_result = res
        self.Cp = np.asarray(res.mo_coeff, complex)
        self.Cn = np.zeros((self.Cp.shape[0], 0), complex)
        self.ep = False
        self.eps = np.asarray(res.mo_energy, float)
        self.nelec = mol.nelectron
        self.nf, self.ni, self.na, self.nea = 0, int(ncore), int(ncas), int(necas)
        self.nocc = self.ni + self.na
        if self.ni + self.nea != self.nelec:
            raise ValueError("inactive + active electrons must equal the electron number")
        self.spaces = [(self.na, self.nea, self.nea)] if spaces is None else [tuple(map(int, x)) for x in spaces]
        if sum(x[0] for x in self.spaces) != self.na:
            raise ValueError("GAS spaces must cover the active spinors")
        self.nroots = int(nroots)
        w = np.ones(self.nroots) if weights is None else np.asarray(weights, float)
        self.w = w / w.sum()
        self.h2c, _ = one_electron(mol, hamiltonian, True, nuclear_model)
        self.L, _ = lr.cholesky_eri(mol, cd_tau)
        self.n = mol.nao_nr()
        self.enuc = float(mol.energy_nuc())

    def _B(self, X, Y):
        n = self.n
        B = np.einsum("pi,Ppq,qj->Pij", X[:n].conj(), self.L, Y[:n], optimize=True)
        return B + np.einsum("pi,Ppq,qj->Pij", X[n:].conj(), self.L, Y[n:], optimize=True)

    def evaluate(self, Cp, Cn, gradient=True, guess=None):
        CO = Cp[:, : self.nocc]
        Y = np.einsum("Paq,Prs->aqrs", self._B(Cp, CO), self._B(CO, CO), optimize=True)
        eriO = Y[: self.nocc]
        hOO = CO.conj().T @ self.h2c @ CO
        H = _c.SpinorHamiltonian(hOO, eriO, self.nelec, self.enuc)
        Hc = H.fold_core(self.ni)
        ci = gasci.GASCI(Hc.h, Hc.eri, Hc.nelec, self.spaces, ecore=Hc.ecore)
        e, X = ci.kernel(nroots=self.nroots, guess=guess)
        roots = []
        g1 = np.zeros((self.nocc, self.nocc), complex)
        g2 = np.zeros((self.nocc,) * 4, complex)
        for k in range(self.nroots):
            d1a, d2a = ci.make_rdm12(k)
            d1, d2 = _c.embed(np.asarray(d1a, complex), np.asarray(d2a, complex), self.ni, self.nocc)
            roots.append({"e_total": float(e[k]), "dm1": d1, "dm2": d2,
                          "largest_ci_weight": float(np.max(np.abs(X[:, k]) ** 2))})
            g1 += self.w[k] * d1
            g2 += self.w[k] * d2
        out = {"E": float(np.dot(self.w, e[: self.nroots])), "roots": roots, "dm1": g1, "dm2": g2,
               "ci_vectors": X, "H": H, "ndet": ci.ndet}
        if not gradient:
            return out
        nall = Cp.shape[1]
        hAO = Cp.conj().T @ self.h2c @ CO
        G = np.zeros((nall, nall), complex)
        o = slice(0, self.nocc)
        G[:, o] += (g1 @ hAO.conj().T).T
        G[o, :] -= (hAO @ g1).T
        G[o, :] -= np.einsum("aqrs,pqrs->pa", Y, g2, optimize=True)
        G[:, o] += np.einsum("bpsr,pqrs->bq", Y.conj(), g2, optimize=True)
        out["G"] = G
        return out

    def _pairs(self):
        el, ep = super()._pairs()
        if len(self.spaces) > 1:
            bounds, off = [], self.ni
            for n_, _, _ in self.spaces:
                bounds.append(range(off, off + n_)); off += n_
            for a in range(len(bounds)):
                for b in range(a + 1, len(bounds)):
                    for q in bounds[a]:
                        for p in bounds[b]:
                            el.append((p, q))
        return el, ep

    def energy_at(self, kappa_vec):
        """Energy after the rotation exp(kappa) (for finite-difference checks of the gradient)."""
        import scipy.linalg
        el, ep = self._pairs()
        K = self._kappa(kappa_vec, el + ep, self.Cp.shape[1])
        C = self.Cp @ scipy.linalg.expm(K)
        return self.evaluate(C, self.Cn, gradient=False)["E"]
