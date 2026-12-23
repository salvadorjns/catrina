"""Frozen-density embedding (Wesolowski & Warshel, J. Phys. Chem. 97, 8050 (1993)) for CATRINA's own SCF.

Subsystem A (the SCF) moves in the field of a frozen electron density rho_B with nuclei Z_B:

    E_int[rho_A] = int rho_A v_nuc,B + int rho_B v_nuc,A + J[rho_A, rho_B] + E_nn(A,B)
                   + E_xc^nad[rho_A, rho_B] + T_s^nad[rho_A, rho_B],
    X^nad = X[rho_A + rho_B] - X[rho_A] - X[rho_B],
    v_emb(r) = v_nuc,B + v_J[rho_B] + dE_xc^nad/drho_A + dT_s^nad/drho_A,

with LDA or GGA nonadditive functionals (libxc through PySCF's evaluator): exchange-correlation e.g. "lda,vwn" or
"pbe", kinetic "lda_k_tf" (Thomas-Fermi) or the GGA "gga_k_lc94" (PW91k, Lembarki & Chermette, Phys. Rev. A 50,
5328 (1994); the usual choice for FDE, Gotz, Beyhan & Visscher, J. Chem. Theory Comput. 5, 3161 (2009)). For a
GGA the potential contains the gradient term  int [v_rho phi_m phi_n + 2 v_sigma grad(rho) . grad(phi_m phi_n)].
Integrals over the supermolecular Becke grid; Coulomb terms analytic (libcint). Used through
NativeSCF(environment=...): the callable returns (E_int without the P-independent constants, v_emb);
``constant()`` gives the rest so that E_A + E_B + E_int is the total energy of the supersystem at this level.

freeze_and_thaw() relaxes both densities alternately (Wesolowski & Weber, Chem. Phys. Lett. 248, 71 (1996)), so
mutual polarization is included; charge transfer between the subsystems is not (each keeps its electron count).
Limits: the nonadditive kinetic functional is approximate (TF, PW91k), which fails for strongly overlapping
densities (covalent bonds between subsystems); closed- and open-shell nonrelativistic or scalar-relativistic
subsystems through the spin-summed density only.
"""
from __future__ import annotations

import numpy as np


class FrozenDensityEmbedding:
    def __init__(self, molA, molB, dmB, xc="lda,vwn", kinetic="lda_k_tf", grid_level=4):
        from pyscf import gto
        from pyscf.dft import gen_grid, numint
        from pyscf.scf import jk as _jk
        self.molA, self.molB, self.xc, self.kin = molA, molB, xc, kinetic
        self.dmB = np.asarray(dmB)
        sup = gto.conc_mol(molA, molB)
        g = gen_grid.Grids(sup)
        g.level = grid_level
        g.build()
        self.coords, self.w = g.coords, g.weights
        self._ni = numint.NumInt()
        self.gga = any(name and self._ni._xc_type(name) != "LDA" for name in (xc, kinetic))
        if any(name and self._ni._xc_type(name) not in ("LDA", "GGA") for name in (xc, kinetic)):
            raise NotImplementedError("FDE nonadditive functionals: LDA or GGA")
        self.aoA1 = numint.eval_ao(molA, self.coords, deriv=1)
        self.aoA = self.aoA1[0]
        aoB = numint.eval_ao(molB, self.coords, deriv=1 if self.gga else 0)
        self.rhoB = numint.eval_rho(molB, aoB, self.dmB, xctype="GGA" if self.gga else "LDA")
        # electrostatics of B acting on A (nuclei and the frozen electrons)
        V = np.zeros((molA.nao_nr(),) * 2)
        for b in range(molB.natm):
            with molA.with_rinv_origin(molB.atom_coord(b)):
                V -= molB.atom_charge(b) * molA.intor("int1e_rinv")
        J = _jk.get_jk((molA, molA, molB, molB), self.dmB, scripts="ijkl,lk->ij", intor="int2e")
        self.v_el = V + J
        self.e_constant = self.constant()

    def _f(self, name, rho):
        """energy density per particle and the potential in PySCF's 'eff' form (LDA: v_rho; GGA: (v_rho,
        2 v_sigma grad rho)), evaluated with the functional's own type on a rho array of the embedding type."""
        t = self._ni._xc_type(name)
        if t == "LDA":
            r = rho[0] if rho.ndim == 2 else rho
            exc, vxc = self._ni.eval_xc_eff(name, r, deriv=1, xctype="LDA")[:2]
            v = vxc[0] if vxc.ndim == 2 else vxc
            if rho.ndim == 2:
                full = np.zeros_like(rho)
                full[0] = v
                return exc, full
            return exc, v
        exc, vxc = self._ni.eval_xc_eff(name, rho, deriv=1, xctype="GGA")[:2]
        return exc, vxc

    def constant(self):
        """P-independent part of E_int: rho_B in the nuclei of A, nucleus-nucleus repulsion A-B."""
        mA, mB = self.molA, self.molB
        e = 0.0
        for a in range(mA.natm):
            with mB.with_rinv_origin(mA.atom_coord(a)):
                e -= mA.atom_charge(a) * float(np.einsum("ij,ji", mB.intor("int1e_rinv"), self.dmB))
            for b in range(mB.natm):
                e += mA.atom_charge(a) * mB.atom_charge(b) / np.linalg.norm(mA.atom_coord(a) - mB.atom_coord(b))
        return e

    def nonadditive(self, rhoA):
        """E^nad (xc + kinetic) and v^nad = dE^nad/drho_A on the grid."""
        e, v = 0.0, np.zeros_like(rhoA)
        rB = self.rhoB
        d0 = (lambda r: r[0]) if rhoA.ndim == 2 else (lambda r: r)
        for name in (self.xc, self.kin):
            if not name:
                continue
            eT, vT = self._f(name, rhoA + rB)
            eA, vA = self._f(name, rhoA)
            eB, _ = self._f(name, rB)
            e += float(np.sum(self.w * (eT * d0(rhoA + rB) - eA * d0(rhoA) - eB * d0(rB))))
            v += vT - vA
        return e, v

    def __call__(self, P):
        from pyscf.dft import numint
        if self.gga:
            rhoA = numint.eval_rho(self.molA, self.aoA1, P, xctype="GGA")
            e_nad, v_nad = self.nonadditive(rhoA)
            wv = self.w * v_nad
            wv[0] *= 0.5
            aow = np.einsum("xgi,xg->gi", self.aoA1[:4], wv, optimize=True)
            Vnad = self.aoA.T @ aow
            Vnad = Vnad + Vnad.T
        else:
            rhoA = numint.eval_rho(self.molA, self.aoA, P)
            e_nad, v_nad = self.nonadditive(rhoA)
            Vnad = (self.aoA * (self.w * v_nad)[:, None]).T @ self.aoA
        # the whole interaction energy E_int[rho_A, rho_B]: the P-independent part (the environment's density in
        # the nuclei of A and the nucleus-nucleus repulsion) included, so that E_A + E_int is the energy of A in
        # the environment (without it, SbH3 next to a water molecule came out 0.86 Eh above the free molecule)
        e = float(np.einsum("ij,ji", self.v_el, P)) + e_nad + self.e_constant
        return e, self.v_el + Vnad


def freeze_and_thaw(molA, molB, method="rks", xc="pbe", fde_xc=None, kinetic="gga_k_lc94", hamiltonian="nr",
                    cycles=20, tol=1e-7, grid_level=4, conv=1e-10, log=print):
    """Freeze-and-thaw FDE: alternate SCF of A in the field of the frozen B and of B in the field of the frozen A
    until the total energy changes by less than ``tol``. The nonadditive xc functional defaults to the subsystem
    functional ``xc`` (or LDA for Hartree-Fock subsystems). Returns the total energy of the supersystem
    E_A[rho_A] + E_B[rho_B] + E_int[rho_A, rho_B], both density matrices and the history."""
    from catrina.scf_native import NativeSCF
    fde_xc = fde_xc if fde_xc is not None else (xc if method in ("rks", "uks") else "lda,vwn")

    def scf(mol, env=None, dm0=None):
        s = NativeSCF(mol, method, hamiltonian, xc=xc if method in ("rks", "uks") else None, conv=conv,
                      environment=env, log=lambda m: None)
        r = s.kernel(dm0)
        P = np.asarray(r.dm)
        P = P[0] + P[1] if P.ndim == 3 else P
        return s, r, P

    _, rA, PA = scf(molA)
    _, rB, PB = scf(molB)
    hist, e_old = [], None
    dmA0, dmB0 = rA.dm, rB.dm
    for it in range(1, cycles + 1):
        embA = FrozenDensityEmbedding(molA, molB, PB, xc=fde_xc, kinetic=kinetic, grid_level=grid_level)
        sA, rA, PA = scf(molA, embA, dmA0)
        embB = FrozenDensityEmbedding(molB, molA, PA, xc=fde_xc, kinetic=kinetic, grid_level=grid_level)
        sB, rB, PB = scf(molB, embB, dmB0)
        dmA0, dmB0 = rA.dm, rB.dm
        e_tot = (rA.e_tot - sA.e_environment) + rB.e_tot          # E_A + (E_B + E_int)
        hist.append(e_tot)
        log(f"freeze-and-thaw cycle {it}: E = {e_tot:.10f} Eh")
        if e_old is not None and abs(e_tot - e_old) < tol:
            break
        e_old = e_tot
    else:
        raise RuntimeError(f"freeze-and-thaw did not converge in {cycles} cycles")
    return {"e_tot": e_tot, "dmA": PA, "dmB": PB, "history": hist, "cycles": it,
            "energy_A": rA.e_tot - sA.e_environment, "energy_B": rB.e_tot - sB.e_environment}
