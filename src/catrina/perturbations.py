"""External one-electron perturbations for every CATRINA Hamiltonian: a uniform electric field and point charges
(electrostatic embedding / QM-MM), added to the nuclear potential *before* any relativistic decoupling.

The object has the interface of catrina.nuclear_qed.NuclearModel (``matrices(spinor=False)`` returning
V = <U> and W = <sigma.p U sigma.p>), so it is passed as ``nuclear_model`` to NativeSCF (NR, DKH, X2C, ZORA)
and DiracSCF (4c). Because the perturbation enters V and W of the Dirac matrix, X2C properties obtained from it
by finite differences are free of picture-change error, and four-component ones are exact.

Electron potential energy of the perturbations (atomic units, electron charge -1):
    field F:            U(r) = +F . r            (so that E(F) = E0 - mu . F - 1/2 F alpha F + ...)
    point charge q at R: U(r) = -q / |r - R|      (plus the classical charge-nucleus and charge-charge energy)
"""
from __future__ import annotations

import numpy as np


class PerturbedNucleus:
    def __init__(self, mol, field=None, charges=None, base=None, origin=None, include_charge_charge=False):
        self.mol, self.base = mol, base
        self.include_charge_charge = include_charge_charge
        self.field = np.zeros(3) if field is None else np.asarray(field, float)
        self.charges = [] if charges is None else [(float(q), np.asarray(R, float)) for q, R in charges]
        self.origin = np.zeros(3) if origin is None else np.asarray(origin, float)

    def energy_classical(self):
        """Nuclei-charges interaction plus the nuclear dipole in the field (Eh); the charge-charge energy is part of
        the force field in QM/MM and is added only with include_charge_charge=True."""
        mol = self.mol
        X, Z = mol.atom_coords(), mol.atom_charges()
        e = -float(np.dot(self.field, Z @ (X - self.origin)))
        for q, R in self.charges:
            e += float(np.sum(q * Z / np.linalg.norm(X - R, axis=1)))
        for a, (q1, R1) in enumerate(self.charges if self.include_charge_charge else []):
            for q2, R2 in self.charges[a + 1:]:
                e += q1 * q2 / np.linalg.norm(R1 - R2)
        return e

    def matrices(self, spinor=False):
        mol = self.mol
        if self.base is not None:
            V, W = self.base.matrices(spinor=spinor)
            V, W = np.array(V, copy=True), np.array(W, copy=True)
        elif spinor:
            V = mol.intor_symmetric("int1e_nuc_spinor").astype(complex)
            W = mol.intor_symmetric("int1e_spnucsp_spinor").astype(complex)
        else:
            V = mol.intor_symmetric("int1e_nuc").copy()
            W = mol.intor("int1e_spnucsp").copy()
        if np.any(self.field):
            with mol.with_common_origin(self.origin):
                if spinor:
                    r = mol.intor("int1e_r_spinor")
                    sr = mol.intor("int1e_sprsp_spinor")
                    V = V + np.einsum("k,kij->ij", self.field, r, optimize=True)
                    W = W + np.einsum("k,kij->ij", self.field, sr, optimize=True)
                else:
                    n = mol.nao_nr()
                    r = mol.intor("int1e_r")
                    sr = mol.intor("int1e_sprsp").reshape(3, 4, n, n)       # r_k with [x, y, z, 0] components
                    V = V + np.einsum("k,kij->ij", self.field, r, optimize=True)
                    W = W + np.einsum("k,kcij->cij", self.field, sr, optimize=True)
        for q, R in self.charges:
            with mol.with_rinv_origin(R):
                if spinor:
                    V = V - q * mol.intor("int1e_rinv_spinor")
                    W = W - q * mol.intor("int1e_sprinvsp_spinor")
                else:
                    V = V - q * mol.intor("int1e_rinv")
                    W = W - q * mol.intor("int1e_sprinvsp")
        return V, W
