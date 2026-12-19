"""Heat-bath selected CI + Epstein-Nesbet PT2 on own GHF spinors converges to full CI (PySCF FCI)."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import fci, gto, scf  # noqa: E402

from catrina.mcscf2c import GASSCF  # noqa: E402
from catrina.selected_ci import HeatBathCI  # noqa: E402


def _ints(mol):
    g = GASSCF(mol, 0, 2 * mol.nao_nr(), mol.nelectron, log=lambda x: None)
    C = g.Cp
    B = g._B(C, C)
    return C.conj().T @ g.h2c @ C, np.einsum("Ppq,Prs->pqrs", B, B)


@pytest.mark.parametrize("atom,basis,tol_var,tol_tot", [
    ("Li 0 0 0; H 0 0 1.6", "6-31g", 2e-6, 1e-7),
    # water: at eps1 = 1e-4 the variational space holds 259 of the 273 determinants that matter and lies 2.5e-9 Eh
    # above FCI; the exact second-order correction (eps2 = 0) recovers it to 1e-11
    # (the HCI integrals come from CATRINA's SCF, the FCI reference from PySCF's: conventional and direct
        # integral paths leave 1e-11 Eh of round-off between the two, so the bound is 5e-11)
        ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", "sto-3g", 5e-9, 5e-11),
])
def test_hci_converges_to_fci(atom, basis, tol_var, tol_tot):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    efci = fci.FCI(scf.RHF(mol).run(conv_tol=1e-12)).kernel()[0]
    h, eri = _ints(mol)
    s = HeatBathCI(h, eri, mol.nelectron, mol.energy_nuc(), log=lambda x: None)
    s.kernel(eps1=1e-4, eps2=0.0)
    assert 0 <= s.e_var[0] - efci < tol_var
    assert abs(s.e_tot - efci) < tol_tot
    s.kernel(eps1=1e-7, eps2=0.0)
    assert abs(s.e_var[0] - efci) < 1e-9
