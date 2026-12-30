"""MS- and XMS-CASPT2 (determinant formulation, state-averaged Fock operator): one state = single-state
IC-CASPT2; when the Fock operator does not couple the model states (a singlet and a triplet component) the XMS
rotation is the identity and XMS = MS; H_eff is Hermitian and its eigenvalues are the reported energies."""
import numpy as np
import pytest

pytest.importorskip("pyscf")
from pyscf import gto  # noqa: E402

from catrina.caspt2 import ic_caspt2, ms_caspt2  # noqa: E402
from catrina.mcscf2c import GASSCF  # noqa: E402


def _ints(mol):
    g = GASSCF(mol, 0, 2 * mol.nao_nr(), mol.nelectron, log=lambda x: None)
    C = g.Cp
    B = g._B(C, C)
    return C.conj().T @ g.h2c @ C, np.einsum("Ppq,Prs->pqrs", B, B)


@pytest.fixture(scope="module")
def lih():
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    return mol, _ints(mol)


def test_one_state_is_single_state(lih):
    mol, (h, e) = lih
    ss = ic_caspt2(h, e, 2, 4, 2, ecore=mol.energy_nuc(), log=lambda x: None)["E_total"]
    for xms in (True, False):
        assert ms_caspt2(h, e, 2, 4, 2, 1, ecore=mol.energy_nuc(), xms=xms, log=lambda x: None)["e_ms"][0] == \
            pytest.approx(ss, abs=1e-10)


def test_uncoupled_states_xms_equals_ms(lih):
    mol, (h, e) = lih
    a = ms_caspt2(h, e, 2, 4, 2, 2, ecore=mol.energy_nuc(), xms=True, log=lambda x: None)
    b = ms_caspt2(h, e, 2, 4, 2, 2, ecore=mol.energy_nuc(), xms=False, log=lambda x: None)
    U = np.abs(np.array(a["rotation"], complex))
    assert np.allclose(np.sort(U.max(axis=0)), 1.0, atol=1e-8)             # a permutation: no rotation
    assert np.allclose(a["e_ms"], b["e_ms"], atol=1e-9)
    H = np.array(a["h_eff"], complex)
    assert np.allclose(H, H.conj().T) and np.allclose(np.linalg.eigvalsh(H), a["e_ms"], atol=1e-12)
