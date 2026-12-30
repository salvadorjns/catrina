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
    # LiH: several determinants have |H_ai c_i| within 1e-12 of eps1, so threaded BLAS (Davidson) moves them in or
    # out of the space from run to run: E(var) - E(FCI) spreads over 1.6-2.0e-6 (this checkout, 1-4 threads) and
    # reached 2.53e-6 on a clean install (Python 3.12, its own NumPy/OpenBLAS); E(var+PT2) - E(FCI) over
    # 0.7-1.1e-7. The variational space at a fixed eps1 is not unique; the bound covers the measured spread
    ("Li 0 0 0; H 0 0 1.6", "6-31g", 3.5e-6, 1.5e-7),
    # water: the GHF spinors of a closed shell are fixed only up to a spin rotation within each Kramers pair, and
    # the rotation the SCF lands on depends on the round-off of the run (thread count). The heat-bath space at
    # eps1 = 1e-4 is selected in that determinant basis, so it is not unique: 235-259 determinants, E(var) - E(FCI)
    # from 1e-9 to 1e-7 and E(var+PT2) - E(FCI) up to 4e-10 (measured with 1, 2 and 4 threads). The bounds cover
    # that spread; the eps1 = 1e-7 limit below is unique and stays at 1e-9.
    ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", "sto-3g", 3e-7, 1e-9),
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


def test_pt2_in_memory_batches_equals_one_batch(monkeypatch):
    """The Epstein-Nesbet PT2 processed in hash batches (memory budget) gives the same energy as in one batch."""
    import numpy as np
    from pyscf import gto, scf
    from catrina.engine import correlated as CR
    from catrina.engine.correlated import spinorbital_hamiltonian
    from catrina.selected_ci import HeatBathCI
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run()
    C = mf.mo_coeff
    n = C.shape[1]
    Cs = np.zeros((2 * n, 2 * n))
    Cs[:n, 0::2] = C
    Cs[n:, 1::2] = C
    H = spinorbital_hamiltonian(mol, np.kron(np.eye(2), mf.get_hcore()), Cs, mol.nelectron, 0)
    out = []
    for budget in (None, 0.02):
        if budget is not None:
            monkeypatch.setattr(CR, "_budget_mb", lambda: budget)
        x = HeatBathCI(H.h, H.eri, H.nelec, H.ecore, log=lambda *a: None)
        x.kernel(eps1=2e-3, eps2=1e-8)
        out.append((x.e_var[0], x.e_pt2))
    assert abs(out[0][0] - out[1][0]) < 1e-12 and abs(out[0][1] - out[1][1]) < 1e-12 and out[0][1] < 0
