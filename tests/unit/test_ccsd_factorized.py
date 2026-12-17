"""CCSD from Cholesky vectors without a four-virtual tensor, against the dense spinor CCSD (same integrals)."""
import numpy as np
from pyscf import gto, lib, scf
from pyscf.scf import dhf

from catrina import integrals_lowrank as lr
from catrina.engine.ccsd import CCSD
from catrina.engine.ccsd_factorized import FactorizedCCSD


def test_factorized_ccsd_equals_dense_four_component():
    mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="6-31g", verbose=0)
    d = scf.DHF(mol); d.conv_tol = 1e-11; d.kernel()
    n2c = mol.nao_2c()
    Cc, C = d.mo_coeff[:, n2c:n2c + 2], d.mo_coeff[:, n2c + 2:n2c + 30]
    dmc = Cc @ Cc.conj().T
    vj, vk = dhf.get_jk_coulomb(mol, dmc, hermi=1, coulomb_allow="SSSS")
    h = C.conj().T @ (d.get_hcore() + vj - vk) @ C
    ecore = float(np.real(np.einsum("ij,ji", d.get_hcore() + 0.5 * (vj - vk), dmc))) + mol.energy_nuc()
    V, _ = lr.spinor_cholesky(mol, 1e-10)
    n = V.shape[-1]
    B1 = sum(np.einsum("pi,Pqp,qj->Pij", C[X * n:(X + 1) * n].conj(), V[:, X], C[X * n:(X + 1) * n], optimize=True) for X in range(2))
    B2 = sum(np.einsum("rk,Prs,sl->Pkl", C[X * n:(X + 1) * n].conj(), V[:, X].conj(), C[X * n:(X + 1) * n], optimize=True) for X in range(2))
    a = CCSD(h, np.einsum("Pij,Pkl->ijkl", B1, B2), 8, ecore, log=lambda s: None); a.kernel(conv=1e-12)
    b = FactorizedCCSD(h, B1, B2, 8, ecore, log=lambda s: None); b.kernel(conv=1e-12)
    assert abs(a.e_corr - b.e_corr) < 1e-10 and abs(b.e_corr_imag) < 1e-12
    # the four-index tensor of the vectors equals the exact no-pair integrals (tau = 1e-10)
    from catrina.engine.correlated import nopair_eri
    assert np.abs(np.einsum("Pij,Pkl->ijkl", B1, B2) - nopair_eri(mol, C, lib.param.LIGHT_SPEED)).max() < 1e-8
    m = b.memory_mb()
    assert m["blocks"] < m["dense_nmo4_would_be"]
