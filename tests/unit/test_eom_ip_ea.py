"""IP- and EA-EOM-CCSD (Fock-space (0,1)/(1,0) sectors) of the own spinor CCSD against PySCF RCCSD EOM-IP/EA."""
import numpy as np
import pytest

pytest.importorskip("jax")
pyscf = pytest.importorskip("pyscf")
from pyscf import cc, gto, scf  # noqa: E402

from catrina import correlated_properties as cp  # noqa: E402
from catrina.engine.eom_properties import eom_ip_ea  # noqa: E402


def test_ip_ea_eom_ccsd_equal_pyscf():
    mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="6-31g", verbose=0)
    e, (c, Ca, s, r) = cp.correlated_energy(mol, "ccsd", return_solver=True)
    wi, _ = eom_ip_ea(c, "ip", 6, log=lambda x: None)
    we, _ = eom_ip_ea(c, "ea", 10, log=lambda x: None)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    m = cc.RCCSD(mf); m.conv_tol = 1e-11; m.kernel()
    ip_ref = m.ipccsd(nroots=3)[0]
    ea_ref = m.eaccsd(nroots=3)[0]
    # closed shell: every doublet appears as a Kramers (spin) pair in the spinor EOM; quartets are extra roots
    assert np.allclose(wi[0::2][:3], ip_ref, atol=1e-7) and np.allclose(wi[0::2], wi[1::2], atol=1e-8)
    for x in ea_ref:
        assert np.min(np.abs(we - x)) < 1e-7
