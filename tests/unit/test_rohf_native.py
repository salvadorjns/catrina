"""Native restricted open-shell SCF (rhf/rks with 2S != 0) against PySCF ROHF/ROKS.

Before this test, rhf/rks with an odd electron count doubly occupied nelectron // 2 orbitals and dropped the
unpaired electron (H2O+ came out 1.03 Eh too high)."""
import pytest
from pyscf import dft, gto, scf

from catrina.scf_native import NativeSCF

CASES = [
    ("O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467", 1, 1),     # H2O+ doublet (cation)
    ("O 0 0 0; O 0 0 1.21", 0, 2),                                   # O2 triplet
    ("O 0 0 0; H 0 0 0.97", 0, 1),                                   # OH radical
]


@pytest.mark.parametrize("atom,charge,spin", CASES)
def test_rohf_equals_pyscf(atom, charge, spin):
    m = gto.M(atom=atom, basis="6-31g", charge=charge, spin=spin, verbose=0)
    ref = scf.ROHF(m).run(conv_tol=1e-11)
    r = NativeSCF(m, "rhf", "nr", None, "exact", log=lambda *a: None).kernel()
    assert r.converged
    assert abs(r.e_tot - ref.e_tot) < 1e-8
    na, nb = m.nelec
    assert r.mo_occ.sum() == m.nelectron and (r.mo_occ == 1).sum() == na - nb
    assert abs(r.s2 - 0.5 * spin * (0.5 * spin + 1)) < 1e-12


def test_roks_equals_pyscf():
    m = gto.M(atom="O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467", basis="6-31g", charge=1, spin=1, verbose=0)
    ref = dft.ROKS(m)
    ref.xc = "pbe0"
    ref.run(conv_tol=1e-11)
    r = NativeSCF(m, "rks", "nr", "pbe0", "exact", log=lambda *a: None).kernel()
    assert abs(r.e_tot - ref.e_tot) < 1e-7


def test_closed_shell_unchanged():
    m = gto.M(atom="O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467", basis="6-31g", verbose=0)
    r = NativeSCF(m, "rhf", "nr", None, "exact", log=lambda *a: None).kernel()
    assert abs(r.e_tot - scf.RHF(m).run(conv_tol=1e-11).e_tot) < 1e-8
    assert r.s2 == 0.0


def test_dhf_triplet_reaches_high_spin():
    """4c DHF of triplet CH2: the spin-polarized start reaches the high-spin state (the minao start stayed in the
    Kramers-paired determinant, 68 mEh higher with cc-pVDZ)."""
    from catrina.scf_dirac import DiracSCF, open_shell_guess
    m = gto.M(atom="C 0 0 0.1; H 0 0.99 -0.3; H 0 -0.99 -0.3", basis="6-31g", spin=2, verbose=0)
    e_pol = DiracSCF(m, log=lambda *a: None).kernel(dm0=open_shell_guess(m))
    e_nr = scf.UHF(m).run().e_tot
    assert e_pol < e_nr                                   # relativity lowers the energy of carbon slightly
    assert abs(e_pol - e_nr) < 0.03                       # and does not move the state by tens of mEh
