"""Four-component London NMR at finite fields (catrina.dirac_london_fd): the generic two-electron Fock equals
DiracUKB.veff (Coulomb and Gaunt), the finite-field B derivative equals the analytic London gradient, the HF
shielding equals catrina.dirac_london's analytic-B result, and for H2 (Z = 1: relativity ~1e-3 ppm) the 4c MP2
correlation shift equals the non-relativistic London MP2 shift."""
import warnings

import numpy as np
import pytest
from pyscf import gto

from catrina import dirac_london as DL
from catrina import dirac_london_fd as F
from catrina import nmr_london_fd as NL

warnings.filterwarnings("ignore")
Q = lambda *a: None                                                              # noqa: E731
HF = "H 0 0 0; F 0 0 0.917"


@pytest.mark.parametrize("gaunt", [False, True])
def test_fock_and_field_derivative(gaunt):
    mol = gto.M(atom=HF, basis="sto-3g", verbose=0)
    L = F.LondonFD4C(mol, 0, gaunt=gaunt, log=Q)
    d = L.d
    rng = np.random.default_rng(0)
    A = rng.normal(size=(d.n4, d.n4)) + 1j * rng.normal(size=(d.n4, d.n4))
    D = A + A.conj().T
    assert np.abs(d.veff(D) - 0.5 * L.fock2(L.plain, D)).max() < 1e-11
    assert L.scf()["e_hf"] == pytest.approx(d.kernel(conv=1e-12), abs=1e-9)
    mm = 0.3
    hp = mm * L.hm[0]
    d.kernel(hpert=hp, dm0=d.dm, conv=1e-14)
    g = L.lon.gradient(d.dm, d.h0 + hp, hmB=mm * L.hmB[0])
    b = 4e-3
    ep = L.scf(b, 0, mm, 0, dm0=d.dm, conv=1e-15)["e_hf"]
    em = L.scf(-b, 0, mm, 0, dm0=d.dm, conv=1e-15)["e_hf"]
    assert (ep - em) / (2 * b) == pytest.approx(g[0], rel=3e-4)       # O(b^2): 1.0e-4 at b = 4e-3 (tested)


def test_hf_shielding_equals_analytic_field_derivative():
    mol = gto.M(atom=HF, basis="sto-3g", verbose=0)
    s = F.shielding(mol, 0, mp2=False, components=(0, 2), log=Q)
    ref, _ = DL.shielding_london(mol, 0, components=(0, 2), conv=1e-13, log=Q)
    assert s["hf"][0, 0] == pytest.approx(ref[0, 0], abs=3e-3)
    assert s["hf"][2, 2] == pytest.approx(ref[2, 2], abs=3e-3)


def test_h2_mp2_shift_equals_nonrelativistic():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.7414", basis="cc-pvdz", verbose=0)
    nr = NL.shielding(mol, 0, components=(0, 2), log=Q)
    s = F.shielding(mol, 0, components=(0, 2), log=Q)
    for k in (0, 2):
        assert s["hf"][k, k] == pytest.approx(nr["hf"][k, k], abs=2e-3)
        assert s["mp2"][k, k] - s["hf"][k, k] == pytest.approx(nr["mp2"][k, k] - nr["hf"][k, k], abs=1e-3)
