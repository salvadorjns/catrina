"""Four-component NMR of doublets (catrina.dirac_london_fd.paramagnetic_shielding): the hyperfine tensor and
the Curie term from three Kramers-unrestricted DHF states polarized along x, y, z equal the non-relativistic
UHF values for light atoms, and the pinned orbital shielding does not depend on the pin."""
import warnings

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.data import nist

from catrina import dirac_london_fd as F

warnings.filterwarnings("ignore")
Q = lambda *a: None                                                              # noqa: E731


def test_h_atom_hyperfine_and_g():
    from pyscf.prop import hfc
    mol = gto.M(atom="H 0 0 0", basis="6-31g", spin=1, verbose=0)
    L = F.LondonFD4C(mol, 0, log=Q)
    st = F.polarized_doublets(L, log=Q)
    for u, (D, E, mv) in zip(np.eye(3), st):
        assert np.allclose(mv, u, atol=1e-3)
    assert max(e for _, e, _ in st) - min(e for _, e, _ in st) < 1e-8
    Nu = np.array([[float(np.real(np.einsum("ij,ji", D, L.hm[l]))) for l in range(3)] for D, _, _ in st])
    gN, muN = 5.58569468, 0.5 * nist.E_MASS / nist.PROTON_MASS
    A = 2 * gN * muN * Nu.T * nist.HARTREE2J / nist.PLANCK / 1e6
    ref = np.asarray(hfc.uhf.HFC(scf.UHF(mol).run()).kernel())[0]
    assert np.allclose(np.diag(A), np.diag(ref), rtol=2e-3)          # 1330.04 vs 1331.59 MHz
    g = 4 * np.array([L.lon.gradient(D, L.d.h0) for D, _, _ in st]).T
    # Breit (1928): the Dirac g factor of the hydrogen 1s state, 2 (1 + 2 sqrt(1 - alpha^2)) / 3 = 2 - 3.55e-5
    a2 = (1 / 137.035999084) ** 2
    assert np.allclose(np.diag(g), 2 * (1 + 2 * np.sqrt(1 - a2)) / 3, atol=3e-6)
    assert abs(g - np.diag(np.diag(g))).max() < 1e-4


@pytest.mark.slow
def test_nh2_doublet_against_nonrelativistic():
    from catrina import nmr_london_fd as NL
    nh2 = gto.M(atom="N 0 0 0.140; H 0 0.803 -0.488; H 0 -0.803 -0.488", basis="sto-3g", spin=1, verbose=0)
    r = F.paramagnetic_shielding(nh2, 1, log=Q)
    p = NL.paramagnetic_shielding(nh2, 1, log=Q, g=2.0 * np.eye(3))
    assert np.allclose(r["A_MHz"], p["A_MHz"], atol=0.5)
    assert np.allclose(np.diag(r["orbital"]), np.diag(p["orbital"]), atol=0.15)
    assert np.allclose(r["orbital_at_lambda"][0], r["orbital_at_lambda"][1], atol=0.01)
    assert np.trace(r["temperature_dependent"]) / 3 == pytest.approx(np.trace(p["temperature_dependent"]) / 3, rel=3e-3)
