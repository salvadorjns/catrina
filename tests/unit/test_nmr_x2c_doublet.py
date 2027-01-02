"""X2C NMR of doublets with London spinors (catrina.nmr_x2c.paramagnetic_shielding): Kramers-unrestricted
states polarized along x, y, z with the magnetization pinned. For light atoms it equals the four-component
result (catrina.dirac_london_fd): H atom g and A, NH2 orbital term, Curie term and A."""
import warnings

import numpy as np
import pytest
from pyscf import gto

from catrina import nmr_x2c as X

warnings.filterwarnings("ignore")


def test_h_atom_g_and_hyperfine():
    mol = gto.M(atom="H 0 0 0", basis="6-31g", spin=1, verbose=0)
    r = X.paramagnetic_shielding(mol, 0)
    a2 = (1 / 137.035999084) ** 2
    assert np.allclose(np.diag(r["g"]), 2 * (1 + 2 * np.sqrt(1 - a2)) / 3, atol=3e-6)   # Breit 1928
    assert np.allclose(np.diag(r["A_MHz"]), 1330.0, atol=0.2)                          # 4c: 1330.0 MHz
    assert np.allclose(r["orbital_at_lambda"][0], r["orbital_at_lambda"][1], atol=1e-3)


@pytest.mark.slow
def test_nh2_against_four_component():
    nh2 = gto.M(atom="N 0 0 0.140; H 0 0.803 -0.488; H 0 -0.803 -0.488", basis="sto-3g", spin=1, verbose=0)
    r = X.paramagnetic_shielding(nh2, 1)
    # four-component DHF (catrina.dirac_london_fd, manual, eighteenth round): 17.41, 3095.1, -116.92
    assert np.trace(r["orbital"]) / 3 == pytest.approx(17.41, abs=0.05)
    assert np.trace(r["temperature_dependent"]) / 3 == pytest.approx(3095.1, rel=1e-3)
    assert np.trace(r["A_MHz"]) / 3 == pytest.approx(-116.92, abs=0.1)


@pytest.mark.slow
def test_mp2_curie_term_reaches_nonrelativistic_ump2():
    """MP2 level (semicanonical spinors of the pinned state with the physical Fock matrix): at c = 1000 the
    hyperfine coupling scales from HF to MP2 as the nonrelativistic UMP2 spin density at the proton (finite
    Fermi-contact field: 0.71670), and the orbital term equals the UMP2 London value (13.273 ppm)."""
    from pyscf import lib
    mol = gto.M(atom="N 0 0 0.140; H 0 0.803 -0.488; H 0 -0.803 -0.488", basis="6-31g", spin=1, verbose=0)
    c0 = lib.param.LIGHT_SPEED
    try:
        lib.param.LIGHT_SPEED = 1000.0
        hf = X.paramagnetic_shielding(mol, 1)
        m2 = X.paramagnetic_shielding(mol, 1, mp2=True)
    finally:
        lib.param.LIGHT_SPEED = c0
    assert np.trace(m2["A_MHz"]) / np.trace(hf["A_MHz"]) == pytest.approx(0.71670, abs=2e-4)
    assert np.trace(m2["orbital"]) / 3 == pytest.approx(13.273, abs=0.05)


def test_spin_susceptibility_axial_triplet():
    """chi over the zero-field levels: Curie law for D = 0; S = 1 axial D: Boltzmann zz and Van Vleck xx."""
    kT, D = 1e-3, 2e-4
    c = X.spin_susceptibility(1.0, np.diag([-D / 3, -D / 3, 2 * D / 3]), kT)
    b = 1 / kT
    assert c[2, 2] == pytest.approx(2 * b * np.exp(-b * D) / (1 + 2 * np.exp(-b * D)), rel=1e-6)
    assert c[0, 0] == pytest.approx(2 / D * (1 - np.exp(-b * D)) / (1 + 2 * np.exp(-b * D)), rel=1e-6)
    assert np.allclose(X.spin_susceptibility(1.5, np.zeros((3, 3)), kT) * kT, 1.5 * 2.5 / 3 * np.eye(3))


def test_triplet_nh_with_zero_field_splitting():
    """NH (3Sigma-): pinned high-spin KU states, D from the spinor CASCI + ROHF spin-spin (2.23 cm-1; exp 1.86);
    at 298 K the split levels change the Curie term by 0.1 % (D << kT)."""
    mol = gto.M(atom="N 0 0 0; H 0 0 1.036", basis="6-31g", spin=2, verbose=0)
    law = X.paramagnetic_shielding(mol, 1, zfs="none")
    z = X.paramagnetic_shielding(mol, 1, zfs="casci")
    assert z["zfs"]["D_cm1"] == pytest.approx(2.23, abs=0.05)
    assert np.allclose(np.diag(law["chi_kT"]), 2 / 3)
    c0, c1 = np.trace(law["temperature_dependent"]), np.trace(z["temperature_dependent"])
    assert 0 < (c1 - c0) / c0 < 3e-3
    assert np.allclose(np.diag(law["g"])[:2], 2.00184, atol=2e-5)
