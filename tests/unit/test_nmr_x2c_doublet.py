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
