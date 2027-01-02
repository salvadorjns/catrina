"""Zero-field splitting of S >= 1 (catrina.zfs_x2c): spinor CASCI with the X2C Hamiltonian and the eamfX2C
two-electron spin-orbit correction. Reference: X2C CASSCF of the chalcogen dimers (arXiv 2602.24236, Table 1):
the two-electron spin-orbit (Coulomb) term removes ~48 % of the X2C-1e splitting of O2 (6.9 -> 3.6 cm-1);
experiment O2 3.96 cm-1."""
import warnings

import numpy as np
import pytest
from pyscf import gto

from catrina import zfs_x2c as Z

warnings.filterwarnings("ignore")
O2 = "O 0 0 0; O 0 0 1.20752"


def test_spin_hamiltonian_fit_recovers_D_E():
    S = 1.0
    Sm = Z.spin_matrices(S)
    Dt = np.diag([-0.3, 0.1, 0.2]) + 0.05 * (np.ones((3, 3)) - np.eye(3))
    Dt -= np.trace(Dt) / 3 * np.eye(3)
    H = sum(Dt[a, b] * Sm[a] @ Sm[b] for a in range(3) for b in range(3))
    w, V = np.linalg.eigh(H)
    T = [np.real(np.array([[V[:, k].conj() @ (0.5 * (Sm[a] @ Sm[b] + Sm[b] @ Sm[a])) @ V[:, k] for b in range(3)]
                           for a in range(3)])) for k in range(3)]
    assert np.allclose(Z._fit_D(S, w, T), Dt, atol=1e-12)


def test_o2_casci(tmp_path, monkeypatch):
    monkeypatch.setenv("CATRINA_CACHE", str(tmp_path))
    mol = gto.M(atom=O2, basis="cc-pvdz", spin=2, verbose=0)
    one = Z.so_casci_zfs(mol, amf=None)
    two = Z.so_casci_zfs(mol, amf="eamf")
    assert one["levels_cm1"][1] == pytest.approx(one["levels_cm1"][2], abs=1e-6)        # Omega = 1 pair
    assert two["D_cm1"] == pytest.approx(2.727, abs=0.01)
    assert 0.45 < 1 - two["D_cm1"] / one["D_cm1"] < 0.55                               # literature 0.48
    mf = Z.spin_orbit_zfs(mol, amf="eamf")
    assert 0.6 * two["D_cm1"] < mf["D_cm1"] < 0.9 * two["D_cm1"]                       # mean field: too small
