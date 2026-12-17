"""BOMD (velocity Verlet on any CATRINA surface) against PySCF's NVE integrator with analytic RHF gradients."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import gto, scf  # noqa: E402
import pyscf.md as pmd  # noqa: E402

from catrina import dynamics as dy  # noqa: E402
from catrina.geometry import masses  # noqa: E402


def test_masses_are_isotope_masses():
    m = masses(gto.M(atom="O 0 0 0; H 0 0 1; H 0 1 0", verbose=0))
    assert np.allclose(m, [15.99491461957, 1.00782503223, 1.00782503223], atol=1e-8)


def test_bomd_equals_pyscf_nve():
    mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="sto-3g", verbose=0)
    v0 = np.array([[0, 0, 0.0], [0, 2e-4, 1e-4], [0, -2e-4, 1e-4]])
    tr = dy.run_bomd(mol, "rhf", steps=3, dt=10.0, veloc=v0, log=lambda x: None)
    mf = scf.RHF(mol.copy()); mf.conv_tol = 1e-12
    integ = pmd.NVE(mf, dt=10, steps=4, veloc=v0.copy())
    integ.incore_anyway = True; integ.frames = []
    integ.verbose = 0
    integ.run()
    for k, f in enumerate(integ.frames):
        assert np.abs(f.coord - tr["coords"][k]).max() < 1e-7
        assert abs(f.epot - tr["epot"][k]) < 1e-8
    assert max(tr["etot"]) - min(tr["etot"]) < 2e-5


class _Harmonic:
    """Model surface: every atom tethered harmonically to its start position (exactly solvable canonical ensemble)."""

    def __init__(self, x0, k):
        self.x0, self.k = np.asarray(x0, float).reshape(-1), k

    def energy(self, x):
        d = np.asarray(x) - self.x0
        return 0.5 * self.k * float(d @ d)

    def gradient(self, x):
        return self.k * (np.asarray(x) - self.x0)


def _sample(thermostat, steps=40000):
    mol = gto.M(atom="H 0 0 0; H 0 0 3; H 0 3 0; H 3 0 0", verbose=0)
    surf = _Harmonic(mol.atom_coords(), 0.05)
    T = 300.0
    tr = dy.run_bomd(mol, None, steps=steps, dt=10.0, T0=T, thermostat_T=T, tau=200.0, surface=surf, seed=7,
                     thermostat=thermostat, ndof=12, log=lambda s: None)
    burn = steps // 10
    return np.array(tr["ekin"][burn:]), np.array(tr["epot"][burn:]), dy.KB_EH * T


def test_bussi_samples_canonical_ensemble():
    """Canonical ensemble of 12 harmonic degrees of freedom: K ~ Gamma(6, kT) (mean 6 kT, variance 6 (kT)^2) and
    <V> = 6 kT (equipartition)."""
    K, V, kT = _sample("bussi")
    assert abs(K.mean() / (6 * kT) - 1) < 0.03
    assert abs(K.var() / (6 * kT * kT) - 1) < 0.10
    assert abs(V.mean() / (6 * kT) - 1) < 0.05


def test_berendsen_is_not_canonical():
    """Berendsen reaches the target mean but suppresses the kinetic-energy fluctuations (not canonical)."""
    K, _, kT = _sample("berendsen")
    assert abs(K.mean() / (6 * kT) - 1) < 0.05
    assert K.var() / (6 * kT * kT) < 0.7
