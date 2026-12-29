"""GP surface of water (HF/STO-3G): interpolation, analytic forces, calibration, active > random."""
import numpy as np
import pytest

pytest.importorskip("pyscf")


def _setup():
    from pyscf import gto, scf

    def geom(r1, r2, th):
        return np.array([[0, 0, 0], [r1, 0, 0], [r2 * np.cos(th), r2 * np.sin(th), 0]])

    def ref(X):
        m = gto.M(atom=[["O", X[0]], ["H", X[1]], ["H", X[2]]], unit="Bohr", basis="sto-3g", verbose=0)
        mf = scf.RHF(m)
        mf.conv_tol = 1e-11
        return mf.kernel()
    rng = np.random.default_rng(5)
    sample = lambda n: [geom(*x) for x in zip(rng.uniform(1.6, 2.1, n), rng.uniform(1.6, 2.1, n),
                                               rng.uniform(np.radians(90), np.radians(120), n))]
    return ref, sample(250), sample(60)


def test_gp_surface_active_learning_forces_and_calibration():
    from catrina import ml_potential as M
    ref, pool, test = _setup()
    et = np.array([ref(g) for g in test])
    out = {}
    for strat in ("sigma", "random"):
        pot, _ = M.active_learning(ref, pool, n_start=5, tol=0.0, max_points=30, strategy=strat)
        mu, sg = pot.predict(test)
        err = np.abs(mu - et)
        out[strat] = (err.mean(), err.max(), np.mean(err < 2 * sg), pot)
    mae, mx, cal, pot = out["sigma"]
    assert mae < 1e-3 and cal >= 0.8                     # nominal 95 %; 85-97 % seen with 30-40 points
    assert mae < out["random"][0] and mx < out["random"][1]
    mu, _ = pot.predict(pot.geoms)
    assert np.max(np.abs(mu - pot.energies)) < 1e-4
    g = test[0]
    F = pot.forces(g).ravel()
    for k in (0, 4, 7):
        d = np.zeros(9)
        d[k] = 1e-4
        fd = -(pot.predict([g + d.reshape(3, 3)])[0][0] - pot.predict([g - d.reshape(3, 3)])[0][0]) / 2e-4
        assert F[k] == pytest.approx(fd, abs=1e-6)
