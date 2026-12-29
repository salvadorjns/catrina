"""Nonadiabatic dynamics on ab initio curves: LiH X/A 1Sigma+ (FCI/6-31G) with finite-difference-overlap
couplings. The stored curves are reproduced at one bond length; the strictly diabatic matrix gives back the
adiabatic energies and the coupling; FSSH and Ehrenfest give the exact (split-operator) branching at E = 0.4 Eh
for a light test mass (40 au, which makes the passage nonadiabatic). FSSH stops at the same t_end as the packet
and counts what lies beyond x_split, so both give the same observable."""
import numpy as np
import pytest

pytest.importorskip("pyscf")


def _model():
    from importlib.resources import files
    from catrina import nonadiabatic as NA
    z = np.load(str(files("catrina") / "resources" / "lih_fci_631g_sigma_curves.npz"))
    return NA, z, NA.CurveModel(z["R"], z["E"], z["D"], pad_to=60)


def test_curves_and_diabatization():
    from catrina import qdynamics as Q
    NA, z, M = _model()
    k = int(np.argmin(np.abs(z["R"] - 6.0)))
    R, E, D = NA.ab_initio_curves(["Li", "H"], "6-31g", R=[z["R"][k]])
    assert np.allclose(E[0], z["E"][k], atol=1e-8) and abs(abs(D[0]) - abs(z["D"][k])) < 1e-4
    for x in (4.0, 6.0, 8.5):
        w, _, d, _ = Q.adiabatic(M.V, M.dV, x)
        assert abs(w[0] - M.E1(x)) < 1e-10 and abs(w[1] - M.E2(x)) < 1e-10
        assert abs(abs(d) - abs(M.d(x))) < 5e-3


def test_fssh_against_exact_branching():
    NA, z, M = _model()
    mass, ekin = 40.0, 0.4
    k0 = np.sqrt(2 * mass * ekin)
    r = NA.branching(M, mass, 4.5, k0, 10.0, 3.0, 60.0, start_state=1, sigma=0.4, N=8192, ntraj=240, dt_fssh=0.2,
                     t_end=1.4 * (20 - 4.5) / (k0 / mass))
    ex = r["exact"]
    frac = ex[0] / (ex[0] + ex[1])
    assert ex[0] + ex[1] > 0.99 and 0.15 < frac < 0.25                 # 0.195 with N = 16384
    assert abs(r["fssh"][0] - frac) < 0.06 and abs(r["ehrenfest"][0] - frac) < 0.04


def test_fssh_nd_conical_intersection_against_exact():
    """Two-mode linear-vibronic-coupling conical intersection: FSSH in 2D (velocity Verlet, rescaling along
    the coupling vector) against exact split-operator dynamics. Upper-state population through the first
    passage and the first recurrence (t <= 700 au); 300 trajectories over 1500 au give MAE 0.036."""
    from catrina import nonadiabatic as NA
    r = NA.lvc_benchmark(ntraj=120, t_end=700.0, seed=5)
    assert r["max_energy_drift"] < 2e-3
    assert np.mean(np.abs(r["exact"] - r["fssh"])) < 0.06
    k = int(np.argmin(np.abs(r["t"] - 600)))
    assert r["exact"][k] > 0.85 and abs(r["fssh"][k] - r["exact"][k]) < 0.12
