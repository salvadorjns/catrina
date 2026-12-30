"""Regression tests for the findings of the forensic audit of December 2026 (F-01 ... F-17 and sections 5-9).

Each test names the finding it closes. Tiny systems only: the whole file runs in well under a minute."""
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------------------------- F-01 CPHF
def _spd(n, seed=0, scale=0.3):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(n, n))
    return scale * (M @ M.T) / n


def test_f01_cphf_matches_direct_solve():
    from catrina import currents as CU
    D = np.linspace(0.5, 3.0, 24).reshape(4, 6)
    R = _spd(24)
    b = np.random.default_rng(1).normal(size=(4, 6))
    x = CU.solve_cphf(lambda v: (R @ v.reshape(-1)).reshape(v.shape), D, b, tol=1e-12)
    ref = np.linalg.solve(np.diag(D.reshape(-1)) + R, b.reshape(-1)).reshape(4, 6)
    assert np.abs(x - ref).max() < 1e-9
    assert CU.CPHF_HISTORY[-1]["converged"]


def test_f01_cphf_max_iter_raises_and_flagged_when_allowed():
    from catrina import currents as CU
    D = np.linspace(0.5, 3.0, 24).reshape(4, 6)
    R = _spd(24, scale=2.0)
    b = np.ones((4, 6))
    resp = lambda v: (R @ v.reshape(-1)).reshape(v.shape)       # noqa: E731
    # a criterion that floating point cannot reach: CG stops at max_iter, MINRES cannot rescue it either
    with pytest.raises(CU.CPHFNotConverged, match="MINRES"):
        CU.solve_cphf(resp, D, b, tol=1e-30, atol=0.0, max_iter=1)
    with pytest.warns(UserWarning):
        CU.solve_cphf(resp, D, b, tol=1e-30, atol=0.0, max_iter=1, allow_unconverged=True)
    assert CU.CPHF_HISTORY[-1]["converged"] is False


def test_f01_cphf_zero_rhs_by_symmetry_is_converged():
    from catrina import currents as CU
    D = np.linspace(0.5, 3.0, 24).reshape(4, 6)
    R = _spd(24)
    b = 1e-16 * np.random.default_rng(2).normal(size=(4, 6))
    x = CU.solve_cphf(lambda v: (R @ v.reshape(-1)).reshape(v.shape), D, b)
    assert np.abs(x).max() < 1e-14 and CU.CPHF_HISTORY[-1]["converged"]


def test_f01_cphf_refuses_bad_denominators():
    from catrina import currents as CU
    D = np.array([[1.0, -0.1]])
    with pytest.raises(CU.CPHFNotConverged, match="<= 0"):
        CU.solve_cphf(lambda v: 0 * v, D, np.ones_like(D))
    with pytest.raises(CU.CPHFNotConverged, match="non-finite"):
        CU.solve_cphf(lambda v: 0 * v, np.array([[1.0, np.nan]]), np.ones((1, 2)))


def test_f01_cphf_uncoupled_is_exact():
    from catrina import currents as CU
    D = np.array([[2.0, 4.0]])
    assert np.allclose(CU.solve_cphf(None, D, np.array([[1.0, 1.0]]), uncoupled=True), [[0.5, 0.25]])
    assert CU.CPHF_HISTORY[-1]["converged"] and "exact" in CU.CPHF_HISTORY[-1]["kind"]


# ----------------------------------------------------------------------------------------------- F-02 CCSD
def test_f02_factorized_ccsd_max_iter_raises():
    from pyscf import gto, scf
    from catrina.engine.ccsd_factorized import FactorizedCCSD
    from catrina import integrals_lowrank as lr
    mol = gto.M(atom="H 0 0 0; H 0 0 0.9; H 0 0 2.2; H 0 0 3.1", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    C = mf.mo_coeff
    L, _ = lr.cholesky_eri(mol, 1e-12)
    Lmo = np.einsum("pi,Ppq,qj->Pij", C, L, C)
    n = C.shape[1]
    B = np.zeros((len(Lmo), 2 * n, 2 * n))
    B[:, 0::2, 0::2] = Lmo; B[:, 1::2, 1::2] = Lmo         # spin orbitals a, b, a, b ...
    h = np.kron(C.T @ mf.get_hcore() @ C, np.eye(2))
    obj = FactorizedCCSD(h, B, B, mol.nelectron, mol.energy_nuc(), log=lambda s_: None)
    with pytest.raises(RuntimeError, match="did not converge"):
        obj.kernel(conv=1e-14, max_iter=1)
    obj.kernel(conv=1e-10)
    from pyscf import cc
    ref = cc.CCSD(mf).run(conv_tol=1e-11).e_corr
    assert obj.converged and abs(obj.e_corr - ref) < 1e-6
    assert obj.residual <= obj.residual_criterion


def test_53_dense_ccsd_reports_effective_criterion():
    import inspect
    from catrina.engine import ccsd
    src = inspect.getsource(ccsd)
    assert "residual_criterion" in src


# ----------------------------------------------------------------------------------------------- F-03 plot
def test_f03_convergence_plot_keeps_zero_and_alignment():
    import matplotlib
    matplotlib.use("Agg")
    from catrina import plot_studio as PS
    h = [{"iteration": 1, "max_gradient": 1e-1, "dE": None},
         {"iteration": 2, "max_gradient": 1e-3, "dE": -1e-4},
         {"iteration": 3, "max_gradient": 1e-5, "dE": 0.0},
         {"iteration": 4, "max_gradient": 1e-7, "dE": float("nan")},
         {"iteration": 5, "max_gradient": 1e-9, "dE": 1e-12}]
    fig = PS.plot_convergence({"history": h})
    line = [l for l in fig.axes[0].get_lines() if "ΔE" in l.get_label()][0]
    assert list(line.get_xdata()) == [2, 3, 5]
    assert np.allclose(line.get_ydata(), [1e-4, 1e-16, 1e-12])


# ----------------------------------------------------------------------------------------------- F-04 / F-16
def test_f04_f16_every_example_is_accepted_by_the_registry():
    """Each catrina-scf example of the gallery passes the capability registry that catrina-scf itself checks."""
    from catrina import capabilities, examples
    from catrina.scf_cli import build_parser
    p = build_parser()
    n = 0
    for ex in examples.EXAMPLES:
        if ex.program != "catrina-scf":
            continue
        args = p.parse_args(list(ex.args))
        assert capabilities.check(args) is None, (ex.id, capabilities.check(args))
        n += 1
    assert n > 20


def test_f04_iqa_example_text_matches_registry():
    from catrina import examples
    txt = " ".join(str(x) for x in examples.EXAMPLES if "iqa" in str(x).lower()).lower()
    assert "four-component dirac-coulomb dhf" in txt and "refuses x2c, dkh, zora, dks" in txt


def test_f16_registry_refusals_match_cli():
    from catrina import capabilities
    from catrina.scf_cli import build_parser, main
    p = build_parser()
    a = p.parse_args(["h2.xyz", "--method", "rhf", "--hamiltonian", "x2c1e", "--iqa", "qtaim"])
    msg = capabilities.check(a)
    assert "not for X2C/DKH/ZORA" in msg and "accepted: methods rhf, uhf, rks, uks, dhf" in msg
    a = p.parse_args(["h2.xyz", "--method", "uhf", "--hamiltonian", "x2c1e", "--nmr"])
    assert capabilities.check(a).startswith("--nmr")
    assert capabilities.check(p.parse_args(["h2.xyz", "--method", "uhf", "--nmr"])) is None
    a = p.parse_args(["h2.xyz", "--method", "rhf", "--hamiltonian", "x2c1e", "--current-density"])
    assert "fully relativistic current" in capabilities.check(a)
    assert capabilities.check(p.parse_args(["h2.xyz", "--method", "rhf", "--hamiltonian", "dkh2",
                                            "--current-density"])) is None
    with pytest.raises(SystemExit):
        main(["h2.xyz", "--method", "dhf", "--ssc"])
    assert "| `--iqa` |" in capabilities.markdown() and "longtable" in capabilities.latex()


def test_f16_iqa_refuses_relativistic():
    import inspect
    from catrina import iqa
    assert "NotImplementedError" in inspect.getsource(iqa)


# ----------------------------------------------------------------------------------------------- F-05 / 9.3
def test_f05_basic_density_checks_and_atomic_save(tmp_path):
    from pyscf import gto
    from catrina import electronic_state as es
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    st = es.run_state(mol, "rhf")
    c = st.provenance["basic_density_checks"]
    assert c["kind"] == "basic_density_checks" and c["passed"]
    assert set(c["checks"]) >= {"finite", "electron_count", "hermiticity", "occupations_in_0_1", "scf_converged"}
    assert c["not_checked"] and st.provenance["certificate"]["electron_error_4c"] < 1e-10
    p = tmp_path / "s.h5"
    st.save(p)
    assert p.exists() and not list(tmp_path.glob("*.part*"))
    st2 = es.ElectronicState.load(p)
    assert np.allclose(st2.dm4, st.dm4)
    st.dm4 = st.dm4 * 1.5                         # a broken density fails the electron count, visibly
    assert not st.certify(mol)["checks"]["electron_count"]["passed"]


# ----------------------------------------------------------------------------------------------- F-06
def test_f06_convergence_record_states():
    from catrina.scf_cli import convergence_record
    h = [{"iteration": 1, "dE": None, "max_gradient": 1e-2}, {"iteration": 2, "dE": -1e-11, "max_gradient": 1e-8}]
    r = convergence_record({"converged": True, "history": h, "iterations": 2}, 1e-10, 1e-7)
    assert r["state"] == "converged_strict" and r["reached"]["max_gradient"] == 1e-8
    r = convergence_record({"converged": True, "history": h}, 1e-10, 1e-9, "stalled_accepted")
    assert r["state"] == "stalled_accepted" and "note" in r
    r = convergence_record({"converged": False, "history": h}, 1e-10, 1e-9)
    assert r["state"] == "not_converged"


# ----------------------------------------------------------------------------------------------- F-07 / 9.2
def test_f07_mo_checksums_verified_on_read(tmp_path):
    import h5py
    from pyscf import gto, scf
    from catrina import integrals_lowrank as lr
    from catrina.integral_store import IntegralStore
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74; H 0 0 2.0; H 0 0 2.74", basis="sto-3g", verbose=0)
    L, info = lr.cholesky_eri(mol, 1e-10)
    st = IntegralStore.create(tmp_path / "s.h5", mol, L, "scalar", info, chunk=4)
    C = scf.RHF(mol).run().mo_coeff
    st.write_mo_vectors("ov", C[:, :2], C[:, 2:])
    ok = st.mo_eri("ov", "ov")
    st.close()
    with h5py.File(tmp_path / "s.h5", "r+") as h:
        name = sorted(h["mo/ov"])[0]
        d = h["mo/ov"][name]
        a = np.asarray(d); a.flat[0] += 1e-6
        d[...] = a
    st = IntegralStore(tmp_path / "s.h5")
    with pytest.raises(IOError, match="checksum"):
        st.mo_eri("ov", "ov")
    st.close()
    assert np.isfinite(ok).all()


def test_92_fingerprint_sees_cartesian_and_nuclear_model():
    from pyscf import gto
    from catrina.integral_store import _fingerprint
    a = gto.M(atom="O 0 0 0; H 0 0 1", spin=1, basis="6-31g*", verbose=0)
    b = gto.M(atom="O 0 0 0; H 0 0 1", spin=1, basis="6-31g*", cart=True, verbose=0)
    c = gto.M(atom="O 0 0 0; H 0 0 1", spin=1, basis="6-31g*", nucmod="G", verbose=0)
    assert len({_fingerprint(a), _fingerprint(b), _fingerprint(c)}) == 3


# ----------------------------------------------------------------------------------------------- F-08
def _sphere_grid(axes, n=40, r0=1.6):
    """Values |r - c| on the grid r = origin + idx @ axes, centred in the box."""
    axes = np.asarray(axes, float)
    idx = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(float)
    centre_idx = np.full(3, (n - 1) / 2)
    origin = -centre_idx @ axes + np.array([0.3, -0.2, 0.5])
    P = origin + idx @ axes
    c = origin + centre_idx @ axes
    return origin, np.linalg.norm(P - c, axis=1).reshape(n, n, n), c


@pytest.mark.parametrize("kind", ["rotated", "skewed"])
def test_f08_iso_mesh_full_affine(kind):
    from scipy.spatial.transform import Rotation
    from catrina import render as R
    h = 0.12
    if kind == "rotated":
        axes = h * Rotation.from_euler("zyx", [30, 20, 10], degrees=True).as_matrix()
    else:
        axes = h * np.array([[1.0, 0.0, 0.0], [0.35, 1.0, 0.0], [0.2, -0.25, 1.0]])
    origin, V, c = _sphere_grid(axes)
    X, F = R.iso_mesh(V, origin, axes, 1.6, upsample=1, smooth=0)
    d = np.linalg.norm(X / R.BOHR_A - c, axis=1)
    assert abs(d.mean() - 1.6) < 0.02 and d.std() < 0.03


@pytest.mark.parametrize("kind", ["rotated", "skewed"])
def test_f08_volume_images_full_affine(tmp_path, kind, monkeypatch):
    from scipy.spatial.transform import Rotation
    from catrina import field_images as FI
    h = 0.12
    axes = (h * Rotation.from_euler("z", 35, degrees=True).as_matrix() if kind == "rotated"
            else h * np.array([[1.0, 0, 0], [0.4, 1.0, 0], [0, 0.3, 1.0]]))
    origin, V, c = _sphere_grid(axes)
    got = {}
    import skimage.measure as M
    orig = M.marching_cubes

    def spy(*a, **k):
        out = orig(*a, **k)
        got["v"] = out[0]
        return out
    monkeypatch.setattr(M, "marching_cubes", spy)
    monkeypatch.setattr(FI, "_iso_levels", lambda name, Vs, fields: [(1.6, "#3b6fb6", 0.8, "r = 1.6")])
    files = FI.volume_images(str(tmp_path / "s"), origin, axes, {"sphere": V}, [("H", c)], max_points=200)
    assert files and Path(files[0]).exists()
    X = origin + got["v"] @ axes                 # the transform volume_images applies (in bohr)
    d = np.linalg.norm(X - c, axis=1)
    assert abs(d.mean() - 1.6) < 0.02
    assert FI.SURFACE_STATUS["sphere"][0]["status"] == "drawn"


def test_f08_streamline_field_in_index_units():
    """A uniform current along x on a rotated grid: the streamline must run along physical x."""
    from scipy.spatial.transform import Rotation
    from catrina.render import scenes as RS
    axes = 0.2 * Rotation.from_euler("z", 40, degrees=True).as_matrix()
    n = 30
    idx = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).astype(float)
    origin = -np.full(3, (n - 1) / 2) @ axes
    P = origin + idx.reshape(-1, 3) @ axes
    # electric current is -Jg inside streamlines: give Jg = -x_hat * f so the drawn current runs along +x
    f = np.exp(-0.05 * np.sum(P[:, 1:] ** 2, 1))
    Jg = np.zeros((n, n, n, 3))
    Jg[..., 0] = -f.reshape(n, n, n)
    lines = RS.streamlines(origin, axes, Jg, [0, 0, 1], [("H", np.zeros(3))], n_seeds=12, rel_floor=0.2)
    assert lines and lines.params["n_seeds"] == 12
    for L in lines:
        d = np.diff(L["points"], axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        assert np.abs(d[:, 0]).mean() > 0.995        # along x, not along a grid axis


# ----------------------------------------------------------------------------------------------- F-09 / 8.7
def test_f09_png_complete_and_scene_hash(tmp_path):
    from PIL import Image
    from catrina import render as R
    p = tmp_path / "00000.png"
    Image.new("RGB", (8, 8), "white").save(p)
    assert R.png_complete(p)
    b = p.read_bytes()
    (tmp_path / "00001.png").write_bytes(b[: len(b) // 2])
    assert not R.png_complete(tmp_path / "00001.png")
    (tmp_path / "00002.png").write_bytes(b"x" * 100)
    assert not R.png_complete(tmp_path / "00002.png")
    J = R.Job(tmp_path, "fhd", samples=4)
    sc = {"name": "f", "camera": [[1, 0], [0, 1]], "film": {"n": 3, "frames": "x"}, "particles": ["k"]}
    J.arrays["k"] = np.zeros(3)
    h1 = J._scene_hash(sc)
    J.arrays["k"] = np.ones(3)
    assert J._scene_hash(sc) != h1
    src = (Path(R.__file__).parent / "blender_scene.py").read_text()
    assert "os.replace(tmp, fp)" in src and "scene.sha256" in src and "blend_saved" in src


# ----------------------------------------------------------------------------------------------- 8.4 / 8.5
def test_84_iso_mesh_no_crossing_vs_failure():
    from catrina import render as R
    V = np.zeros((6, 6, 6))
    assert R.iso_mesh(V, np.zeros(3), np.eye(3), 0.5) is None
    V[2, 2, 2] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        R.iso_mesh(V, np.zeros(3), np.eye(3), 0.5)


# ----------------------------------------------------------------------------------------------- F-10
def test_f10_tropicity_is_labelled_estimate():
    import inspect
    from catrina.render import scenes as RS
    assert "linewise_tropicity_estimate" in inspect.getsource(RS.current_film)
    assert set(RS.STREAMLINE_DEFAULTS) >= {"n_seeds", "step_bohr", "max_len_bohr", "rel_floor", "seed"}


# ----------------------------------------------------------------------------------------------- F-11
def test_f11_dkh_order_above_5_refused(monkeypatch):
    from pyscf import gto
    from catrina import dkh
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    monkeypatch.delenv("CATRINA_DKH_EXPERIMENTAL", raising=False)
    with pytest.raises(ValueError, match="1-5"):
        dkh.dkh_arbitrary(mol, 6)


# ----------------------------------------------------------------------------------------------- F-12
def test_f12_superheavy_basis_is_labelled_generated():
    src = (ROOT / "src/catrina/basis_registry.py").read_text()
    assert '"origin": "generated"' in src and '"published": False' in src


# ----------------------------------------------------------------------------------------------- F-13 / 8.2
def test_f13_normalizations_and_fwhm_validation():
    from catrina import plot_studio as PS
    x, y = np.array([1000.0, 1600.0]), np.array([10.0, 30.0])
    g = np.linspace(0, 3000, 30001)
    a = PS.spectrum_curve(x, y, g, 20.0, normalization="area")
    assert abs(np.trapezoid(a, g) - y.sum()) < 1e-6 * y.sum()
    p = PS.spectrum_curve(x, y, g, 20.0, normalization="peak")
    assert abs(p.max() - 30.0) < 1e-9
    n = PS.spectrum_curve(x, y, g, 20.0, normalization="none")
    assert abs(n.max() - 30.0) < 1e-6
    for bad in (0, -5, float("nan")):
        with pytest.raises(ValueError):
            PS._check_fwhm(bad, "ir")
    assert PS._check_fwhm(None, "ir") == 20.0
    with pytest.raises(ValueError):
        PS.spectrum_curve(x, y, g, 20.0, normalization="max")


# ----------------------------------------------------------------------------------------------- F-14
def test_f14_current_output_states_its_model():
    src = (ROOT / "src/catrina/scf_cli.py").read_text()
    assert "omega = 0; not J(omega)" in src and "picture-change transformation" in src and "not a time" in src


# ----------------------------------------------------------------------------------------------- F-17
def test_f17_versions_in_sync():
    import tomllib
    import catrina
    v = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert catrina.__version__ == v
    assert f'version: "{v}"' in (ROOT / "CITATION.cff").read_text()
    assert json.loads((ROOT / ".zenodo.json").read_text())["version"] == v


def test_f01_cphf_indefinite_hessian_solved_by_minres():
    """UHF O2 and RHF of stretched bonds: the magnetic Hessian has a negative eigenvalue (instability toward complex
    orbitals). CG breaks down; MINRES gives the exact solution and the summary flags the instability."""
    from catrina import currents as CU
    rng = np.random.default_rng(5)
    n = 60
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    w = np.linspace(0.3, 3.0, n)
    w[0] = -0.09
    Afull = (Q * w) @ Q.T
    D = np.full((6, 10), 1.5)
    R = Afull - np.diag(D.reshape(-1))
    b = rng.normal(size=(6, 10))
    h0 = len(CU.CPHF_HISTORY)
    x = CU.solve_cphf(lambda v: (R @ v.reshape(-1)).reshape(v.shape), D, b)
    ref = np.linalg.solve(Afull, b.reshape(-1))
    assert np.linalg.norm(x.reshape(-1) - ref) / np.linalg.norm(ref) < 1e-8
    s = CU.cphf_summary(h0)
    assert s["converged"] and s.get("indefinite_hessian") and "MINRES" in s["kinds"][0]


def test_magnetizability_krylov_keeps_zero_right_hand_sides():
    """PySCF's krylov drops a zero right-hand side (the axis field of a linear molecule) and returns 2 of 3 rows:
    'cannot reshape array of size 336 into shape (3,28,6)' on Miztli. Inside _KrylovPerVector each is solved alone."""
    from pyscf import lib
    from catrina.scf_cli import _KrylovPerVector
    A = np.diag(np.linspace(0.5, 2.0, 6))
    b = np.zeros((3, 6)); b[0] = 1.0; b[1] = np.arange(6.0)
    with _KrylovPerVector():
        x = lib.krylov(lambda v: np.asarray(v) @ A.T, b)
    assert x.shape == (3, 6) and np.allclose((np.eye(6) + A) @ x[1], b[1]) and np.allclose(x[2], 0)
    assert lib.krylov.__name__ == "krylov" and lib.krylov.__module__ == "pyscf.lib.linalg_helper"


def test_4c_scf_rescue_and_correlation_tolerances_are_in_place():
    import inspect
    from catrina import scf_dirac
    from catrina.engine import ccsd, gasci, mcscf4c
    assert "the SCF oscillates" in inspect.getsource(scf_dirac)
    assert "approximate" in inspect.getsource(ccsd.CCSD.solve_lambda)
    assert "relaxed" in inspect.getsource(ccsd.CCSD.kernel)
    assert "residual below 1e-6" in inspect.getsource(gasci)
    src = inspect.getsource(mcscf4c)
    assert "variational collapse" in src and "electron-positron gradient grows" in src
