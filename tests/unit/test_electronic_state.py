"""Common electronic-state model: registry, conversions to the 4c layout, persistence."""
import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.dft import gen_grid, numint, r_numint

from catrina import electronic_state as es

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


@pytest.fixture(scope="module")
def mol():
    return gto.M(atom=WATER, basis="6-31g", verbose=0)


def test_registry_and_specs():
    with pytest.raises(ValueError, match="two-component"):
        es.parse_state_spec("rhf/x2c1e")
    with pytest.raises(ValueError, match="functional"):
        es.parse_state_spec("rks")
    with pytest.raises(ValueError, match="unknown method"):
        es.parse_state_spec("ccsd")
    p = es.parse_state_spec("gks/pbe0/x2c1e/df")
    assert p == {"method": "gks", "xc": "pbe0", "hamiltonian": "x2c1e", "eri": "df", "interaction": "coulomb"}
    assert es.parse_state_spec("dhf/breit")["interaction"] == "breit"
    with pytest.raises(ValueError, match="four-component"):
        es.parse_state_spec("rks/b3lyp/gaunt")
    assert es.parse_state_spec("dks/b3lyp")["hamiltonian"] == "dc"


@pytest.mark.parametrize("spec", ["rhf", "uks/pbe", "gks/pbe/x2c1e", "rhf/sfx2c1e", "dhf"])
def test_electron_number_in_common_layout(mol, spec):
    st = es.run_state(mol, spec)
    assert st.converged and st.provenance["certificate"]["electron_error_4c"] < 1e-10
    g = gen_grid.Grids(mol); g.level = 4; g.build()
    assert abs(g.weights @ es.density_on_points(mol, st.dm4, g.coords) - 10) < 1e-6


def test_four_component_density_equals_spinor_evaluation(mol):
    st = es.run_state(mol, "dhf")
    P = np.array([0, 0, 0.1173 / 0.52917721]) + np.random.default_rng(0).normal(scale=0.05, size=(200, 3))
    ni = r_numint.RNumInt()
    r = ni.eval_rho(mol, ni.eval_ao(mol, P, with_s=True), st.dm_native, xctype="LDA")
    r = np.real(r[0] if r.ndim > 1 else r)
    assert np.abs(es.density_on_points(mol, st.dm4, P) - r).max() < 1e-10 * r.max()


def test_nonrelativistic_density_unchanged(mol):
    st = es.run_state(mol, "uks/pbe")
    P = np.random.default_rng(1).normal(size=(100, 3))
    ref = numint.eval_rho(mol, numint.eval_ao(mol, P), st.dm_native[0] + st.dm_native[1])
    assert np.abs(es.density_on_points(mol, st.dm4, P) - ref).max() < 1e-12


def test_x2c_picture_change_at_nucleus(mol):
    """Picture-changed X2C density: the small component is present and the density at the O nucleus differs
    from the uncorrected two-component density (the picture-change error is largest at the nuclei)."""
    st = es.run_state(mol, "rhf/sfx2c1e")
    n = mol.nao_nr()
    assert np.abs(st.dm4[2 * n:, 2 * n:]).max() > 0
    O = np.array([[0, 0, 0.1173 / 0.52917721]])
    D2 = es.spin_orbital_density("r", np.asarray(st.dm_native), n)
    no_pc = es.density_on_points(mol, es.dm4_from_two_component(D2), O)
    assert es.density_on_points(mol, st.dm4, O)[0] != pytest.approx(no_pc[0], rel=1e-6)


def test_save_and_load(tmp_path, mol):
    st = es.run_state(mol, "rks/b3lyp")
    st.save(tmp_path / "s.h5")
    st2 = es.ElectronicState.load(tmp_path / "s.h5")
    assert st2.e_tot == st.e_tot and np.array_equal(st2.dm4, st.dm4)
    assert st2.provenance["certificate"] == st.provenance["certificate"]


def test_dirac_open_shell_ions():
    for ch in (-1, 1):
        m = gto.M(atom=WATER, basis="6-31g", charge=ch, spin=1, verbose=0)
        st = es.run_state(m, "dhf")
        r = scf.DHF(m); r.conv_tol = 1e-11; e = r.kernel()
        assert st.converged and abs(st.e_tot - e) < 1e-7
