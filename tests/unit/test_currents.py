"""Induced current density (GIAO): gauge-origin independence (translation), open shells (UHF = RHF for a closed
shell, translation invariance of an open-shell cation), the scalar-relativistic current, planes by points or
vectors, cubes, and the field operations of catrina-field (integration, arithmetic, flux, VTK/cube output)."""
import numpy as np
import pytest

pytest.importorskip("pyscf")
from pyscf import gto  # noqa: E402

from catrina import currents as CU  # noqa: E402
from catrina import fieldops as FO  # noqa: E402
from catrina.scf_native import NativeSCF  # noqa: E402

SHIFT = np.array([0.9, -1.3, 0.6])
PTS = np.array([[0.3, 0.2, 0.5], [0.7, -0.4, 1.1], [-0.6, 0.5, -0.3]])


def _tensor(atoms, method, basis="6-31g", charge=0, spin=0, shift=np.zeros(3), xc=None, ham="nr", rel=False):
    mol = gto.M(atom=[(a, np.asarray(x) + shift) for a, x in atoms], basis=basis, unit="Bohr", charge=charge,
                spin=spin, verbose=0)
    s = NativeSCF(mol, method, ham, xc, conv=1e-11)
    r = s.kernel()
    if rel:
        from catrina import currents_rel as CR
        J = CR.ScalarRelativisticCurrentDensity(s, r)
    else:
        J = CU.CurrentDensity(s, r)
    return J.tensor(PTS + shift)


WATER = [("O", [0, 0, 0.2217]), ("H", [0, 1.4309, -0.8867]), ("H", [0, -1.4309, -0.8867])]
CO = [("C", [0, 0, 0]), ("O", [0, 0, 2.132])]


def test_gauge_origin_independence_rhf():
    a = _tensor(WATER, "rhf")
    b = _tensor(WATER, "rhf", shift=SHIFT)
    assert np.abs(a - b).max() < 1e-6 * max(1.0, np.abs(a).max())
    assert np.abs(a).max() > 1e-3


def test_open_shell_uhf_equals_rhf_for_closed_shell():
    a = _tensor(CO, "rhf")
    b = _tensor(CO, "uhf")
    assert np.abs(a - b).max() < 1e-6


def test_open_shell_cation_translation():
    a = _tensor(WATER, "uhf", charge=1, spin=1)
    b = _tensor(WATER, "uhf", charge=1, spin=1, shift=SHIFT)
    assert np.abs(a - b).max() < 1e-6


def test_uks_open_shell_translation():
    a = _tensor(WATER, "uks", charge=1, spin=1, xc="pbe")
    b = _tensor(WATER, "uks", charge=1, spin=1, xc="pbe", shift=SHIFT)
    assert np.abs(a - b).max() < 1e-5


@pytest.mark.slow
def test_scalar_relativistic_current_hbr():
    """sfX2C-1e current of HBr: small residual gauge dependence (resolution of the identity) and a nonzero
    relativistic change."""
    hbr = [("Br", [0, 0, 0]), ("H", [0, 0, 2.673])]
    nr = _tensor(hbr, "rhf", basis="cc-pvdz")
    a = _tensor(hbr, "rhf", basis="cc-pvdz", ham="sfx2c1e", rel=True)
    b = _tensor(hbr, "rhf", basis="cc-pvdz", ham="sfx2c1e", rel=True, shift=SHIFT)
    big = np.abs(a).max()
    assert np.abs(a - b).max() < 5e-3 * big
    assert np.abs(a - nr).max() > 1e-4 * big


def test_plane_frames():
    mol = gto.M(atom="C 0 0 0; C 1.4 0 0; C 0.7 1.2 0", basis="sto-3g", verbose=0)
    o, e1, e2, n = CU.plane_frame(mol, "points:0,0,1;1,0,1;0,1,1")
    assert np.allclose(np.abs(n), [0, 0, 1]) and abs(e1 @ e2) < 1e-12
    assert np.allclose(o, np.array([0, 0, 1]) / CU.BOHR_A)
    o, e1, e2, n = CU.plane_frame(mol, "vectors:0,0,0;0,0,1;1,0,0")
    assert np.allclose(np.abs(n), [0, 1, 0])
    o, e1, e2, n = CU.plane_frame(mol, "atoms:1,2,3")
    assert np.allclose(np.abs(n), [0, 0, 1])
    with pytest.raises(ValueError):
        CU.plane_frame(mol, "points:0,0,0;1,0,0;2,0,0")


def test_plane_map_flux_and_field_operations(tmp_path):
    mol = gto.M(atom=[(a, x) for a, x in WATER], basis="sto-3g", unit="Bohr", verbose=0)
    s = NativeSCF(mol, "rhf", "nr", conv=1e-10)
    r = s.kernel()
    J = CU.CurrentDensity(s, r)
    o, e1, e2, n = CU.plane_frame(mol, "vectors:0,0,0;0,1,0;0,0,1")      # the molecular plane (yz)
    pm = CU.plane_map(J, o, e1, e2, n, field=[1, 0, 0], half=4.0, n=31)
    G = pm["grids"]
    # with the field normal to the plane, the current stays in the plane of the molecule: no flux through it
    assert np.abs(G["J_n"]).max() < 1e-8 * max(1.0, np.abs(G["J_abs"]).max())
    assert abs(FO.integrate_plane(pm, "J_n")) < 1e-8
    st = FO.plane_stats(pm, "J_abs")
    assert st["min"] >= 0 and st["area"] == pytest.approx(64.0, rel=1e-12)
    # arithmetic: |J| from the components
    out = FO.plane_calc("sqrt(J_u**2 + J_v**2 + J_n**2) - J_abs", {"P": pm})
    assert np.abs(out["grids"]["result"]).max() < 1e-12
    with pytest.raises(ValueError):
        FO.evaluate("__import__('os')", {"a": 1})
    FO.save_plane_vtk(pm, tmp_path / "p.vtk")
    assert (tmp_path / "p.vtk").read_text().startswith("# vtk DataFile")
    # cube: write, read back, integrate
    lo, axes, Jg = CU.cube_field(J, mol, [1, 0, 0], spacing=0.6, margin=2.0)
    FO.save_vector_cube(str(tmp_path / "w"), lo, axes, Jg, [(8, mol.atom_coord(0))], "test")
    cubes = sorted(p.name for p in tmp_path.glob("w_*.cube"))
    assert cubes == ["w_Jabs.cube", "w_Jx.cube", "w_Jy.cube", "w_Jz.cube"]
    tot = FO.integrate_cube(str(tmp_path / "w_Jabs.cube"))
    assert tot > 0
