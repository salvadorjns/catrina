"""Properties from wave-function files (catrina.wfn_fields): WFX/WFN export and re-reading, analytic derivatives
against finite differences, the local virial theorem, ELF limits, open shells, the volume/plane writers
(cube, VTI, DX, XSF, VTS) and the catrina-field plane/cube/points commands; the magnetic options of
catrina-scf (NICS at points and on planes, magnetizability, spin-spin couplings, NR hyperfine) and the
'--basis file' / '--no-scf' workflow starting from a WFX file."""
import json

import numpy as np
import pytest

pytest.importorskip("pyscf")
from pyscf import gto, scf  # noqa: E402

from catrina import wfn_fields as WF  # noqa: E402

WATER = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"


@pytest.fixture(scope="module")
def water():
    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    return mol, mf


@pytest.fixture(scope="module")
def oh():
    mol = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="6-31g*", spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-11)
    return mol, mf


def _points(n=60, seed=3):
    return np.random.default_rng(seed).normal(scale=1.2, size=(n, 3)) + np.array([0, 0, 0.4])


def test_derivatives_against_finite_differences(water):
    mol, mf = water
    f = WF.WaveFunctionField.from_result(mol, mf)
    P = _points(12)
    h = 1e-4
    v = f.evaluate(P, ["rho", "grad", "lap"])
    lap_fd = np.zeros(len(P))
    for k in range(3):
        d = np.zeros(3); d[k] = h
        lap_fd += (f.evaluate(P + d, ["rho"])["rho"] - 2 * v["rho"] + f.evaluate(P - d, ["rho"])["rho"]) / h ** 2
    assert np.allclose(v["lap"], lap_fd, rtol=1e-4, atol=1e-6)
    g_fd = np.stack([(f.evaluate(P + h * e, ["rho"])["rho"] - f.evaluate(P - h * e, ["rho"])["rho"]) / (2 * h)
                     for e in np.eye(3)])
    assert np.allclose(v["grad"], np.linalg.norm(g_fd, axis=0), rtol=1e-6, atol=1e-9)


def test_energy_densities_and_bounds(water):
    mol, mf = water
    f = WF.WaveFunctionField.from_result(mol, mf)
    v = f.evaluate(_points(), ["rho", "lap", "G", "K", "V", "H", "elf", "lol", "rdg"])
    assert np.allclose(2 * v["G"] + v["V"], v["lap"] / 4)            # local virial theorem
    assert np.allclose(v["H"], v["G"] + v["V"])
    assert np.allclose(v["K"], v["G"] - v["lap"] / 4)
    assert np.all(v["G"] >= 0)
    for k in ("elf", "lol"):
        assert np.all((v[k] >= 0) & (v[k] <= 1))
    # one occupied orbital: ELF = 1 (H2 at the bond midpoint and anywhere)
    h2 = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="cc-pvdz", verbose=0)
    m2 = scf.RHF(h2).run()
    e = WF.WaveFunctionField.from_result(h2, m2).evaluate(_points(20) * 0.5, ["elf"])["elf"]
    assert np.allclose(e, 1.0, atol=1e-8)
    # integral of rho on the default cube grid
    o, axes, fl = f.cube(["rho"], spacing=0.15, margin=5.0)
    assert abs(fl["rho"].sum() * abs(np.linalg.det(axes)) - 10.0) < 0.05


def test_esp_matches_pyscf(water):
    mol, mf = water
    f = WF.WaveFunctionField.from_result(mol, mf)
    P = _points(8) + np.array([0, 0, 2.5])
    v = f.evaluate(P, ["esp"])["esp"]
    dm = mf.make_rdm1()
    ref = []
    for p in P:
        with mol.with_rinv_origin(p):
            el = np.einsum("ij,ji->", mol.intor("int1e_rinv"), dm)
        nuc = sum(mol.atom_charge(i) / np.linalg.norm(p - mol.atom_coord(i)) for i in range(mol.natm))
        ref.append(nuc - el)
    assert np.allclose(v, ref, atol=1e-10)


@pytest.mark.parametrize("fmt", ["wfx", "wfn"])
def test_export_roundtrip_closed_shell(tmp_path, water, fmt):
    mol, mf = water
    w = getattr(WF, f"write_{fmt}")(tmp_path / f"w.{fmt}", mol, [mf.mo_coeff], [mf.mo_occ], [mf.mo_energy],
                                     mf.e_tot, "water")
    assert w["orbitals"] == 5
    f = WF.WaveFunctionField.from_file(tmp_path / f"w.{fmt}")
    g = WF.WaveFunctionField.from_result(mol, mf)
    P = _points()
    a, b = f.evaluate(P, ["rho", "lap", "elf"]), g.evaluate(P, ["rho", "lap", "elf"])
    tol = 1e-12 if fmt == "wfx" else 1e-7          # WFN: fixed 8-digit coefficients
    for k in a:
        assert np.max(np.abs(a[k] - b[k])) <= tol * max(1.0, np.max(np.abs(b[k])))
    assert abs(f.nelectron - 10) < 1e-10


def test_export_roundtrip_open_shell(tmp_path, oh):
    mol, mf = oh
    WF.write_wfx(tmp_path / "oh.wfx", mol, list(mf.mo_coeff), list(mf.mo_occ), list(mf.mo_energy), mf.e_tot)
    f = WF.WaveFunctionField.from_file(tmp_path / "oh.wfx")
    assert f.unrestricted
    g = WF.WaveFunctionField.from_result(mol, mf)
    P = _points()
    a, b = f.evaluate(P, ["rho", "spin", "elf", "lol"]), g.evaluate(P, ["rho", "spin", "elf", "lol"])
    for k in a:
        assert np.allclose(a[k], b[k], atol=1e-11)
    o, axes, fl = g.cube(["spin"], spacing=0.2, margin=5.0)
    assert abs(fl["spin"].sum() * abs(np.linalg.det(axes)) - 1.0) < 0.02


def test_writers_and_orbitals(tmp_path, water):
    mol, mf = water
    f = WF.WaveFunctionField.from_result(mol, mf)
    o, axes, fl = f.cube(["rho", "mo:homo"], spacing=0.4, margin=3.0)
    files = WF.save_volume(str(tmp_path / "w"), o, axes, fl, f.atoms(), ("cube", "vti", "dx", "xsf", "npz"))
    names = {p.name for p in map(__import__("pathlib").Path, files)}
    assert {"w_rho.cube", "w_mo_homo.cube", "w.vti", "w_rho.dx", "w.xsf", "w.npz"} <= names
    assert ":" not in "".join(names)
    homo = f._mo_index("mo:homo")
    assert homo == (0, 4) and f._mo_index("mo:lumo+1") == (0, 6) and f._mo_index("mo:3") == (0, 2)
    # DX re-read: the values in the file are the grid
    txt = (tmp_path / "w_rho.dx").read_text().split("data follows\n")[1].split("attribute")[0]
    assert np.allclose(np.array(txt.split(), float), fl["rho"].reshape(-1), rtol=1e-7)
    vtk = pytest.importorskip("vtk")
    from vtk.util.numpy_support import vtk_to_numpy
    r = vtk.vtkXMLImageDataReader(); r.SetFileName(str(tmp_path / "w.vti")); r.Update()
    img = r.GetOutput()
    rho = vtk_to_numpy(img.GetPointData().GetArray("rho"))
    k = int(np.argmax(rho))
    assert np.linalg.norm(np.array(img.GetPoint(k)) - mol.atom_coord(0)) < 0.4   # maximum at the O nucleus
    pm = f.plane("atoms:1,2,3", ["rho", "lap"], points=21)
    pf = WF.save_plane(str(tmp_path / "p"), pm, f.atoms(), ("npz", "csv", "vtk", "vts", "cube"))
    assert len(pf) == 6
    r2 = vtk.vtkXMLStructuredGridReader(); r2.SetFileName(str(tmp_path / "p.vts")); r2.Update()
    assert r2.GetOutput().GetNumberOfPoints() == 441


def test_catrina_field_commands(tmp_path, water, capsys):
    from catrina import fieldops
    mol, mf = water
    WF.write_wfx(tmp_path / "w.wfx", mol, [mf.mo_coeff], [mf.mo_occ], [mf.mo_energy], mf.e_tot)
    stem = str(tmp_path / "w")
    assert fieldops.main(["plane", str(tmp_path / "w.wfx"), "--plane", "atoms:1,2,3", "--props", "rho,lap,elf",
                          "--points", "31", "--formats", "npz,vtk", "-o", stem]) == 0
    assert (tmp_path / "w_plane.cplane.npz").exists() and (tmp_path / "w_plane.vtk").exists()
    assert fieldops.main(["cube", str(tmp_path / "w.wfx"), "--props", "rho", "--spacing", "0.4",
                          "--formats", "cube,vti,dx,xsf", "-o", stem]) == 0
    for n in ("w_grid_rho.cube", "w_grid.vti", "w_grid_rho.dx", "w_grid.xsf"):
        assert (tmp_path / n).exists()
    js = tmp_path / "pts.json"
    assert fieldops.main(["points", str(tmp_path / "w.wfx"), "--at", "0,0,0.3;0,0.4,0.45", "--props",
                          "rho,lap,H", "--json", str(js)]) == 0
    d = json.loads(js.read_text())
    ref = WF.WaveFunctionField.from_result(mol, mf).evaluate(np.array([[0, 0, 0.3], [0, 0.4, 0.45]]) / WF.BOHR_A,
                                                            ["rho"])["rho"]
    assert np.allclose([p["rho"] for p in d["points"]], ref, rtol=1e-10)
    # cube -> vti / dx / xsf conversion
    assert fieldops.main(["convert", str(tmp_path / "w_grid_rho.cube"), "--to", "vti", "-o", str(tmp_path / "c")]) == 0
    assert (tmp_path / "c.vti").exists()


@pytest.fixture(scope="module")
def water_xyz(tmp_path_factory):
    d = tmp_path_factory.mktemp("mag")
    p = d / "w.xyz"
    p.write_text("3\nwater\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n")
    return p


def test_cli_magnetic_options(water_xyz):
    from catrina import scf_cli
    d = water_xyz.parent
    assert scf_cli.main([str(water_xyz), "--method", "rhf", "--basis", "6-31g", "--nmr", "--nics",
                         "atoms:1,2|points:0,0,1.5", "--nics-plane", "atoms:1,2,3", "--nics-points", "9",
                         "--magnetizability", "--ssc", "all", "--outdir", str(d)]) == 0
    out = json.loads((d / "w_rhf_scf.json").read_text())
    nics = out["nics"]
    assert len(nics) == 2 and nics[0]["label"].startswith("midpoint")
    from catrina import nmr
    with pytest.raises(ValueError):
        nmr.nics_points(gto.M(atom=WATER, verbose=0), "atoms:1")
    assert out["nics_plane"]["NICS_zz_min_ppm"] <= out["nics_plane"]["NICS_zz_max_ppm"]
    chi = out["magnetizability_au"]["isotropic"]
    assert -3.2 < chi < -2.5                                         # water, 6-31G GIAO-RHF
    J = {r["pair"]: r["J_iso_Hz"] for r in out["spin_spin_couplings"]["pairs"]}
    assert J["H2-O1"] == pytest.approx(J["H3-O1"], abs=1e-6)
    assert -110 < J["H2-O1"] < -60                                   # 1J(17O,1H), RHF
    assert J["H3-H2"] < 0


def test_cli_nics_shielding_at_nucleus_equals_nmr(water_xyz):
    """NICS at the position of a nucleus is minus the nuclear shielding tensor (same GIAO response)."""
    from catrina import scf_cli
    d = water_xyz.parent
    X = np.array([0, 0.757, 0.587])
    assert scf_cli.main([str(water_xyz), "--method", "rhf", "--basis", "6-31g", "--nmr", "--nics",
                         f"points:{X[0]},{X[1]},{X[2]}", "--outdir", str(d / "n2")]) == 0
    out = json.loads((d / "n2" / "w_rhf_scf.json").read_text())
    sig_h = out["nmr_shielding_ppm"]["isotropic"][1]
    assert out["nics"][0]["NICS_iso_ppm"] == pytest.approx(-sig_h, abs=1e-6)


def test_cli_hyperfine_uhf(tmp_path):
    from catrina import scf_cli
    p = tmp_path / "oh.xyz"
    p.write_text("2\nOH\nO 0 0 0\nH 0 0 0.97\n")
    assert scf_cli.main([str(p), "--method", "uhf", "--basis", "6-31g", "--multiplicity", "2", "--hyperfine", "1,2",
                         "--outdir", str(tmp_path)]) == 0
    out = json.loads((tmp_path / "oh_uhf_scf.json").read_text())
    hf = out["hyperfine_nr"]
    assert set(hf) == {"O1", "H2"}
    assert hf["H2"]["isotropic_MHz"] < 0                             # negative spin density at H in OH


def test_cli_from_wfx_file_basis_and_no_scf(tmp_path, water):
    from catrina import scf_cli
    mol, mf = water
    WF.write_wfx(tmp_path / "w.wfx", mol, [mf.mo_coeff], [mf.mo_occ], [mf.mo_energy], mf.e_tot, "water")
    # no SCF: orbitals as they are, re-exported unchanged
    assert scf_cli.main([str(tmp_path / "w.wfx"), "--method", "rhf", "--basis", "file", "--no-scf", "--wfx",
                         "--point-nucleus", "--outdir", str(tmp_path / "a")]) == 0
    f0 = WF.WaveFunctionField.from_file(tmp_path / "w.wfx")
    f1 = WF.WaveFunctionField.from_file(tmp_path / "a" / "w_rhf.wfx")
    P = _points(30)
    assert np.allclose(f0.evaluate(P, ["rho"])["rho"], f1.evaluate(P, ["rho"])["rho"], atol=1e-12)
    out = json.loads((tmp_path / "a" / "w_rhf_scf.json").read_text())
    assert out["e_tot"] == pytest.approx(mf.e_tot, abs=1e-9)
    # GIAO shielding requested: CATRINA converges the SCF in the file's basis from the file density
    assert scf_cli.main([str(tmp_path / "w.wfx"), "--method", "rhf", "--basis", "file", "--no-scf", "--nmr",
                         "--point-nucleus", "--outdir", str(tmp_path / "b")]) == 0
    out = json.loads((tmp_path / "b" / "w_rhf_scf.json").read_text())
    assert out["converged"] and out["iterations"] >= 1
    assert out["e_tot"] <= mf.e_tot + 1e-8                           # uncontracted primitives: variationally lower


def test_stored_correlated_density_from_fchk(tmp_path):
    """A 'Total CC Density' block of a Gaussian fchk is used (through its natural orbitals) when present; here it
    is a copy of the SCF density, so every property must equal the one from the orbitals."""
    import re
    from pathlib import Path
    src = Path(__file__).parents[1] / "data" / "other_programs" / "gaussian16_water_ccsd.fchk"
    t = src.read_text()
    blk = re.search(r"Total SCF Density.*?\n((?:\s+-?\d\.\d+E[+-]\d+.*\n)+)", t).group(0)
    (tmp_path / "cc.fchk").write_text(t.replace(blk, blk + blk.replace("Total SCF Density", "Total CC Density ")))
    f0 = WF.WaveFunctionField.from_file(src)
    f1 = WF.WaveFunctionField.from_file(tmp_path / "cc.fchk")
    assert "CC density" in f1.source and abs(f1.nelectron - 10) < 1e-6
    P = _points(40)
    a, b = f0.evaluate(P, ["rho", "lap", "elf", "esp"]), f1.evaluate(P, ["rho", "lap", "elf", "esp"])
    for k in a:
        assert np.max(np.abs(a[k] - b[k])) < 1e-5 * max(1.0, np.max(np.abs(a[k])))
    f2 = WF.WaveFunctionField.from_file(tmp_path / "cc.fchk", density="orbitals")
    assert "density" not in f2.source
    with pytest.raises(ValueError):
        WF.WaveFunctionField.from_file(src, density="MP2")


def test_plane_read_back_converts_to_vts(tmp_path, water):
    """A plane saved as .cplane.npz and read back (grids stored encoded) converts to VTK XML (.vts)."""
    from catrina import fieldops
    mol, mf = water
    f = WF.WaveFunctionField.from_result(mol, mf)
    WF.save_plane(str(tmp_path / "p"), f.plane("atoms:1,2,3", ["rho", "lap"], points=11), f.atoms(), ("npz",))
    assert fieldops.main(["convert", str(tmp_path / "p.cplane.npz"), "--to", "vts", "-o", str(tmp_path / "q")]) == 0
    txt = (tmp_path / "q.vts").read_text()
    assert txt.count("<DataArray") >= 3 and 'Name="rho"' in txt


def test_heavy_atom_wfx_basis_converges(tmp_path):
    """SbH3: a WFX file holds uncontracted Cartesian primitives, nearly linearly dependent for Sb (overlap eigenvalues
    ~1e-11); --basis file removes them and the SCF (and GIAO shieldings) converge."""
    from catrina import scf_cli
    p = tmp_path / "sbh3.xyz"
    p.write_text("4\nSbH3\nSb 0 0 0\nH 1.414 0 -0.956\nH -0.707 1.2246 -0.956\nH -0.707 -1.2246 -0.956\n")
    assert scf_cli.main([str(p), "--method", "rhf", "--basis", "x2c-SVPall", "--wfx", "--outdir", str(tmp_path)]) == 0
    assert scf_cli.main([str(tmp_path / "sbh3_rhf.wfx"), "--basis", "file", "--method", "rhf", "--nmr",
                         "--outdir", str(tmp_path / "b")]) == 0
    out = json.loads((tmp_path / "b" / "sbh3_rhf_rhf_scf.json").read_text())
    assert out["converged"] and out["iterations"] < 100
    assert len(out["nmr_shielding_ppm"]["isotropic"]) == 4
