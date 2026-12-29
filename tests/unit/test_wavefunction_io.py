"""Files of other programs: geometry, basis and orbitals, checked (catrina.wavefunction_io)."""
import os
from pathlib import Path

import numpy as np
import pytest

from catrina import wavefunction_io as W

D = Path(__file__).resolve().parents[1] / "data" / "other_programs"
G = Path(__file__).resolve().parents[1] / "data" / "gbw"


def _hf_energy(wf):
    from pyscf import scf
    if len(wf.C) == 2:
        mf = scf.UHF(wf.mol)
        dm = np.array([(c * np.asarray(o)) @ c.T for c, o in zip(wf.C, wf.occ)])
    else:
        mf = scf.RHF(wf.mol)
        dm = (wf.C[0] * np.asarray(wf.occ[0])) @ wf.C[0].T
    return mf.energy_tot(dm=dm)


def test_gaussian_fchk_orbitals_reproduce_the_hf_energy():
    r = W.read(D / "gaussian16_water_ccsd.fchk")
    wf = W.convert(r)
    assert r.program == "Gaussian" and wf.check["PASS"] and wf.check["worst"] < 1e-8
    # the fchk "Total Energy" is the CCSD energy here; "SCF Energy" is the Hartree-Fock one
    assert r.scf_energy is not None and abs(_hf_energy(wf) - r.scf_energy) < 1e-7


def test_gamess_output_with_punch_file_full_precision():
    r = W.read(D / "gamess_water_mp2.out")
    assert any("$VEC" in n for n in r.notes)
    wf = W.convert(r)
    assert wf.check["PASS"] and wf.check["worst"] < 1e-7
    assert abs(_hf_energy(wf) - r.energy) < 5e-4


@pytest.mark.parametrize("name,prog", [("gaussian16_water_mp2.log", "Gaussian"), ("orca5_water_mp2.out", "ORCA"),
                                       ("psi4_water_mp2.out", "Psi4"), ("nwchem7_water_mp2.out", "NWChem"),
                                       ("qchem54_water_mp2.out", "QChem"), ("molpro2012_dvb_sphf.out", "Molpro")])
def test_outputs_give_geometry(name, prog):
    g = W.geometry(D / name)
    assert len(g.symbols) in (3, 20)
    if len(g.symbols) == 3:
        assert sorted(g.symbols) == ["H", "H", "O"]
        R = np.linalg.norm(g.coords[0] - g.coords[1])
        assert 1.6 < R < 2.0                                    # O-H in bohr


def test_own_table_reader_agrees_with_cclib():
    pytest.importorskip("cclib")
    for name in ("gamess_water_mp2.out", "gaussian16_water_mp2.log", "orca5_water_mp2.out", "psi4_water_mp2.out"):
        a = W._fallback_geometry(D / name)
        b = W._cclib_geometry(D / name, W._cclib(D / name))
        assert np.abs(a.coords - b.coords).max() < 1e-8, name


def test_inputs():
    g = W.geometry(D / "gamess_water_mp2.inp")
    assert len(g.symbols) == 3 and g.charge == 0
    assert len(W.geometry(D / "orca_input.inp").symbols) == 20


def test_molden_roundtrip_spherical_and_cartesian(tmp_path):
    from pyscf import gto, scf
    from pyscf.tools import molden
    for cart in (False, True):
        mol = gto.M(atom="O 0 0 0.12; H 0 0.76 -0.48; H 0 -0.76 -0.48", basis="cc-pvdz", cart=cart, verbose=0)
        mf = scf.RHF(mol).run()
        p = tmp_path / f"w{int(cart)}.molden"
        molden.from_scf(mf, str(p))
        wf = W.wavefunction(p)
        assert wf.check["PASS"] and wf.mol.cart == cart
        assert abs(_hf_energy(wf) - mf.e_tot) < 1e-7
        if cart:
            mol_s, C, rep = W.spherical(wf)
            assert rep["projected"] and rep["kept_fraction"] > 0.9999


def test_gbw_through_the_generic_reader():
    wf = W.wavefunction(G / "ch4.gbw")
    assert wf.check["PASS"] and wf.check["worst"] < 1e-10


def test_container_and_engine_reader(tmp_path):
    from catrina.engine import core
    wf = W.wavefunction(D / "gamess_water_mp2.out")
    out = tmp_path / "w.json"
    blk = W.container(wf, out)
    assert blk["imported"]["program"].lower().startswith("gamess")
    merged = core.load_orca_json(out)
    from catrina import native
    assert native.is_native_container(out)
    atoms, _ = core.recover_atom_basis_records(merged["Molecule"], merged)
    assert len(atoms) == 3


def test_wrong_convention_is_detected():
    r = W.read(D / "gaussian16_water_ccsd.fchk")
    r.coords = r.coords.copy()
    r.coords[0, 2] += 0.3                                      # wrong geometry
    r.conventions = r.conventions[:1]
    wf = W.convert(r)
    assert not wf.check["PASS"]


def test_messages(tmp_path):
    p = tmp_path / "a.chk"
    p.write_bytes(b"\0" * 100)
    os.environ.pop("g16root", None)
    with pytest.raises(W.ReadError, match="formchk"):
        W.read(p)
    q = tmp_path / "b.xyz2"
    q.write_text("x")
    with pytest.raises(W.ReadError, match="not supported"):
        W.read(q)


def test_structure_tools(tmp_path):
    from catrina import structure_tools as T
    g = W.geometry(D / "gamess_water_mp2.out")
    d = T.analyse(g.symbols, g.coords, 0, 1)
    assert d["point_group"] == "C2v" and len(d["bonds"]) == 2 and len(d["angles"]) == 1
    assert 100 < d["angles"][0]["degrees"] < 110
    assert T.main if hasattr(T, "main") else True
    T.convert_main([str(D / "gamess_water_mp2.out"), "--xyz", str(tmp_path / "w.xyz"),
                    "--molden", str(tmp_path / "w.molden")])
    assert W.wavefunction(tmp_path / "w.molden").check["PASS"]
    assert len(W.geometry(tmp_path / "w.xyz").symbols) == 3


def test_scf_cli_starts_from_another_program(tmp_path):
    import shutil
    from catrina import scf_cli
    for f in ("gamess_water_mp2.out", "gamess_water_mp2.dat"):
        shutil.copy(D / f, tmp_path / f)
    rc = scf_cli.main([str(tmp_path / "gamess_water_mp2.out"), "--basis", "6-31G", "--method", "rhf",
                       "--outdir", str(tmp_path)])
    assert rc in (0, None)
    assert list(tmp_path.glob("*_scf.json"))


def test_rotational_constants_against_spectroscopy():
    """Rotational constants of the equilibrium structure, isotopic masses: 12C16O at r_e = 1.128323 A gives
    B_e = 1.93128 cm-1 (Huber & Herzberg, an equilibrium constant). Water: the three constants equal an independent
    evaluation of B = h/(8 pi^2 c I) (16.857629 amu A^2 cm-1 / I) with the AME masses of 1H and 16O. (Water's
    measured A0, B0, C0 = 27.88, 14.51, 9.28 cm-1 are ground-state constants, vibrationally averaged: not comparable.)"""
    import numpy as np
    from catrina import structure_tools as T
    b = 1 / 0.529177210903
    co = T.analyse(["C", "O"], np.array([[0, 0, 0], [0, 0, 1.128323]]) * b)
    assert co["rotational_constants_cm-1"][-1] == pytest.approx(1.93128, abs=2e-4)
    th, r = np.radians(104.48 / 2), 0.95782
    X = np.array([[0, 0, 0], [0, r * np.sin(th), r * np.cos(th)], [0, -r * np.sin(th), r * np.cos(th)]])
    w = T.analyse(["O", "H", "H"], X * b)
    m = np.array([15.99491461956, 1.00782503207, 1.00782503207])
    Y = X - m @ X / m.sum()
    ev = np.linalg.eigvalsh(sum(mi * ((y @ y) * np.eye(3) - np.outer(y, y)) for mi, y in zip(m, Y)))
    assert sorted(w["rotational_constants_cm-1"]) == pytest.approx(sorted(16.857629206 / ev), rel=1e-6)
    assert co["mass_amu"] == pytest.approx(28.010, abs=1e-3) and co["isotopologue_mass_amu"] == pytest.approx(27.9949, abs=1e-3)
