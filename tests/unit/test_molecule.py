import numpy as np
import pytest

from catrina import molecule as M


def test_xyz_roundtrip(tmp_path):
    p = tmp_path / "w.xyz"
    p.write_text("3\nwater charge=0 multiplicity=1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n")
    m = M.load(str(p))
    assert m.symbols == ["O", "H", "H"] and m.nelectron == 10 and m.multiplicity == 1
    assert np.allclose(m.coords_angstrom[1], [0, 0.7572, -0.4692])
    q = tmp_path / "w2.xyz"
    q.write_text(m.to_xyz())
    assert M.load(str(q)).geometry_hash() == m.geometry_hash()


def test_superheavy_and_open_shell_defaults(tmp_path):
    p = tmp_path / "ogh.xyz"
    p.write_text("2\n\nOg 0 0 0\nH 0 0 1.9\n")
    m = M.load(str(p))
    assert m.atomic_numbers == [118, 1] and m.nelectron == 119 and m.multiplicity == 2
    with pytest.raises(ValueError):
        M.Molecule(["Og", "H"], m.coords_bohr, 0, 1)      # 119 electrons cannot be a singlet


def test_mol_v2000_and_pdb(tmp_path):
    mol = """water
  manual

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.1173 O   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000    0.7572   -0.4692 H   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000   -0.7572   -0.4692 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  1  3  1  0
M  END
"""
    (tmp_path / "w.mol").write_text(mol)
    pdb = ("HETATM    1  O   HOH A   1       0.000   0.000   0.117  1.00  0.00           O\n"
           "HETATM    2  H1  HOH A   1       0.000   0.757  -0.469  1.00  0.00           H\n"
           "HETATM    3  H2  HOH A   1       0.000  -0.757  -0.469  1.00  0.00           H\nEND\n")
    (tmp_path / "w.pdb").write_text(pdb)
    a, b = M.load(str(tmp_path / "w.mol")), M.load(str(tmp_path / "w.pdb"))
    assert a.symbols == b.symbols == ["O", "H", "H"]
    assert np.allclose(a.coords_bohr, b.coords_bohr, atol=1e-3 * M.ANGSTROM_TO_BOHR)


def test_smiles_rdkit():
    m = M.load("smiles:O")
    assert sorted(m.symbols) == ["H", "H", "O"] and m.charge == 0 and m.multiplicity == 1
    assert "not optimized" in m.source


def test_bad_inputs():
    with pytest.raises(ValueError):
        M.normalize_symbol("Xx")
    with pytest.raises(ValueError):
        M.Molecule(["H", "H"], [[0, 0, 0], [0, 0, 0.01]])
