"""Coordinate formats: every native reader gives the same water molecule (bond 0.9572 A, angle 104.52 deg), the
Z-matrix builder matches Cartesian geometry (including dihedrals and dummy atoms), and the ASE / Open Babel
fallbacks are used for formats CATRINA does not read itself."""
import math

import numpy as np
import pytest

from catrina import molecule as M
from catrina import structure_formats as SF

R, A = 0.9572, 104.52
th = math.radians(A / 2)
WATER = {"O": (0.0, 0.0, 0.0), "H1": (0.0, R * math.sin(th), R * math.cos(th)),
         "H2": (0.0, -R * math.sin(th), R * math.cos(th))}
CART = "\n".join(f"{k[0]} {x:.8f} {y:.8f} {z:.8f}" for k, (x, y, z) in WATER.items())


def _check_water(m, charge=None, mult=None, tol=1e-5):
    assert [s for s in m.symbols] == ["O", "H", "H"]
    x = np.asarray(m.coords_bohr) / M.ANGSTROM_TO_BOHR
    d1, d2 = np.linalg.norm(x[1] - x[0]), np.linalg.norm(x[2] - x[0])
    ang = math.degrees(math.acos((x[1] - x[0]) @ (x[2] - x[0]) / d1 / d2))
    assert abs(d1 - R) < tol and abs(d2 - R) < tol and abs(ang - A) < 100 * tol
    if charge is not None:
        assert m.charge == charge
    if mult is not None:
        assert m.multiplicity == mult


CASES = {
    "w.zmat": f"O\nH 1 {R}\nH 1 {R} 2 {A}\n",
    "w_var.gzmt": "O\nH 1 roh\nH 1 roh 2 aoh\n\nroh = 0.9572\naoh = 104.52\n",
    "w_dummy.zmat": f"O\nX 1 1.0\nH 1 {R} 2 {A / 2}\nH 1 {R} 2 {A / 2} 3 180.0\n",
    "POSCAR": "water in a box\n1.0\n10 0 0\n0 10 0\n0 0 10\nO H\n1 2\nCartesian\n" + "\n".join(
        f"{x:.8f} {y:.8f} {z:.8f}" for x, y, z in WATER.values()) + "\n",
    "w.gen": "3 C\nO H\n" + "\n".join(f"{i + 1} {1 if i == 0 else 2} {x:.8f} {y:.8f} {z:.8f}"
                                      for i, (x, y, z) in enumerate(WATER.values())) + "\n",
    "geometry.in": "\n".join(f"atom {x:.8f} {y:.8f} {z:.8f} {k[0]}" for k, (x, y, z) in WATER.items()) + "\n",
    "w.pwi": "&system\n ibrav=0, nat=3\n/\nATOMIC_POSITIONS angstrom\n" + CART + "\n",
    "w.cell": "%block positions_abs\n" + CART + "\n%endblock positions_abs\n",
    "w.cif": "data_w\nloop_\n_atom_site.label_atom_id\n_atom_site.type_symbol\n_atom_site.Cartn_x\n"
             "_atom_site.Cartn_y\n_atom_site.Cartn_z\n" + "\n".join(
                 f"{k} {k[0]} {x:.8f} {y:.8f} {z:.8f}" for k, (x, y, z) in WATER.items()) + "\n",
    "w.xsf": "ATOMS\n" + CART + "\n",
    "w.gro": "water\n3\n" + "".join(f"{1:5d}{'SOL':<5s}{k:>5s}{i + 1:5d}{x / 10:8.5f}{y / 10:8.5f}{z / 10:8.5f}\n"
                                   for i, (k, (x, y, z)) in enumerate(WATER.items())) + "   1.0 1.0 1.0\n",
    "w.hin": "".join(f"atom {i + 1} - {k[0]} ** - 0 {x:.8f} {y:.8f} {z:.8f} 0\n"
                     for i, (k, (x, y, z)) in enumerate(WATER.items())),
    "w.cml": "<molecule formalCharge='0' spinMultiplicity='1'><atomArray>" + "".join(
        f"<atom id='a{i}' elementType='{k[0]}' x3='{x}' y3='{y}' z3='{z}'/>"
        for i, (k, (x, y, z)) in enumerate(WATER.items())) + "</atomArray></molecule>",
    "w.qcin": "$molecule\n0 1\n" + CART + "\n$end\n$rem\n method hf\n$end\n",
    "w.psi4": "molecule {\n0 1\n" + CART + "\nunits angstrom\n}\nenergy('scf')\n",
    "w_z.psi4": f"molecule {{\n0 1\nO\nH 1 {R}\nH 1 {R} 2 {A}\n}}\n",
    "w.molpro": "geometry={\nO\nH1,O,roh\nH2,O,roh,H1,aoh\n}\nroh=0.9572\naoh=104.52\nhf\n",
    "w.mop": "PM7 CHARGE=0\nwater\n\n" + "\n".join(f"{k[0]} {x:.8f} 1 {y:.8f} 1 {z:.8f} 1" for k, (x, y, z)
                                                in WATER.items()) + "\n",
    "w_zmat.gjf": f"# hf/sto-3g\n\nwater\n\n0 1\nO\nH 1 r\nH 1 r 2 a\n\nr 0.9572\na 104.52\n\n",
    "w_int.inp": f"! HF\n* int 0 1\nO 0 0 0 0 0 0\nH 1 0 0 {R} 0 0\nH 1 2 0 {R} {A} 0\n*\n",
    "w.qe": "ATOMIC_POSITIONS {bohr}\n" + "\n".join(f"{k[0]} {x * M.ANGSTROM_TO_BOHR:.10f} "
                                                f"{y * M.ANGSTROM_TO_BOHR:.10f} {z * M.ANGSTROM_TO_BOHR:.10f}"
                                                for k, (x, y, z) in WATER.items()) + "\n",
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_native_formats_give_water(tmp_path, name):
    p = tmp_path / name
    p.write_text(CASES[name])
    _check_water(M.load(str(p)), tol=2e-4 if name.endswith(".gro") else 1e-5)    # .gro: 1e-5 nm


def test_fractional_cif_and_shelx(tmp_path):
    a = 10.0
    frac = {k: np.array(v) / a + 0.5 for k, v in WATER.items()}
    cif = ("data_w\n_cell_length_a 10.0\n_cell_length_b 10.0\n_cell_length_c 10.0\n_cell_angle_alpha 90\n"
           "_cell_angle_beta 90\n_cell_angle_gamma 90\nloop_\n_atom_site_label\n_atom_site_type_symbol\n"
           "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
           + "\n".join(f"{k} {k[0]} {f[0]:.8f} {f[1]:.8f} {f[2]:.8f}" for k, f in frac.items()) + "\n")
    (tmp_path / "f.cif").write_text(cif)
    _check_water(M.load(str(tmp_path / "f.cif")))
    res = ("TITL w\nCELL 0.71073 10 10 10 90 90 90\nSFAC O H\n"
           + "\n".join(f"{k} {1 if k == 'O' else 2} {f[0]:.8f} {f[1]:.8f} {f[2]:.8f} 11.0 0.05"
                       for k, f in frac.items()) + "\nEND\n")
    (tmp_path / "w.res").write_text(res)
    _check_water(M.load(str(tmp_path / "w.res")))


def test_direct_poscar_and_multiframe_xyz(tmp_path):
    frac = "\n".join(f"{x / 10 + 0.5:.8f} {y / 10 + 0.5:.8f} {z / 10 + 0.5:.8f}" for x, y, z in WATER.values())
    (tmp_path / "CONTCAR").write_text(f"w\n1.0\n10 0 0\n0 10 0\n0 0 10\nO H\n1 2\nDirect\n{frac}\n")
    _check_water(M.load(str(tmp_path / "CONTCAR")))
    bad = "3\nfirst\nO 0 0 0\nH 0 0 1.5\nH 0 1.5 0\n"
    good = "3\nlast\n" + CART + "\n"
    (tmp_path / "t.xyz").write_text(bad + good)
    _check_water(M.load(str(tmp_path / "t.xyz") + "@-1"))
    _check_water(M.load(str(tmp_path / "t.xyz") + "@2"))


def test_zmatrix_dihedral_convention():
    """H2O2 with a 120 deg dihedral: the built Cartesians have that dihedral (IUPAC sign)."""
    syms, x = SF.parse_zmatrix(["H", "O 1 0.97", "O 2 1.45 1 100.0", "H 3 0.97 2 100.0 1 120.0"])
    b0, b1, b2 = x[0] - x[1], x[2] - x[1], x[3] - x[2]
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - (b0 @ b1) * b1, b2 - (b2 @ b1) * b1
    phi = math.degrees(math.atan2(np.cross(b1, v) @ w, v @ w))
    assert abs(phi - 120.0) < 1e-6                                     # same sign as Open Babel (gzmat)
    assert abs(np.linalg.norm(x[3] - x[2]) / M.ANGSTROM_TO_BOHR - 0.97) < 1e-10


def test_charge_and_multiplicity_from_inputs(tmp_path):
    (tmp_path / "c.qcin").write_text("$molecule\n1 2\n" + CART + "\n$end\n")
    _check_water(M.load(str(tmp_path / "c.qcin")), charge=1, mult=2)


def test_prefix_forces_the_format(tmp_path):
    (tmp_path / "geom.txt").write_text(CASES["w.zmat"])
    _check_water(M.load("zmat:" + str(tmp_path / "geom.txt")))


def test_ase_and_openbabel_fallbacks(tmp_path):
    pytest.importorskip("ase")
    import ase
    import ase.io
    at = ase.Atoms("OH2", positions=list(WATER.values()))
    ase.io.write(str(tmp_path / "w.traj"), at)                 # ASE trajectory: not a native format
    _check_water(M.load(str(tmp_path / "w.traj")))
    pytest.importorskip("openbabel")
    from openbabel import pybel
    mol = pybel.readstring("xyz", "3\n\n" + CART + "\n")
    mol.write("mopcrt", str(tmp_path / "w.mopcrt"), overwrite=True)
    _check_water(M.load("obabel:" + str(tmp_path / "w.mopcrt")))
