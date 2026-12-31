"""amfX2C / eamfX2C (catrina.amfx2c): the two-electron picture-change correction brings the two-component SCF to
the four-component DHF; X2C-1e misses it by orders of magnitude more."""
import json
import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("pyscf")


def test_argon_atom_reproduces_four_component_dhf():
    from pyscf import gto, scf
    from catrina import amfx2c as A
    mol = gto.M(atom="Ar 0 0 0", basis="cc-pvdz", verbose=0)
    r1, ra, re = (A.scf(mol, v) for v in ("x2c1e", "amf", "eamf"))
    pm = re["mol"]
    d = scf.DHF(pm)
    d.conv_tol, d.verbose = 1e-10, 0
    d.kernel()
    e4 = np.sort(d.mo_energy[pm.nao_2c():])[:18]
    err = {k: (r["e_tot"] - d.e_tot, np.abs(np.sort(r["mo_energy"])[:18] - e4).max()) for k, r in
           (("x2c1e", r1), ("amf", ra), ("eamf", re))}
    assert abs(err["eamf"][0]) < 2e-4 and err["eamf"][1] < 5e-5
    assert abs(err["x2c1e"][0]) > 100 * abs(err["eamf"][0]) and err["x2c1e"][1] > 500 * err["eamf"][1]
    assert ra["e_tot"] == pytest.approx(re["e_tot"], abs=1e-8)        # one atom: amf = eamf


@pytest.mark.slow
def test_hbr_against_catrina_dhf(tmp_path):
    """HBr/unc-cc-pVDZ: eamfX2C within 2 mEh (total) and 3e-4 Eh (occupied spinors) of CATRINA's own 4c DHF;
    X2C-1e is 0.44 Eh off."""
    if shutil.which("catrina-scf") is None:
        pytest.skip("catrina-scf not on PATH")
    from pyscf import gto
    from catrina import amfx2c as A
    (tmp_path / "hbr.xyz").write_text("2\n\nH 0 0 0\nBr 0 0 1.41\n")
    subprocess.run(["catrina-scf", "hbr.xyz", "--method", "dhf", "--basis", "unc-cc-pvdz", "--point-nucleus"],
                   cwd=tmp_path, check=True, capture_output=True, timeout=3000)
    d = json.loads(next(tmp_path.glob("*_scf.json")).read_text())
    e4 = np.sort(np.array(d["positive_energy_orbital_energies"], float))[:36]
    mol = gto.M(atom="H 0 0 0; Br 0 0 1.41", basis="unc-cc-pvdz", verbose=0)
    r = A.scf(mol, "eamf")
    r1 = A.scf(mol, "x2c1e")
    assert abs(r["e_tot"] - d["e_tot"]) < 2e-3 and np.abs(np.sort(r["mo_energy"])[:36] - e4).max() < 3e-4
    assert abs(r1["e_tot"] - d["e_tot"]) > 0.3
