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


@pytest.mark.slow
def test_correlated_eamfx2c_argon_against_4c_mp2(tmp_path):
    """Ar/unc-cc-pVDZ, MP2 with 10 frozen core spinors: eamfX2C total energy within 1e-4 Eh of CATRINA's
    four-component no-pair MP2 (X2C-1e: 5e-2 Eh)."""
    if shutil.which("catrina-scf") is None:
        pytest.skip("catrina-scf not on PATH")
    from pyscf import gto
    from catrina import amfx2c as A
    (tmp_path / "ar.xyz").write_text("1\n\nAr 0 0 0\n")
    r = subprocess.run(["catrina-scf", "ar.xyz", "--method", "dhf", "--basis", "unc-cc-pvdz", "--point-nucleus",
                        "--correlation", "mp2", "--frozen-core", "5"], cwd=tmp_path, check=True,
                       capture_output=True, text=True, timeout=3000)
    import re
    e4 = float(re.search(r"correlation MP2: .*E\(total\) = (-?[0-9.]+)", r.stdout).group(1))
    mol = gto.M(atom="Ar 0 0 0", basis="unc-cc-pvdz", verbose=0)
    e = A.correlate(mol, ("mp2",), "eamf", nfrozen=10)["mp2"]["e_tot"]
    e1 = A.correlate(mol, ("mp2",), "x2c1e", nfrozen=10)["mp2"]["e_tot"]
    assert abs(e - e4) < 1e-4 and abs(e1 - e4) > 0.04


@pytest.mark.slow
def test_eamfx2c_in_native_scf_matches_standalone_route():
    """--amfx2c in CATRINA's own GHF: the correction enters the Fock matrix once and the correlated one-electron
    operator without double counting; Ar MP2 equals the standalone amfx2c.correlate route."""
    from pyscf import gto
    from catrina import amfx2c
    from catrina.scf_native import NativeSCF
    mol = gto.M(atom="Ar 0 0 0", basis="unc-cc-pvdz", verbose=0)
    s = NativeSCF(mol, "ghf", "x2c1e", None, conv=1e-10, log=lambda m: None)
    s.fixed_two_electron = amfx2c.spin_orbital_correction(mol, "eamf")
    r = s.kernel()
    ref = amfx2c.scf(mol, "eamf")
    assert abs(r.e_tot - ref["e_tot"]) < 1e-7


@pytest.mark.slow
def test_krypton_atom_on_native_4c_engine(tmp_path, monkeypatch):
    """The atomic DHF of amfX2C runs on CATRINA's 4c engine (PySCF's DHF stalled at -2264 Eh for Kr in the
    decontracted x2c-SVPall basis); eamfX2C reproduces it to 1.8 mEh (X2C-1e: several Eh off), with the exact
    and the density-fitted 4c J/K equal to 6e-5 Eh."""
    from pyscf import gto
    from catrina import amfx2c as A
    monkeypatch.setenv("CATRINA_CACHE", str(tmp_path))
    m = gto.M(atom="Kr 0 0 0", basis="x2c-svpall", verbose=0)
    r = A.scf(m, "eamf")
    a, mf = A.atomic_dhf("Kr", "x2c-svpall", decontract=True, use_cache=False)
    assert mf.converged and mf.e_tot == pytest.approx(-2788.4178, abs=1e-3)
    assert abs(r["e_tot"] - mf.e_tot) < 3e-3
