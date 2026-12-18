import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from catrina import native

WATER = "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"


def test_container_is_self_consistent(tmp_path):
    (tmp_path / "w.xyz").write_text(WATER)
    p = native.prepare(str(tmp_path / "w.xyz"), "cc-pVDZ", log=lambda m: None)
    assert native.is_native_container(p)
    d = json.loads(p.read_text())
    blk = d["CATRINANativeSource"]
    assert blk["schema"] == native.SCHEMA and blk["reference_scf"]["converged"]
    assert abs(blk["reference_scf"]["energy_hartree"] - (-76.0267720534)) < 1e-8
    S = np.array(d["Molecule"]["S-Matrix"])
    C = np.array([mo["MOCoefficients"] for mo in d["Molecule"]["MolecularOrbitals"]["MOs"]]).T
    assert np.allclose(C.T @ S @ C, np.eye(C.shape[1]), atol=1e-9)      # MOs orthonormal in container order
    occ = [mo["Occupancy"] for mo in d["Molecule"]["MolecularOrbitals"]["MOs"]]
    assert sum(occ) == 10
    assert d["Molecule"]["CoordinateUnits"] == "Bohr"
    assert all(n["model"] == "gaussian" for n in blk["nuclear_model_target"])


def test_open_shell_uses_uhf(tmp_path):
    (tmp_path / "oh.xyz").write_text("2\n\nO 0 0 0\nH 0 0 0.9697\n")
    p = native.prepare(str(tmp_path / "oh.xyz"), "cc-pVDZ", log=lambda m: None)
    d = json.loads(p.read_text())
    assert d["Molecule"]["HFTyp"] == "UHF" and d["Molecule"]["Multiplicity"] == 2


@pytest.mark.slow
def test_native_water_full_engine_matches_reference(tmp_path):
    """XYZ -> BSE basis -> reference SCF -> 4c DCB DHF -> X2C -> QTAIM, without ORCA.
    Reference: the same molecule through the ORCA-layout converter route (E = -76.074031336202 Eh)."""
    (tmp_path / "h2o.xyz").write_text(WATER)
    src = Path(__file__).resolve().parents[2] / "src"
    r = subprocess.run([sys.executable, "-m", "catrina.engine", "h2o.xyz", "--basis", "cc-pVDZ"], cwd=tmp_path,
                       env={"PYTHONPATH": str(src), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=3000)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-3000:]
    assert "FINAL SCIENTIFIC STATUS: PASS_INTERNAL_QC" in out
    import re
    e = float(re.findall(r"production convergence PASS using guess='transferred', E=(-?\d+\.\d+)", out)[-1])
    assert abs(e - (-76.074031336202)) < 1e-8


@pytest.mark.slow
def test_native_water_with_catrina_scf_states(tmp_path):
    """One run, one record: the 4c DHF state plus CATRINA SCF states (NR RKS, X2C-1e GKS, 4c DKS, NR RHF)
    analysed by the same QTAIM code. Checks: the run passes its QC, every state is converged with an exact electron
    number, each state's atomic charges sum to zero, and the NR RHF QTAIM charge of O is within 2e-3 e of the 4c DHF
    one (relativistic effects on water are small)."""
    import csv, json, re
    (tmp_path / "h2o.xyz").write_text(WATER)
    src = Path(__file__).resolve().parents[2] / "src"
    r = subprocess.run([sys.executable, "-m", "catrina.engine", "h2o.xyz", "--basis", "cc-pVDZ", "--scf-states",
                        "rks/b3lyp,gks/pbe0/x2c1e,dks/b3lyp,rhf"], cwd=tmp_path,
                       env={"PYTHONPATH": str(src), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=5000)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-3000:]
    assert "FINAL SCIENTIFIC STATUS: PASS_INTERNAL_QC" in out
    summ = json.loads(next(tmp_path.rglob("catrina_scf_states.json")).read_text())
    states = {s["state"]: s for s in summ["states"]}
    assert set(states) == {"scf_rks_b3lyp_nr", "scf_gks_pbe0_x2c1e", "scf_dks_b3lyp_dc", "scf_rhf_nr"}
    for s in states.values():
        assert s["converged"] and s["certificate"]["electron_error_4c"] < 1e-8
    q = {}
    for f in tmp_path.glob("h2o_qtaim_properties_*.csv"):
        q[f.stem[len("h2o_qtaim_properties_"):]] = {row["Atom"]: float(row["q(A)"]) for row in csv.DictReader(open(f))}
    assert {"scf_rks_b3lyp_nr", "scf_gks_pbe0_x2c1e", "scf_dks_b3lyp_dc", "scf_rhf_nr", "x2c_projected_dhf"} <= set(q)
    for st in q.values():
        assert abs(sum(st.values())) < 2e-3                          # neutral molecule
    assert abs(q["scf_rhf_nr"]["O1"] - q["x2c_projected_dhf"]["O1"]) < 2e-3


def test_container_signs_match_the_engine_transform():
    """The container's AO order and phases are exactly the engine's deterministic ORCA->PySCF angular map (a
    signed permutation for every l); without the phases the engine's AO map fails for f and higher functions."""
    import numpy as np
    from catrina.engine.core import _qtaim_deterministic_orca_pyscf_angular_transform as T
    from catrina.native import _orca_perm, _orca_signs, container_ao_order, container_ao_signs
    for l in range(7):
        O, _ = T(l)
        n = 2 * l + 1
        P = np.zeros((n, n))
        for j, (i, s) in enumerate(zip(_orca_perm(l), _orca_signs(l))):
            P[i, j] = s
        assert np.array_equal(P, O), l
        assert np.allclose(np.abs(O).sum(0), 1) and np.allclose(np.abs(O).sum(1), 1)
    from pyscf import gto
    mol = gto.M(atom="Pb 0 0 0; H 0 0 1.75", basis={"Pb": "x2c-svpall", "H": "sto-3g"}, spin=1, verbose=0)
    sg, o = container_ao_signs(mol), container_ao_order(mol)
    assert sorted(o) == list(range(mol.nao_nr())) and (sg < 0).any()
    # the overlap in the container representation is the engine's transform of the PySCF overlap
    S = mol.intor("int1e_ovlp")
    Sc = sg[:, None] * S[np.ix_(o, o)] * sg[None, :]
    assert np.allclose(np.diag(Sc), 1.0)
    w = np.linalg.eigvalsh(Sc)
    assert np.allclose(np.sort(w), np.sort(np.linalg.eigvalsh(S)))
