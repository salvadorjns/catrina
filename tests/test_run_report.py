"""ORCA-style output files: <name>_<method>.log, .bibtex, .err (catrina-scf) and the engine's
<stem>_electronic.log / <stem>_qtaim.log / <stem>.err."""
import json
import re

import numpy as np
import pytest

from catrina import run_citations as RC
from catrina import scf_cli

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n"


def _run(tmp_path, *extra):
    xyz = tmp_path / "w.xyz"
    xyz.write_text(WATER)
    rc = scf_cli.main([str(xyz), "--outdir", str(tmp_path), *extra])
    return rc, xyz


def test_scf_log_sections_and_numbers(tmp_path):
    rc, _ = _run(tmp_path, "--method", "rks", "--xc", "b3lyp", "--basis", "def2-svp")
    assert rc == 0
    log = (tmp_path / "w_rks.log").read_text()
    for sec in ("INPUT", "|  1> 3", "CARTESIAN COORDINATES (ANGSTROEM)", "CARTESIAN COORDINATES (A.U.)",
                "BASIS SET INFORMATION", "pattern {511/31/1}", "SCF SETTINGS", "SCF ITERATIONS", "SUCCESS",
                "TOTAL SCF ENERGY", "Virial Ratio", "ORBITAL ENERGIES", "MULLIKEN ATOMIC CHARGES",
                "LOEWDIN ATOMIC CHARGES", "MAYER POPULATION ANALYSIS", "DIPOLE MOMENT",
                "SUGGESTED CITATIONS FOR THIS RUN", "CATRINA TERMINATED NORMALLY", "TOTAL RUN TIME"):
        assert sec in log, sec
    assert not (tmp_path / "w_rks.err").exists()
    # numbers against PySCF
    from pyscf import dft, gto
    mol = gto.M(atom=WATER.split("\n", 2)[2], basis="def2-svp", verbose=0)
    mf = dft.RKS(mol, xc="b3lyp").run()
    q = mf.mulliken_pop(verbose=0)[1]
    got = [float(x) for x in re.findall(r"^\s+\d+ [A-Z][a-z]? :\s+(-?\d+\.\d+)", log.split("MULLIKEN ATOMIC CHARGES")[1]
                                        .split("Sum of")[0], re.M)]
    assert np.allclose(got, q, atol=2e-5)
    mu = float(re.search(r"Magnitude \(Debye\)\s+:\s+(\S+)", log).group(1))
    assert abs(mu - np.linalg.norm(mf.dip_moment(verbose=0))) < 1e-3
    bib = (tmp_path / "w_rks.bibtex").read_text()
    assert bib.count("@") >= 8 and "10.1063/5.0006074" in bib  # PySCF 2020
    assert "Libxc" in log and "Stephens" in log  # functional reference from Libxc


def test_open_shell_log(tmp_path):
    xyz = tmp_path / "oh.xyz"
    xyz.write_text("2\noh 0 2\nO 0 0 0\nH 0 0 0.97\n")
    assert scf_cli.main([str(xyz), "--outdir", str(tmp_path), "--method", "uhf", "--basis", "sto-3g"]) == 0
    log = (tmp_path / "oh_uhf.log").read_text()
    assert "SPIN DOWN ORBITALS" in log and "<S**2>" in log and " spin " in log


def test_not_converged_writes_err(tmp_path, monkeypatch):
    # the second-order (Newton) rescue would converge it: off, so that the SCF really stops unconverged
    monkeypatch.setenv("CATRINA_SOSCF", "0")
    rc, _ = _run(tmp_path, "--method", "rhf", "--basis", "sto-3g", "--max-iter", "2")
    assert rc == 2
    assert "FAILURE" in (tmp_path / "w_rhf.log").read_text()
    assert "CATRINA TERMINATED WITH ERRORS" in (tmp_path / "w_rhf.log").read_text()
    assert "did not converge" in (tmp_path / "w_rhf.err").read_text()


def test_crash_writes_err(tmp_path):
    rc, _ = _run(tmp_path, "--method", "rhf", "--basis", "no-such-basis")
    assert rc == 1
    err = (tmp_path / "w_rhf.err").read_text()
    assert "WHAT HAPPENED" in err and "no-such-basis" in err and "Traceback" in err and "WHAT TO TRY" in err
    assert "CATRINA TERMINATED WITH ERRORS" in (tmp_path / "w_rhf.log").read_text()


def test_citations_follow_the_methods(tmp_path):
    ess, high, sug = RC.collect({"xc": "pbe0", "pcm": "IEF-PCM", "nmr": True, "hamiltonian": "x2c1e"})
    assert "CATRINA" in ess and "Libxc2018" in high and "Cances1997" in high and "Wolinski1990" in high
    assert "Dyall1997" in high
    ess, high, _ = RC.collect({"qtaim": True, "dcb": True})
    assert {"Bader1990", "Breit1929", "Gaunt1929"} <= set(high) and "zquatev2017" in ess
    for k in RC.DB:
        b = RC.bibtex(k)
        assert b.startswith("@") and b.count("{") == b.count("}"), k


def test_engine_logs_from_artifacts(tmp_path):
    from catrina import engine_report as ER
    art = tmp_path / "x_catrina_v1.0.0_artifacts"
    sd = art / "qtaim_test"
    sd.mkdir(parents=True)
    (art / "x_execution.log").write_text(
        "[2026-01-01 10:00:00][INIT] Starting CATRINA\n"
        "[2026-01-01 10:00:01][SCF] 4c RDHF [LLLL] cycle 1 [full]: E=-1.000000000000 dE=+1.0e+00 |g|=1.0e-03\n"
        "[2026-01-01 10:00:02][OK] 4c RDHF production convergence PASS using guess='x', E=-1.100000000000 Ha\n"
        "[2026-01-01 10:00:03][X2C] DHF -> X2C decoupled representation built in 0.05s\n"
        "[2026-01-01 10:00:04][QTAIM] QTAIM MOLECULAR GRAPH: bond_paths=1 counts={'NCP': 2} Poincare-Hopf=1 files=a\n"
        "[2026-01-01 10:00:09][WARN] QTAIM something to look at\n")
    (art / "results_index.json").write_text(json.dumps({"states": {"qtaim_test": {"scientific_status": "PASS_INTERNAL_QC"}}}))
    (sd / "atomic_properties.json").write_text(json.dumps({"atoms": [
        {"label": "H1", "element": "H", "position_bohr": [0, 0, 0], "population_e": 1.0, "charge_e": 0.0, "L_A": 1e-6,
         "LI": 0.5, "DI_sum": 1.0, "LI_DI_closure_error": 0.0},
        {"label": "H2", "element": "H", "position_bohr": [0, 0, 1.4], "population_e": 1.0, "charge_e": 0.0, "L_A": -1e-6,
         "LI": 0.5, "DI_sum": 1.0, "LI_DI_closure_error": 0.0}]}))
    (sd / "delocalization_pairs.csv").write_text("atom_i,atom_j,element_i,element_j,distance_bohr,DI,DI_over_2\n"
                                                "0,1,H,H,1.4,1.0,0.5\n")
    inp = tmp_path / "x.xyz"
    inp.write_text("2\n\nH 0 0 0\nH 0 0 0.74\n")
    files = ER.write_engine_logs(inp, type("A", (), {"basis": "sto-3g"})(), artifacts=art, base="x", argv=["catrina-engine"])
    names = sorted(p.name for p in files)
    assert names == ["x_electronic.log", "x_qtaim.log"]
    el = (tmp_path / "x_electronic.log").read_text()
    assert "-1.10000000000000" in el and "TERMINATED NORMALLY" in el and "X2C DECOUPLING" in el
    q = (tmp_path / "x_qtaim.log").read_text()
    assert "Some Atomic Properties:" in q and "Atomic Electron Pair Contributions:" in q and "N_AIMInt(SumA)" in q
    assert "Bader" in q and "something to look at" in q
    files = ER.write_engine_logs(inp, type("A", (), {"basis": "sto-3g"})(), artifacts=art, base="x",
                                 exc=RuntimeError("boom"), argv=["catrina-engine"])
    assert (tmp_path / "x.err").exists() and "boom" in (tmp_path / "x.err").read_text()
