"""CATRINA input files (catrina-job), checkpoints (.cchk), user basis functions and natural orbitals - all on H2."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catrina import inputfile as IF  # noqa: E402

H2 = """* xyz 0 1
H 0 0 0
H 0 0 0.74
*
"""
STO3G_H = """%basis
  newgto H
    S 3
      1 3.42525091 0.15432897
      2 0.62391373 0.53532814
      3 0.16885540 0.44463454
  end
end
"""


def _resolve(text, tmp_path):
    steps = IF.parse(text, "t.cin")
    res = IF.resolve(steps, tmp_path, "t")
    return steps, res


@pytest.mark.parametrize("line,expect", [
    ("! HF sto-3g", ["--method", "rhf"]),
    ("! PBE0 cc-pVDZ", ["--method", "rks", "--xc", "pbe0"]),
    ("! UKS B3LYP sto-3g", ["--method", "uks", "--xc", "b3lyp"]),
    ("! DKS PBE0 sto-3g Gaunt", ["--method", "dks", "--interaction", "gaunt"]),
    ("! HF X2C sto-3g", ["--method", "ghf", "--hamiltonian", "x2c1e"]),
    ("! B3LYP sto-3g Opt Freq NMR TightSCF RIJCOSX DefGrid3", ["--optimize", "--frequencies", "--nmr", "--conv",
                                                                "1e-10", "--eri", "df", "--grid-level", "6"]),
    ("! HF MP2 NatOrbs sto-3g", ["--natural-orbitals", "mp2"]),
    ("! B3LYP sto-3g CPCM(water) TD(5)", ["--pcm", "C-PCM", "--solvent", "water", "--excited", "5"]),
])
def test_keywords(tmp_path, line, expect):
    steps, _ = _resolve(line + "\n" + H2, tmp_path)
    a = steps[0].scf_args
    for i, x in enumerate(expect):
        assert x in a, (x, a)


def test_open_shell_and_blocks(tmp_path):
    text = """! HF sto-3g
%pal nprocs 2 end
%maxcore 500
%scf maxiter 50 end
%tddft nroots 3 tda true end
* xyz 1 2
H 0 0 0
H 0 0 0.74
*
"""
    steps, res = _resolve(text, tmp_path)
    a = steps[0].scf_args
    assert a[a.index("--method") + 1] == "uhf" and "--tda" in a and a[a.index("--excited") + 1] == "3"
    assert res["cores"] == 2 and res["memory_mb"] == 1000


@pytest.mark.parametrize("text,msg", [
    ("! HF sto-3g Banana\n" + H2, "unknown keyword 'Banana'"),
    ("! HF sto-3g\n%scff maxiter 3 end\n" + H2, "did you mean %scf"),
    ("! HF\n" + H2, "no basis set"),
    ("! RKS sto-3g\n" + H2, "needs a functional"),
    ("! HF sto-3g\n* xyz 0 1\nH 0 0 0\n", "not closed"),
    ("! HF sto-3g\n* read\n", "no previous step"),
])
def test_errors_are_clear(tmp_path, text, msg):
    with pytest.raises(IF.InputError) as e:
        _resolve(text, tmp_path)
    assert msg in str(e.value)


def test_user_basis_equals_library(tmp_path):
    """newgto STO-3G for H gives the library STO-3G energy."""
    from catrina import molecule as M
    from catrina.native import build_pyscf_molecule
    from catrina.scf_native import NativeSCF
    steps, _ = _resolve("! HF\n" + STO3G_H + H2, tmp_path)
    spec = steps[0].basis
    assert "file:" in spec
    xyz = tmp_path / "h.xyz"
    xyz.write_text("2\n\nH 0 0 0\nH 0 0 0.74\n")
    m = M.load(str(xyz))
    e_user = NativeSCF(build_pyscf_molecule(m, spec)[0], "rhf", "nr", None).kernel().e_tot
    e_lib = NativeSCF(build_pyscf_molecule(m, "sto-3g")[0], "rhf", "nr", None).kernel().e_tot
    assert abs(e_user - e_lib) < 1e-8


def _job(tmp_path, text, *extra):
    (tmp_path / "h2.cin").write_text(text)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return subprocess.run([sys.executable, "-m", "catrina.programs", "catrina-job", "h2.cin", *extra], cwd=tmp_path,
                          env=env, capture_output=True, text=True, timeout=900)


@pytest.mark.slow
def test_compound_job_restart_and_reuse(tmp_path):
    text = ("! HF sto-3g Opt\n* xyz 0 1\nH 0 0 0\nH 0 0 0.9\n*\n$new_job\n! HF MP2 NatOrbs sto-3g NMR\n* read\n")
    p = _job(tmp_path, text)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    out = (tmp_path / "h2.out").read_text()
    assert "CATRINA TERMINATED NORMALLY" in out and "STEP 2 OF 2" in out
    from catrina import checkpoint as CK
    c1 = CK.load(tmp_path / "h2_step1_rhf.cchk")
    assert c1.header["geometry_kind"] == "optimized"
    d2 = json.loads((tmp_path / "h2_step2_rhf_scf.json").read_text())
    # step 2 ran at the optimized geometry of step 1 ...
    x2 = np.loadtxt(tmp_path / "h2_step2.xyz", skiprows=2, usecols=(1, 2, 3))
    r2 = np.linalg.norm(x2[0] - x2[1]) / 0.529177210903
    r1 = np.linalg.norm(c1.coords_bohr[0] - c1.coords_bohr[1])
    assert abs(r1 - r2) < 1e-6
    # ... with MP2 natural orbitals (2 electrons) and NMR, and nothing that was not asked for
    no = d2["natural_orbitals"]
    assert abs(no["n_electrons"] - 2) < 1e-8 and no["e_corr"] < 0
    assert "nmr_shielding_ppm" in d2 and "polarizability_au" not in d2 and "excited_states" not in d2
    # running the same input again reuses both steps
    p = _job(tmp_path, text)
    assert p.returncode == 0 and (tmp_path / "h2.out").read_text().count("results reused") == 2
    # restart from the checkpoint (same basis, same geometry): converges at once to the same energy
    from catrina import programs
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    q = subprocess.run(programs.command("catrina-scf", [str(tmp_path / "h2_step2_rhf.cchk"), "--basis", "sto-3g",
                                                        "--outdir", str(tmp_path / "re")]),
                       env=env, capture_output=True, text=True, timeout=600)
    assert q.returncode == 0 and "starting density" in q.stdout
    e = json.loads((tmp_path / "re" / "h2_step2_rhf_rhf_scf.json").read_text())["e_tot"]
    assert abs(e - d2["e_tot"]) < 1e-9


@pytest.mark.slow
def test_check_mode_and_custom_basis_job(tmp_path):
    p = _job(tmp_path, "! HF\n" + STO3G_H + H2, "--check")
    assert p.returncode == 0 and "input OK" in p.stdout and "file:" in p.stdout
    p = _job(tmp_path, "! HF\n" + STO3G_H + H2)
    assert p.returncode == 0
    assert (tmp_path / "h2_step1_basis.nw").exists()


@pytest.mark.parametrize("line,expect", [
    ("! HF sto-3g CCSD(T) FrozenCore", ["--correlation", "ccsd(t)", "--frozen-core", "auto"]),
    ("! HF sto-3g CASSCF(2,2)", ["--correlation", "casscf", "--cas", "2,2"]),
    ("! HF sto-3g NEVPT2(2,2)", ["--correlation", "nevpt2", "--cas", "2,2"]),
    ("! DHF sto-3g DCG Fermi QED FCI", ["--method", "dhf", "--interaction", "gaunt", "--nucleus", "fermi",
                                        "--qed", "--correlation", "fci"]),
    ("! HF X2C sto-3g CCSD Recoil", ["--method", "ghf", "--hamiltonian", "x2c1e", "--recoil", "--correlation"]),
    ("! HF cc-pVDZ Decontract", ["cc-pVDZ:unc"]),
])
def test_relativistic_and_correlation_keywords(tmp_path, line, expect):
    steps, _ = _resolve(line + "\n" + H2, tmp_path)
    a = steps[0].scf_args
    for x in expect:
        assert x in a, (x, a)


def test_multireference_needs_active_space(tmp_path):
    with pytest.raises(IF.InputError) as e:
        _resolve("! HF sto-3g\n%corr method casscf end\n" + H2, tmp_path)
    assert "active space" in str(e.value)


@pytest.mark.slow
def test_correlation_on_every_hamiltonian_h2(tmp_path):
    """Two electrons: CISD = CCSD = CCSD(T) = FCI on every reference (scalar, X2C spinors, four-component)."""
    text = ("! HF sto-3g CCSD(T)\n" + H2 + "$new_job\n! HF sto-3g FCI\n"
            "$new_job\n! HF X2C sto-3g CCSD(T)\n$new_job\n! HF X2C sto-3g FCI\n"
            "$new_job\n! DHF sto-3g CCSD(T)\n$new_job\n! DHF sto-3g MRCISD(2,4)\n$new_job\n! DHF sto-3g FCI QED\n")
    p = _job(tmp_path, text)
    assert p.returncode == 0, p.stdout[-3000:]
    E = {}
    for k, m in enumerate(["rhf", "rhf", "ghf", "ghf", "dhf", "dhf", "dhf"], 1):
        E[k] = json.loads((tmp_path / f"h2_step{k}_{m}_scf.json").read_text())["correlation"]["e_total"]
    assert abs(E[1] - E[2]) < 1e-7 and abs(E[3] - E[4]) < 1e-7 and abs(E[5] - E[6]) < 1e-7
    assert abs(E[1] - E[3]) < 1e-4                     # spin-orbit is tiny for H2
    assert abs(E[7] - E[5]) > 1e-12                   # the Uehling potential changes the four-component energy


ORCA_STEP = """%orca
  ! CCSD(T) DKH2 cc-pVTZ-DK TightSCF
  %scf
    maxiter 300
  end
  @load orca/6.1.1
end
! QTAIM
* xyz 0 1
H 0 0 0
H 0 0 0.74
*
$new_job
! HF sto-3g CCSD
* read
"""


def test_external_step_is_parsed_with_nested_blocks(tmp_path):
    steps, _ = _resolve(ORCA_STEP, tmp_path)
    assert steps[0].kind == "orca" and steps[0].engine_args is not None
    block = (tmp_path / "t_step1_orca.block").read_text()
    assert "maxiter 300" in block and "@load orca/6.1.1" in block and block.count("end") == 1
    cmds = IF.commands(steps, tmp_path, "t", nprocs=4)
    assert cmds[0][0][:2] == ["catrina-external", "orca"] and cmds[0][1][0] == "catrina-engine"
    assert cmds[0][1][1] == "t_step1_orca.gbw"
    assert "--guess-from" not in cmds[1][0]                     # no CATRINA checkpoint after an ORCA step
    with pytest.raises(IF.InputError):
        _resolve(ORCA_STEP.replace("! QTAIM", "! QTAIM Opt"), tmp_path)


@pytest.mark.slow
def test_external_orca_step_runs_and_next_step_reads_its_geometry(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "orca").write_text("#!/bin/bash\nb=${1%.inp}\ncp " + str(ROOT / "validation" / "h2.gbw") + " $b.gbw\n"
                               "printf '2\\nfinal\\nH 0 0 0\\nH 0 0 0.7414\\n' > $b.xyz\n"
                               "echo 'FINAL SINGLE POINT ENERGY   -1.17345'\necho '****ORCA TERMINATED NORMALLY****'\n")
    (fake / "orca").chmod(0o755)
    text = ORCA_STEP.replace("  @load orca/6.1.1\n", "").replace("! QTAIM\n", "")
    (tmp_path / "h2.cin").write_text(text)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PATH=f"{fake}{os.pathsep}{os.environ['PATH']}")
    p = subprocess.run([sys.executable, "-m", "catrina.programs", "catrina-job", "h2.cin"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    d1 = json.loads((tmp_path / "h2_step1_orca_scf.json").read_text())
    assert abs(d1["e_tot"] + 1.17345) < 1e-9 and d1["external"]["normal_termination"]
    x2 = (tmp_path / "h2_step2.xyz").read_text()
    assert "0.7414" in x2                                       # step 2 used the geometry ORCA wrote
    assert "correlation" in json.loads((tmp_path / "h2_step2_rhf_scf.json").read_text())


def test_magnetic_and_wavefunction_file_keywords(tmp_path):
    """'! ... filebasis Magnetizability WFX', %nics and %eprnmr ssc; the step runs on a copy of the WFX file."""
    from catrina import inputfile as I
    (tmp_path / "w.wfx").write_text("placeholder")
    txt = ("! RHF filebasis NMR Magnetizability WFX\n%nics\n ring 1,2,3@0,1\n atoms 1,2\n plane atoms:1,2,3\n"
           " height 1.0\nend\n%eprnmr\n ssc 1,2\nend\n* xyzfile 0 1 w.wfx\n")
    steps = I.parse(txt)
    I.resolve(steps, tmp_path, "w")
    a = steps[0].scf_args
    assert a[a.index("--basis") + 1] == "file"
    for x in ("--magnetizability", "--wfx", "--nmr"):
        assert x in a
    assert a[a.index("--nics") + 1] == "ring:1,2,3@0,1|atoms:1,2"
    assert a[a.index("--nics-plane") + 1] == "atoms:1,2,3" and a[a.index("--nics-height") + 1] == "1.0"
    assert a[a.index("--ssc") + 1] == "1,2"
    cmd = I.commands(steps, tmp_path, "w")[0][0]
    assert cmd[1] == "w_step1.wfx"


def test_qtaim_quality_and_planes(tmp_path):
    """%qtaim quality expands to the Run QTAIM dialog's preset; planes/plane map to the engine's map options."""
    from catrina import inputfile as I
    from catrina.jobs import QUALITY_PRESETS
    steps = I.parse("! RHF sto-3g QTAIM\n%qtaim\n quality fine\n planes 1,2,3\n plane atoms:1,2,3\nend\n"
                    "* xyz 0 1\nH 0 0 0\nH 0 0 0.74\nH 0 1 0\nH 1 0 0\n*\n")
    I.resolve(steps, tmp_path, "x")
    e = steps[0].engine_args
    for a in QUALITY_PRESETS["fine"]["args"]:
        assert a in e
    assert e[e.index("--qtaim-plane") + 1] == "1,2,3" and e[e.index("--laplacian-plane") + 1] == "atoms:1,2,3"
    import pytest
    with pytest.raises(I.InputError):
        s2 = I.parse("! RHF sto-3g QTAIM\n%qtaim\n quality superb\nend\n* xyz 0 1\nH 0 0 0\nH 0 0 0.74\n*\n")
        I.resolve(s2, tmp_path, "y")
