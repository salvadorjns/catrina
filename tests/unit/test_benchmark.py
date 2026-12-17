"""catrina-benchmark (matrix, n/a cells, decontracted basis names, a small real curve with the static/dynamic
decomposition), the correlation-character indices and the LSF scripts of catrina-campaign."""
import json

import numpy as np
import pytest

pytest.importorskip("pyscf")
from catrina import benchmark as B  # noqa: E402
from catrina import campaign  # noqa: E402
from catrina import correlation_diagnostics as CD  # noqa: E402


def test_decontracted_and_distances():
    assert B.decontracted("cc-pVDZ; Au=dyall-v2z") == "cc-pVDZ:uncontracted; Au=dyall-v2z:uncontracted"
    assert B.parse_distances("1.0:1.4:0.2") == [1.0, 1.2, 1.4]
    assert B.reference_for("x2c1e") == "ghf" and B.reference_for("dcb") == "dhf"
    assert B.reference_for("dkh5", multiplicity=3) == "uhf"


def test_dry_run_matrix(tmp_path):
    B.main(["--dimer", "Li,H", "--distances", "1.5,1.6", "--hamiltonians", "nr,x2c1e,dcg",
            "--methods", "hf,scs-mp2,ccsd(t),casscf", "--cas", "2,2", "--basis", "sto-3g",
            "--contraction", "both", "--workdir", str(tmp_path / "b"), "--dry-run"])
    meta = json.loads((tmp_path / "b" / "benchmark.json").read_text())
    jobs = [e for e in meta["matrix"] if "job" in e]
    na = [e for e in meta["matrix"] if e.get("status") == "n/a"]
    assert len(jobs) == 3 * 2 * 2
    # SCS-MP2 needs spin: n/a for x2c1e (ghf) and dcg (dhf); CASSCF n/a for ghf only
    assert {(e["hamiltonian"], e["method"]) for e in na} == {("x2c1e", "scs-mp2"), ("dcg", "scs-mp2"),
                                                              ("x2c1e", "casscf")}
    camp = json.loads((tmp_path / "b" / "campaign.json").read_text())
    dcg = next(j for j in camp["jobs"] if j["id"].startswith("dcg__"))
    assert "--interaction" in dcg["command"] and "gaunt" in dcg["command"]
    assert dcg["command"][dcg["command"].index("--cas") + 1] == "2,4"          # spinors
    dec = next(j for j in camp["jobs"] if "decontracted" in j["id"])
    assert dec["command"][dec["command"].index("--basis") + 1] == "sto-3g:uncontracted"


@pytest.mark.slow
def test_small_curve_with_decomposition(tmp_path):
    rc = B.main(["--dimer", "Li,H", "--distances", "1.2:2.8:0.4", "--hamiltonians", "nr",
                 "--methods", "hf,mp2,casscf,nevpt2", "--cas", "2,2", "--basis", "sto-3g",
                 "--contraction", "contracted", "--workdir", str(tmp_path / "c"), "--workers", "2"])
    assert rc == 0
    res = json.loads((tmp_path / "c" / "benchmark_results.json").read_text())
    ok = [r for r in res["rows"] if r["status"] == "ok"]
    assert len(ok) == 5 * 4
    curves = {c["method"]: c for c in res["analysis"]["curves"]}
    k = curves["nevpt2"]["constants"]
    assert 1.4 < k["R_e"] < 1.8 and k["omega_e"] > 500
    dec = sorted(res["analysis"]["decomposition"], key=lambda d: d["R"])
    assert len(dec) == 5 and all(d["E_static"] < 0 and d["E_dynamic"] < 0 for d in dec)
    assert dec[-1]["I_ND_casscf"] > dec[0]["I_ND_casscf"]                       # static part grows as LiH breaks
    assert (tmp_path / "c" / "benchmark_report.md").exists()
    assert (tmp_path / "c" / "curves_sto-3g_contracted.png").exists()


def test_occupation_indices():
    # one fully paired closed shell: no correlation
    d = CD.occupation_indices([2, 2, 0, 0], "spatial", 2, 2)
    assert d["I_T"] == pytest.approx(0) and d["M_diagnostic"] == pytest.approx(0)
    # H2 at dissociation: n = (1, 1) -> spin occupations 1/2: maximal nondynamic, no dynamic part
    d = CD.occupation_indices([1.0, 1.0], "spatial", 1, 1)
    assert d["I_ND"] == pytest.approx(0.5) and d["I_D"] == pytest.approx(0.0, abs=1e-12)
    assert d["N_U"] == pytest.approx(2.0) and d["M_diagnostic"] == pytest.approx(1.0)
    # weak correlation: dynamic dominates
    d = CD.occupation_indices([1.98, 0.02], "spatial", 1, 1)
    assert d["I_D"] > d["I_ND"]
    f = CD.flags({"T1_diagnostic": 0.03, "D1_diagnostic": 0.01, "c0_squared": 0.8})
    assert len(f) == 2


def test_lsf_scripts(tmp_path):
    (tmp_path / "a.xyz").write_text("2\n\nH 0 0 0\nH 0 0 0.74\n")
    spec = {"name": "t", "workdir": "runs", "_dir": str(tmp_path),
            "resources": {"cpus": 4, "mem": "8G", "time": "02:30", "queue": "q_residual"},
            "jobs": [{"id": "a", "command": ["catrina-scf", "a.xyz", "--basis", "sto-3g"]},
                     {"id": "b", "command": ["catrina-scf", "a.xyz", "--basis", "6-31g"], "after": ["a"]}]}
    path, todo = campaign.write_batch(spec, "lsf")
    js = (tmp_path / "runs" / "a" / "job.sh").read_text()
    assert "#BSUB -n 4" in js and 'rusage[mem=8192]' in js and "#BSUB -W 02:30" in js and "#BSUB -q q_residual" in js
    assert (tmp_path / "runs" / "a" / "a.xyz").exists()                         # input staged into the job folder
    sub = path.read_text()
    assert 'bsub -w "done(${J_a})"' in sub and todo == ["a", "b"]
