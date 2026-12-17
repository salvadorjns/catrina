"""The self-test packages: manifests and cards are consistent, every card is accepted by catrina-job --check, and
the controller runs a small package end to end under the fake LSF of tests/fake_lsf (probe job, two cases, one
refused on purpose, the report)."""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import make_selftest as MS  # noqa: E402


@pytest.mark.parametrize("set_", ["water", "pbh4"])
def test_manifest_and_cards_agree(set_):
    man, cards = MS.load(set_)
    assert MS.validate(man, cards) == []
    assert len(man["cases"]) >= (326 if set_ == "water" else 165)


@pytest.mark.parametrize("set_,only", [("water", "scf_rhf_nr|err_"), ("pbh4", "pb_scf_rhf_sfx2c|pb_err_")])
def test_cards_pass_check(set_, only):
    man, cards = MS.load(set_)
    bad, n = MS.check_cards(man, cards, only)
    assert n >= 2 and bad == []


def test_final_energy_parser():
    assert MS.final_energy("  step  1   rks/pbe0  cc-pVDZ   E = -76.338965867937 Eh\n") == pytest.approx(-76.338965867937)


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_controller_end_to_end_with_fake_lsf(tmp_path):
    z = MS.write_package("water", *MS.load("water"), tmp_path, only="^(scf_rhf_nr|err_unknown_keyword)$")
    with zipfile.ZipFile(z) as f:
        f.extractall(tmp_path)
    root = tmp_path / "test-catrina"
    for p in list(root.rglob("*.sh")) + list(root.rglob("*.py")):
        p.chmod(0o755)
    home = tmp_path / "catrina-cluster"
    home.mkdir()
    (home / "bin").mkdir()
    cat = home / "bin" / "catrina"
    cat.write_text("#!/bin/bash\nexec \"" + sys.executable + "\" -c 'import sys; from catrina.programs import catrina_main; sys.argv[0]=\"catrina\"; sys.exit(catrina_main())' \"$@\"\n")
    cat.chmod(0o755)
    (home / "catrina-env.sh").write_text(
        f'export PATH="{home / "bin"}:$PATH"\nexport PYTHONPATH="{REPO / "src"}"\n')
    env = {**os.environ, "PATH": f"{REPO / 'tests' / 'fake_lsf'}:{os.environ['PATH']}", "CATRINA_HOME": str(home),
           "FAKE_LSF_DIR": str(tmp_path / "lsf"), "POLL": "2", "MEM_MB": "4000", "CORES": "2",
           "LSF_ENVDIR": str(tmp_path)}
    (tmp_path / "lsf.conf").write_text("LSF_UNIT_FOR_LIMITS=MB\n")
    subprocess.run(["bash", "self-test.sh"], cwd=root, env=env, capture_output=True, text=True, timeout=120)
    t0 = time.time()
    while time.time() - t0 < 600:
        rep = root / "report.json"
        clog = root / "state" / "controller.log"
        text = clog.read_text(errors="replace") if clog.exists() else ""
        if "every case finished" in text or "STOPPED" in text:
            break
        time.sleep(3)
    subprocess.run(["bash", "self-test.sh", "stop", "--kill"], cwd=root, env=env, capture_output=True, timeout=60)
    log = (root / "state" / "controller.log").read_text(errors="replace")
    assert "every case finished" in log, log[-2000:]
    passed = sorted(p.name for p in (root / "logs" / "PASS").iterdir())
    failed = sorted(p.name for p in (root / "logs" / "FAIL").iterdir())
    assert passed == ["err_unknown_keyword", "scf_rhf_nr"] and failed == [], (passed, failed)
    report = (root / "REPORT.txt").read_text()
    assert "2 PASS" in report and "0 FAIL" in report, report[:1500]
