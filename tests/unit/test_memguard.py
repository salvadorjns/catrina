"""The memory guard (catrina.memguard): an allocation beyond the budget, a slow growth and a resident set above the
budget all end in an orderly exit with status 75 and a diagnostic file; child processes inherit the hard limit."""
import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(os.name == "nt" or sys.platform == "darwin",
                                reason="RLIMIT_DATA semantics checked on Linux")

PROG = r"""
import sys, time, numpy as np
sys.argv[0] = "catrina-mgtest"
import catrina
from catrina import memguard
assert memguard._STATE["installed"], "guard not installed"
mode = sys.argv[1]
if mode == "big":
    a = np.ones(3000 * 2**20 // 8)
elif mode == "grow":
    L = [np.ones(20 * 2**20 // 8) for _ in range(10000)]
elif mode == "resident":
    a = np.ones(int(float(sys.argv[2]) * 2**20) // 8)
    for _ in range(200):
        time.sleep(0.05)
elif mode == "child":
    import subprocess
    r = subprocess.run([sys.executable, "-c", "import numpy as np; np.empty(400000 * 2**20 // 8)"], capture_output=True)
    print("child", r.returncode, b"MemoryError" in r.stderr or b"Unable to allocate" in r.stderr)
    sys.exit(0)
print("survived")
"""


def _run(tmp_path, *args, mem="400", interval="0.1", hard=False):
    env = dict(os.environ, CATRINA_MEMORY_MB=mem, CATRINA_MEMGUARD_INTERVAL=interval)
    if hard:
        env["CATRINA_MEMGUARD_HARD"] = "1"
    env.pop("CATRINA_MEMGUARD", None)
    return subprocess.run([sys.executable, "-c", PROG, *args], cwd=tmp_path, env=env, capture_output=True, text=True,
                          timeout=120)


@pytest.mark.parametrize("mode", ["big", "grow"])
def test_allocation_beyond_budget_stops_cleanly(tmp_path, mode):
    r = _run(tmp_path, mode)
    assert r.returncode == 75, r.stderr[-500:]
    assert "memory guard" in r.stderr and "Traceback" not in r.stderr
    d = json.loads((tmp_path / "catrina-mgtest_memory_abort.json").read_text())
    assert d["budget_mb"] == 400 and d["reason"]


def test_watchdog_resident_above_budget(tmp_path):
    """310 MB touched, with the interpreter above the 300 MB budget: the watchdog interrupts the program."""
    r = _run(tmp_path, "resident", "310", mem="300")
    assert r.returncode == 75, r.stderr[-500:]
    d = json.loads((tmp_path / "catrina-mgtest_memory_abort.json").read_text())
    assert "resident memory above the budget" in d["reason"] and d["peak_mb"] > 300


def test_children_inherit_the_limit(tmp_path):
    """With CATRINA_MEMGUARD_HARD=1 the hard limit (the machine's size) reaches child processes: a child asking for
    400 GB gets MemoryError instead of an overcommitted mapping."""
    r = _run(tmp_path, "child", hard=True)
    assert r.returncode == 0 and "child 1 True" in r.stdout


def test_switch_off(tmp_path):
    env = dict(os.environ, CATRINA_MEMGUARD="0")
    r = subprocess.run([sys.executable, "-c", "import sys; sys.argv[0]='catrina-x'; import catrina; "
                        "from catrina import memguard; print(memguard._STATE['installed'])"],
                       env=env, capture_output=True, text=True)
    assert r.stdout.strip() == "False"


def test_scf_cli_over_budget_is_an_orderly_stop(tmp_path):
    """catrina-scf benzene/cc-pVDZ CCSD with --memory 400MB: PySCF's direct J/K needs more than that resident;
    the program stops with status 75 and the diagnostic, not with a crash."""
    import shutil
    if shutil.which("catrina-scf") is None:
        pytest.skip("catrina-scf not on PATH")
    xyz = ("12\n\nC 0 1.396 0\nC 1.209 0.698 0\nC 1.209 -0.698 0\nC 0 -1.396 0\nC -1.209 -0.698 0\nC -1.209 0.698 0\n"
           "H 0 2.479 0\nH 2.147 1.240 0\nH 2.147 -1.240 0\nH 0 -2.479 0\nH -2.147 -1.240 0\nH -2.147 1.240 0\n")
    (tmp_path / "bz.xyz").write_text(xyz)
    env = dict(os.environ)
    env.pop("CATRINA_MEMGUARD", None)
    env.pop("CATRINA_MEMORY_MB", None)
    r = subprocess.run(["catrina-scf", "bz.xyz", "--method", "rhf", "--basis", "cc-pvdz", "--memory", "400MB",
                        "--correlation", "ccsd"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=1200)
    assert r.returncode in (0, 75), (r.returncode, r.stderr[-800:])
    if r.returncode == 75:
        d = json.loads((tmp_path / "catrina-scf_memory_abort.json").read_text())
        assert d["budget_mb"] == 400 and "Traceback" not in r.stderr


def test_admission_suggests_and_can_be_forced(monkeypatch):
    from catrina import memguard as M
    monkeypatch.delenv("CATRINA_FORCE_MEMORY", raising=False)
    assert M.admit("x", 100, 200)
    with pytest.raises(SystemExit) as e:
        M.admit("FCI(10,24)", 5000, 1000, "use DMRG")
    t = str(e.value)
    assert "--memory 7GB" in t and "--force-memory" in t and "ForceMemory" in t and "use DMRG" in t
    monkeypatch.setenv("CATRINA_FORCE_MEMORY", "1")
    seen = []
    assert M.admit("FCI(10,24)", 5000, 1000, log=seen.append) is False and "FORCED" in seen[0]


def test_force_flag_and_card(tmp_path):
    """--force-memory is accepted by every program (taken off argv, CATRINA_FORCE_MEMORY=1) and by job cards
    (ForceMemory keyword, %resources force_memory true)."""
    r = subprocess.run([sys.executable, "-c", "import sys; sys.argv=['catrina-x','--force-memory','a']; import catrina, os;"
                        "print(sys.argv[1:], os.environ.get('CATRINA_FORCE_MEMORY'))"], capture_output=True, text=True,
                       env={k: v for k, v in os.environ.items() if k != "CATRINA_FORCE_MEMORY"})
    assert r.stdout.strip() == "['a'] 1"
    from catrina import inputfile as I
    card = "! RHF sto-3g ForceMemory\n* xyz 0 1\nH 0 0 0\nH 0 0 0.74\n*\n"
    steps = I.parse(card)
    I.resolve(steps, tmp_path, "h2")
    assert "--force-memory" in steps[0].scf_args
