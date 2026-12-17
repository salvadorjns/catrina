"""Offline installation: wheelhouse with checksums, installation with pip --no-index into a fresh environment
(dependencies from the system site packages), entry points present."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.slow
def test_offline_wheelhouse_install(tmp_path):
    wh = tmp_path / "wh"
    subprocess.check_call([sys.executable, str(ROOT / "tools" / "build_wheelhouse.py"), "--dest", str(wh), "--no-deps"])
    assert subprocess.call([sys.executable, str(ROOT / "tools" / "build_wheelhouse.py"), "--dest", str(wh), "--verify"]) == 0
    whl = next(wh.glob("catrina-*.whl"))
    data = bytearray(whl.read_bytes()); data[-10] ^= 0xFF
    bad = tmp_path / "bad"; bad.mkdir(); (bad / whl.name).write_bytes(bytes(data))
    (bad / "SHA256SUMS").write_text((wh / "SHA256SUMS").read_text())
    assert subprocess.call([sys.executable, str(ROOT / "tools" / "build_wheelhouse.py"), "--dest", str(bad), "--verify"]) == 1
    venv = tmp_path / "venv"
    subprocess.check_call([sys.executable, "-m", "venv", "--system-site-packages", str(venv)])
    py = venv / "bin" / "python"
    subprocess.check_call([str(py), "-m", "pip", "install", "--no-index", "--ignore-installed", "--no-deps", "--find-links", str(wh), "catrina"])
    for exe in ("catrina-scf", "catrina-view", "catrina-plot", "catrina-campaign", "catrina-engine"):
        assert (venv / "bin" / exe).exists()
    out = subprocess.check_output([str(py), "-c", "import catrina, catrina.campaign; print(catrina.__file__)"], cwd=tmp_path)
    assert str(venv) in out.decode()
