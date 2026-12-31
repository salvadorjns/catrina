"""The compendium of the manual describes every implemented atlas capability (equations, how CATRINA computes it,
advantages, limits); a capability added to the atlas without its description fails here."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_every_implemented_capability_is_described():
    tool = ROOT / "tools" / "compendium.py"
    if not tool.exists() or not (ROOT / "docs" / "methods").is_dir():
        pytest.skip("the manual sources (tools/compendium.py, docs/methods) are not part of this installation")
    r = subprocess.run([sys.executable, "-W", "error", str(tool), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
