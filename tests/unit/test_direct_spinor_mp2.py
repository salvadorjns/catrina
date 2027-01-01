"""Integral-direct spinor MP2 (catrina.correlation.direct_mp2) = the MP2 of the full spinor Hamiltonian, 2c and 4c,
with one block of occupied spinors or several (memory-bounded batches)."""
import os
import re
import subprocess

import pytest


def _run(tmp_path, args, env):
    xyz = tmp_path / "hbr.xyz"
    xyz.write_text("2\n\nH 0 0 0\nBr 0 0 1.41\n")
    p = subprocess.run(f"catrina-scf {xyz} {args} --basis sto-3g --correlation mp2", shell=True, capture_output=True,
                       text=True, env=dict(os.environ, OMP_NUM_THREADS="2", **env), timeout=1200)
    m = re.findall(r"correlation MP2: E\(ref\).*E\(corr\) = (-?\d+\.\d+)", p.stdout + p.stderr)
    assert m, (p.stdout + p.stderr)[-2000:]
    return float(m[-1])


@pytest.mark.parametrize("args", ["--method ghf --hamiltonian x2c1e", "--method dhf"])
def test_direct_equals_hamiltonian_route(tmp_path, args):
    ref = _run(tmp_path, args, {"CATRINA_SPINOR_MP2": "hamiltonian"})
    one = _run(tmp_path, args, {})
    blocks = _run(tmp_path, args, {"CATRINA_MP2_OCC_BLOCK": "7"})
    assert one == pytest.approx(ref, abs=1e-9) and blocks == pytest.approx(ref, abs=1e-9)
