"""catrina-benchsets on a two-reaction excerpt of ACCDB's W4-11: reactions and stoichiometry parsed, the
Angstrom (numbered) geometry preferred, ACCDB's bohr-valued file recognized, and the statistics equal the
deviations computed by hand."""
import json
from pathlib import Path

import numpy as np
import pytest

from catrina import benchsets as B

ROOT = Path(__file__).resolve().parents[1] / "data" / "accdb_mini"


def test_parse_and_geometry():
    rx = B.reactions(ROOT, "GMTKN55", "W4-11")
    assert [r[0] for r in rx] == ["W4-11_1", "W4-11_3"]
    assert rx[0][1] == [(-1.0, "W4-11_h2"), (2.0, "W4-11_h")]
    assert rx[0][2] * B.HARTREE_KCAL == pytest.approx(109.49, abs=0.01)       # W4 D_e of H2
    assert B.geometry(ROOT, "W4-11_h2").name.startswith("179_")
    a, q, m = B.read_xyz(ROOT / "Geometries" / "W4-11_h2.xyz")                  # bohr in ACCDB
    assert np.linalg.norm(np.subtract(a[0][1], a[1][1])) == pytest.approx(0.7414, abs=2e-3)
    assert (q, m) == (0, 1)


def test_run_statistics(tmp_path):
    pytest.importorskip("pyscf")
    out = tmp_path / "r.json"
    r = B.run(ROOT, "GMTKN55", "W4-11", method="rhf", basis="sto-3g", out=out, log=lambda s: None)
    e = r["species"]
    d1 = (2 * e["W4-11_h"]["e"] - e["W4-11_h2"]["e"] - 0.174488334) * B.HARTREE_KCAL
    d3 = (e["W4-11_al"]["e"] + e["W4-11_h"]["e"] - e["W4-11_alh"]["e"] - 0.117241346) * B.HARTREE_KCAL
    assert r["statistics_kcal"]["MAD"] == pytest.approx((abs(d1) + abs(d3)) / 2, abs=1e-9)
    assert r["statistics_kcal"]["n"] == 2 and json.loads(out.read_text())["subset"] == "W4-11"
