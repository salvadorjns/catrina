import pytest

pytest.importorskip("pyscf")


def test_estimate_stages_and_budget(monkeypatch):
    from pyscf import gto
    from catrina import estimator
    mol = gto.M(atom="O 0 0 0; O 0 0 1.21", basis="cc-pvdz", spin=2, verbose=0)
    monkeypatch.setenv("CATRINA_MEMORY_MB", "1000")
    rows = estimator.estimate(mol, "ghf", "x2c1e", "exact", ["ccsd(t)"], 4, rate=1e10)
    names = [r["stage"] for r in rows]
    assert names[0] == "SCF" and any(n.startswith("CCSD (spinor, 12 occupied, 40 virtual)") for n in names)
    dens = [r for r in rows if r["stage"].startswith("(T) response")][0]
    # o^3 v^3 complex, three copies: 12^3 * 40^3 * 16 * 3 bytes = 5062.5 MB > 1000 MB budget
    assert abs(dens["memory_mb"] - 12 ** 3 * 40 ** 3 * 48 / 2 ** 20) < 0.1 and not dens["fits"]
    assert "budget: 1000 MB" in estimator.report(rows)
