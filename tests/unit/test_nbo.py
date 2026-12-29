"""NBO: orthonormal NBOs, occupancies sum to N, textbook Lewis structures, literature E(2) energies (B3LYP/6-31G*):
ethane vicinal sigma(CH) -> sigma*(CH) anti about 2.3 kcal/mol, benzene pi -> pi* about 20 kcal/mol."""
import pytest

pytest.importorskip("pyscf")


def _run(atom):
    from pyscf import dft, gto
    from catrina import nbo as N
    mol = gto.M(atom=atom, basis="6-31g*", verbose=0)
    return N.analyse(dft.RKS(mol, xc="b3lyp").run()), mol


def test_water_and_ethane():
    r, mol = _run("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587")
    assert r["orthonormality"] < 1e-10 and abs(r["total_electrons"] - 10) < 1e-8
    names = sorted(o["name"] for o in r["orbitals"] if o["lewis"])
    assert names == ["BD(O1-H2)", "BD(O1-H3)", "CR(O1)", "LP(O1)", "LP(O1)"] and r["lewis_percent"] > 99.9
    r, _ = _run("""C 0 0 0.7655; C 0 0 -0.7655; H 1.0165 0 1.1601; H -0.5083 0.8803 1.1601; H -0.5083 -0.8803 1.1601;
H -1.0165 0 -1.1601; H 0.5083 -0.8803 -1.1601; H 0.5083 0.8803 -1.1601""")
    top = r["e2"][0]
    assert top["donor"].startswith("BD(C") and "H" in top["donor"] and top["acceptor"].startswith("BD*(C")
    assert 1.8 < top["E2_kcal"] < 2.8 and r["lewis_percent"] > 99.5


def test_benzene_pi_delocalization():
    r, _ = _run("""C 0 1.3915 0; C 1.2051 0.6958 0; C 1.2051 -0.6958 0; C 0 -1.3915 0; C -1.2051 -0.6958 0;
C -1.2051 0.6958 0; H 0 2.4715 0; H 2.1404 1.2357 0; H 2.1404 -1.2357 0; H 0 -2.4715 0; H -2.1404 -1.2357 0;
H -2.1404 1.2357 0""")
    assert sum(1 for o in r["orbitals"] if o["lewis"] and o["name"].startswith("BD(C") and "H" not in o["name"]) == 9
    assert 18.0 < r["e2"][0]["E2_kcal"] < 23.0 and 96 < r["lewis_percent"] < 98.5


def test_nbo_refuses_what_it_does_not_cover():
    """Fail closed outside the documented scope: open shells and elements beyond Ar."""
    from pyscf import gto, scf
    from catrina import nbo as N
    oh = scf.UHF(gto.M(atom="O 0 0 0; H 0 0 0.97", basis="sto-3g", spin=1, verbose=0)).run()
    with pytest.raises(NotImplementedError):
        N.analyse(oh)
    kbr = scf.RHF(gto.M(atom="K 0 0 0; Br 0 0 3.0", basis="sto-3g", verbose=0)).run()
    with pytest.raises(NotImplementedError):
        N.analyse(kbr)
