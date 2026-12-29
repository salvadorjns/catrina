"""Grimme dispersion through catrina-scf --dispersion (simple-dftd3 / dftd4 via pyscf-dispersion): the damping
parameters chosen by CATRINA for a functional give the reference energies of the upstream test suites
(simple-dftd3 python/dftd3/test_pyscf.py and dftd4 python/dftd4/test_pyscf.py; iodobenzene...methanethiol):
B3LYP-D3(BJ) -0.034889411100, r2SCAN-D3(BJ) -0.005784011924, r2SCAN-D4 -0.005001101059 Eh."""
import argparse

import pytest

pytest.importorskip("pyscf.dispersion")
ATOMS = """C -0.755422531 -0.796459123 -1.023590391; C 0.634274834 -0.880017014 -1.075233285
C 1.406955202 0.199695367 -0.653144334; C 0.798863737 1.361204515 -0.180597909
C -0.593166787 1.434312023 -0.133597923; C -1.376239198 0.359205222 -0.553258516
I -1.514344238 3.173268101 0.573601106; H 1.110906949 -1.778801728 -1.440619836
H 1.399172302 2.197767355 0.147412751; H 2.486417780 0.142466525 -0.689380574
H -2.454252250 0.422581120 -0.512807958; H -1.362353593 -1.630564523 -1.348743149
S -3.112683203 6.289227834 1.226984439; H -4.328789697 5.797771251 0.973373089
C -2.689135032 6.703163830 -0.489062886; H -1.684433029 7.115457372 -0.460265708
H -2.683867206 5.816530502 -1.115183775; H -3.365330613 7.451201412 -0.890098894"""


@pytest.mark.parametrize("model,xc,ref", [("d3bj", "b3lyp", -0.034889411100056264),
                                          ("d3bj", "r2scan", -0.00578401192369041),
                                          ("d4", "r2scan", -0.005001101058518388)])
def test_upstream_reference_energies(model, xc, ref):
    from pyscf import gto
    from catrina.scf_cli import _dispersion
    mol = gto.M(atom=ATOMS.replace("\n", ";"), verbose=0)
    out = {"e_tot": 0.0}
    r = _dispersion(argparse.Namespace(dispersion=model, dispersion_xc=None, xc=xc), mol, out, lambda *a: None)
    assert r["energy"] == pytest.approx(ref, abs=1e-7)
    assert out["e_total_dispersion_corrected"] == pytest.approx(ref, abs=1e-7)
