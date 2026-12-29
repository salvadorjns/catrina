"""XAS (CVS-TDA) and XES (ground-state-orbital model on a MOM core hole)."""
import numpy as np
import pytest

pytest.importorskip("pyscf")


def _water(basis="6-31g*"):
    from pyscf import dft, gto
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis=basis, verbose=0)
    return dft.RKS(mol, xc="pbe0").run(conv_tol=1e-11)


def test_cvs_tda_is_tda_without_separation_and_close_to_the_full_core_roots():
    from pyscf import tdscf
    from catrina import xray as XR
    mf = _water()
    nocc = mf.mol.nelectron // 2
    a = XR.cvs_tda(mf, range(nocc), nroots=5)
    td = tdscf.TDA(mf)
    td.nstates, td.conv_tol = 5, 1e-10
    td.kernel()
    assert np.allclose(a["energies"], td.e, atol=1e-8)
    assert np.allclose(a["oscillator"], td.oscillator_strength(), atol=1e-8)
    core = XR.core_orbitals(mf, 0)
    assert core == [0]
    c = XR.cvs_tda(mf, core, 4)
    w, X = XR.full_tda_singlets(mf)
    full = w[np.einsum("iak,iak->k", X[core], X[core]) > 0.5][:4]
    assert np.max(np.abs(c["energies"] - full)) * 27.2114 < 0.05      # CVS error in eV


def test_xes_lines_of_water():
    from catrina import xray as XR
    r = XR.xes(_water(), 0, xc="pbe0")
    e = [l["energy_ev"] for l in r["lines"]]
    assert r["converged"] and e == sorted(e, reverse=True)
    # 1b1, 3a1, 1b2 near the measured 527.0, 525.1, 521.1 eV (6-31G*, PBE0: within 1.5 eV)
    for got, exp in zip(e[:3], (527.0, 525.1, 521.1)):
        assert abs(got - exp) < 1.5
