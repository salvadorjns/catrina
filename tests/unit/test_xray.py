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


def test_delta_scf_places_the_water_k_edge():
    """Spin-purified Delta-SCF (B3LYP, sfX2C-1e, aug-cc-pCVTZ on O): O 1s -> 4a1 within 0.5 eV of the measured
    534.0 eV and O 1s -> 2b2 within 0.8 eV of 535.9 eV; the singlet lies above the triplet; the shifted CVS
    spectrum keeps the linear-response spacings."""
    from pyscf import dft, gto
    from catrina import xray as XR
    mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
                basis={"O": "aug-cc-pcvtz", "H": "aug-cc-pvdz"}, verbose=0)
    mf = dft.RKS(mol, xc="b3lyp").x2c()
    mf.grids.level = 4
    mf.run(conv_tol=1e-11)
    d1 = XR.delta_scf_core_excitation(mf, 0, 0, "b3lyp", x2c=True)
    d2 = XR.delta_scf_core_excitation(mf, 0, 1, "b3lyp", x2c=True)
    assert d1["hole_kept"] and d1["converged"] and d1["singlet_ev"] > d1["triplet_ev"]
    assert abs(d1["singlet_ev"] - 534.0) < 0.5 and abs(d2["singlet_ev"] - 535.9) < 0.8
    c = XR.cvs_tda(mf, XR.core_orbitals(mf, 0), 3)
    sh = XR.shifted_spectrum(c, d1)
    assert sh[0] == pytest.approx(d1["singlet_ev"]) and np.allclose(np.diff(sh), np.diff(c["energies"]) * 27.211386245988)
