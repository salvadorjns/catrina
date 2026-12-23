"""Matrix-free TDHF/TDDFT (RPA and TDA) for RHF/RKS/UHF/UKS/GHF states of the own SCF against PySCF TDSCF and
the dense PySCF response matrices; two-component (X2C-1e spin-orbit) states against dense diagonalization."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import dft, gto, scf, tdscf  # noqa: E402

from catrina.response import MatrixFreeResponse  # noqa: E402
from catrina.scf_native import NativeSCF  # noqa: E402

W = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def _contains(own, ref, tol):
    return max(np.min(np.abs(own - x)) for x in ref) < tol


@pytest.mark.parametrize("meth,xc,charge,tda", [("rhf", None, 0, True), ("rhf", None, 0, False), ("uhf", None, 1, False),
                                                ("rks", "b3lyp", 0, True), ("uks", "pbe", 1, True)])
def test_against_pyscf(meth, xc, charge, tda):
    mol = gto.M(atom=W, basis="6-31g", charge=charge, spin=charge, verbose=0)
    s = NativeSCF(mol, meth, "nr", xc=xc, conv=1e-11)
    r = s.kernel()
    R = MatrixFreeResponse(s, r, tda=tda)
    w, f = R.kernel(nroots=10, tol=1e-7)
    assert R.converged
    mf = {"rhf": scf.RHF, "uhf": scf.UHF}.get(meth, None)
    mf = mf(mol) if mf else (dft.RKS(mol, xc=xc) if meth == "rks" else dft.UKS(mol, xc=xc))
    mf.conv_tol = 1e-12
    mf.kernel()
    td = mf.TDA() if tda else (mf.TDDFT() if xc else mf.TDHF())
    td.nstates = 3; td.conv_tol = 1e-10
    td.kernel()
    ref = td.e[td.e < w.max() - 1e-6]
    assert len(ref) and _contains(w, ref, 1e-7)
    if meth in ("rhf", "rks"):
        # singlet oscillator strengths (spin-orbital roots: the singlet with the same energy)
        for e_, f_ in zip(td.e, td.oscillator_strength()):
            k = np.argmin(np.abs(w - e_))
            if abs(w[k] - e_) < 1e-7:
                assert abs(f[k] - f_) < 1e-6


def test_ghf_rpa_against_dense():
    mol = gto.M(atom=W, basis="6-31g", verbose=0)
    s = NativeSCF(mol, "ghf", "nr", conv=1e-11)
    r = s.kernel()
    w, _ = MatrixFreeResponse(s, r).kernel(nroots=10, tol=1e-7)
    mf = scf.GHF(mol).run(conv_tol=1e-12)
    A, B = tdscf.ghf.get_ab(mf)
    no = mol.nelectron
    A2, B2 = A.reshape(no * A.shape[1], -1), B.reshape(no * A.shape[1], -1)
    ev = np.linalg.eigvals(np.block([[A2, B2], [-B2.conj(), -A2.conj()]])).real
    ev = np.sort(ev[ev > 1e-3])[:10]
    assert np.allclose(np.sort(w), ev, atol=1e-7)


def test_x2c_spin_orbit_tda_dense():
    mol = gto.M(atom="H 0 0 0; Br 0 0 1.41", basis="sto-3g", verbose=0)
    s = NativeSCF(mol, "ghf", "x2c1e", conv=1e-11)
    r = s.kernel()
    R = MatrixFreeResponse(s, r, tda=True)
    w, f = R.kernel(nroots=6, tol=1e-7)
    N = len(R.sel)
    A = np.column_stack([R.matvec(np.eye(N)[:, j].astype(complex)) for j in range(N)])
    assert np.abs(A - A.conj().T).max() < 1e-9
    assert np.allclose(np.sort(w), np.linalg.eigvalsh(A)[:6], atol=1e-8)
    Rr = MatrixFreeResponse(s, r, tda=False)
    wr, fr = Rr.kernel(nroots=6, tol=1e-7)
    assert np.all(wr <= w + 1e-8) and np.all(fr >= 0)        # RPA roots lie below TDA roots (stable reference)


def test_gks_collinear_kernel_against_pyscf():
    """GKS TDDFT with the collinear kernel equals PySCF's GKS TDDFT (collinear='col')."""
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="6-31g", verbose=0)
    s = NativeSCF(mol, "gks", "nr", xc="pbe0", conv=1e-11)
    r = s.kernel()
    w, _ = MatrixFreeResponse(s, r).kernel(nroots=6, tol=1e-7)
    mf = dft.GKS(mol)
    mf.xc, mf.collinear, mf.conv_tol = "pbe0", "col", 1e-12
    mf.kernel()
    td = mf.TDDFT()
    td.nstates, td.conv_tol = 6, 1e-10
    td.kernel()
    assert np.allclose(np.sort(w)[:6], np.sort(td.e)[:6], atol=2e-6)


def test_x2c_oscillator_strengths_follow_the_nonrelativistic_ones():
    """Complex X2C spinors: the bright singlet of LiH keeps its intensity (the transition dipole conjugation)."""
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="6-31g", verbose=0)
    out = {}
    for ham in ("nr", "x2c1e"):
        s = NativeSCF(mol, "ghf", ham, conv=1e-11)
        w, f = MatrixFreeResponse(s, s.kernel()).kernel(nroots=6, tol=1e-7)
        out[ham] = (w, f)
    k = int(np.argmax(out["nr"][1]))
    j = int(np.argmin(np.abs(out["x2c1e"][0] - out["nr"][0][k])))
    assert abs(out["x2c1e"][1][j] - out["nr"][1][k]) < 2e-3
    assert out["x2c1e"][1][np.abs(out["x2c1e"][0] - out["nr"][0][0]) < 1e-3].max() < 1e-3   # triplet stays dark
