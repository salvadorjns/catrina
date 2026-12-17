"""Recoil (normal and specific mass shifts): hydrogen against the exact reduced-mass shift; helium full-CI
<p1.p2> against the exact value 0.159 070 6 (Pekeris-type calculations); determinant formula = RDM formula."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import fci, gto, scf  # noqa: E402

from catrina import recoil as rc  # noqa: E402


def test_hydrogen_normal_mass_shift():
    mol = gto.M(atom="H 0 0 0", basis="aug-cc-pv5z", spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12)
    M = rc.nuclear_mass_me(mol)
    r = rc.mass_shifts_determinant(mol, mf.make_rdm1(), M)
    exact = 0.5 * (1 - M / (M + 1))                      # E(inf) - E(M) for the 1s state, first order 1/(2M)
    assert abs(r["total"] - exact) / exact < 2e-3 and abs(r["SMS"]) < 1e-20


def test_helium_specific_mass_shift_fci():
    mol = gto.M(atom="He 0 0 0", basis="cc-pvtz", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    n = mol.nao_nr()
    _, c = fci.FCI(mf).kernel()
    d1, d2 = fci.direct_spin1.make_rdm12(c, n, (1, 1))
    C = mf.mo_coeff
    pm = np.einsum("pi,kpq,qj->kij", C, rc.momentum_matrices(mol), C)
    t = C.T @ mol.intor("int1e_kin") @ C
    r = rc.mass_shifts_rdm(t, pm, d1, d2, 1.0)
    assert abs(r["SMS"] - 0.1590706) < 0.003            # <p1.p2> (M = 1)
    assert rc.mass_shifts_determinant(mol, mf.make_rdm1(), 1.0)["SMS"] == pytest.approx(0, abs=1e-20)


def test_determinant_equals_rdm_formula():
    mol = gto.M(atom="B 0 0 0", basis="cc-pvdz", spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12)
    n = mol.nao_nr()
    det = rc.mass_shifts_determinant(mol, mf.make_rdm1(), 1.0)
    # spin-orbital determinant RDMs in the orthonormal spin-orbital MO basis
    Ca, Cb = mf.mo_coeff
    C = np.zeros((2 * n, 2 * n)); C[:n, :n] = Ca; C[n:, n:] = Cb
    na, nb = mol.nelec
    occ = np.r_[np.arange(na), n + np.arange(nb)]
    D = np.zeros((2 * n, 2 * n)); D[occ, occ] = 1.0
    G = np.einsum("qp,sr->pqrs", D, D) - np.einsum("sp,qr->pqrs", D, D)
    p = rc.momentum_matrices(mol, spinor=True)
    pm = np.einsum("pi,kpq,qj->kij", C, p, C)
    t = C.T @ np.kron(np.eye(2), mol.intor("int1e_kin")) @ C
    rdm = rc.mass_shifts_rdm(t, pm, D, G, 1.0)
    assert abs(det["SMS"] - rdm["SMS"]) < 1e-10 and abs(det["NMS"] - rdm["NMS"]) < 1e-10
    assert abs(det["SMS"]) > 1e-3                         # exchange with the 2p electron


def test_dboc_atoms_and_h2():
    """DBOC from wave-function overlaps: equals NMS+SMS for an atom (He), T/M for H, ~101 cm-1 for H2 (HF)."""
    from catrina.scf_native import NativeSCF

    def run(meth):
        return lambda m: NativeSCF(m, meth, "nr", conv=1e-12, log=lambda x: None).kernel()
    he = gto.M(atom="He 0 0 0", basis="cc-pvtz", verbose=0)
    d = rc.dboc_determinant(he, run("rhf"), "r")
    ms = rc.mass_shifts_determinant(he, run("rhf")(he).dm, rc.nuclear_mass_me(he))
    assert abs(d["DBOC"] - ms["total"]) < 1e-8
    h = gto.M(atom="H 0 0 0", basis="aug-cc-pvqz", spin=1, verbose=0)
    d = rc.dboc_determinant(h, run("uhf"), "u")
    assert abs(d["DBOC"] * rc.nuclear_mass_me(h) - 0.5) < 5e-4
    h2 = gto.M(atom="H 0 0 0; H 0 0 0.7414", basis="aug-cc-pvtz", verbose=0)
    assert 95 < rc.dboc_determinant(h2, run("rhf"), "r")["DBOC_cm-1"] < 105
