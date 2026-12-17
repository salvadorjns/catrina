"""CATRINA's own spinor CCSD against PySCF GCCSD: complex orbitals, Lambda, densities."""
import numpy as np
import pytest
from pyscf import cc, gto, scf

from catrina.engine.ccsd import CCSD, antisym, fock


_MOL = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="6-31g", verbose=0)
_MF = scf.GHF(_MOL); _MF.conv_tol = 1e-12; _MF.kernel()     # one GHF solution: its global spin orientation is arbitrary


def _ghf_spinor_hamiltonian(rotate):
    mol, mf = _MOL, _MF
    C = mf.mo_coeff.astype(complex); nocc = mol.nelectron; nao = mol.nao; nmo = C.shape[1]
    if rotate:                                     # random complex unitaries inside occ and virt: E invariant
        rng = np.random.default_rng(7)
        for sl in (slice(0, nocc), slice(nocc, nmo)):
            n = sl.stop - sl.start
            q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
            C[:, sl] = C[:, sl] @ q
    Ca, Cb = C[:nao], C[nao:]
    hc = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    h = Ca.conj().T @ hc @ Ca + Cb.conj().T @ hc @ Cb
    g = mol.intor("int2e")
    tr = lambda A, B, X, Y: np.einsum("pqrs,pi,qj,rk,sl->ijkl", g, A.conj(), B, X.conj(), Y, optimize=True)
    eri = tr(Ca, Ca, Ca, Ca) + tr(Cb, Cb, Cb, Cb) + tr(Ca, Ca, Cb, Cb) + tr(Cb, Cb, Ca, Ca)
    return mol, mf, h, eri, nocc


@pytest.fixture(scope="module")
def reference():
    mol, mf, h, eri, nocc = _ghf_spinor_hamiltonian(False)
    r = cc.GCCSD(mf); r.conv_tol = 1e-11; r.kernel(); r.solve_lambda()
    return r


def test_real_orbitals_energy_and_rdms_equal_pyscf(reference):
    mol, mf, h, eri, nocc = _ghf_spinor_hamiltonian(False)
    m = CCSD(h, eri, nocc, mol.energy_nuc(), log=lambda s: None)
    m.kernel(); m.solve_lambda(); d1, d2 = m.make_rdms()
    assert abs(m.e_corr - reference.e_corr) < 1e-9
    H1, H2 = CCSD.hermitian_part(d1, d2)
    assert np.max(np.abs(H1 - reference.make_rdm1())) < 1e-7
    assert np.max(np.abs(H2 - reference.make_rdm2())) < 1e-7
    c = m.certify(d1, d2)
    assert c["energy_difference"] < 1e-9 and c["partial_trace_error"] < 1e-10 and c["trace_error_2rdm"] < 1e-10


def test_complex_rotated_orbitals_invariant(reference):
    mol, mf, h, eri, nocc = _ghf_spinor_hamiltonian(True)
    V = antisym(eri); f = fock(h, V, nocc)        # semicanonicalize (as the CATRINA driver does)
    R = np.zeros_like(f)
    R[:nocc, :nocc] = np.linalg.eigh(f[:nocc, :nocc])[1]; R[nocc:, nocc:] = np.linalg.eigh(f[nocc:, nocc:])[1]
    h = R.conj().T @ h @ R
    eri = np.einsum("pqrs,pi,qj,rk,sl->ijkl", eri, R.conj(), R, R.conj(), R, optimize=True)
    m = CCSD(h, eri, nocc, mol.energy_nuc(), log=lambda s: None)
    m.kernel(); m.solve_lambda(); d1, d2 = m.make_rdms()
    assert abs(m.e_corr - reference.e_corr) < 1e-9 and abs(m.e_corr_imag) < 1e-12
    occ = np.sort(np.linalg.eigvalsh(0.5 * (d1 + d1.conj().T)))
    r1 = reference.make_rdm1()
    assert np.max(np.abs(occ - np.sort(np.linalg.eigvalsh(r1)))) < 1e-7      # natural occupations invariant
    c = m.certify(d1, d2)
    assert c["energy_difference"] < 1e-9 and c["partial_trace_error"] < 1e-10


def test_two_electrons_ccsd_equals_fci():
    from pyscf import fci
    mol = gto.M(atom="H 0 0 0; H 0 0 1.6", unit="Angstrom", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    e_fci = fci.FCI(mf).kernel()[0]
    g = scf.addons.convert_to_ghf(mf)
    C = g.mo_coeff; nao = mol.nao; Ca, Cb = C[:nao], C[nao:]
    hc = mf.get_hcore(); h = Ca.T @ hc @ Ca + Cb.T @ hc @ Cb
    I = mol.intor("int2e")
    tr = lambda A, B, X, Y: np.einsum("pqrs,pi,qj,rk,sl->ijkl", I, A, B, X, Y, optimize=True)
    eri = tr(Ca, Ca, Ca, Ca) + tr(Cb, Cb, Cb, Cb) + tr(Ca, Ca, Cb, Cb) + tr(Cb, Cb, Ca, Ca)
    m = CCSD(h, eri, 2, mol.energy_nuc(), log=lambda s: None)
    assert abs(m.kernel() - e_fci) < 1e-9


def _semicanonical_rotated():
    mol, mf, h, eri, nocc = _ghf_spinor_hamiltonian(True)
    V = antisym(eri); f = fock(h, V, nocc)
    R = np.zeros_like(f)
    R[:nocc, :nocc] = np.linalg.eigh(f[:nocc, :nocc])[1]; R[nocc:, nocc:] = np.linalg.eigh(f[nocc:, nocc:])[1]
    h = R.conj().T @ h @ R
    eri = np.einsum("pqrs,pi,qj,rk,sl->ijkl", eri, R.conj(), R, R.conj(), R, optimize=True)
    m = CCSD(h, eri, nocc, mol.energy_nuc(), log=lambda s: None)
    m.kernel()
    return m


def test_triples_correction_equals_pyscf(reference):
    from catrina.engine.ccsd import triples_correction
    m = _semicanonical_rotated()
    et = triples_correction(m.t1, m.t2, m.f, m.V, m.nocc)
    assert abs(et.imag) < 1e-12
    assert abs(et.real - reference.ccsd_t()) < 1e-10


def test_eom_ccsd_equals_pyscf(reference):
    from pyscf.cc import eom_gccsd
    from catrina.engine.ccsd import eom_ee
    m = _semicanonical_rotated()
    w, vecs, wim = eom_ee(m, nroots=4, log=lambda s: None)
    ref, _ = eom_gccsd.EOMEE(reference).kernel(nroots=4)
    assert np.max(np.abs(np.sort(w) - np.sort(np.real(ref)))) < 1e-7 and wim < 1e-8
