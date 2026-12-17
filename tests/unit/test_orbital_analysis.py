"""IAO/IBO: real orbitals against PySCF lo.iao/lo.ibo; generalized spinors (GHF) reproduce the closed-shell
values (each spatial IBO twice); X2C spinors run with complex rotations."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import gto, lo, scf  # noqa: E402

from catrina import orbital_analysis as oa  # noqa: E402
from catrina.scf_native import NativeSCF  # noqa: E402


def _water():
    return gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="cc-pvdz", verbose=0)


def test_iao_ibo_real_equal_pyscf():
    mol = _water()
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    Co = mf.mo_coeff[:, mf.mo_occ > 0]
    S = mf.get_ovlp()
    ref = lo.orth.vec_lowdin(lo.iao.iao(mol, Co), S)
    A, pmol, _ = oa.iao(mol, Co)
    assert np.abs(A - ref).max() < 1e-10
    C, info = oa.ibo(mol, Co)
    Cr = lo.ibo.ibo(mol, Co, locmethod="IBO", exponent=4, verbose=0)
    lab = np.zeros(pmol.nao_nr(), int)
    loc = pmol.ao_loc_nr()
    for b in range(pmol.nbas):
        lab[loc[b]:loc[b + 1]] = pmol.bas_atom(b)

    def func(Cx):
        X = ref.T @ S @ Cx
        return sum(np.sum(np.sum(X[lab == a] ** 2, axis=0) ** 4) for a in range(mol.natm))
    assert abs(info["functional"] - func(Cr)) < 1e-8 and abs(func(C) - func(Cr)) < 1e-8
    assert np.allclose(C.T @ S @ C, np.eye(C.shape[1]), atol=1e-10)


def test_spinor_iao_ibo():
    mol = _water()
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    Co = mf.mo_coeff[:, mf.mo_occ > 0]
    q_r = oa.iao_charges(mol, Co)
    _, info_r = oa.ibo(mol, Co)
    r = NativeSCF(mol, "ghf", "nr", conv=1e-11).kernel()
    Cs = np.asarray(r.mo_coeff)[:, :mol.nelectron]
    assert np.allclose(oa.iao_charges(mol, Cs), q_r, atol=1e-8)
    _, info_s = oa.ibo(mol, Cs)
    assert abs(info_s["functional"] - 2 * info_r["functional"]) < 1e-7
    rx = NativeSCF(mol, "ghf", "x2c1e", conv=1e-11).kernel()
    _, info_x = oa.ibo(mol, np.asarray(rx.mo_coeff)[:, :mol.nelectron])
    assert info_x["max_gradient"] < 1e-7 and abs(info_x["functional"] - 2 * info_r["functional"]) < 1e-2
