"""The efficiency paths give the same numbers as the plain ones (in-core vs direct ERIs, one integral pass for
all density blocks, staged/lagged Gaunt-Breit and incremental Fock in the 4c DHF, batched isodensity roots,
frozen natural spinors that keep every virtual)."""
import os
import types

import numpy as np
import pytest
from pyscf import gto

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def _scf(mol, method, ham, incore):
    from catrina.scf_native import NativeSCF
    os.environ["CATRINA_SCF_INCORE"] = incore
    try:
        return NativeSCF(mol, method, ham).kernel()
    finally:
        os.environ.pop("CATRINA_SCF_INCORE", None)


@pytest.mark.parametrize("method,ham,spin", [("rhf", "nr", 0), ("uhf", "nr", 2), ("ghf", "x2c1e", 2)])
def test_incore_equals_direct(method, ham, spin):
    mol = (gto.M(atom=WATER, basis="6-31g", verbose=0) if spin == 0
           else gto.M(atom="O 0 0 0; O 0 0 1.21", basis="6-31g", spin=spin, verbose=0))
    a = _scf(mol, method, ham, "1")
    b = _scf(mol, method, ham, "0")
    assert a.two_electron["algorithm"].startswith("conventional")
    assert b.two_electron["algorithm"] == "integral-direct"
    assert abs(a.e_tot - b.e_tot) < 1e-9


def test_rhf_matches_pyscf():
    from pyscf import scf
    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    assert abs(_scf(mol, "rhf", "nr", "1").e_tot - scf.RHF(mol).run().e_tot) < 1e-8


def test_jk_many_equals_separate_builds():
    from pyscf.scf import hf
    from catrina.scf_native import TwoElectron
    mol = gto.M(atom=WATER, basis="6-31g", verbose=0)
    n = mol.nao_nr()
    rng = np.random.default_rng(3)
    D = [rng.normal(size=(n, n)) for _ in range(3)]
    for inc in ("1", "0"):
        os.environ["CATRINA_SCF_INCORE"] = inc
        te = TwoElectron(mol, "exact")
        J, K = te.jk_many(D)
        for i, d in enumerate(D):
            j0, k0 = hf.get_jk(mol, d, hermi=0)
            assert np.abs(J[i] - j0).max() < 1e-10 and np.abs(K[i] - k0).max() < 1e-10
    os.environ.pop("CATRINA_SCF_INCORE", None)


def test_dhf_staged_gaunt_same_energy():
    from catrina.scf_dirac import DiracSCF
    mol = gto.M(atom="H 0 0 0; F 0 0 0.92", basis="sto-3g", verbose=0)
    e = {}
    for staged in ("1", "0"):
        os.environ["CATRINA_DHF_STAGED"] = staged
        os.environ["CATRINA_INCREMENTAL_FOCK"] = staged
        d = DiracSCF(mol, interaction="gaunt")
        e[staged] = d.kernel()
        assert d.converged
    os.environ.pop("CATRINA_DHF_STAGED", None)
    os.environ.pop("CATRINA_INCREMENTAL_FOCK", None)
    assert abs(e["1"] - e["0"]) < 1e-9


def test_batched_outer_roots_match_scalar_search():
    from catrina.aim_dimer import _outer_root, _outer_roots_rays
    A = np.array([0.7, 1.3, 2.0])

    class F:
        nray = 3

        def __call__(self, r, rays=None):
            a = A if rays is None else A[rays]
            return np.exp(-a[:, None] * np.asarray(r))

    got = _outer_roots_rays(F(), 30.0, [0.001, 0.01], n=160, lo=1e-6)
    for thr in (0.001, 0.01):
        for j, a in enumerate(A):
            ref = _outer_root(lambda r: np.exp(-a * r) - thr, 30.0, n=160, lo=1e-6)
            assert abs(got[thr][j] - ref) < 1e-12


def test_fno_keeping_every_virtual_changes_nothing():
    from catrina import correlation as CO
    mol = gto.M(atom="H 0 0 0; F 0 0 0.92", basis="6-31g", verbose=0)
    from catrina.scf_native import NativeSCF
    r = NativeSCF(mol, "ghf", "nr").kernel()
    C = np.asarray(r.mo_coeff, complex)
    eps = np.asarray(r.mo_energy)
    nocc = mol.nelectron
    args = types.SimpleNamespace(fno=1e-30, _log=lambda *a: None)
    C2, e2 = CO.frozen_natural_spinors(args, mol, C, eps, nocc, 2, "2c")
    info = args._fno_info
    assert info["virtuals_kept"] == info["virtuals_before"]
    assert abs(info["delta_mp2"]) < 1e-10
    # the kept virtual space is the same space (rotated): projector unchanged
    S = mol.intor("int1e_ovlp")
    S2 = np.kron(np.eye(2), S)
    Pv = C[:, nocc:] @ C[:, nocc:].conj().T
    Pv2 = C2[:, nocc:] @ C2[:, nocc:].conj().T
    assert np.abs(S2 @ Pv @ S2 - S2 @ Pv2 @ S2).max() < 1e-8
