"""HDF5 out-of-core integral store: checksums, J/K chunk by chunk, MO vectors and blocks, 4c Cholesky DHF."""
import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.scf import dhf

from catrina import integrals_lowrank as lr
from catrina.integral_store import IntegralStore
from catrina.scf_dirac import DiracSCF
from catrina.scf_native import NativeSCF, TwoElectron

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


@pytest.fixture(scope="module")
def mol():
    return gto.M(atom=WATER, basis="6-31g", verbose=0)


def test_scalar_store_jk_and_mo_blocks(mol, tmp_path):
    L, info = lr.cholesky_eri(mol, 1e-10)
    st = IntegralStore.create(tmp_path / "s.h5", mol, L, "scalar", info, chunk=16)
    st.check(mol)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    dm = mf.make_rdm1()
    J0, K0 = mf.get_jk(mol, dm)
    J, K = st.jk_scalar(dm)
    assert np.abs(J - J0).max() < 1e-8 and np.abs(K - K0).max() < 1e-8
    C = mf.mo_coeff; o, v = C[:, :5], C[:, 5:]
    st.write_mo_vectors("ov", o, v)
    st.write_mo_vectors("oo", o, o)
    ref = np.einsum("pqrs,pi,qa,rj,sb->iajb", mol.intor("int2e"), o, v, o, v, optimize=True)
    assert np.abs(st.mo_eri("ov", "ov") - ref).max() < 1e-8
    other = gto.M(atom="O 0 0 0; H 0 0 1", basis="6-31g", spin=1, verbose=0)
    with pytest.raises(ValueError):
        st.check(other)


def test_checksum_detects_corruption(mol, tmp_path):
    import h5py
    L, info = lr.cholesky_eri(mol, 1e-6)
    IntegralStore.create(tmp_path / "c.h5", mol, L, "scalar", info, chunk=8).close()
    with h5py.File(tmp_path / "c.h5", "r+") as h:
        d = h["vectors"]["000000"]; x = d[...]; x[0, 0, 0] += 1e-3; d[...] = x
    with pytest.raises(IOError):
        list(IntegralStore(tmp_path / "c.h5").chunks())


def test_out_of_core_rhf_equals_in_memory(mol):
    e_mem = NativeSCF(mol, "rhf", two_electron="cd", cd_tau=1e-9).kernel().e_tot
    s = NativeSCF(mol, "rhf", two_electron="cd", cd_tau=1e-9)
    s.eri = TwoElectron(mol, "cd", 1e-9, out_of_core=True)
    assert abs(s.kernel().e_tot - e_mem) < 1e-10


def test_four_component_cholesky_jk_and_dhf(mol, tmp_path):
    r = scf.DHF(mol); r.kernel(); dm = r.make_rdm1()
    J0, K0 = dhf.get_jk_coulomb(mol, dm, hermi=1, coulomb_allow="SSSS")
    V, info = lr.spinor_cholesky(mol, 1e-10)
    J, K = IntegralStore.create(tmp_path / "v.h5", mol, V, "spinor4c", info, chunk=16).jk_4c(dm)
    assert np.abs(J - J0).max() < 1e-9 and np.abs(K - K0).max() < 1e-9
    e0 = DiracSCF(mol).kernel()
    assert abs(DiracSCF(mol, two_electron="cd", cd_tau=1e-9).kernel() - e0) < 1e-8
