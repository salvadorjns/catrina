"""Own PCM (C-PCM, COSMO, IEF-PCM, SS(V)PE; SWIG surface) in CATRINA's SCF against pyscf.solvent.pcm."""
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import dft, gto, scf  # noqa: E402

from catrina.scf_native import NativeSCF  # noqa: E402
from catrina.solvation import PCMSolvent  # noqa: E402


def _water():
    return gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="6-31g*", verbose=0)


@pytest.mark.parametrize("model", ["C-PCM", "COSMO", "IEF-PCM", "SS(V)PE"])
def test_pcm_models_equal_pyscf(model):
    mol = _water()
    mf = scf.RHF(mol).PCM()
    mf.with_solvent.method = model
    mf.with_solvent.eps = 78.3553
    mf.conv_tol = 1e-12
    mf.kernel()
    r = NativeSCF(mol, "rhf", conv=1e-12, environment=PCMSolvent(mol, model, eps=78.3553)).kernel()
    assert abs(r.e_tot - mf.e_tot) < 1e-10


def test_pcm_kohn_sham_and_generalized():
    mol = _water()
    mf = dft.RKS(mol, xc="b3lyp").PCM()
    mf.with_solvent.method = "IEF-PCM"
    mf.conv_tol = 1e-12
    mf.kernel()
    rk = NativeSCF(mol, "rks", xc="b3lyp", conv=1e-12, environment=PCMSolvent(mol, "IEF-PCM")).kernel()
    assert abs(rk.e_tot - mf.e_tot) < 1e-9
    r = NativeSCF(mol, "rhf", conv=1e-12, environment=PCMSolvent(mol, "IEF-PCM")).kernel()
    g = NativeSCF(mol, "ghf", "nr", conv=1e-12, environment=PCMSolvent(mol, "IEF-PCM")).kernel()
    assert abs(g.e_tot - r.e_tot) < 1e-9
    x = NativeSCF(mol, "ghf", "x2c1e", conv=1e-11, environment=PCMSolvent(mol, "IEF-PCM")).kernel()
    assert x.converged
