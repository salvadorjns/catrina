"""Four-component g tensors of Kramers doublets against the exact Dirac g factors of hydrogen-like ions
(Breit 1928 for 1s; kappa/(j(j+1)) (kappa E - 1/2) in general), and for a many-electron atom."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import gto, lib  # noqa: E402

from catrina import epr  # noqa: E402
from catrina.scf_dirac import DiracSCF  # noqa: E402


def _bare_dirac(Z, el):
    exps = list(0.02 * 2.2 ** np.arange(28 + Z // 10))
    basis = {el: [[0, [e, 1.0]] for e in exps] + [[1, [e, 1.0]] for e in exps[:22]]}
    mol = gto.M(atom=f"{el} 0.1 0.2 0.3", basis=basis, charge=Z - 1, spin=1, verbose=0)
    h, S, n2c = DiracSCF(mol).matrices()
    w, U = np.linalg.eigh(S); k = w > 1e-12; X = U[:, k] / np.sqrt(w[k])
    e, c = np.linalg.eigh(X.conj().T @ h @ X)
    nneg = int(np.sum(np.linalg.eigvalsh(S[n2c:, n2c:]) > 1e-12))
    return mol, X @ c, S, nneg, n2c


def _p_weight(mol, v):
    loc = mol.ao_loc_2c()
    return sum(np.sum(abs(v[loc[i]:loc[i + 1]]) ** 2) for i in range(mol.nbas) if mol.bas_angular(i) == 1)


@pytest.mark.parametrize("Z,el", [(1, "H"), (50, "Sn"), (80, "Hg")])
def test_hydrogenic_1s_g_factor(Z, el):
    mol, C, S, nneg, n2c = _bare_dirac(Z, el)
    r = epr.g_tensor(mol, C[:, [nneg]], S, origin=mol.atom_coord(0))
    ref = epr.dirac_g_hydrogenic(Z, -1, 1, lib.param.LIGHT_SPEED)
    assert np.allclose(r["principal"], ref, atol=5e-7)
    # gauge-origin independence for an exact (one-electron) state
    r2 = epr.g_tensor(mol, C[:, [nneg]], S, origin=[1.0, -2.0, 0.5])
    assert np.allclose(r2["principal"], r["principal"], atol=1e-9)


def test_hydrogenic_2p12_g_factor():
    mol, C, S, nneg, n2c = _bare_dirac(50, "Sn")
    cands = list(range(nneg + 2, nneg + 6))
    col = cands[int(np.argmax([_p_weight(mol, C[:n2c, k]) for k in cands]))]
    r = epr.g_tensor(mol, C[:, [col]], S)
    assert np.allclose(r["principal"], epr.dirac_g_hydrogenic(50, 1, 2, lib.param.LIGHT_SPEED), atol=1e-5)


def test_many_electron_doublet_dhf():
    """Li 2S, own Kramers-unrestricted DHF in an uncontracted basis (the RKB small component needs it). The
    unpaired-spinor g shift is about -1.4e-5 (experiment minus QED: g_J(Li) - g_e = -1.8e-5); the full
    determinant adds the anisotropic collinear core spin polarization of the Kramers-unrestricted state."""
    mol = gto.M(atom="Li 0 0 0", basis="unc-cc-pvtz", spin=1, verbose=0)
    s = DiracSCF(mol, conv=1e-11)
    s.kernel()
    h, S, n2c = s.matrices()
    nn = s.n_negative_energy
    occ = s.mo_coeff[:, nn:nn + mol.nelectron]
    r = epr.g_tensor(mol, occ, S)
    assert r["partner_overlap"] < 1e-6 and r["hermiticity"] < 1e-10
    assert np.all(r["principal"] - 2.0 < 0) and np.all(r["principal"] - 2.0 > -1e-4)
    one = epr.g_tensor(mol, occ[:, [2]], S)["principal"]
    assert np.ptp(one) < 1e-9 and -2e-5 < one[0] - 2.0 < -1e-5
