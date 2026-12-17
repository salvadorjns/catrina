"""Sharing/multicenter/aromaticity indices, source function and stress tensor: sum rules, the textbook
occupied-orbital formulas, spin-orbital (GHF) = closed-shell results, Poisson identity and the local virial."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import dft, gto, scf  # noqa: E402

from catrina import chemical_indices as ci  # noqa: E402
from catrina.scf_native import NativeSCF  # noqa: E402

BENZENE = """C 0 1.3915 0; C 1.2051 0.69575 0; C 1.2051 -0.69575 0; C 0 -1.3915 0; C -1.2051 -0.69575 0;
C -1.2051 0.69575 0; H 0 2.4715 0; H 2.1404 1.2357 0; H 2.1404 -1.2357 0; H 0 -2.4715 0; H -2.1404 -1.2357 0;
H -2.1404 1.2357 0"""


@pytest.fixture(scope="module")
def benzene():
    mol = gto.M(atom=BENZENE, basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-10)
    return mol, mf, ci.fuzzy_aoms(mol, "becke", level=3)


def test_sum_rules_and_textbook_formulas(benzene):
    mol, mf, S = benzene
    assert np.abs(sum(S) - mf.get_ovlp()).max() < 1e-4          # quadrature (level 3)
    si = ci.sharing_indices(mol, mf.make_rdm1(), S)
    assert abs(si.populations().sum() - 42) < 1e-3
    assert abs(si.li().sum() + si.di().sum() / 2 - 42) < 1e-3
    ring = [0, 1, 2, 3, 4, 5]
    assert abs(si.iring([0, 1]) - si.di()[0, 1] / 2) < 1e-12
    Co = mf.mo_coeff[:, mf.mo_occ > 0]
    P = np.eye(Co.shape[1])
    for a in ring:
        P = P @ (Co.T @ S[a] @ Co)
    assert abs(si.iring(ring) - 2 ** 5 * np.trace(P)) < 1e-12           # Giambiagi/Bultinck RHF formula
    # MCI = 1/(2n) sum over all n! orderings (brute force)
    import itertools
    brute = sum(si.iring(list(p)) for p in itertools.permutations(ring)) / 12
    assert abs(si.mci(ring) - brute) < 1e-12
    assert si.mci(ring) > si.iring(ring) > 0 and si.pdi(ring) > si.di()[0, 2]
    assert abs(si.flu(ring, {("C", "C"): si.di()[0, 1]})) < 1e-6
    R = [np.linalg.norm(mol.atom_coord(ring[k]) - mol.atom_coord(ring[(k + 1) % 6])) * 0.529177210903 for k in range(6)]
    assert abs(ci.homa(mol, ring) - (1 - 257.7 * np.mean((1.388 - np.array(R)) ** 2))) < 1e-8


def test_spinor_density_gives_closed_shell_indices():
    mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    S = ci.fuzzy_aoms(mol, "hirshfeld", level=3)
    r = NativeSCF(mol, "ghf", "nr", conv=1e-11).kernel()
    a = ci.sharing_indices(mol, mf.make_rdm1(), S)
    b = ci.sharing_indices(mol, np.asarray(r.dm), S)
    assert np.allclose(a.di(), b.di(), atol=1e-8) and np.allclose(a.li(), b.li(), atol=1e-8)
    assert abs(a.iring([0, 1, 2]) - b.iring([0, 1, 2])) < 1e-9


def test_source_function_and_stress_tensor():
    mol = gto.M(atom="N 0 0 0; N 0 0 1.0977", unit="Angstrom", basis="cc-pvdz", verbose=0)
    mf = dft.RKS(mol, xc="pbe").run(conv_tol=1e-10)
    dm = mf.make_rdm1()
    mid = 0.5 * (mol.atom_coord(0) + mol.atom_coord(1))
    SF, rho = ci.source_function(mol, dm, mid)
    assert abs(SF.sum() - rho) < 1e-5 * rho and abs(SF[0] - SF[1]) < 1e-6
    pts = np.array([mid, mid + [0.1, 0.2, 0.05], [0.3, 0.0, 0.4]])
    sig = ci.stress_tensor(mol, dm, pts)
    from pyscf.dft import numint
    ao = numint.eval_ao(mol, pts, deriv=1)
    G = 0.5 * sum(np.einsum("gi,ij,gj->g", ao[k], dm, ao[k]) for k in (1, 2, 3))
    lap = ci.laplacian_rho(mol, dm, pts)
    assert np.allclose(np.trace(sig, axis1=1, axis2=2), 0.25 * lap - 2 * G, atol=1e-10)   # Tr sigma = V
    d = ci.ng_qtaim_descriptors(mol, dm, mid)
    assert d["eigenvalues"][0] <= d["eigenvalues"][1] <= d["eigenvalues"][2] and d["stiffness"] > 0
