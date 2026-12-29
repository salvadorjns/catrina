import numpy as np
import pytest

pytest.importorskip("pyscf")


def _state(mol, method, ham="nr", xc=None):
    from catrina.scf_native import NativeSCF
    from catrina import bonding

    class A:
        pass
    a = A()
    a.method, a.hamiltonian = method, ham
    s = NativeSCF(mol, method, ham, xc)
    r = s.kernel()
    return bonding.occupied_orbitals_4c(mol, {"result": r, "scf": s}, a)


def test_seven_schemes_water_neutral_and_against_known_values():
    from pyscf import gto
    from catrina import charges
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31g*", verbose=0)
    C4, occ, _ = _state(mol, "rhf")
    res = charges.compute(mol, C4, occ)
    for s in charges.SCHEMES:
        assert abs(sum(res[s])) < 5e-3, s
        assert res[s][0] < 0 < res[s][1], s
    # NPA (PySCF NAO) and the gradient-path QTAIM charge of oxygen (catrina IQA QTAIM gives -1.1670)
    assert abs(res["npa"][0] + 0.9599) < 2e-3
    assert abs(res["aim"][0] + 1.1670) < 1e-2
    assert abs(res["mulliken"][1] - res["mulliken"][2]) < 1e-8
    assert res["details"]["chelpg"]["rrms"] < 0.2


def test_scalar_and_two_component_agree_for_a_light_molecule():
    from pyscf import gto
    from catrina import charges
    mol = gto.M(atom="C 0 0 0; O 0 0 1.128", basis="6-31g", verbose=0)
    a = charges.compute(mol, *_state(mol, "rhf")[:2], schemes=("npa", "hirshfeld", "chelpg"))
    b = charges.compute(mol, *_state(mol, "ghf", "x2c1e")[:2], schemes=("npa", "hirshfeld", "chelpg"))
    for s in ("npa", "hirshfeld", "chelpg"):
        assert np.allclose(a[s], b[s], atol=3e-3), s


def test_lowdin_against_an_independent_scalar_route():
    """Loewdin charges of the 4c layout = diag(S^1/2 P S^1/2) built directly from PySCF's scalar density."""
    from pyscf import gto, scf
    from scipy.linalg import sqrtm
    from catrina import charges
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31g*", verbose=0)
    C4, occ, _ = _state(mol, "rhf")
    q = charges.compute(mol, C4, occ, schemes=("lowdin", "mulliken"))
    mf = scf.RHF(mol)
    mf.kernel()
    Sh = np.real(sqrtm(mol.intor("int1e_ovlp")))
    pop = np.diag(Sh @ mf.make_rdm1() @ Sh)
    ref = mol.atom_charges() - np.bincount([s[0] for s in mol.ao_labels(fmt=False)], weights=pop)
    assert np.allclose(q["lowdin"], ref, atol=2e-6)
    assert abs(sum(q["lowdin"])) < 1e-8
    assert abs(q["lowdin"][0]) < abs(q["mulliken"][0])        # Loewdin charges are the less polar ones


def test_conceptual_dft_globals():
    from pyscf import gto, scf
    from catrina.scf_cli import conceptual_dft_globals
    # hydrogen atom: UHF is exact for one electron, so I -> 0.5 Eh in a large basis
    m = gto.M(atom="H 0 0 0", basis="aug-cc-pv5z", spin=1, verbose=0)
    e = scf.UHF(m).kernel()
    g = conceptual_dft_globals(e, 0.0, e - 0.02)
    assert abs(g["I"] - 0.5) < 1e-4
    I, A = 0.45, 0.12
    g = conceptual_dft_globals(-1.0, -1.0 + I, -1.0 - A)
    assert g["mu"] == pytest.approx(-(I + A) / 2)
    assert g["eta"] == pytest.approx(I - A)
    assert g["omega"] == pytest.approx((I + A) ** 2 / (8 * (I - A)))        # Parr, Szentpaly & Liu (1999)
