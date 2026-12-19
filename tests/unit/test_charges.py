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
