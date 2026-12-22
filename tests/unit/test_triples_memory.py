import pytest

pytest.importorskip("pyscf")


def test_catrina_triples_replace_pyscf_full_tensor_when_it_does_not_fit(monkeypatch):
    """PySCF's gccsd_t holds o^3 v^3 arrays; when they do not fit, CATRINA's O(v^3) (T) gives the energy."""
    from pyscf import gto, scf
    from catrina.engine import correlated as cr
    mol = gto.M(atom="N 0 0 0; N 0 0 1.0977", basis="6-31g", verbose=0)
    g = scf.GHF(mol).run(conv_tol=1e-11)
    H = cr.spinorbital_hamiltonian(mol, g.get_hcore(), g.mo_coeff, mol.nelectron, 4)
    e = {}
    for fits in (True, False):
        monkeypatch.setattr(cr, "_pyscf_t3_fits", lambda no, nv, f=fits: f)
        e[fits] = cr.single_reference("gccsd_t", H, 0, log=lambda s: None)
    assert abs(e[True]["e_triples"] - e[False]["e_triples"]) < 1e-8
    assert e[False]["triples_algorithm"].startswith("catrina")
