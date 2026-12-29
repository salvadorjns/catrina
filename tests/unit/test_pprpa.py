"""pp-RPA: exact for two electrons from the bare-nuclei reference, and its correlation energy equals ladder CCD."""
import numpy as np
import pytest

pytest.importorskip("pyscf")


def test_two_electrons_from_the_bare_reference_is_full_ci():
    from pyscf import ao2mo, fci, gto, scf
    from catrina import pprpa as R
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="cc-pvdz", verbose=0)
    mf0 = R.bare_reference(mol)
    states = np.unique(np.round(R.pprpa(mf0)["addition"] + mf0.e_tot, 9))[:6]
    mf = scf.RHF(mol).run()
    h1 = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    e, _ = fci.direct_spin1.kernel(h1, ao2mo.kernel(mol, mf.mo_coeff), h1.shape[0], 2, nroots=8,
                                   ecore=mol.energy_nuc())
    assert np.allclose(states, np.sort(e)[:6], atol=1e-8)


def test_pprpa_correlation_equals_ladder_ccd():
    from pyscf import gto, scf
    from catrina import pprpa as R
    for atom in ("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", "N 0 0 0; N 0 0 1.10"):
        mf = scf.RHF(gto.M(atom=atom, basis="6-31g", verbose=0)).run()
        r = R.pprpa(mf)
        el, _ = R.ladder_ccd(mf)
        assert r["e_corr"] < 0 and abs(r["e_corr"] - el) < 1e-8
