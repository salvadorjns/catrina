"""Dipole (finite field, all Hamiltonians), polarizability (response and finite field), EFG (NR, X2C, 4c),
Raman activities, point-charge embedding."""
import numpy as np
import pytest
from pyscf import gto, scf

from catrina import electronic_state as es
from catrina.geometry import dipole_moment
from catrina.properties import (dipole_finite_field, efg, polarizability_finite_field, polarizability_response,
                                raman_activities)
from catrina.scf_native import NativeSCF

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
prop = pytest.importorskip("pyscf.prop", reason="pyscf-properties is the independent oracle")


@pytest.fixture(scope="module")
def mol():
    return gto.M(atom=WATER, basis="6-31g", verbose=0)


@pytest.mark.parametrize("spec", ["rhf", "ghf/x2c1e", "dhf"])
def test_finite_field_dipole_equals_expectation(mol, spec):
    """Hellmann-Feynman: -dE/dF (field inside the Dirac/X2C operator) = <mu> of the (picture-changed) density."""
    st = es.run_state(mol, spec)
    assert np.abs(dipole_finite_field(mol, spec) - dipole_moment(mol, st)).max() < 5e-6


def test_polarizability_response_and_finite_field(mol):
    from pyscf.prop import polarizability
    s = NativeSCF(mol, "rhf")
    a = polarizability_response(s, s.kernel())
    m = scf.RHF(mol); m.conv_tol = 1e-12; m.verbose = 0; m.kernel()
    assert np.abs(a - polarizability.rhf.Polarizability(m).polarizability()).max() < 1e-8
    assert np.abs(polarizability_finite_field(mol, "rhf") - a).max() < 2e-4


def test_efg_nonrelativistic_and_four_component():
    from pyscf.prop import efg as pefg
    w = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    m = scf.RHF(w); m.conv_tol = 1e-12; m.verbose = 0; m.kernel()
    ref = pefg.rhf.kernel(m)
    st = es.run_state(w, "rhf")
    for a in range(3):
        assert np.abs(efg(w, st.dm4, a) - ref[a]).max() < 1e-6
    hcl = gto.M(atom="H 0 0 0; Cl 0 0 1.2746", unit="Angstrom", basis="cc-pvdz", verbose=0)
    st = es.run_state(hcl, "dhf")
    d = scf.DHF(hcl); d.verbose = 0
    d.make_rdm1 = lambda *a, **k: st.dm_native          # PySCF's 4c EFG integrals on CATRINA's DHF density
    ref = pefg.dhf.kernel(d)
    for a in range(2):
        assert np.abs(efg(hcl, st.dm4, a) - ref[a]).max() < 1e-5 * max(1.0, np.abs(ref[a]).max())


def test_raman_activities(mol):
    from pyscf.prop import polarizability
    from catrina.geometry import Surface, harmonic
    s = Surface(mol, es.parse_state_spec("rhf"))
    x = mol.atom_coords()
    hv = harmonic(s, x, with_ir=False)

    def own(m):
        sc = NativeSCF(m, "rhf"); return polarizability_response(sc, sc.kernel())

    def ref(m):
        r = scf.RHF(m); r.conv_tol = 1e-12; r.verbose = 0; r.kernel()
        return polarizability.rhf.Polarizability(r).polarizability()
    a = raman_activities(mol, None, x, hv["modes_mass_weighted"], hv["masses_u"], alpha_fn=own)
    b = raman_activities(mol, None, x, hv["modes_mass_weighted"], hv["masses_u"], alpha_fn=ref)
    assert np.allclose(a, b, rtol=1e-5) and np.all(a > 0)


def test_point_charge_embedding_equals_pyscf_qmmm(mol):
    from pyscf import qmmm
    from catrina.perturbations import PerturbedNucleus
    from catrina.properties import state_energy
    coords = np.array([[0.0, 0.0, 5.0], [3.0, 1.0, -4.0]]); q = [0.4, -0.8]
    e = state_energy(mol, es.parse_state_spec("rhf"), PerturbedNucleus(mol, charges=list(zip(q, coords))))
    m = qmmm.mm_charge(scf.RHF(mol), coords, q, unit="Bohr"); m.conv_tol = 1e-12; m.verbose = 0
    assert abs(e - m.kernel()) < 1e-8
