"""Four-component Gaussian-basis 1s1/2 energies of one-electron ions against an independent
numerical radial Dirac solution with the same Gaussian nucleus (Hg79+, Og117+)."""
import math

import pytest
from pyscf import gto, lib, scf

from catrina import basis_registry as br, nuclear
from catrina import validation_radial_dirac as R
from catrina.engine.core import _dhf_lowest_electronic_level

C = lib.param.LIGHT_SPEED


def test_radial_solver_point_and_finite_size_limits():
    # hydrogen: finite-size shift = (2/3) <r^2> to first order (nonrelativistic limit)
    zeta = nuclear.gaussian_zeta(1)
    e = R.finite_nucleus_energy(1, zeta, c=C)
    shift = e - R.point_nucleus_energy(1, c=C)
    expected = (2.0 / 3.0) * 1.5 / zeta
    assert abs(shift - expected) / expected < 0.01


@pytest.mark.parametrize("el,z,tol", [("Hg", 80, 1e-4), ("Og", 118, 2e-2)])
def test_gaussian_basis_1s_matches_radial_dirac(el, z, tol):
    b, _ = br.assign([el], "dyall-v2z")
    mol = gto.M(atom=f"{el} 0 0 0", basis=b, charge=z - 1, spin=1, nucmod={el: "G"}, verbose=0)
    nuclear.apply_to_mole(mol)
    zeta = mol._env[mol._atm[0, gto.PTR_ZETA]]
    e_basis = _dhf_lowest_electronic_level(scf.dhf.get_hcore(mol), scf.dhf.get_ovlp(mol))
    e_ref = R.finite_nucleus_energy(z, zeta, c=C)
    assert abs(e_basis - e_ref) < tol, (e_basis, e_ref)
    # the uncorrected PySCF nucleus of Og (r = 0.57 fm) is off by ~89 Eh: the correction matters
    if z == 118:
        e_point_like = R.point_nucleus_energy(z, c=C)
        assert e_ref - e_point_like > 100.0
