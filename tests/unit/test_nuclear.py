"""Finite-nucleus model: identical to PySCF where its isotope table is complete, corrected for Z=110-118."""
import math

import pytest
from pyscf import gto
from pyscf.data import elements

from catrina import nuclear


def _pyscf_zeta(sym):
    mol = gto.M(atom=f"{sym} 0 0 0", basis={sym: [[0, [1.0, 1.0]]]}, spin=None, nucmod={sym: "G"}, verbose=0,
                charge=0)
    return mol._env[mol._atm[0, gto.PTR_ZETA]]


@pytest.mark.parametrize("z", range(1, 110))
def test_identical_to_pyscf_up_to_mt(z):
    sym = elements.ELEMENTS[z]
    assert math.isclose(nuclear.gaussian_zeta(nuclear.mass_number(z)), _pyscf_zeta(sym), rel_tol=1e-12)


@pytest.mark.parametrize("z", range(110, 119))
def test_superheavy_mass_numbers_are_set(z):
    a = nuclear.mass_number(z)
    assert a == nuclear.SUPERHEAVY_MASS_NUMBERS[z]
    assert 5.5 < nuclear.rms_radius_fm(a) < 6.5            # about 6 fm, not PySCF's 0.57 fm


def test_pyscf_default_radius_is_wrong_for_og_and_fixed_by_apply():
    mol = gto.M(atom="Og 0 0 0", basis={"Og": [[0, [1.0, 1.0]]]}, spin=0, nucmod={"Og": "G"}, verbose=0)
    zeta_default = mol._env[mol._atm[0, gto.PTR_ZETA]]
    assert math.isclose(1.5 / zeta_default, (0.570 / nuclear.PYSCF_BOHR_IN_FM) ** 2, rel_tol=1e-9)  # A = 0
    rows = nuclear.apply_to_mole(mol)
    assert rows[0]["mass_number"] == 294
    assert math.isclose(rows[0]["r_rms_fm"], 0.836 * 294 ** (1 / 3) + 0.570)
    assert math.isclose(mol._env[mol._atm[0, gto.PTR_ZETA]], nuclear.gaussian_zeta(294), rel_tol=1e-12)


def test_override():
    assert nuclear.mass_number(82, {"Pb": 206}, "Pb") == 206
