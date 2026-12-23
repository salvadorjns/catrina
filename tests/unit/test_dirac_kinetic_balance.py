"""Kinetic balance of contracted bases in the four-component SCF of catrina-scf (dhf/dks): the shell sets whose
restricted kinetic balance fails near a heavy nucleus are replaced by their primitives (the engine's audit)."""
import types

import pytest

pytest.importorskip("pyscf")
from pyscf import gto  # noqa: E402


def _args(policy="auto"):
    return types.SimpleNamespace(dhf_kinetic_balance=policy, dhf_kinetic_balance_tol=1e-4, basis="x2c-SVPall",
                                 point_nucleus=True, nuclear_mass_numbers=None)


def test_heavy_atom_sets_are_decontracted_light_ones_kept():
    from catrina.scf_cli import _kinetic_balance_4c
    mol = gto.M(atom="Sb 0 0 0; H 0 0 1.7", basis="x2c-svpall", verbose=0)
    m = types.SimpleNamespace(mass_numbers=None, symbols=["Sb", "H"])
    mol2, kb = _kinetic_balance_4c(_args(), mol, m, lambda *a: None)
    assert 0 in kb["plan"]["Sb"] and "H" not in kb["plan"]
    assert mol2.nao_nr() > mol.nao_nr()
    mol3, kb3 = _kinetic_balance_4c(_args("off"), mol, m, lambda *a: None)
    assert mol3 is mol and not kb3["plan"]


def test_light_molecule_unchanged():
    from catrina.scf_cli import _kinetic_balance_4c
    mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="x2c-svpall", verbose=0)
    m = types.SimpleNamespace(mass_numbers=None, symbols=["N", "N"])
    mol2, kb = _kinetic_balance_4c(_args(), mol, m, lambda *a: None)
    assert mol2 is mol and not kb["plan"]
