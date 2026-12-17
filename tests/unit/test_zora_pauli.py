"""ZORA (scalar and spin-orbit) against the radial ZORA equation, first-order Pauli against the analytic
hydrogenic result, and SNSO against four-component Dirac-Hartree-Fock."""
import numpy as np
import pytest
import scipy.linalg
from pyscf import gto, lib

from catrina import nuclear
from catrina.zora_pauli import pauli_first_order, zora_hcore, snso_factors
from catrina.validation_radial_dirac import zora_energy


@pytest.fixture(scope="module")
def hg79():
    exps = np.geomspace(0.05, 3e8, 45)
    basis = [[0, [e, 1.0]] for e in exps] + [[1, [e, 1.0]] for e in exps]
    mol = gto.M(atom=[["Hg", (0, 0, 0)]], basis={"Hg": basis}, charge=79, spin=1, verbose=0, nucmod={"Hg": "G"})
    nuclear.apply_to_mole(mol)
    return mol


def test_zora_one_electron_ion_against_radial(hg79):
    """Hg79+: 1s, 2s, 2p1/2, 2p3/2 of spin-orbit ZORA in the Gaussian basis equal the radial ZORA equation."""
    mol = hg79
    c = lib.param.LIGHT_SPEED
    zeta = mol._env[mol._atm[0, gto.PTR_ZETA]]
    S = mol.intor("int1e_ovlp")
    e = scipy.linalg.eigh(zora_hcore(mol, True, "nuclear", 6), scipy.linalg.block_diag(S, S), eigvals_only=True)
    ref = [zora_energy(80, zeta, 0, 0, 1, c=c), zora_energy(80, zeta, 1, -2, 2, c=c),
           zora_energy(80, zeta, 0, 0, 2, c=c), zora_energy(80, zeta, 1, 1, 2, c=c)]
    assert np.abs(e[[0, 2, 4, 6]] - np.array(ref)).max() < 1e-6
    es = scipy.linalg.eigh(zora_hcore(mol, False, "nuclear", 6), S, eigvals_only=True)
    assert abs(es[0] - ref[0]) < 1e-6


def test_pauli_first_order_hydrogenic():
    c = lib.param.LIGHT_SPEED
    Z = 10
    basis = [[0, [e, 1.0]] for e in np.geomspace(0.05, 1e9, 60)]
    mol = gto.M(atom=[["Ne", (0, 0, 0)]], basis={"Ne": basis}, charge=Z - 1, spin=1, verbose=0)
    S = mol.intor("int1e_ovlp")
    _, C = scipy.linalg.eigh(mol.intor("int1e_kin") + mol.intor("int1e_nuc"), S)
    p = pauli_first_order(mol, np.outer(C[:, 0], C[:, 0]))
    assert abs(p["mass_velocity"] / (-5 * Z ** 4 / (8 * c * c)) - 1) < 5e-4
    assert abs(p["darwin"] / (Z ** 4 / (2 * c * c)) - 1) < 5e-4


def test_snso_factors():
    mol = gto.M(atom="Kr 0 0 0", basis="cc-pvdz", verbose=0)
    f = snso_factors(mol)
    l = np.concatenate([[mol.bas_angular(i)] * (mol.ao_loc_nr()[i + 1] - mol.ao_loc_nr()[i]) for i in range(mol.nbas)])
    p = np.where(l == 1)[0][0]; d = np.where(l == 2)[0][0]; s = np.where(l == 0)[0][0]
    assert abs(f[p, p] - (1 - 2 / 36)) < 1e-12 and abs(f[d, d] - (1 - 10 / 36)) < 1e-12 and f[s, s] == 1.0


@pytest.mark.slow
def test_snso_brings_x2c_spin_orbit_towards_dirac():
    """Kr (dyall-v2z): the 4p spin-orbit splitting of X2C-1e is 8 % too large against 4c DHF; SNSO reduces the
    error to about 2 %."""
    from catrina import molecule as cm
    from catrina.native import build_pyscf_molecule
    from catrina.scf_native import NativeSCF
    from catrina.scf_dirac import DiracSCF
    mol, _, _ = build_pyscf_molecule(cm.Molecule(symbols=["Kr"], coords_bohr=np.zeros((1, 3))), "dyall-v2z",
                                     finite_nucleus=True)
    d = DiracSCF(mol); d.kernel(); ep = d.mo_energy[d.n_negative_energy:]
    s4 = ep[32] - ep[30]
    sp = {}
    for h in ("x2c1e", "x2c1e-snso"):
        e = np.sort(NativeSCF(mol, "ghf", h).kernel().mo_energy)
        sp[h] = e[32] - e[30]
    assert abs(sp["x2c1e-snso"] - s4) < 0.4 * abs(sp["x2c1e"] - s4)
