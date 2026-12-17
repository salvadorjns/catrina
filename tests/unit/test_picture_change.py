"""Picture change of two-component densities and operators.

* one-electron ions (Z = 20, 50, 80): the density at the nucleus of the picture-changed DKH2 and ZORA states is
  compared with the exact Dirac solution in the same basis (X2C-1e is exact for one electron); the correction
  must reduce the error (ZORA keeps its intrinsic large-component error);
* the picture-changed dipole operator r_2c = R^+(r_LL + X^+ r_SS X)R gives the same expectation value as the
  four-component density of the state (two independent code paths).
"""
import numpy as np
import pytest
import scipy.linalg

pyscf = pytest.importorskip("pyscf")
from pyscf import gto, lib  # noqa: E402

from catrina import electronic_state as es  # noqa: E402
from catrina.geometry import dipole_moment  # noqa: E402
from catrina.properties import picture_changed_dipole_operator  # noqa: E402
from catrina.scf_native import x2c1e_hcore, zora_dm4  # noqa: E402
from catrina.zora_pauli import zora_w4  # noqa: E402


def _ion(Z, el):
    exps = list(0.1 * 2.8 ** np.arange(18))
    basis = {el: [[0, [e, 1.0]] for e in exps] + [[1, [e, 1.0]] for e in exps[:10]]}
    return gto.M(atom=f"{el} 0 0 0", basis=basis, charge=Z - 1, spin=1, verbose=0)


@pytest.mark.parametrize("Z,el", [(20, "Ca"), (50, "Sn"), (80, "Hg")])
def test_density_at_nucleus_one_electron(Z, el):
    mol = _ion(Z, el)
    c = lib.param.LIGHT_SPEED
    n = mol.nao_nr()
    nuc = mol.atom_coords()[:1]
    s, t, v = mol.intor("int1e_ovlp"), mol.intor("int1e_kin"), mol.intor("int1e_nuc")
    _, Xx, Rx = x2c1e_hcore(t, v, mol.intor("int1e_pnucp"), s, c)
    h = x2c1e_hcore(t, v, mol.intor("int1e_pnucp"), s, c)[0]
    px = scipy.linalg.eigh(h, s)[1][:, 0]
    D = np.zeros((2 * n, 2 * n)); D[:n, :n] = np.outer(px, px)
    exact = es.density_on_points(mol, es.dm4_from_two_component(D, (np.kron(np.eye(2), Xx), np.kron(np.eye(2), Rx))), nuc)[0]
    # DKH2 (own SCF, one electron), with and without picture change
    nopc = es.run_state(mol, "uhf/dkh2", conv=1e-10, picture_change=False)
    pc = es.run_state(mol, "uhf/dkh2", conv=1e-10, picture_change=True)
    e_no = abs(es.density_on_points(mol, nopc.dm4, nuc)[0] / exact - 1)
    e_pc = abs(es.density_on_points(mol, pc.dm4, nuc)[0] / exact - 1)
    assert e_pc < 0.25 * e_no and e_pc < 0.1        # residual: the DKH2 orbital itself near the nucleus
    # ZORA (nuclear potential in K for the bare ion), orbital-wise four-component normalization
    W = zora_w4(mol, "nuclear", level=8)[3]
    phi = scipy.linalg.eigh(W + v, s)[1][:, 0]
    Dz = np.zeros((2 * n, 2 * n)); Dz[:n, :n] = np.outer(phi, phi)
    z_no = abs(es.density_on_points(mol, es.dm4_from_two_component(Dz, None), nuc)[0] / exact - 1)
    d4, info = zora_dm4(mol, np.concatenate([phi, np.zeros(n)])[:, None], [1.0], np.kron(np.eye(2), np.linalg.solve(t, W)))
    z_pc = abs(es.density_on_points(mol, d4, nuc)[0] / exact - 1)
    assert z_pc < z_no
    # small-component weight of the Dirac 1s: (1 - gamma)/2, gamma = sqrt(1 - (Z alpha)^2)
    g = np.sqrt(1 - (Z / c) ** 2)
    assert abs(info["small_component_weight"][0] - (1 - g) / 2) < 0.15 * (1 - g) / 2


@pytest.mark.parametrize("ham", ["x2c1e", "sfx2c1e", "dkh2"])
def test_picture_changed_dipole_equals_4c_density(ham):
    mol = gto.M(atom="H 0 0 0; I 0 0 1.61", basis={"H": "cc-pvdz", "I": "dyall-v2z"}, verbose=0)
    st = es.run_state(mol, f"ghf/{ham}" if ham == "x2c1e" else f"uhf/{ham}", conv=1e-10)
    r2 = picture_changed_dipole_operator(mol, ham)
    n = mol.nao_nr()
    D2 = es.spin_orbital_density("g" if ham == "x2c1e" else "u", np.asarray(st.dm_native), n)
    el = np.array([np.real(np.einsum("ij,ji", r2[k], D2)) for k in range(3)])
    mu = mol.atom_charges() @ mol.atom_coords() - el
    assert np.allclose(mu, dipole_moment(mol, st), atol=1e-9)
    # and differs from the untransformed operator
    rr = mol.intor("int1e_r")
    el0 = np.array([np.real(np.einsum("ij,ji", np.kron(np.eye(2), rr[k]), D2)) for k in range(3)])
    assert np.abs(el - el0).max() > 1e-8           # small for a valence property (6e-7 au for HI)
