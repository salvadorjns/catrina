"""London orbitals for the native 4c NMR shielding (catrina.dirac_london)."""
import warnings

import numpy as np
import pytest
from pyscf import gto, scf

from catrina.dirac_london import LondonUKB, raised_basis, shielding_london
from catrina.dirac_ukb import DiracUKB, shielding

warnings.filterwarnings("ignore")
Q = lambda *a: None                                                              # noqa: E731
HF = "F 0 0 0; H 0 0 0.917"


@pytest.mark.parametrize("atoms,basis", [(None, "6-31g"), ("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", "cc-pvdz")])
def test_raised_basis_is_r_times_chi(atoms, basis):
    """Also with equal atoms: their shells share coefficient blocks in env, which were once scaled twice (every
    London property of molecules with two equal atoms was wrong until this was found)."""
    m = gto.M(atom=atoms or HF, basis=basis, cart=True, verbose=0)
    r, idx = raised_basis(m)
    from pyscf.gto.mole import conc_mol
    cm = conc_mol(r, m)
    nr = r.nao_nr()
    S = cm.intor("int1e_ovlp")[:nr, nr:]
    m.set_common_origin((0, 0, 0))
    rr, s0 = m.intor("int1e_r"), m.intor("int1e_ovlp")
    cen = np.array([m.atom_coord(m.bas_atom(b)) for b in range(m.nbas)
                    for _ in range((m.bas_angular(b) + 1) * (m.bas_angular(b) + 2) // 2 * m.bas_nctr(b))])
    for a in range(3):
        assert abs(S[idx[a]] - (rr[a] - cen[:, a][:, None] * s0)).max() < 1e-13


@pytest.mark.parametrize("gaunt", [False, True])
def test_two_electron_evaluator_and_zero_field_gradient(gaunt):
    mol = gto.M(atom=HF, basis="sto-3g", verbose=0)
    d = DiracUKB(mol, gaunt=gaunt, restrict="ukb", log=Q)
    d.kernel()
    lon = LondonUKB(d)
    a = lon.e2_all(lon.plain_ints(), d.dm)
    b = np.einsum("ij,ji->", d.dm, d.veff(d.dm))
    assert abs(a - b) < 1e-10
    assert np.abs(lon.gradient(d.dm, d.h0)).max() < 1e-9        # closed shell: no first-order field energy


def test_rkb_london_equals_pyscf_giao():
    from pyscf.prop import nmr
    mol = gto.M(atom=HF, basis="sto-3g", verbose=0)
    mf = scf.DHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    n = nmr.DHF(mf)
    n.mb = "RKB"
    n.verbose = 0
    ref = n.kernel()
    for nuc in (0, 1):
        s, _ = shielding_london(mol, nuc, restrict="rkb", moment=0.2, log=Q, components=(0, 2))
        assert abs(s[0, 0] - ref[nuc][0, 0]) < 2e-3
        assert abs(s[2, 2] - ref[nuc][2, 2]) < 2e-3


def test_gauge_origin_independence_by_translation():
    a = gto.M(atom=HF, basis="sto-3g", verbose=0)
    b = gto.M(atom="F 0.7 -1.1 2.3; H 0.7 -1.1 3.217", basis="sto-3g", verbose=0)
    sa, _ = shielding_london(a, 1, restrict="ukb", moment=0.2, log=Q, components=(0,))
    sb, _ = shielding_london(b, 1, restrict="ukb", moment=0.2, log=Q, components=(0,))
    assert abs(sa[0, 0] - sb[0, 0]) < 1e-3


def test_atom_london_equals_common_gauge_at_nucleus():
    mol = gto.M(atom="Ne 0 0 0", basis="sto-3g", verbose=0)
    sl, _ = shielding_london(mol, 0, restrict="ukb", moment=0.2, log=Q, components=(2,))
    sc, _ = shielding(mol, 0, restrict="ukb", moment=0.2, log=Q, components=(2,))
    assert abs(sl[2, 2] - sc[2, 2]) < 0.05              # sc: plain central difference (O(m^2) error)
