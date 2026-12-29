"""Breit-Pauli SOMF spin-orbit coupling: hydrogen 2p (exact), PyBlock2's independent assembly, atomic fine
structure, and the Mg 3s3p 3P1 -> 3s2 1S0 intercombination rate."""
import numpy as np
import pytest

pytest.importorskip("pyscf")


def test_hydrogen_2p_and_pyblock2():
    from pyscf import gto, scf
    from scipy.linalg import eigh
    from catrina import soc as S
    ex = [0.02 * 2.2 ** k for k in range(16)]
    mol = gto.M(atom="H 0 0 0", basis={"H": [[1, [e, 1.0]] for e in ex]}, spin=1, verbose=0)
    h = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    s = mol.intor("int1e_ovlp")
    lab = mol.ao_labels(fmt=False)
    # 2p_x and 2p_y from their own blocks: the full eigenproblem is degenerate (2p_x, 2p_y, 2p_z), and LAPACK may
    # return any rotation of the three (a clean installation with another BLAS did: zeta came out 8 % low)
    orb = {}
    for ax in "xy":
        idx = [i for i, l in enumerate(lab) if l[3] == ax]
        w, c = eigh(h[np.ix_(idx, idx)], s[np.ix_(idx, idx)])
        orb[ax] = np.zeros(mol.nao)
        orb[ax][idx] = c[:, 0]
    z = abs(orb["x"] @ S.somf_matrices(mol, np.zeros_like(h))[2] @ orb["y"])
    assert z == pytest.approx(S.ALPHA ** 2 / 48, rel=1e-2)          # zeta(2p) = alpha^2 <1/r^3>/2, <1/r^3> = 1/24
    try:
        from pyblock2._pyscf.ao2mo import soc_integrals as SI
    except ImportError:
        pytest.skip("pyblock2 not installed")
    m = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="cc-pvdz", verbose=0)
    mf = scf.RHF(m).run()
    for amfi in (False, True):
        mine = 1j * S.somf_matrices(m, mf.make_rdm1(), amfi=amfi)
        assert np.max(np.abs(mine - SI.get_somf_hsoao(mf, amfi=amfi, x2c1e=False, x2c2e=False))) < 1e-10


def test_fine_structure_of_light_atoms():
    from catrina import soc as S
    for sym, exp, tol in (("B", 15.29, 0.08), ("F", 404.14, 0.05), ("Cl", 882.35, 0.06), ("Al", 112.06, 0.2)):
        assert S.fine_structure_p(sym, "unc-cc-pvtz") == pytest.approx(exp, rel=tol)


def test_mg_intercombination_rate():
    """Mg 3P1 -> 1S0 (457 nm): measured lifetimes 2-5 ms (A = 200-480 s^-1; log gf = -5.69 gives 220 s^-1).
    PBE0/aug-cc-pVTZ TDA + SOMF: 121 s^-1 (within a factor 2 of 220 s^-1); the S0-3P coupling vanishes."""
    from pyscf import dft, gto
    from catrina import soc as S
    mol = gto.M(atom="Mg 0 0 0", basis="aug-cc-pvtz", verbose=0)
    mf = dft.RKS(mol, xc="pbe0")
    mf.conv_tol = 1e-11
    mf.kernel()
    st = S.tda_states(mf, 16)
    es, Xs = st["singlet"]
    et, Xt = st["triplet"]
    H = S.somf_matrices(mol, mf.make_rdm1())
    rates = []
    for t in [k for k in range(len(et)) if abs(et[k] - et[0]) < 1e-5][:3]:
        st2 = {"singlet": (es, Xs), "triplet": (np.r_[et[t], np.delete(et, t)], [Xt[t]] + [x for k, x in enumerate(Xt) if k != t])}
        r = S.phosphorescence(mf, H=H, states=st2)
        assert r["soc_s0_t1_cm"] < 1e-6
        rates.append(r["rate_mean_s"])
    A = 3 * np.mean(rates)                                   # only 3P1 (3 of the 9 3P states) radiates
    assert 110 < A < 440


def test_phosphorescence_perturbative_equals_spin_orbit_cis():
    """Independent check of the spin-adapted sum-over-states formula: exact diagonalization of CIS + SOMF in
    spin-orbital determinants (no triplet phase conventions). H2CO/6-31G, all CIS states in the sum:
    119.20 vs 118.96 s^-1 (the remainder is higher-order SOC); the two paths interfere strongly
    (each alone ~10^4 s^-1 in a fixed origin), so a phase or sqrt2 error shows up at once."""
    from pyscf import gto, scf
    from catrina import soc as S
    mol = gto.M(atom="C 0 0 0; O 0 0 1.205; H 0 0.943 -0.587; H 0 -0.943 -0.587", basis="6-31g", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.kernel()
    H = S.somf_matrices(mol, mf.make_rdm1())
    nocc = mol.nelectron // 2
    p = S.phosphorescence(mf, H=H, states=S.tda_states(mf, nocc * (mol.nao - nocc)))
    q = S.phosphorescence_socis(mf, H=H)
    assert abs(p["e_t1_ev"] - q["e_t1_ev"]) < 1e-3
    assert abs(p["rate_mean_s"] / q["rate_mean_s"] - 1) < 0.01
    assert sorted(p["rates_sublevels_s"]) == pytest.approx(sorted(q["rates_sublevels_s"]), rel=0.02)


def test_socis_mg_triplet_j_structure():
    """Mg 3s3p 3P with SO-CIS: of the nine sublevels only the three of 3P1 radiate to 1S0 (Delta J = 0, +-1;
    0 -> 0 forbidden; 3P2 needs Delta J = 2)."""
    from pyscf import gto, scf
    from catrina import soc as S
    mf = scf.RHF(gto.M(atom="Mg 0 0 0", basis="aug-cc-pvtz", verbose=0))
    mf.kernel()
    r = sorted(S.phosphorescence_socis(mf, n_sublevels=9)["rates_sublevels_s"])
    assert max(r[:6]) < 1e-10 and min(r[6:]) > 1.0 and np.std(r[6:]) < 1e-6 * r[-1]
