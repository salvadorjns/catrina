import numpy as np
import pytest

pytest.importorskip("pyscf")


def _state(mol, method, ham="nr", xc=None):
    from catrina.scf_native import NativeSCF
    from catrina import bonding

    class A:
        pass
    a = A()
    a.method, a.hamiltonian = method, ham
    s = NativeSCF(mol, method, ham, xc)
    r = s.kernel()
    return bonding.occupied_orbitals_4c(mol, {"result": r, "scf": s}, a)


def test_seven_schemes_water_neutral_and_against_known_values():
    from pyscf import gto
    from catrina import charges
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31g*", verbose=0)
    C4, occ, _ = _state(mol, "rhf")
    res = charges.compute(mol, C4, occ)
    for s in charges.SCHEMES:
        assert abs(sum(res[s])) < 5e-3, s
        assert res[s][0] < 0 < res[s][1], s
    # NPA (PySCF NAO) and the gradient-path QTAIM charge of oxygen (catrina IQA QTAIM gives -1.1670)
    assert abs(res["npa"][0] + 0.9599) < 2e-3
    assert abs(res["aim"][0] + 1.1670) < 1e-2
    assert abs(res["mulliken"][1] - res["mulliken"][2]) < 1e-8
    assert res["details"]["chelpg"]["rrms"] < 0.2


def test_scalar_and_two_component_agree_for_a_light_molecule():
    from pyscf import gto
    from catrina import charges
    mol = gto.M(atom="C 0 0 0; O 0 0 1.128", basis="6-31g", verbose=0)
    a = charges.compute(mol, *_state(mol, "rhf")[:2], schemes=("npa", "hirshfeld", "chelpg"))
    b = charges.compute(mol, *_state(mol, "ghf", "x2c1e")[:2], schemes=("npa", "hirshfeld", "chelpg"))
    for s in ("npa", "hirshfeld", "chelpg"):
        assert np.allclose(a[s], b[s], atol=3e-3), s


def test_lowdin_against_an_independent_scalar_route():
    """Loewdin charges of the 4c layout = diag(S^1/2 P S^1/2) built directly from PySCF's scalar density."""
    from pyscf import gto, scf
    from scipy.linalg import sqrtm
    from catrina import charges
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31g*", verbose=0)
    C4, occ, _ = _state(mol, "rhf")
    q = charges.compute(mol, C4, occ, schemes=("lowdin", "mulliken"))
    mf = scf.RHF(mol)
    mf.kernel()
    Sh = np.real(sqrtm(mol.intor("int1e_ovlp")))
    pop = np.diag(Sh @ mf.make_rdm1() @ Sh)
    ref = mol.atom_charges() - np.bincount([s[0] for s in mol.ao_labels(fmt=False)], weights=pop)
    assert np.allclose(q["lowdin"], ref, atol=2e-6)
    assert abs(sum(q["lowdin"])) < 1e-8
    assert abs(q["lowdin"][0]) < abs(q["mulliken"][0])        # Loewdin charges are the less polar ones


def test_conceptual_dft_globals():
    from pyscf import gto, scf
    from catrina.scf_cli import conceptual_dft_globals
    # hydrogen atom: UHF is exact for one electron, so I -> 0.5 Eh in a large basis
    m = gto.M(atom="H 0 0 0", basis="aug-cc-pv5z", spin=1, verbose=0)
    e = scf.UHF(m).kernel()
    g = conceptual_dft_globals(e, 0.0, e - 0.02)
    assert abs(g["I"] - 0.5) < 1e-4
    I, A = 0.45, 0.12
    g = conceptual_dft_globals(-1.0, -1.0 + I, -1.0 - A)
    assert g["mu"] == pytest.approx(-(I + A) / 2)
    assert g["eta"] == pytest.approx(I - A)
    assert g["omega"] == pytest.approx((I + A) ** 2 / (8 * (I - A)))        # Parr, Szentpaly & Liu (1999)


CM5_SET = {   # experimental dipole moments (D), NIST CCCBDB
    "H2O": ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", 1.855),
    "NH3": ("N 0 0 0.1162; H 0 0.9377 -0.2711; H 0.8121 -0.4689 -0.2711; H -0.8121 -0.4689 -0.2711", 1.47),
    "HF": ("F 0 0 0; H 0 0 0.9168", 1.82),
    "H2CO": ("C 0 0 0; O 0 0 1.205; H 0 0.943 -0.587; H 0 -0.943 -0.587", 2.33),
    "HCN": ("H 0 0 -1.065; C 0 0 0; N 0 0 1.153", 2.98),
}


def test_cm5_charges_conserve_the_charge_and_improve_charge_dipoles():
    """CM5 (Marenich et al. 2012) was fitted so that the dipole of the point charges reproduces molecular dipoles:
    for five polar molecules at B3LYP/def2-SVP the mean error of the CM5 charge dipole is far below Hirshfeld's,
    and the total charge is unchanged (antisymmetric corrections)."""
    from pyscf import gto
    from catrina import charges
    err = {"hirshfeld": [], "cm5": []}
    for name, (atom, mu_exp) in CM5_SET.items():
        mol = gto.M(atom=atom, basis="def2-svp", verbose=0)
        C4, occ, _ = _state(mol, "rks", xc="b3lyp")
        res = charges.compute(mol, C4, occ, schemes=("hirshfeld", "cm5"))
        assert abs(sum(res["cm5"]) - sum(res["hirshfeld"])) < 1e-12
        X = mol.atom_coords()
        for s in err:
            q = np.array(res[s])
            err[s].append(abs(np.linalg.norm(q @ X) * 2.541746 - mu_exp))
    assert np.mean(err["cm5"]) < 0.5 * np.mean(err["hirshfeld"])
    assert np.mean(err["cm5"]) < 0.35


def test_hirshfeld_i_fixed_point_independent_of_the_start_and_closer_to_the_esp():
    """Hirshfeld-I (Bultinck et al. 2007): the self-consistent charges do not depend on the starting promolecule
    (Bultinck et al., Chem. Phys. Lett. 444, 205 (2007)), sum to the molecular charge, are larger than Hirshfeld's
    and close to the ESP-fitted charges; for OH- they put the extra charge on O, where Hirshfeld leaves H negative."""
    from pyscf import gto
    from catrina import charges
    for atom, chg in (("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", 0), ("O 0 0 0; H 0 0 0.97", -1)):
        mol = gto.M(atom=atom, basis="6-31g*", charge=chg, verbose=0)
        C4, occ, _ = _state(mol, "rhf")
        r = charges.compute(mol, C4, occ, schemes=("hirshfeld", "hirshfeld-i", "chelpg"))
        qi, qh, qe = (np.array(r[k]) for k in ("hirshfeld-i", "hirshfeld", "chelpg"))
        assert r["details"]["hirshfeld-i"]["converged"]
        assert abs(qi.sum() - chg) < 2e-3
        assert abs(qi[0]) > abs(qh[0]) and abs(qi[0] - qe[0]) < abs(qh[0] - qe[0])
        st = charges.State(mol, C4, occ)
        P, w = charges._grid(mol, 3)
        q2, _ = charges.hirshfeld_iterative(st, P, w, st.rho(P), start=[0.5, -0.5, 0.0][:mol.natm])
        assert np.max(np.abs(q2 - qi)) < 1e-5
        if chg == -1:
            assert qh[1] < 0 < qi[1]
    assert qi[0] == pytest.approx(-1.229, abs=2e-3)
