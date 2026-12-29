"""Delegated methods of catrina-methods, each with the check that admits it."""
import argparse

import numpy as np
import pytest

from catrina import methods_extra as M

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def _a(**kw):
    d = dict(tda=False, ci_level="cisdt", frozen_core=False, method="rhf", xc="pbe0", hamiltonian="nr", atom=1, adc_method="adc(2)", type="ip", ncvs=0, nroots=3,
             gw_flavor="g0w0", window=3, cas="2,2", otfnal="tPBE", solvent="water", step=2e-3, check=False)
    d.update(kw)
    return argparse.Namespace(**d)


def _mol(atom, basis, spin=0, charge=0):
    from pyscf import gto
    return gto.M(atom=atom, basis=basis, spin=spin, charge=charge, verbose=0)


def test_rohf_spin_is_exact_and_variational_order():
    r = M.t_rohf(_mol("O 0 0 0; O 0 0 1.2075", "6-31g", spin=2), _a())
    assert r["check"]["s2_is_exact"] and r["s2"] == pytest.approx(2.0, abs=1e-10)
    assert r["e_tot"] > r["e_unrestricted"] and r["s2_unrestricted"] > 2.0


def test_rpa_equals_the_plasmon_formula():
    r = M.t_rpa(_mol(WATER, "6-31g"), _a())
    assert abs(r["difference"]) < 2e-4                # PySCF: density fitting + frequency integration
    assert r["e_corr_rpa"] < 0


def test_hyperpolarizability_analytic_equals_finite_field():
    r = M.t_hyperpol(_mol(WATER, "6-31g"), _a())
    assert r["max_diff_alpha"] < 1e-3 and r["max_diff_beta"] < 1e-2
    b = np.array(r["beta"])
    assert abs(b[0, 0, 0]) < 1e-8 and abs(b[1, 1, 1]) < 1e-8     # C2v, molecule in the yz plane, axis z
    assert np.allclose(b, b.transpose(1, 0, 2)) and np.allclose(b, b.transpose(0, 2, 1))


def test_xps_core_ionization_of_water():
    """Delta-SCF with MOM keeps the O 1s hole and lands within 1.5 eV of the gas-phase O 1s binding energy
    (539.9 eV); Koopmans' theorem is about 20 eV too high (no relaxation)."""
    r = M.t_xps(_mol(WATER, {"O": "cc-pcvdz", "H": "cc-pvdz"}), _a())
    assert r["core_hole_kept"] and r["converged"]
    assert abs(r["ie_delta_scf_ev"] - 539.9) < 1.5
    assert r["ie_koopmans_ev"] > r["ie_delta_scf_ev"] + 15


def test_gw_improves_the_ionization_energy_of_water():
    from pyscf import scf
    mol = _mol(WATER, "cc-pvdz")
    r = M.t_gw(mol, _a())
    hf = scf.RHF(mol).run()
    ip_hf = -hf.mo_energy[mol.nelectron // 2 - 1] * M.EV
    assert abs(r["ip_ev"] - 12.62) < abs(ip_hf - 12.62)          # vertical IE of water, 12.62 eV


def test_adc_brackets_eom_ip_ccsd_and_agf2_is_close():
    from pyscf import cc, scf
    mol = _mol(WATER, "6-31g")
    mf = scf.RHF(mol).run()
    mycc = cc.CCSD(mf).run()
    eom = mycc.ipccsd(nroots=1)[0] * M.EV
    adc2 = M.t_adc(mol, _a(adc_method="adc(2)", nroots=1))["energies_ev"][0]
    adc3 = M.t_adc(mol, _a(adc_method="adc(3)", nroots=1))["energies_ev"][0]
    agf2 = M.t_agf2(mol, _a(nroots=1))["ip_ev"][0]
    assert adc2 < eom < adc3            # ADC(2) underestimates and ADC(3) overestimates valence IPs
    assert abs(agf2 - eom) < 0.5


def test_zfs_spin_spin_of_triplet_o2():
    r = M.t_zfs(_mol("O 0 0 0; O 0 0 1.2075", "6-31g", spin=2), _a(method="uhf"))["spin_spin"]
    T = np.array(r["tensor_cm1"])
    assert r["symmetric"] and abs(np.trace(T)) < 1e-8 and r["E_cm1"] < 1e-6 and r["D_cm1"] > 0   # linear: E = 0


def test_mcpdft_dissociates_h2_correctly():
    """At 6 A, tPBE on CAS(2,2) gives twice the PBE energy of a hydrogen atom, where restricted PBE fails."""
    from pyscf import dft
    mol = _mol("H 0 0 0; H 0 0 6.0", "cc-pvdz")
    e = M.t_mcpdft(mol, _a())["e_mcpdft"]
    h = _mol("H 0 0 0", "cc-pvdz", spin=1)
    eh = dft.UKS(h).set(xc="pbe").run().e_tot
    rks = dft.RKS(mol).set(xc="pbe").run().e_tot
    assert abs(e - 2 * eh) < 5e-3 and abs(rks - 2 * eh) > 0.05


def test_smd_solvation_is_negative_for_water():
    r = M.t_smd(_mol(WATER, "6-31g*"), _a(method="rks", xc="b3lyp"))
    assert r["dG_solv_kcal"] < -3


def test_electron_phonon_analytic_equals_finite_differences():
    r = M.t_eph(_mol(WATER, "6-31g"), _a(check=True))
    assert r["max_diff_finite_difference"] < 2e-3 * r["max_coupling"] + 1e-6


def _h2o2(sign, basis):
    import math
    O1, O2, d = np.array([0, 0.7, 0]), np.array([0, -0.7, 0]), math.radians(sign * 112)
    H1 = O1 + np.array([0.93 * math.cos(d / 2), 0.17, 0.93 * math.sin(d / 2)])
    H2 = O2 + np.array([0.93 * math.cos(-d / 2), -0.17, 0.93 * math.sin(-d / 2)])
    from pyscf import gto
    return gto.M(atom=[["O", O1], ["O", O2], ["H", H1], ["H", H2]], basis=basis, verbose=0)


def test_ecd_mirror_images_and_gauge_agreement():
    """H2O2 with dihedral +112 and -112 degrees: the rotatory strengths change sign, the energies do not; with
    aug-cc-pVDZ the length and velocity forms agree to 20 % on the first four states."""
    r1 = M.t_ecd(_h2o2(1, "6-31g"), _a(nroots=4))
    r2 = M.t_ecd(_h2o2(-1, "6-31g"), _a(nroots=4))
    assert np.allclose(r1["excitation_ev"], r2["excitation_ev"], atol=1e-6)
    assert np.allclose(r1["R_length_cgs"], -np.array(r2["R_length_cgs"]), atol=1e-4)
    r = M.t_ecd(_h2o2(1, "aug-cc-pvdz"), _a(nroots=4))
    Rl, Rv = np.array(r["R_length_cgs"]), np.array(r["R_velocity_cgs"])
    assert np.all(np.sign(Rl) == np.sign(Rv)) and np.all(np.abs(Rl - Rv) < 0.2 * np.abs(Rl) + 0.5)


def test_truncated_ci_hierarchy():
    """CISD equals PySCF's CISD (an independent code) to 1e-9 Eh; CISD > CISDT > CISDTQ > FCI (variational,
    monotonic); for the four electrons of Be, CISDTQ is the full CI."""
    from pyscf import ci, fci, mcscf, scf
    from catrina import truncated_ci as T
    mol = _mol(WATER, "6-31g")
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    e = {lv: T.kernel(mf, lv, nfrozen=1)["e_tot"][0] for lv in ("cisd", "cisdt", "cisdtq")}
    assert e["cisd"] == pytest.approx(ci.CISD(mf).set(frozen=1).run().e_tot, abs=1e-9)
    cas = mcscf.CASCI(mf, mol.nao - 1, mol.nelectron - 2)
    cas.verbose = 0
    efci = cas.kernel()[0]
    assert e["cisd"] > e["cisdt"] > e["cisdtq"] > efci
    be = _mol("Be 0 0 0", "cc-pvdz")
    mb = scf.RHF(be).run(conv_tol=1e-12)
    assert T.kernel(mb, "cisdtq")["e_tot"][0] == pytest.approx(fci.FCI(mb).kernel()[0], abs=1e-9)
    assert T.kernel(mb, "cid")["e_tot"][0] > T.kernel(mb, "cisd")["e_tot"][0]


def test_smd_hydration_free_energies_against_experiment():
    """SMD (M05-2X/6-31G*, the model's parametrization level) for six neutral solutes at MMFF geometries: mean
    unsigned error below 0.7 kcal/mol and every error below 1 kcal/mol against the Minnesota Solvation Database
    (methanol -5.11, ammonia -4.31, acetamide -9.71, benzene -0.87, methane 2.00, acetone -3.85)."""
    import warnings
    warnings.filterwarnings("ignore")
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from pyscf import dft, gto
    exp = {"CO": -5.11, "N": -4.31, "NC(C)=O": -9.71, "c1ccccc1": -0.87, "C": 2.00, "CC(C)=O": -3.85}
    err = []
    for smi, e in exp.items():
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        AllChem.EmbedMolecule(m, randomSeed=1)
        AllChem.MMFFOptimizeMolecule(m)
        mol = gto.M(atom=[[a.GetSymbol(), p] for a, p in zip(m.GetAtoms(), m.GetConformer().GetPositions())],
                    basis="6-31g*", verbose=0)
        g = dft.RKS(mol, xc="m05-2x")
        g.grids.level = 4
        g.kernel()
        s = dft.RKS(mol, xc="m05-2x").SMD()
        s.grids.level = 4
        s.with_solvent.solvent = "water"
        s.kernel()
        err.append((s.e_tot - g.e_tot) * 627.509474 - e)
    err = np.abs(err)
    assert err.mean() < 0.7 and err.max() < 1.0
