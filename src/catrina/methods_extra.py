"""catrina-methods: methods that CATRINA runs through PySCF inside its own workflow (delegated), each one with the
check that admits it: restricted open-shell SCF, maximum-overlap core holes (XPS), ADC, GW and GW-BSE, RPA,
AGF2, MC-PDFT, zero-field splitting, hyperpolarizabilities, SMD solvation and electron-phonon couplings.

    catrina-methods TASK structure --basis B [--charge Q --multiplicity M --method rhf|uhf|rks|uks --xc F
                                               --hamiltonian nr|sfx2c1e] [task options]

Tasks (catrina-methods --list):
    rohf, roks        restricted open-shell HF / KS (Roothaan 1960): <S^2> = S(S+1) exactly, E >= E(UHF)
    xps               core ionization by Delta-SCF with the maximum-overlap method (Gilbert, Besley & Gill,
                      J. Phys. Chem. A 112, 13164 (2008)), with the Koopmans value and CVS-ADC for comparison
    adc               algebraic diagrammatic construction ADC(2), ADC(2)-X, ADC(3): IP, EA, EE, CVS-IP
                      (Schirmer, Phys. Rev. A 26, 2395 (1982); Banerjee & Sokolov)
    gw                G0W0 / evGW quasiparticle energies (Hedin 1965; Zhu & Chan, JCTC 17, 727 (2021))
    bse               GW-BSE excitation energies
    rpa               direct RPA correlation energy, checked against CATRINA's own plasmon formula
    agf2              auxiliary second-order Green's function (Backhouse, Nusspickel & Booth, JCTC 16, 1090 (2020))
    mcpdft            multiconfiguration pair-density functional theory (Li Manni, Carlson, Luo, Ma, Olsen,
                      Truhlar & Gagliardi, JCTC 10, 3669 (2014))
    zfs               spin-spin zero-field splitting tensor D, E (UHF; Sinnecker & Neese 2006)
    hyperpol          static first hyperpolarizability beta (analytic CPHF) checked against finite fields
    smd               SMD solvation free energy (Marenich, Cramer & Truhlar, J. Phys. Chem. B 113, 6378 (2009))
    eph               electron-phonon coupling matrices (analytic, checked against finite differences)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import warnings

warnings.filterwarnings("ignore", message="Module .* (under testing|not fully tested)")

EV = 27.211386245988
KCAL = 627.509474
TASKS = {}


def task(name, help_):
    def deco(f):
        TASKS[name] = (f, help_)
        return f
    return deco


# ------------------------------------------------------------------------------------------------ building blocks
def build_mol(structure, basis, charge=0, multiplicity=1):
    from catrina import molecule as MOL, native
    m = MOL.load(structure, charge, multiplicity)
    mol = native.build_pyscf_molecule(m, basis)[0]
    mol.verbose = 0
    return mol


def mean_field(mol, method="rhf", xc="pbe0", hamiltonian="nr", conv=1e-10, run=True):
    from pyscf import dft, scf
    cls = {"rhf": scf.RHF, "uhf": scf.UHF, "rohf": scf.ROHF, "rks": dft.RKS, "uks": dft.UKS,
           "roks": dft.ROKS}[method]
    mf = cls(mol)
    if method.endswith("ks"):
        mf.xc = xc
    if hamiltonian == "sfx2c1e":
        mf = mf.x2c()
    elif hamiltonian != "nr":
        raise SystemExit("catrina-methods: --hamiltonian nr or sfx2c1e")
    mf.conv_tol = conv
    mf.verbose = 0
    if run:
        mf.kernel()
        if not mf.converged:
            mf = mf.newton().run()
        if not mf.converged:
            raise SystemExit(f"{method}: the SCF did not converge")
    return mf


# ------------------------------------------------------------------------------------------------ tasks
@task("rohf", "restricted open-shell Hartree-Fock")
def t_rohf(mol, a):
    return _ro(mol, a, "rohf")


@task("roks", "restricted open-shell Kohn-Sham")
def t_roks(mol, a):
    return _ro(mol, a, "roks")


def _ro(mol, a, m):
    mf = mean_field(mol, m, a.xc, a.hamiltonian)
    s2, mult = mf.spin_square()
    u = mean_field(mol, "uhf" if m == "rohf" else "uks", a.xc, a.hamiltonian)
    S = mol.spin / 2
    return {"e_tot": float(mf.e_tot), "s2": float(s2), "s2_exact": S * (S + 1), "e_unrestricted": float(u.e_tot),
            "s2_unrestricted": float(u.spin_square()[0]),
            "mo_energy": np.asarray(mf.mo_energy).tolist(),
            "check": {"s2_is_exact": abs(s2 - S * (S + 1)) < 1e-8,
                      "variational_order": bool(mf.e_tot >= u.e_tot - 1e-8)}}


@task("xps", "core ionization energy by Delta-SCF with the maximum-overlap method")
def t_xps(mol, a):
    from pyscf import scf
    from pyscf.scf import addons
    atom = a.atom - 1
    # the core orbital: the lowest MO with most weight on the atom
    g = mean_field(mol, "uhf", a.xc, a.hamiltonian)
    S = mol.intor("int1e_ovlp")
    ao_on = np.array([lab[0] == atom for lab in mol.ao_labels(fmt=False)])
    C = g.mo_coeff[0]
    pops = [(C[:, i] @ S[:, ao_on] @ C[ao_on, i]) for i in range(int(g.nelec[0]))]
    core = int(np.argmax(np.array(pops) > 0.9)) if max(pops) > 0.9 else int(np.argmax(pops))
    occ = [np.array(g.mo_occ[0], float), np.array(g.mo_occ[1], float)]
    occ[0][core] = 0.0
    m2 = mol.copy()
    m2.charge, m2.spin = mol.charge + 1, mol.spin + 1
    m2.build(False, False)
    h = scf.UHF(m2) if a.method in ("rhf", "uhf") else __import__("pyscf.dft", fromlist=["UKS"]).UKS(m2)
    if hasattr(h, "xc"):
        h.xc = a.xc
    if a.hamiltonian == "sfx2c1e":
        h = h.x2c()
    h.verbose, h.conv_tol, h.max_cycle = 0, 1e-9, 200
    dm0 = h.make_rdm1(g.mo_coeff, occ)
    h = addons.mom_occ(h, g.mo_coeff, occ)
    h.kernel(dm0)
    ie = float(h.e_tot - g.e_tot)
    hole = float(h.mo_occ[0][core])
    out = {"atom": a.atom, "core_orbital": core + 1, "ie_delta_scf_ev": ie * EV,
           "ie_koopmans_ev": float(-g.mo_energy[0][core] * EV), "core_hole_kept": hole < 0.5,
           "e_ground": float(g.e_tot), "e_core_hole": float(h.e_tot), "converged": bool(h.converged)}
    if a.method == "rhf" and mol.spin == 0:
        try:
            from pyscf import adc
            r = mean_field(mol, "rhf", a.xc, a.hamiltonian)
            ad = adc.ADC(r)
            ad.method, ad.method_type, ad.ncvs = "adc(2)", "ip", core + 1
            e = ad.kernel(nroots=1)[0]
            out["ie_cvs_adc2_ev"] = float(np.atleast_1d(e)[0] * EV)
        except Exception as exc:                 # CVS-ADC is a comparison, not the result
            out["cvs_adc_note"] = str(exc)[:200]
    return out


@task("adc", "ADC(2), ADC(2)-X, ADC(3): IP, EA, EE or CVS-IP")
def t_adc(mol, a):
    from pyscf import adc
    mf = mean_field(mol, "rhf" if mol.spin == 0 else "uhf", a.xc, a.hamiltonian)
    ad = adc.ADC(mf)
    ad.method = a.adc_method
    ad.method_type = a.type
    if a.ncvs:
        ad.ncvs = a.ncvs
    res = ad.kernel(nroots=a.nroots)
    e, spec = np.atleast_1d(res[0]), np.atleast_1d(res[1]) if len(res) > 1 else None
    # ip: E(N-1) - E(N); ea: E(N+1) - E(N) (= -EA); ee: excitation energies
    return {"method": a.adc_method, "type": a.type, "energies_ev": (e * EV).tolist(),
            "spectroscopic_factors": None if spec is None else np.asarray(spec).tolist(),
            "e_corr_ground": float(ad.e_corr)}


@task("gw", "G0W0 or evGW quasiparticle energies")
def t_gw(mol, a):
    from pyscf import gw as GW
    mf = mean_field(mol, a.method if a.method in ("rhf", "rks") else "rhf", a.xc, a.hamiltonian)
    nocc = mol.nelectron // 2
    lo, hi = max(0, nocc - a.window), min(mf.mo_energy.size, nocc + a.window)
    orbs = list(range(lo, hi))
    g = GW.evGW(mf) if a.gw_flavor == "evgw" else GW.GW(mf, freq_int="ac")
    g.orbs = orbs
    g.verbose = 0
    g.kernel()
    qp = np.asarray(g.mo_energy)
    return {"flavor": a.gw_flavor, "reference": mf.__class__.__name__, "orbitals": [o + 1 for o in orbs],
            "qp_energies_ev": [float(qp[o] * EV) for o in orbs],
            "mf_energies_ev": [float(mf.mo_energy[o] * EV) for o in orbs],
            "ip_ev": float(-qp[nocc - 1] * EV), "ea_ev": float(-qp[nocc] * EV)}


@task("bse", "GW-BSE excitation energies (singlets)")
def t_bse(mol, a):
    from pyscf import gw as GW
    from pyscf.gw.bse import BSE
    mf = mean_field(mol, a.method if a.method in ("rhf", "rks") else "rhf", a.xc, a.hamiltonian)
    g = GW.GW(mf, freq_int="ac")
    g.kernel()
    b = BSE(g)
    b.nroot = a.nroots
    try:
        b.kernel("s")                                # PySCF >= 2.13: the multiplicity is an argument
    except TypeError:
        b.multi = "s"
        b.kernel()
    return {"excitations_ev": (np.sort(np.asarray(b.exci))[:a.nroots] * EV).tolist(),
            "note": "BSE@G0W0 (analytic continuation), singlets; checked: with W = v and HF orbital energies the "
                    "same BSE equations give density-fitted TDHF exactly (tests/unit/test_gw_bse.py)"}


def drpa_plasmon(mf):
    """Direct RPA correlation energy from the plasmon formula, E_c = (sum omega - tr A)/2 with
    A = De + 2 (ia|jb), B = 2 (ia|jb) (closed shell, no exchange), from exact four-index integrals."""
    from pyscf import ao2mo
    mol = mf.mol
    nocc = mol.nelectron // 2
    C = mf.mo_coeff
    o, v = C[:, :nocc], C[:, nocc:]
    nv = v.shape[1]
    eri = ao2mo.general(mol, (o, v, o, v), compact=False).reshape(nocc * nv, nocc * nv)
    de = (mf.mo_energy[nocc:][None, :] - mf.mo_energy[:nocc][:, None]).reshape(-1)
    A = np.diag(de) + 2 * eri
    B = 2 * eri
    w, U = np.linalg.eigh(A - B)
    sq = U @ np.diag(np.sqrt(w)) @ U.T
    om = np.sqrt(np.linalg.eigvalsh(sq @ (A + B) @ sq))
    return float(0.5 * (om.sum() - np.trace(A)))


@task("rpa", "direct RPA correlation energy (PySCF, frequency integration) and CATRINA's plasmon formula")
def t_rpa(mol, a):
    from pyscf.gw import rpa
    mf = mean_field(mol, a.method if a.method in ("rhf", "rks") else "rhf", a.xc, a.hamiltonian)
    r = rpa.RPA(mf)
    r.verbose = 0
    r.kernel()
    ep = drpa_plasmon(mf) if mol.nao_nr() <= 120 else None
    return {"e_corr_rpa": float(r.e_corr), "e_corr_plasmon": ep, "e_tot_rpa": float(r.e_tot),
            "difference": None if ep is None else float(r.e_corr - ep)}


@task("pprpa", "particle-particle RPA: correlation (checked against ladder CCD), double ionization and addition")
def t_pprpa(mol, a):
    from catrina import pprpa as R
    mf = mean_field(mol, a.method, a.xc, a.hamiltonian)
    nso = 2 * mol.nao_nr()
    npair = (nso - mol.nelectron) * (nso - mol.nelectron - 1) // 2
    big = npair > 3000 and mol.spin == 0 and a.method in ("rhf", "rks")
    if big or a.engine == "pyscf":                 # spin-adapted, density-fitted (PySCF pprpa)
        from pyscf.pprpa.rpprpa_direct import RppRPADirect
        p = RppRPADirect(mf, auxbasis=a.auxbasis or None)
        p.verbose = 0
        ec = float(p.get_correlation())
        return {"engine": "pyscf pprpa (singlet + 3 x triplet, density fitting)", "e_corr_pprpa": ec,
                "e_corr_singlet": float(p.ec_s), "e_corr_triplet": float(p.ec_t),
                "e_tot_pprpa": float(mf.e_tot + ec)}
    r = R.pprpa(mf)
    out = {"engine": "catrina spin-orbital (exact integrals)", "e_corr_pprpa": r["e_corr"],
           "e_tot_pprpa": float(mf.e_tot + r["e_corr"]),
           "double_addition_ev": (r["addition"][:a.nroots] * EV).tolist(),
           "double_ionization_ev": (r["removal"][:a.nroots] * EV).tolist(),
           "dim_pp": r["dim_pp"], "dim_hh": r["dim_hh"]}
    if a.check:
        el, it = R.ladder_ccd(mf)
        out.update(e_corr_ladder_ccd=el, difference=r["e_corr"] - el)
    return out


@task("romp2", "RMP2 of an ROHF reference (PySCF ROMP2, checked by CATRINA's orbital-invariant route)")
def t_romp2(mol, a):
    from pyscf.mp import romp2
    from catrina import oomp2 as O
    from pyscf import scf
    mf = scf.ROHF(mol)
    mf.verbose = 0
    mf.conv_tol = 1e-11
    mf.kernel()
    p = romp2.ROMP2(mf)
    p.verbose = 0
    p.kernel()
    own = O.rmp2(mf)
    return {"e_rohf": float(mf.e_tot), "e_corr": float(p.e_corr), "e_tot": float(p.e_tot),
            "e_singles": own["e_singles"], "e_corr_catrina": own["e_corr"], "difference": float(p.e_corr - own["e_corr"])}


@task("omp2", "orbital-optimized MP2 (closed shell: density-fitted; open shell: spin orbitals, small molecules)")
def t_omp2(mol, a):
    from pyscf import scf
    from catrina import oomp2 as O
    if mol.spin == 0 and a.engine != "spin-orbital":
        from catrina import dfomp2 as D
        mf = scf.RHF(mol).density_fit(auxbasis=a.auxbasis or None)
        mf.verbose, mf.conv_tol = 0, 1e-11
        mf.kernel()
        d = D.DFOMP2(mf, a.auxbasis or None)
        e_mp2 = d.energy(mf.mo_coeff)["e_tot"]
        r = d.run()
        return {"engine": "DF-OMP2 (closed shell)", "auxbasis": str(d.auxbasis), "e_scf": float(mf.e_tot),
                "e_mp2": e_mp2, "e_omp2": r["e_tot"], "e_ref_omp2": r["e_ref"], "lowering": r["e_tot"] - e_mp2,
                "iterations": r["iterations"], "final_gradient": r["history"][-1][1]}
    mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    mf.verbose = 0
    mf.conv_tol = 1e-11
    mf.kernel()
    so = O.from_mf(mf)
    e_mp2 = so.energy(*so.C0)["e_tot"]
    r = so.omp2()
    return {"engine": "spin-orbital OMP2 (exact integrals)", "e_scf": float(mf.e_tot), "e_mp2": e_mp2,
            "e_omp2": r["e_tot"], "e_ref_omp2": r["e_ref"], "lowering": r["e_tot"] - e_mp2,
            "iterations": r["iterations"], "final_gradient": r["history"][-1][1]}


@task("pccd", "pair coupled-cluster doubles (pCCD/AP1roG) and doubly occupied CI (DOCI)")
def t_pccd(mol, a):
    from catrina import pccd as P
    mf = mean_field(mol, "rhf", a.xc, a.hamiltonian)
    p = P.pccd(mf)
    out = {"e_scf": float(mf.e_tot), "e_pccd": p["e_tot"], "e_corr_pccd": p["e_corr"]}
    if a.check:
        d = P.doci(mf)
        out.update(e_doci=d["e_tot"], doci_dimension=d["dimension"], pccd_minus_doci=p["e_tot"] - d["e_tot"])
    return out


@task("sctst", "SCTST rate constants at a saddle-point geometry (VPT2 by finite differences of SCF gradients)")
def t_sctst(mol, a):
    from catrina import sctst as S
    from pyscf.data import elements
    mf = mean_field(mol, a.method, a.xc, a.hamiltonian)
    g = mf.nuc_grad_method()
    g.verbose = 0
    x0 = mol.atom_coords().ravel()
    masses = np.repeat([elements.MASSES[elements.charge(mol.atom_pure_symbol(i))] * 1822.888486
                        for i in range(mol.natm)], 3)
    cache = {}

    def run(x):
        key = tuple(np.round(x, 9))
        if key not in cache:
            m2 = mol.set_geom_(x.reshape(-1, 3), unit="Bohr", inplace=False)
            f = mf.__class__(m2) if not hasattr(mf, "xc") else mf.__class__(m2, xc=mf.xc)
            f.verbose = 0
            f.conv_tol = 1e-11
            f.kernel(mf.make_rdm1())
            gg = f.nuc_grad_method()
            gg.verbose = 0
            cache[key] = (f.e_tot, gg.kernel().ravel())
        return cache[key]
    v = S.vpt2_saddle(lambda x: run(x)[0], x0, masses, grad=lambda x: run(x)[1], molecule=True)
    au2cm = 219474.6313705
    out = {"e_saddle": v["V0"], "imaginary_frequency_cm": v["Omega"] * au2cm,
           "frequencies_cm": (v["omega"] * au2cm).tolist(), "x_FF_cm": v["x_FF"] * au2cm,
           "x_kF_over_i_cm": (v["y_F"] * au2cm).tolist(), "gradients": len(cache),
           "note": "VPT2 at the saddle point without Coriolis terms; rates need the reactant partition function "
                   "(catrina-rate); N(E) and theta(E) from catrina.sctst"}
    return out


@task("nmr4c-native", "four-component NMR shielding with the Gaunt term: native UKB Dirac-Hartree-Fock, London orbitals for molecules")
def t_nmr4c_native(mol, a):
    from catrina import dirac_london as DL
    from catrina import dirac_ukb as U
    nuc = int(a.atom) - 1
    out = {}
    london = mol.natm > 1 and not getattr(a, "common_gauge", False)
    for g in ((False, True) if a.gaunt else (False,)):
        if london:
            s, info = DL.shielding_london(mol, nuc, gaunt=g, restrict="ukb")
        else:
            s, info = U.shielding(mol, nuc, gaunt=g, restrict="ukb")
        key = "dirac_coulomb_gaunt" if g else "dirac_coulomb"
        out[key] = {"tensor_ppm": s.tolist(), "isotropic_ppm": float(np.trace(s) / 3), "e_tot": info["e_tot"]}
        print(f"{key}: sigma_iso({mol.atom_pure_symbol(nuc)}{nuc + 1}) = {np.trace(s) / 3:.4f} ppm  (E = {info['e_tot']:.10f} Eh)")
    if a.gaunt:
        out["gaunt_correction_ppm"] = out["dirac_coulomb_gaunt"]["isotropic_ppm"] - out["dirac_coulomb"]["isotropic_ppm"]
        print(f"Gaunt correction: {out['gaunt_correction_ppm']:+.4f} ppm")
    out["gauge"] = "London orbitals (catrina.dirac_london)" if london else "common gauge origin at the nucleus"
    out["note"] = ("unrestricted kinetic balance (small basis: Cartesian l+-1 shells of every primitive); molecules "
                   "use London orbitals on every large and small function, with the analytic London field gradient "
                   "and central differences in the nuclear moment (Richardson-extrapolated); atoms the common gauge "
                   "at the nucleus, which is exact for them")
    return out


@task("nmr-london", "NMR shielding with London orbitals at the HF and MP2 levels (finite fields), closed and open shells; pNMR for doublets")
def t_nmr_london(mol, a):
    from catrina import nmr_london_fd as NL
    nuc = int(a.atom) - 1
    mp2 = bool(getattr(a, "mp2", False))
    if getattr(a, "four_component", False):
        from catrina import dirac_london_fd as DF
        if mol.spin == 1:
            r = DF.paramagnetic_shielding(mol, nuc, temperature=float(a.temperature or 298.15), gaunt=a.gaunt)
            out = {k: (np.asarray(v).tolist() if hasattr(v, "__len__") else v) for k, v in r.items()}
            out["note"] = ("four-component doublet (Kramers pair): sigma_orb from Kramers-unrestricted DHF states "
                           "magnetized along each axis with the magnetization pinned; Curie term -(1/kT) sum_u "
                           "<dH/dB>_u <dH/dm>_u over the three polarized states; g and A (MHz) from the same "
                           "first derivatives; HF level; no zero-field splitting (doublets only)")
            return out
        if mol.spin != 0:
            raise SystemExit("catrina-methods nmr-london --four-component: closed shells and doublets")
        s = DF.shielding(mol, nuc, gaunt=a.gaunt, mp2=mp2)
        out = {lev: {"tensor_ppm": s[lev].tolist(), "isotropic_ppm": float(np.trace(s[lev]) / 3)}
               for lev in (("hf", "mp2") if mp2 else ("hf",))}
        out["note"] = ("four-component Dirac-Coulomb" + ("-Gaunt" if a.gaunt else "") + " HF and no-pair MP2 with "
                       "London orbitals on every large and small function (UKB); sigma = d2E/dB dm by central "
                       "finite differences; diagonal components; every integral class in memory (small molecules)")
        return out
    if mol.spin == 0:
        from catrina.correlation import auto_core
        s = NL.shielding(mol, nuc, mp2=mp2, frozen=auto_core(mol) if a.frozen_core else 0)
        out = {lev: {"tensor_ppm": s[lev].tolist(), "isotropic_ppm": float(np.trace(s[lev]) / 3)}
               for lev in (("hf", "mp2") if mp2 else ("hf",))}
    else:
        r = NL.paramagnetic_shielding(mol, nuc, temperature=float(getattr(a, "temperature", None) or 298.15), mp2=mp2)
        out = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items()}
        out["isotropic_ppm"] = float(np.trace(r["total"]) / 3)
    out["note"] = ("London orbitals on every basis function; sigma = d2E/dB dm by central finite differences of complex "
                   "SCF (and MP2) energies with the integrals linearized in B (exact for the first B derivative); "
                   "non-relativistic; doublets: Moon-Patchkovskii sigma_orb - (h mu_B/(g_N mu_N)) S(S+1)/(3kT) g.A^T "
                   "with g = g_e unless given")
    return out


@task("thc-ccsd", "CCSD with a tensor-hypercontracted (LS-THC) particle-particle ladder, nonrelativistic or X2C spinors")
def t_thc_ccsd(mol, a):
    from catrina import thc
    C, nocc, h, ecore, e_scf = thc.reference(mol, two_component=a.thc_x2c, frozen_core=a.frozen_core, log=print)
    B = thc._df_vectors(mol, C, a.auxbasis or "def2-universal-jkfit")
    v = np.arange(nocc, C.shape[1])
    X, Z, info = thc.ls_thc(mol, C, v, B, npts=a.thc_points or None, tol=a.thc_tol, log=print)
    cc = thc.THCCCSD(h, B, nocc, X, Z, ecore, log=print)
    cc.kernel(conv=1e-10)
    out = {"e_scf": e_scf, "e_corr_thc_ccsd": cc.e_corr, "e_tot_thc_ccsd": cc.e_tot, "thc": info,
           "reference": "X2C-1e spinors" if a.thc_x2c else "RHF spin orbitals",
           "note": "LS-THC of the virtual-virtual pairs (points by pivoted QR on a DFT grid), ladder hypercontracted; "
                   "the other blocks from density-fitting vectors"}
    print(f"THC-CCSD: E_corr = {cc.e_corr:.12f}  E = {cc.e_tot:.12f} Eh  ({info['points']} THC points)")
    if a.check:
        from catrina.engine.ccsd_factorized import FactorizedCCSD
        ref = FactorizedCCSD(h, B, B, nocc, ecore, log=print)
        ref.kernel(conv=1e-10)
        out["e_corr_df_ccsd"] = ref.e_corr
        out["thc_error"] = cc.e_corr - ref.e_corr
        print(f"DF-CCSD (same vectors, ladder from the vectors): E_corr = {ref.e_corr:.12f}; THC error "
              f"{cc.e_corr - ref.e_corr:+.2e} Eh")
    return out


@task("amfx2c", "two-component X2C with atomic mean-field two-electron picture-change corrections (amfX2C, eamfX2C)")
def t_amfx2c(mol, a):
    from catrina import amfx2c as AX
    rows = {}
    for v in ("x2c1e", "amf", "eamf"):
        r = AX.scf(mol, v, log=print)
        rows[v] = r
        print(f"{r['variant']:9s} E = {r['e_tot']:.10f} Eh  (converged {r['converged']})")
    out = {"e_x2c1e": rows["x2c1e"]["e_tot"], "e_amfx2c": rows["amf"]["e_tot"], "e_eamfx2c": rows["eamf"]["e_tot"],
           "basis": "decontracted (the X2C decoupling and the atomic 4c densities use the primitive basis)",
           "occupied_spinor_energies_eamfx2c": np.sort(rows["eamf"]["mo_energy"])[:mol.nelectron].tolist()}
    if getattr(a, "amf_correlation", ""):
        meths = [x.strip().lower() for x in a.amf_correlation.split(",") if x.strip()]
        for v in ("x2c1e", "eamf"):
            c = AX.correlate(mol, meths, v, nfrozen=2 * int(getattr(a, "doci_core", 0) or 0))
            for mth in meths:
                out[f"{v}_{mth}"] = c[mth]
                print(f"{v:6s} {mth.upper():8s} E_corr = {c[mth]['e_corr']:.10f}  E = {c[mth]['e_tot']:.10f} Eh")
    if a.check:
        from pyscf import scf
        pm = rows["eamf"]["mol"]
        d = scf.DHF(pm)
        d.conv_tol, d.verbose, d.max_cycle = 1e-10, 0, 200
        d.kernel()
        n2c = pm.nao_2c()
        e4 = np.sort(d.mo_energy[n2c:])[:mol.nelectron]
        out["e_dhf_4c"] = float(d.e_tot)
        for v in ("x2c1e", "amf", "eamf"):
            de = rows[v]["e_tot"] - d.e_tot
            dd = float(np.abs(np.sort(rows[v]["mo_energy"])[:mol.nelectron] - e4).max())
            out[f"{v}_minus_4c"] = de
            out[f"{v}_spinor_energy_error_max"] = dd
            print(f"  {v:6s} E - E(4c DHF) = {de:+.3e} Eh, occupied spinor energies within {dd:.2e} Eh")
    return out


@task("oo-doci", "orbital-optimized doubly occupied CI (seniority-zero geminal wave function, Newton orbital steps)")
def t_oo_doci(mol, a):
    from catrina import geminals as G
    mf = mean_field(mol, "rhf", a.xc, "nr")
    r = G.oo_doci(mf, ncore=int(getattr(a, "doci_core", 0) or 0), log=print)
    return {"e_scf": float(mf.e_tot), "e_doci_rhf_orbitals": r["e_doci_initial"], "e_oo_doci": r["e_tot"],
            "converged": r["converged"], "iterations": r["iterations"], "gradient_max": r["gradient_max"],
            "pair_occupations": r["n_pair_occupations"]}


@task("spinor-doci", "Kramers-paired spinor DOCI (two-component X2C-1e, spin-orbit included) in Kramers-restricted X2C spinors")
def t_spinor_doci(mol, a):
    from pyscf import x2c
    from catrina import geminals as G
    if mol.nelectron % 2:
        raise SystemExit("spinor-doci: an even number of electrons (Kramers-even closed shell)")
    mf = x2c.RHF(mol)
    mf.conv_tol = 1e-11
    mf.verbose = 0
    mf.kernel()
    S = mol.intor("int1e_ovlp_spinor")
    U, B = G.kramers_pairs(mol, mf.mo_coeff, mf.mo_energy, S)
    h, eri = G.x2c_spinor_integrals(mol, U, B, mf.get_hcore())
    e, v, confs = G.spinor_doci(h, eri, mol.nelectron // 2, mol.energy_nuc())
    out = {"e_x2c_rhf": float(mf.e_tot), "e_spinor_doci": e, "dimension": len(confs),
           "note": "spinor DOCI in the X2C-RHF spinors; X2C-1e, nonrelativistic 2e operator"}
    if getattr(a, "optimize_orbitals", False):
        r = G.oo_spinor_doci(mol, mf.get_hcore(), U, B, mol.nelectron // 2, mol.energy_nuc(), max_iter=3000, log=print)
        out.update(e_oo_spinor_doci=r["e_tot"], converged=r["converged"], iterations=r["iterations"],
                   gradient_max=r["gradient_max"],
                   note="Kramers-restricted orbital-optimized spinor DOCI (BFGS, analytic gradient); X2C-1e")
    return out


@task("sosex", "direct RPA and RPA+SOSEX correlation energies from ring-CCD amplitudes")
def t_sosex(mol, a):
    from catrina import sosex as S
    mf = mean_field(mol, a.method, a.xc, a.hamiltonian)
    r = S.ring_ccd(mf)
    return {"e_scf": float(mf.e_tot), **r, "e_tot_rpa_sosex": float(mf.e_tot + r["e_rpa_sosex"])}


@task("emission", "excited-state minimum: fluorescence/phosphorescence energy, Stokes shift, radiative rate")
def t_emission(mol, a):
    from catrina import excited as X
    xc = "hf" if a.method in ("rhf", "uhf") else a.xc
    return X.emission(mol, xc, state=a.state, triplet=a.triplet, tda=a.tda, log=print)


@task("chi", "condensed linear response function chi_AB = dN_A/dv_B (Hirshfeld atoms, finite potentials)")
def t_chi(mol, a):
    from pyscf import dft, scf
    from catrina import reactivity as RX

    def factory(m):
        if a.method in ("rhf", "uhf"):
            return (scf.RHF if a.method == "rhf" else scf.UHF)(m)
        mf = (dft.RKS if a.method == "rks" else dft.UKS)(m)
        mf.xc = a.xc
        return mf
    return RX.condensed_linear_response(factory, mol)


@task("xas", "X-ray absorption: CVS-TDA/TDDFT core excitations, edge placed by spin-purified Delta-SCF")
def t_xas(mol, a):
    from catrina import xray as XR
    mf = mean_field(mol, "rks" if a.method in ("rks", "uks") else "rhf", a.xc, a.hamiltonian)
    core = XR.core_orbitals(mf, a.atom - 1)
    r = XR.cvs_tda(mf, core, a.nroots)
    out = {"atom": a.atom, "core_orbitals": [c + 1 for c in core], "energies_ev": (r["energies"] * EV).tolist(),
           "oscillator_strengths": r["oscillator"].tolist(),
           "transitions": [f"{i + 1}->{j + 1}" for i, j in r["dominant"]], "cvs_dimension": r["dimension"]}
    if not a.no_delta_scf:
        xc = None if a.method in ("rhf", "uhf") else a.xc
        d = XR.delta_scf_core_excitation(mf, a.atom - 1, 0, xc, x2c=a.hamiltonian == "sfx2c1e")
        out.update(delta_scf_first_singlet_ev=d["singlet_ev"], delta_scf_triplet_ev=d["triplet_ev"],
                   delta_scf_hole_kept=d["hole_kept"],
                   energies_shifted_ev=XR.shifted_spectrum(r, d).tolist(),
                   shift_ev=d["singlet_ev"] - float(r["energies"][0] * EV))
    return out


@task("xes", "X-ray emission: valence-to-core lines of the relaxed core hole (ground-state-orbital model)")
def t_xes(mol, a):
    from catrina import xray as XR
    mf = mean_field(mol, "rks" if a.method in ("rks", "uks") else "rhf", a.xc, a.hamiltonian)
    return XR.xes(mf, a.atom - 1, xc=None if a.method in ("rhf", "uhf") else a.xc)


@task("phosphorescence", "T1 -> S0 radiative rate: Breit-Pauli SOMF couplings with TDA singlets and triplets")
def t_phos(mol, a):
    from catrina import soc as S
    mf = mean_field(mol, "rks" if a.method in ("rks", "uks") else "rhf", a.xc, a.hamiltonian)
    r = S.phosphorescence(mf, max(a.nroots, 12))
    r["note"] = ("first-order perturbation theory (checked against exact spin-orbit CIS to 1 %); T1 sublevels "
                 "averaged (degenerate T1 components are not averaged: check the triplet energies); no vibronic "
                 "(Herzberg-Teller) intensity")
    nocc = mol.nelectron // 2
    if a.method == "rhf" and 4 * nocc * (mol.nao - nocc) < 6000:
        q = S.phosphorescence_socis(mf)
        r["socis_rate_mean_s"] = q["rate_mean_s"]
        r["socis_rates_sublevels_s"] = q["rates_sublevels_s"]
        r["socis_zfs_cm"] = q["zfs_cm"]
        r["socis_note"] = "exact CIS + SOMF diagonalization; with --method rhf both routes use CIS states"
    return r


@task("finestructure", "2P(3/2)-2P(1/2) splitting of B, Al, F or Cl with Breit-Pauli SOMF")
def t_fs(mol, a):
    from catrina import soc as S
    sym = mol.atom_pure_symbol(0)
    return {"atom": sym, "basis": a.basis, "splitting_cm1": S.fine_structure_p(sym, a.basis)}


@task("nbo", "natural bond orbitals: Lewis structure, hybrids, donor-acceptor E(2)")
def t_nbo(mol, a):
    from catrina import nbo as N
    mf = mean_field(mol, a.method, a.xc, a.hamiltonian)
    r = N.analyse(mf)
    for line in N.report_lines(r, 20):
        print(line)
    for e in r["e2"]:
        e.pop("i", None)
        e.pop("j", None)
    return {"lewis_percent": r["lewis_percent"], "threshold": r["threshold"], "orbitals": r["orbitals"],
            "hybrids": r["hybrids"], "e2": r["e2"][:60]}


@task("sapt", "SAPT0 of a dimer (all terms incl. exch-ind and exch-disp); --fragment = atoms of A")
def t_sapt(mol, a):
    from catrina import sapt as SP
    nA = [int(x) - 1 for part in a.fragment.split(",") for x in
          (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1) if "-" in part else [part])]
    nB = [k for k in range(mol.natm) if k not in nA]
    X = mol.atom_coords() * 0.529177210903
    atoms = [(mol.atom_pure_symbol(k), tuple(X[k])) for k in range(mol.natm)]
    r = SP.sapt0_full(atoms, nA, nB, a.basis, freeze_core=a.frozen_core)
    r.pop("_mf")
    r_k = {k + "_kcal": v * KCAL for k, v in r.items() if isinstance(v, float)}
    k = KCAL
    print(f"SAPT0/{a.basis} (kcal/mol): elst {r['elst10'] * k:.4f}  exch {r['exch10'] * k:.4f}  "
          f"ind {(r['ind20_resp'] + r['exch_ind20_resp'] + r['delta_hf']) * k:.4f}  "
          f"disp {(r['disp20'] + r['exch_disp20']) * k:.4f}  total {r['sapt0'] * k:.4f}")
    r_k["note"] = "complete SAPT0 (dense integrals, dimer-centred basis); induction includes exch-ind and delta HF"
    return r_k


@task("cosmosac", "COSMO-SAC-dsp (or 2002) sigma profiles of a molecule, and ln gamma_inf in --solvent (an xyz file)")
def t_cosmosac(mol, a):
    from catrina import cosmosac as CS
    model = a.cosmosac_model
    c = CS.component(mol, basis=a.basis, model=model)
    out = {"model": model, "area_A2": c["area"], "volume_A3": c["volume"], "sigma": CS.SIG.tolist()}
    if model == "2002":
        out["p_sigma"] = c["p"].tolist()
    else:
        out.update(p_nhb=c["p_nhb"].tolist(), p_oh=c["p_oh"].tolist(), p_ot=c["p_ot"].tolist(),
                   dispersion_flag=c["disp_flag"], dispersion_e_over_k=c["disp_ekB"])
    out["note"] = ("COSMO-SAC-dsp (Hsieh, Lin & Vrabec 2014; Bell et al. 2020 reference code reproduced to 4e-5) on "
                   "PySCF BP86 C-PCM surfaces: ln gamma_inf MAE 0.66 over 9 pairs without water-in-alkane, which the "
                   "model overestimates by ~6 with any surface (tools/cosmosac_validation.py)" if model == "dsp" else
                   "COSMO-SAC 2002: ln gamma_inf MAE 1.6; prefer --cosmosac-model dsp")
    from pathlib import Path
    if a.solvent and Path(a.solvent).exists():
        sm = build_mol(a.solvent, a.basis)
        cs = CS.component(sm, basis=a.basis, model=model)
        out["ln_gamma_inf"] = CS.ln_gamma_inf(c, cs)
    return out


@task("agf2", "auxiliary second-order Green's function: IP and EA")
def t_agf2(mol, a):
    from pyscf import agf2
    mf = mean_field(mol, "rhf", a.xc, a.hamiltonian)
    g = agf2.AGF2(mf)
    g.verbose = 0
    g.conv_tol = 1e-7
    g.kernel()
    ip = np.atleast_1d(g.ipagf2(nroots=a.nroots)[0])
    ea = np.atleast_1d(g.eaagf2(nroots=a.nroots)[0])
    return {"e_corr": float(g.e_corr), "ip_ev": (ip * EV).tolist(),
            "attachment_energies_ev": (ea * EV).tolist(),             # E(N+1) - E(N) of each state = -EA
            "converged": bool(g.converged)}


@task("mcpdft", "MC-PDFT on a CASSCF reference")
def t_mcpdft(mol, a):
    from pyscf import mcpdft
    mf = mean_field(mol, "rhf" if mol.spin == 0 else "rohf", a.xc, a.hamiltonian)
    nel, norb = (int(x) for x in a.cas.split(","))
    mc = mcpdft.CASSCF(mf, a.otfnal, norb, nel)
    mc.verbose = 0
    mc.kernel()
    return {"otfnal": a.otfnal, "cas": [nel, norb], "e_mcpdft": float(mc.e_tot), "e_casscf": float(mc.e_mcscf),
            "converged": bool(mc.converged)}


@task("zfs", "zero-field splitting D, E for S >= 1: spin-spin (ROHF) + spin-orbit (X2C spinor CASCI with the eamfX2C correction, or the mean-field magnetic anisotropy)")
def t_zfs(mol, a):
    from pyscf.prop.zfs import uhf as Z
    from catrina import zfs_x2c as ZX
    if mol.spin < 2:
        raise SystemExit("zfs: S >= 1 (multiplicity 3 or higher)")
    from pyscf import scf as _scf
    mf = mean_field(mol, "uhf", a.xc, a.hamiltonian)
    z = Z.ZFS(mf)
    z.verbose = 0
    # spin-spin from the restricted (ROHF, scalar X2C) spin density: the UHF one is spin-contaminated and
    # overestimates it (O2/cc-pVDZ: UHF 2.51, ROHF 1.51 cm-1; MCSCF 1.455, Vahtras et al. 2002)
    ro = _scf.ROHF(mol).sfx2c1e()
    ro.verbose, ro.conv_tol = 0, 1e-11
    ro.kernel()
    ss = np.asarray(Z.direct_spin_spin(z, mol, ro.make_rdm1()))
    # PySCF's own spin-orbit part (Z.make_soc) is broken in PySCF 2.15 (undefined names) and is second-order
    # Breit-Pauli perturbation theory: the spin-orbit part comes from catrina.zfs_x2c instead
    cm = ZX.CM
    out = {}
    D, E, _ = ZX.D_E(ss)
    out["spin_spin"] = {"D_cm1": D * cm, "E_cm1": E * cm, "tensor_cm1": (ss * cm).tolist(),
                        "method": "ROHF (sfX2C-1e) spin density, Breit-Pauli spin-spin operator (PySCF direct_spin_spin)"}
    route = getattr(a, "zfs_soc", "casci")
    amf = (getattr(a, "zfs_amf", "eamf") or None)
    amf = None if amf == "none" else amf
    if route != "none":
        if route == "casci":
            r = ZX.so_casci_zfs(mol, amf=amf, cas_extra=(a.zfs_cas_closed, a.zfs_cas_virtual), log=print)
        else:
            r = ZX.spin_orbit_zfs(mol, amf=amf, log=print)
        out["spin_orbit"] = r
        tot = ss * cm + np.asarray(r["tensor_cm1"])
        Dt, Et, ax = ZX.D_E(tot)
        out["total"] = {"D_cm1": Dt, "E_cm1": Et, "tensor_cm1": tot.tolist(), "axis": ax.tolist()}
        print(f"ZFS: spin-spin D = {D * cm:.4f}, spin-orbit D = {r['D_cm1']:.4f} ({route}, "
              f"{amf or 'X2C-1e'}), total D = {Dt:.4f}, E = {Et:.4f} cm-1")
    out["note"] = ("spin-spin: ROHF spin density with the Breit-Pauli operator; spin-orbit: " +
                   {"casci": "X2C spinor CASCI on sfX2C ROHF orbitals (levels and D, E)",
                    "meanfield": "magnetic anisotropy of the pinned KU X2C energy (about half of D for 3Sigma- diatomics)",
                    "none": "not included"}[route])
    return out


@task("ci", "truncated CI of any excitation level: CIS, CID, CISD, CISDT, CISDTQ, CISDTQP")
def t_ci(mol, a):
    from catrina import truncated_ci as T
    from catrina.correlation import auto_core
    mf = mean_field(mol, "rhf" if mol.spin == 0 else "rohf", a.xc, a.hamiltonian, conv=1e-12)
    nf = auto_core(mol) if a.frozen_core else 0
    return T.kernel(mf, a.ci_level, nfrozen=nf, nroots=a.nroots if a.nroots > 1 else 1)


R_CGS = 471.4436            # 10^-40 esu^2 cm^2 per atomic unit (e a0) (e hbar / m_e) of rotatory strength


@task("ecd", "electronic circular dichroism: rotatory strengths in the length and velocity forms")
def t_ecd(mol, a):
    """R_n = Im(<0|mu|n>.<n|m|0>) (Rosenfeld); length form with mu = -r, velocity form with <0|nabla|n>/omega_n,
    which is independent of the gauge origin; both should agree as the basis grows. TDHF/TDDFT (RPA) or TDA."""
    from pyscf import tdscf
    mf = mean_field(mol, a.method if a.method in ("rhf", "rks") else "rhf", a.xc, a.hamiltonian, conv=1e-11)
    td = (tdscf.TDA if a.tda else tdscf.TDHF if a.method == "rhf" else tdscf.TDDFT)(mf)
    td.nstates = a.nroots
    td.verbose = 0
    td.kernel()
    mu, m, v = td.transition_dipole(), td.transition_magnetic_dipole(), td.transition_velocity_dipole()
    Rl = np.einsum("nx,nx->n", mu, m)
    Rv = np.einsum("nx,nx->n", v, m) / td.e
    return {"excitation_ev": (td.e * EV).tolist(), "oscillator_strength": np.asarray(td.oscillator_strength()).tolist(),
            "R_length_cgs": (Rl * R_CGS).tolist(), "R_velocity_cgs": (Rv * R_CGS).tolist(),
            "units": "R in 10^-40 esu^2 cm^2"}


def dipole_in_field(mol, F, method="rhf", xc="pbe0", hamiltonian="nr", dm0=None):
    mf = mean_field(mol, method, xc, hamiltonian, conv=1e-12, run=False)
    r = mol.intor("int1e_r")
    h0 = mf.get_hcore()
    mf.get_hcore = lambda *args: h0 + np.einsum("x,xij->ij", F, r)
    mf.conv_tol_grad = 1e-10                    # dipoles to ~1e-10: second differences need them
    mf.kernel(dm0)
    dm = mf.make_rdm1()
    return mol.atom_charges() @ mol.atom_coords() - np.einsum("xij,ji->x", r, dm), dm


@task("hyperpol", "static first hyperpolarizability beta: analytic (CPHF) and finite fields")
def t_hyperpol(mol, a):
    from pyscf.prop.polarizability import rhf as P
    if a.method != "rhf":
        raise SystemExit("hyperpol: --method rhf (the analytic CPHF route of PySCF is RHF)")
    mf = mean_field(mol, "rhf", a.xc, a.hamiltonian, conv=1e-12)
    pol = P.Polarizability(mf)
    alpha = np.asarray(pol.polarizability())
    beta = np.asarray(pol.hyper_polarizability())
    h = a.step
    mu0, dm = dipole_in_field(mol, np.zeros(3), dm0=None)
    beta_ff = np.zeros((3, 3, 3))
    alpha_ff = np.zeros((3, 3))
    for j in range(3):
        e = np.zeros(3); e[j] = h
        mp, _ = dipole_in_field(mol, e, dm0=dm)
        mm, _ = dipole_in_field(mol, -e, dm0=dm)
        alpha_ff[:, j] = (mp - mm) / (2 * h)
        beta_ff[:, j, j] = (mp - 2 * mu0 + mm) / h ** 2
        for k in range(j + 1, 3):
            f = np.zeros(3); f[j] = h; f[k] = h
            pp, _ = dipole_in_field(mol, f, dm0=dm)
            f[k] = -h; pm, _ = dipole_in_field(mol, f, dm0=dm)
            f[j] = -h; mm2, _ = dipole_in_field(mol, f, dm0=dm)
            f[k] = h; mp2, _ = dipole_in_field(mol, f, dm0=dm)
            beta_ff[:, j, k] = beta_ff[:, k, j] = (pp - pm - mp2 + mm2) / (4 * h * h)
    # sign convention: mu(F) = mu0 + alpha F + beta F F / 2 (the field enters as +F.r for electrons, i.e. E = -mu.F)
    return {"alpha": alpha.tolist(), "alpha_finite_field": alpha_ff.tolist(), "beta": beta.tolist(),
            "beta_finite_field": beta_ff.tolist(),
            "max_diff_alpha": float(np.abs(alpha - alpha_ff).max()),
            "max_diff_beta": float(np.abs(beta - beta_ff).max()),
            "beta_parallel_z": float(sum(beta[2, i, i] + beta[i, 2, i] + beta[i, i, 2] for i in range(3)) / 5)}


@task("smd", "SMD solvation free energy")
def t_smd(mol, a):
    mf = mean_field(mol, a.method, a.xc, a.hamiltonian)
    s = mean_field(mol, a.method, a.xc, a.hamiltonian, run=False).SMD()
    s.with_solvent.solvent = a.solvent
    s.verbose = 0
    s.conv_tol = 1e-10
    s.kernel()
    return {"solvent": a.solvent, "e_gas": float(mf.e_tot), "e_solution": float(s.e_tot),
            "dG_solv_kcal": float((s.e_tot - mf.e_tot) * KCAL)}


@task("eph", "electron-phonon coupling matrices (analytic and finite differences)")
def t_eph(mol, a):
    from pyscf import eph
    mf = mean_field(mol, a.method if a.method in ("rhf", "rks") else "rhf", a.xc, a.hamiltonian, conv=1e-12)
    cls = eph.EPH if a.method == "rhf" else eph.rks.EPH
    e = cls(mf)
    mat, omega = e.kernel()
    out = {"phonon_frequencies_cm1": (np.asarray(omega) * 219474.6313705).tolist(),
           "coupling_shape": list(np.asarray(mat).shape), "max_coupling": float(np.abs(mat).max())}
    if a.check:
        from pyscf.eph import eph_fd
        fd, ofd = eph_fd.kernel(mf, disp=1e-4)
        out["max_diff_finite_difference"] = float(np.min([np.abs(np.abs(mat) - np.abs(fd)).max()]))
    return out


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-methods", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("task", nargs="?", choices=sorted(TASKS))
    ap.add_argument("structure", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--multiplicity", type=int, default=None)
    ap.add_argument("--method", default="rhf", choices=("rhf", "uhf", "rks", "uks"))
    ap.add_argument("--xc", default="pbe0")
    ap.add_argument("--hamiltonian", default="nr", choices=("nr", "sfx2c1e"))
    ap.add_argument("--atom", type=int, default=1, help="xps, xas, xes: the atom (1-based) whose core is ionized or excited")
    ap.add_argument("--adc-method", default="adc(2)", choices=("adc(2)", "adc(2)-x", "adc(3)"))
    ap.add_argument("--type", default="ip", choices=("ip", "ea", "ee"))
    ap.add_argument("--ncvs", type=int, default=0, help="adc: core-valence separation (number of core orbitals)")
    ap.add_argument("--doci-core", type=int, default=0, help="oo-doci: frozen doubly occupied core orbitals")
    ap.add_argument("--amf-correlation", default="", help="amfx2c: spinor correlation on the corrected Hamiltonian, "
                    "e.g. mp2,ccsd,ccsd(t) (frozen core: --doci-core N doubly occupied orbitals)")
    ap.add_argument("--gaunt", action="store_true", help="nmr4c-native, nmr-london --four-component: also with the Gaunt interaction")
    ap.add_argument("--mp2", action="store_true", help="nmr-london and nmr-x2c: also at the MP2 level (nmr-x2c doublets: everything at MP2, Curie term included)")
    ap.add_argument("--four-component", action="store_true",
                    help="nmr-london: four-component Dirac-Coulomb (with --gaunt: -Gaunt) HF/MP2 (closed shells), "
                         "HF pNMR with g and A (doublets)")
    ap.add_argument("--temperature", type=float, default=298.15, help="nmr-london and nmr-x2c (doublets): temperature (K)")
    ap.add_argument("--common-gauge", action="store_true",
                    help="nmr4c-native: common gauge origin at the nucleus instead of London orbitals for molecules")
    ap.add_argument("--thc-points", type=int, default=0, help="thc-ccsd: number of THC points (0: by --thc-tol)")
    ap.add_argument("--thc-tol", type=float, default=1e-6, help="thc-ccsd: relative pivot threshold of the points")
    ap.add_argument("--thc-x2c", action="store_true", help="thc-ccsd: two-component X2C-1e spinor reference")
    ap.add_argument("--optimize-orbitals", action="store_true",
                    help="spinor-doci: Kramers-restricted orbital optimization of the spinor pairs")
    ap.add_argument("--nroots", type=int, default=3)
    ap.add_argument("--gw-flavor", default="g0w0", choices=("g0w0", "evgw"))
    ap.add_argument("--window", type=int, default=3, help="gw: orbitals around the gap")
    ap.add_argument("--cas", default="2,2", help="mcpdft: electrons,orbitals")
    ap.add_argument("--otfnal", default="tPBE")
    ap.add_argument("--solvent", default="water")
    ap.add_argument("--cosmosac-model", default="dsp", choices=["dsp", "2002"])
    ap.add_argument("--step", type=float, default=2e-3, help="hyperpol: finite field (au)")
    ap.add_argument("--check", action="store_true", help="eph: also finite differences; pprpa: also ladder CCD; pccd: also DOCI; amfx2c: also the four-component DHF; thc-ccsd: also the DF-CCSD")
    ap.add_argument("--tda", action="store_true", help="ecd, emission: Tamm-Dancoff approximation")
    ap.add_argument("--no-delta-scf", action="store_true", help="xas: CVS-TDDFT only, no Delta-SCF edge")
    ap.add_argument("--state", type=int, default=1, help="emission: excited state (1 = lowest)")
    ap.add_argument("--triplet", action="store_true", help="emission: triplet state (phosphorescence energy)")
    ap.add_argument("--ci-level", default="cisdt", choices=("cis", "cid", "cisd", "cisdt", "cisdtq", "cisdtqp"))
    ap.add_argument("--frozen-core", action="store_true", help="ci: freeze the noble-gas cores")
    ap.add_argument("--fragment", default="", help="sapt: atoms (1-based) of monomer A, e.g. 1-3")
    ap.add_argument("--engine", default="auto", choices=("auto", "pyscf", "spin-orbital"),
                    help="pprpa/omp2: which implementation (auto: by size and spin)")
    ap.add_argument("--auxbasis", default="", help="density-fitting basis (default: the MP2-fit/RI basis)")
    ap.add_argument("--dmet-self-consistent", action="store_true",
                    help="dmet: fit a correlation potential to the impurity densities (Knizia & Chan)")
    ap.add_argument("--dmet-fragments", default="", help="dmet: atoms per fragment, '1-2;3-4' or 'size:2'")
    ap.add_argument("--afqmc-walkers", type=int, default=200)
    ap.add_argument("--afqmc-timestep", type=float, default=0.005)
    ap.add_argument("--afqmc-blocks", type=int, default=200, help="afqmc: blocks of 25 steps")
    ap.add_argument("--afqmc-seed", type=int, default=7)
    ap.add_argument("--qmc-steps", type=int, default=40000, help="fciqmc: imaginary-time steps; dmc: steps per timestep")
    ap.add_argument("--qmc-target", type=int, default=20000, help="fciqmc: walkers at which the shift starts to vary; "
                                                                  "dmc: target walkers")
    ap.add_argument("--qmc-timestep", type=float, default=0.0, help="fciqmc: tau (0 = automatic); dmc: the smallest "
                                                                    "timestep of the extrapolation")
    ap.add_argument("--qmc-seed", type=int, default=7)
    ap.add_argument("--fciqmc-initiator", type=float, default=3.0,
                    help="fciqmc: initiator threshold n_add (0 = the original, unbiased FCIQMC)")
    ap.add_argument("--zfs-soc", default="casci", choices=("casci", "meanfield", "none"),
                    help="zfs: spin-orbit part from an X2C spinor CASCI (default), the mean-field anisotropy, or none")
    ap.add_argument("--zfs-amf", default="eamf", choices=("eamf", "amf", "none"),
                    help="zfs: two-electron spin-orbit picture-change correction of the X2C Hamiltonian")
    ap.add_argument("--zfs-cas-closed", type=int, default=3, help="zfs casci: doubly occupied spatial orbitals added")
    ap.add_argument("--zfs-cas-virtual", type=int, default=1, help="zfs casci: virtual spatial orbitals added")
    ap.add_argument("--nmr-atoms", default="", help="nmr-x2c: nuclei (1-based; default all)")
    ap.add_argument("--nmr-frozen", type=int, default=0, help="nmr-x2c --mp2: lowest spinors kept uncorrelated")
    ap.add_argument("--nmr-amf", default="", choices=("", "amf", "eamf"),
                    help="nmr-x2c: add the atomic mean-field (amf) or extended (eamf) picture-change correction")
    ap.add_argument("--omegas", default="0,0.05,0.1", help="magnetizability: frequencies (au)")
    ap.add_argument("--gauge-origin", default="0,0,0", help="magnetizability: common gauge origin (bohr)")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    if a.list or not a.task:
        for k, (_f, h) in sorted(TASKS.items()):
            print(f"  {k:<10} {h}")
        return 0
    if not a.structure:
        ap.error("give the structure")
    mult = a.multiplicity
    mol = build_mol(a.structure, a.basis, a.charge, mult)
    res = TASKS[a.task][0](mol, a)
    res = {"task": a.task, "basis": a.basis, "method": a.method, "hamiltonian": a.hamiltonian, **res}
    from catrina import log_beauty as LB
    print("\n".join(LB.section(f"catrina-methods {a.task}")))
    for k, v in res.items():
        if isinstance(v, list) and len(v) > 12:
            v = f"[{len(v)} values]"
        print(f"  {k:<28} {v}")
    path = Path(a.json) if a.json else Path(f"{Path(a.structure).stem}_{a.task}.json")
    path.write_text(json.dumps(res, indent=1, default=float))
    print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def blocking_error(y):
    """Flyvbjerg-Petersen blocking: mean and the standard error at the plateau (the largest error over block
    sizes whose estimate is still statistically meaningful, at least 16 blocks)."""
    y = np.asarray(y, float)
    best, n = 0.0, len(y)
    x = y.copy()
    while len(x) >= 16:
        best = max(best, float(np.std(x, ddof=1) / np.sqrt(len(x))))
        x = 0.5 * (x[: len(x) // 2 * 2:2] + x[1: len(x) // 2 * 2:2])
    return float(np.mean(y)), best, n


@task("afqmc", "phaseless auxiliary-field QMC with an RHF/UHF trial (ipie): energy with a blocking error bar")
def t_afqmc(mol, a):
    """Phaseless AFQMC (Zhang & Krakauer, Phys. Rev. Lett. 90, 136401 (2003)) through ipie (Malone et al., J. Chem.
    Theory Comput. 19, 109 (2023), Apache-2.0). Statistical: the error bar is from blocking; the phaseless
    constraint and the finite timestep bias the energy (water/6-31G: 2-4 mEh below FCI at dt = 0.002-0.005)."""
    try:
        from ipie.hamiltonians.generic import Generic  # noqa: F401
        from ipie.qmc.afqmc import AFQMC
        from ipie.trial_wavefunction.single_det import SingleDet
        from ipie.utils.from_pyscf import generate_hamiltonian
        from ipie.analysis.extraction import extract_observable
    except ImportError:
        raise SystemExit("catrina-methods afqmc needs ipie (pip install ipie)")
    import os
    import tempfile
    mf = mean_field(mol, "uhf" if mol.spin else "rhf", a.xc, a.hamiltonian)
    C = mf.mo_coeff[0] if mol.spin else mf.mo_coeff
    ham = generate_hamiltonian(mol, C, mf.get_hcore(), C, chol_cut=1e-8)
    na, nb = mol.nelec
    nmo = C.shape[1]
    if mol.spin:
        Sa = C.T @ mf.get_ovlp() @ mf.mo_coeff[1]          # beta orbitals in the alpha MO basis
        psi = np.hstack([np.eye(nmo)[:, :na], Sa[:, :nb]])
    else:
        psi = np.hstack([np.eye(nmo)[:, :na], np.eye(nmo)[:, :nb]])
    trial = SingleDet(psi, (na, nb), nmo)
    trial.build()
    trial.half_rotate(ham)
    nblocks = int(a.afqmc_blocks)
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as td:
        os.chdir(td)
        try:
            q = AFQMC.build((na, nb), ham, trial, num_walkers=int(a.afqmc_walkers), num_steps_per_block=25,
                            num_blocks=nblocks, timestep=float(a.afqmc_timestep), seed=int(a.afqmc_seed),
                            verbose=False)
            q.run()
            q.finalise(verbose=False)
            e = extract_observable(q.estimators.filename, "energy")["ETotal"].values
        finally:
            os.chdir(cwd)
    skip = max(1, nblocks // 10)
    mean, err, n = blocking_error(np.real(e[skip:]))
    return {"e_scf": float(mf.e_tot), "e_afqmc": mean, "e_afqmc_error": err, "blocks_used": n,
            "equilibration_blocks": skip, "walkers": int(a.afqmc_walkers), "timestep": float(a.afqmc_timestep),
            "trial": "UHF" if mol.spin else "RHF",
            "note": "phaseless AFQMC: statistical, biased by the phaseless constraint and the timestep"}


@task("fciqmc", "initiator FCIQMC (CATRINA's own, numba): projected energy and shift with blocking error bars")
def t_fciqmc(mol, a):
    from pyscf import mcscf
    from catrina import fciqmc as Q
    from catrina.correlation import auto_core
    mf = mean_field(mol, "rhf" if not mol.spin else "rohf", a.xc, a.hamiltonian)
    nf = auto_core(mol) if a.frozen_core else 0
    n = mf.mo_coeff.shape[1] - nf
    ne = (mol.nelec[0] - nf, mol.nelec[1] - nf)
    cas = mcscf.CASCI(mf, n, ne)
    h1, ec = cas.get_h1eff()
    q = Q.FCIQMC(h1, cas.get_h2eff(), n, ne, ecore=ec, tau=a.qmc_timestep or None, target=a.qmc_target,
                 n_add=a.fciqmc_initiator, seed=a.qmc_seed, log=print)
    q.kernel(a.qmc_steps)
    return {"e_scf": float(mf.e_tot), "e_fciqmc_projected": q.e_proj, "e_fciqmc_projected_error": q.e_proj_error,
            "e_fciqmc_shift": q.e_shift, "e_fciqmc_shift_error": q.e_shift_error, "determinants": int(q.dim),
            "walkers": q.walkers, "tau": q.tau, "initiator": q.n_add, "frozen_core_orbitals": nf,
            "note": "statistical; the initiator approximation vanishes as the walker number grows (n_add 0: exact)"}


@task("dmc", "fixed-node diffusion Monte Carlo, Slater-Jastrow trial (CATRINA's own): VMC, DMC at 3 timesteps, tau -> 0")
def t_dmc(mol, a):
    from catrina import dmc as D
    mf = mean_field(mol, "rhf" if not mol.spin else "rohf", a.xc, a.hamiltonian)
    t0 = a.qmc_timestep or 0.005
    r = D.run(mf, taus=(4 * t0, 2 * t0, t0), walkers=a.qmc_target if a.qmc_target != 20000 else 1000,
              steps=a.qmc_steps if a.qmc_steps != 40000 else 2000, seed=a.qmc_seed, log=print)
    r.update(e_scf=float(mf.e_tot), note="fixed-node DMC with the RHF/ROHF nodes: exact for nodeless ground states "
                                         "(He, H2), an upper bound otherwise; statistical errors from blocking")
    return r


@task("magnetizability", "frequency-dependent magnetizability xi(omega), RHF/TDHF (RPA), common gauge origin")
def t_magnetizability(mol, a):
    from catrina.magresp import MagneticResponse
    mf = mean_field(mol, "rhf", a.xc, a.hamiltonian)
    R = MagneticResponse(mf, origin=[float(x) for x in a.gauge_origin.split(",")])
    om, _ = R.states()
    rows = []
    for w in [float(x) for x in a.omegas.split(",")]:
        xi = R.magnetizability(w)
        sos = R.xi_dia + R.para_sos(w)
        rows.append({"omega_au": w, "xi_au": xi.tolist(), "xi_iso_au": float(np.trace(xi) / 3),
                     "sos_minus_direct": float(np.abs(sos - xi).max())})
        print(f"omega = {w:.4f} au: xi_iso = {np.trace(xi) / 3:.6f} au (dia {np.trace(R.xi_dia) / 3:.6f}); "
              f"sum over states - direct = {rows[-1]['sos_minus_direct']:.1e}")
    return {"e_scf": float(mf.e_tot), "frequencies": rows, "first_poles_au": om[:5].tolist(),
            "gauge_origin_bohr": R.origin.tolist(),
            "note": "1 au = 78.9104e-30 J/T^2; common gauge origin (origin dependent in finite bases); poles = "
                    "TDHF singlet excitation energies"}


@task("nmr-x2c", "two-component X2C-1e NMR shielding (finite fields, field-dependent decoupling; London spinors by default, or the common gauge at each nucleus)")
def t_nmr_x2c(mol, a):
    from catrina import nmr_x2c as X
    atoms = [int(x) - 1 for x in a.nmr_atoms.split(",")] if a.nmr_atoms else list(range(mol.natm))
    gauge = "nucleus" if a.common_gauge else "london"
    amf = getattr(a, "nmr_amf", "") or None
    if mol.spin:
        if gauge != "london":
            raise SystemExit("nmr-x2c (doublets): London spinors only")
        rows = {}
        T = float(getattr(a, "temperature", None) or 298.15)
        for at in atoms:
            r = X.paramagnetic_shielding(mol, at, temperature=T, amf=amf, log=print, mp2=bool(getattr(a, "mp2", False)),
                                         frozen=int(getattr(a, "nmr_frozen", 0) or 0),
                                         zfs=getattr(a, "zfs_soc", "casci") if mol.spin > 1 else "none")
            lab = f"{mol.atom_pure_symbol(at)}{at + 1}"
            rows[lab] = {k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
            print(f"X2C pNMR {lab}: sigma = {r['isotropic_ppm']:.3f} ppm (orbital {np.trace(r['orbital']) / 3:.3f}, "
                  f"Curie {np.trace(r['temperature_dependent']) / 3:.3f} at {T} K), A_iso = "
                  f"{np.trace(r['A_MHz']) / 3:.3f} MHz, g = {np.round(np.linalg.svd(r['g'], compute_uv=False), 5)}")
        return {"paramagnetic_shielding": rows, "gauge": "london", "amf": amf, "temperature": T,
                "note": "Kramers-unrestricted X2C: three states polarized along x, y, z with the magnetization "
                        "pinned; orbital term by finite fields, Curie term from the first derivatives; S >= 1: "
                        "thermal spin susceptibility over the zero-field-split levels (--zfs-soc)"}
    rows = {}
    mp2 = bool(getattr(a, "mp2", False))
    for at in atoms:
        t = X.shielding(mol, at, gauge=gauge, amf=amf)
        lab = f"{mol.atom_pure_symbol(at)}{at + 1}"
        rows[lab] = {"tensor_ppm": t.tolist(), "isotropic_ppm": float(np.trace(t) / 3)}
        print(f"X2C-1e shielding {lab}: {np.trace(t) / 3:.3f} ppm ({'London spinors' if gauge == 'london' else 'common gauge origin at the nucleus'})")
        if mp2:
            t2 = X.shielding(mol, at, gauge=gauge, amf=amf, mp2=True, frozen=int(getattr(a, "nmr_frozen", 0) or 0))
            rows[lab].update({"mp2_tensor_ppm": t2.tolist(), "mp2_isotropic_ppm": float(np.trace(t2) / 3)})
            print(f"X2C-1e MP2 shielding {lab}: {np.trace(t2) / 3:.3f} ppm")
    return {"shielding": rows, "gauge": gauge, "amf": amf,
            "note": "X2C-1e (nonrelativistic two-electron operator" + (f" + {amf}X2C picture-change correction" if amf else "")
                    + "), restricted magnetic balance, decoupling at every field point; London spinors (GIAO) with the "
                      "field in the two-electron integrals (int2e_g1_spinor), integral-direct; --common-gauge: origin at the nucleus"}


@task("dmet", "density matrix embedding theory (one-shot, FCI impurity solver, chemical-potential fit)")
def t_dmet(mol, a):
    from catrina import dmet as D
    if not a.dmet_fragments:
        raise SystemExit("dmet: give --dmet-fragments, e.g. '1-2;3-4;5-6' (atoms, 1-based) or 'size:2'")
    if a.dmet_fragments.startswith("size:"):
        k = int(a.dmet_fragments.split(":")[1])
        frags = [list(range(i, min(i + k, mol.natm))) for i in range(0, mol.natm, k)]
    else:
        frags = []
        for part in a.dmet_fragments.split(";"):
            idx = []
            for t in part.split(","):
                lo, _, hi = t.partition("-")
                idx += list(range(int(lo) - 1, int(hi or lo)))
            frags.append(idx)
    d = D.DMET(mol, frags, log=print)
    if a.dmet_self_consistent:
        d.self_consistent()
    else:
        d.kernel()
    return {"e_scf": float(d.mf.e_tot), "e_dmet": float(d.e_tot), "chemical_potential": float(d.mu),
            "electrons": float(d.n_electrons), "fragments": [[i + 1 for i in f] for f in frags],
            "self_consistent": bool(a.dmet_self_consistent),
            **({"sc_converged": d.sc_converged, "sc_iterations": len(d.sc_history),
                "density_residual": d.sc_history[-1]["fit_residual"]} if a.dmet_self_consistent else {}),
            "note": ("self-consistent DMET (correlation potential fitted to the impurity densities)"
                     if a.dmet_self_consistent else "one-shot DMET (no correlation potential)")
                    + "; exact when one impurity spans the molecule"}
