"""Four-component Dirac-Hartree-Fock NMR shielding tensors with restricted magnetic balance (RMB) and London
orbitals (GIAO) or a common gauge origin.

Theory (Komorovsky, Repisky, Malkina, Malkin, Malkin Ondik & Kaupp, J. Chem. Phys. 128, 104101 (2008);
Cheng, Xiao & Liu, J. Chem. Phys. 130, 144102 (2009); Olejniczak, Bast, Saue & Pecul, J. Chem. Phys. 136, 014108
(2012)). In a magnetic field the small-component basis is the field-dependent magnetic balance
sigma.(p + A) chi; the diamagnetic term then comes from the small-small block of the RMB basis and the
paramagnetic term from the coupled-perturbed DHF equations over positive- AND negative-energy virtual spinors.
The integrals, the RMB/GIAO first-order Fock matrix and the CPHF solver are PySCF's (pyscf.prop.nmr.dhf,
Q. Sun); CATRINA supplies the converged DHF state, checks that its Fock operator is the one PySCF linearizes,
refuses what PySCF does not linearize (Gaunt/Breit, QED potentials, Kohn-Sham), and validates the result:

* one-electron Dirac atoms (point nucleus, the two electrons of a 1s^2 shell made non-interacting): sigma equals
  the exact analytic shielding of the hydrogen-like ion (Moore 1999; Pyper & Zhang 1999; closed form of
  Szmytkowski & Stefanska, arXiv:1102.1811),
      sigma = -(2 Z alpha^2 / 27) (4 g^3 + 6 g^2 - 7 g - 12) / [g (g + 1)(2 g - 1)],   g = sqrt(1 - (alpha Z)^2),
  to 1e-5 at Z = 1-10, 1e-4 at Z = 50 and 2e-3 at Z = 80 (Gaussian basis near the point nucleus);
* c -> large: the four-component GIAO tensor equals CATRINA's own nonrelativistic GIAO RHF tensor;
* GIAO results do not depend on the gauge origin; common-origin results at the nucleus equal GIAO for atoms.
"""
from __future__ import annotations

import numpy as np


def analytic_hydrogenlike(Z, c=None):
    """Exact Dirac shielding of the 1s state of a hydrogen-like ion with a point nucleus (dimensionless)."""
    from pyscf import lib
    c = lib.param.LIGHT_SPEED if c is None else c
    a = 1.0 / c
    g = np.sqrt(1 - (a * Z) ** 2)
    return float(-(2 * Z * a * a / 27) * (4 * g ** 3 + 6 * g ** 2 - 7 * g - 12) / (g * (g + 1) * (2 * g - 1)))


def shielding_pyscf(mf, gauge="giao", nuclei=None, noninteracting=False, mb="RMB"):
    """Shielding tensors (ppm, one 3x3 per nucleus) of a converged PySCF DHF object. gauge: 'giao' or a common
    origin (bohr). noninteracting: drop every two-electron term of the response and of the first-order Fock
    matrix (for the one-electron reference only; the SCF must have been run without electron repulsion)."""
    from pyscf.prop.nmr import dhf as N
    m = N.NMR(mf)
    m.mb = mb
    m.verbose = 0
    if nuclei is not None:
        m.shielding_nuc = list(nuclei)
    if gauge != "giao":
        m.gauge_orig = tuple(float(x) for x in np.asarray(gauge, float))
    saved = (N._call_rmb_vhf1, N._call_giao_vhf1, N.gen_vind)
    try:
        if noninteracting:
            N._call_rmb_vhf1 = lambda mol, dm, key="giao": (np.zeros((3,) + dm.shape, complex),) * 2
            N._call_giao_vhf1 = lambda mol, dm: (np.zeros((3,) + dm.shape, complex),) * 2
            N.gen_vind = lambda mf_, C, occ: (lambda mo1: np.zeros_like(np.asarray(mo1)).ravel())
        if mf.mo_coeff.shape[1] != mf.mol.nao_2c() * 2:
            raise ValueError("the DHF solution dropped near-linearly-dependent functions; PySCF's NMR needs the "
                             "full four-component basis (choose a basis without near-linear dependencies)")
        return np.asarray(m.kernel())
    finally:
        N._call_rmb_vhf1, N._call_giao_vhf1, N.gen_vind = saved


def _pyscf_dhf_from(mol, d, tol=1e-6, xc=None, grid_level=None, interaction="coulomb"):
    """A PySCF DHF (or, with xc, DKS) object carrying CATRINA's converged spinors, after checking that PySCF's
    Fock operator (the one its NMR code linearizes) is diagonal in them with CATRINA's orbital energies."""
    from pyscf import scf
    if xc:
        from pyscf.dft import dks
        mf = dks.RDKS(mol)
        mf.xc = xc
        if grid_level is not None:
            mf.grids.level = grid_level
    else:
        mf = scf.DHF(mol)
        mf.with_gaunt = interaction in ("gaunt", "breit")
        mf.with_breit = interaction == "breit"
    mf.verbose = 0
    mf.with_ssss = True
    C = np.asarray(d.mo_coeff)
    n_neg = int(d.n_negative_energy)
    occ = np.zeros(C.shape[1])
    occ[n_neg:n_neg + mol.nelectron] = 1.0
    dm = (C[:, occ > 0]) @ C[:, occ > 0].conj().T
    F = mf.get_fock(dm=dm)
    Fmo = C.conj().T @ F @ C
    e = np.asarray(d.mo_energy)
    off = float(np.abs(Fmo - np.diag(np.diag(Fmo)))[:, occ > 0].max())
    de = float(np.abs(np.real(np.diag(Fmo)) - e)[n_neg:n_neg + mol.nelectron + 20].max())
    if off > tol * 100 or de > tol * 100:
        raise SystemExit(f"4c NMR: CATRINA's DHF state is not a solution of PySCF's Dirac-{interaction} Fock operator "
                         f"(max off-diagonal {off:.1e}, energies {de:.1e} Eh); the response would be inconsistent")
    mf.mo_coeff, mf.mo_energy, mf.mo_occ = C, e, occ
    mf.e_tot = float(getattr(d, "e_tot", 0.0) or 0.0)
    mf.converged = True
    return mf, {"fock_offdiagonal": off, "orbital_energy_difference": de}


def shielding(mol, d, gauge="giao", nuclei=None):
    """--nmr with --method dhf: shielding tensors (ppm) of CATRINA's DHF state. Refuses what PySCF's response
    does not include."""
    inter = getattr(d, "interaction", "coulomb")
    if inter != "coulomb":
        raise SystemExit("4c NMR shielding: Dirac-Coulomb only. The Gaunt/Breit terms of the London (GIAO) and "
                         "magnetically balanced first-order Fock matrix need LS-SL integrals with the field "
                         "derivative that libcint does not provide; the common-gauge RKB correction that can be "
                         "formed (catrina.nmr4c.shielding_with_breit, verified by finite fields) is not converged in "
                         "practical bases (Ne: +0.05, -0.27, +0.10, +0.14 ppm for cc-pVDZ, cc-pVTZ, unc-cc-pVDZ, "
                         "unc-cc-pVTZ), so it is not offered as a result")
    if getattr(d, "nuclear_model", None) is not None:
        raise SystemExit("4c NMR shielding: Gaussian or point nuclei only (Fermi/QED potentials are not in the "
                         "magnetic integrals)")
    if getattr(d, "ssss_approx", "full") != "full":
        raise SystemExit("4c NMR shielding needs the full (SS|SS) integrals (--ssss full)")
    if mol.nelectron % 2:
        raise SystemExit("4c NMR shielding: closed shells only (an odd number of electrons has a Kramers-doublet "
                         "ground state; the shielding then belongs with the EPR parameters)")
    xc = getattr(d, "xc", None)
    if xc:
        if gauge != "giao":
            raise SystemExit("4c DKS NMR shielding: London orbitals (GIAO) only")
        from catrina import nmr4c_dks as DK
        mf, chk = _pyscf_dhf_from(mol, d, tol=1e-5, xc=xc, grid_level=getattr(getattr(d, "grids", None), "level", None))
        mf.collinear = "mcol"           # multicollinear kernel: the response magnetization in every direction
        t = np.asarray(DK.DKSNMR(mf).shielding())
        if nuclei is not None:
            t = t[list(nuclei)]
        chk["kernel"] = "multicollinear (mcfun)"
        return t, chk
    mf, chk = _pyscf_dhf_from(mol, d)
    t = shielding_pyscf(mf, gauge, nuclei)
    return t, chk


def _cg_rkb(mf, nuc):
    """Common-gauge (origin at nucleus nuc), restricted-kinetic-balance shielding tensor (ppm) of nucleus nuc from
    the coupled response of PySCF's DHF object mf. The first-order Fock matrix of a common-gauge RKB field has no
    two-electron part, so the Gaunt/Breit terms of mf enter only through the response kernel (mf.get_veff); PySCF's
    make_h10rkb is called without with_gaunt (its branch for that only prints a message, and with a common origin
    there is nothing to add)."""
    from pyscf.prop.nmr import dhf as N
    orig = N.make_h10rkb
    try:
        N.make_h10rkb = lambda mol, dm0, gauge_orig=None, with_gaunt=False, verbose=0: orig(mol, dm0, gauge_orig,
                                                                                            False, verbose)
        m = N.NMR(mf)
        m.mb, m.verbose, m.conv_tol = "RKB", 0, 1e-10
        m.gauge_orig = tuple(float(x) for x in mf.mol.atom_coord(nuc))
        m.shielding_nuc = [nuc]
        return np.asarray(m.kernel())[0]
    finally:
        N.make_h10rkb = orig


def shielding_with_breit(mol, d, interaction, nuclei=None):
    """Shielding tensors (ppm) of a Dirac-Coulomb-Gaunt or Dirac-Coulomb-Breit state:

        sigma = sigma_DC(GIAO, RMB) + [sigma_DCG(cg, RKB) - sigma_DC(cg, RKB)],

    the Gaunt/Breit correction from the coupled response with the common gauge origin at each nucleus (restricted
    kinetic balance, where the field perturbation is a one-electron operator and the magnetic two-electron
    interaction enters through the response kernel, self-consistently), added to the London-orbital Dirac-Coulomb
    value. The DC state is a separate PySCF DHF calculation; the DCG/DCB state is CATRINA's (checked to solve
    PySCF's Gaunt/Breit Fock operator). Verified against finite nuclear-moment fields on Kramers-unrestricted DHF:
    the Gaunt correction of Ne/cc-pVDZ is +0.0501 ppm both ways, the Breit one +0.0734.
    EXPERIMENTAL, NOT A RESULT: common-gauge RKB shieldings converge very slowly with the basis (Ne Dirac-Coulomb:
    755.6, 560.5, 394.3, 442.7 ppm for cc-pVDZ, cc-pVTZ, unc-cc-pVDZ, unc-cc-pVTZ against 555-566 ppm with London
    orbitals and RMB), and the correction is not converged either (+0.050, -0.274, +0.096, +0.137 ppm);
    catrina-scf refuses Gaunt/Breit NMR for that reason."""
    from pyscf import scf
    mfg, chk = _pyscf_dhf_from(mol, d, interaction=interaction)
    mf0 = scf.DHF(mol)
    mf0.verbose, mf0.conv_tol, mf0.with_ssss = 0, 1e-11, True
    mf0.kernel()
    if not mf0.converged:
        raise SystemExit("4c NMR with Gaunt/Breit: the Dirac-Coulomb reference did not converge")
    nuc = list(range(mol.natm)) if nuclei is None else list(nuclei)
    giao = shielding_pyscf(mf0, "giao", nuc)
    corr = np.array([_cg_rkb(mfg, a) - _cg_rkb(mf0, a) for a in nuc])
    chk.update({"interaction": interaction, "dirac_coulomb_giao_isotropic": [float(np.trace(x) / 3) for x in giao],
                "breit_correction_isotropic": [float(np.trace(x) / 3) for x in corr],
                "breit_correction_gauge": "common origin at each nucleus, RKB, coupled"})
    return giao + corr, chk


# ----------------------------------------------------------------------------------- 4c induced current density
_SIG = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)


def _sigma_dot(v, phi):
    """(sigma . v) phi for 2-spinor fields: v (3, ng), phi (2, ng, n) -> (2, ng, n)."""
    M = np.einsum("kab,kg->abg", _SIG, v)
    return np.einsum("abg,bgn->agn", M, phi)


def current_density(mf, coords, gauge_origin=(0.0, 0.0, 0.0), mo10=None, parts=False, block=20000):
    """First-order magnetically induced (probability) current density j^(k)(r) = d j / d B_k of a closed-shell
    four-component DHF state in the restricted-magnetic-balance basis, with a common gauge origin or London
    orbitals (gauge_origin='giao').

    j = c psi^dagger alpha psi = 2 c Re(psi_L^dagger sigma psi_S); the operator does not depend on the field, so
    j^(k) comes from the first-order spinors alone: the coupled-perturbed coefficients (PySCF's mo10, positive-
    and negative-energy virtuals) and the field dependence of the basis. Common origin O:
        chi_S(B) = (1/2c) sigma.(p + A) chi,  A = B x (r - O)/2,  d chi_S/d B_k = (1/4c) sigma.(e_k x (r - O)) chi.
    London orbitals chi_mu(B) = exp(-(i/2)(B x R_mu).r) chi_mu and their magnetic balance
    (1/2c) sigma.(p + A) chi_mu(B) = exp(...) (1/2c) sigma.(p + B x (r - R_mu)/2) chi_mu give
        d chi_L/d B_k = -(i/2)((e_k x R_mu).r) chi_mu,
        d chi_S/d B_k = -(i/2)((e_k x R_mu).r) (1/2c) sigma.p chi_mu + (1/4c) sigma.(e_k x (r - R_mu)) chi_mu.
    In the nonrelativistic limit the basis terms become the diamagnetic (and London-phase) current and the
    coefficient term the paramagnetic one. Checks (tests): Biot-Savart of this current at each nucleus reproduces
    the 4c shielding tensor (both parts separately with a common origin, the total with GIAO); c -> large gives
    CATRINA's nonrelativistic current; the GIAO current moves with the molecule.
    Returns (3, ngrid, 3) [field component, point, current component]; parts=True returns (total, basis, coeff)."""
    from pyscf import lib
    from pyscf.prop.nmr import dhf as N
    mol = mf.mol
    c = lib.param.LIGHT_SPEED
    giao = isinstance(gauge_origin, str)
    O = None if giao else np.asarray(gauge_origin, float)
    n2c = mol.nao_2c()
    C = np.asarray(mf.mo_coeff)
    occ = np.asarray(mf.mo_occ) > 0
    Co = C[:, occ]
    if mo10 is None:
        m = N.NMR(mf)
        m.verbose = 0
        m.gauge_orig = None if giao else tuple(O)
        mo10 = m.solve_mo1()[0]
    dCo = np.einsum("pq,kqi->kpi", C, np.asarray(mo10))        # (3, n4c, nocc)
    if giao:
        loc = mol.ao_loc_2c()
        Rmu = np.zeros((n2c, 3))
        for sh in range(mol.nbas):
            Rmu[loc[sh]:loc[sh + 1]] = mol.bas_coord(sh)
    coords = np.asarray(coords, float)
    jb = np.zeros((3, len(coords), 3))
    jc = np.zeros((3, len(coords), 3))
    for g0 in range(0, len(coords), block):
        P = coords[g0:g0 + block]
        L = mol.eval_gto("GTOval_spinor", P)                    # (2, ng, n2c)
        S = mol.eval_gto("GTOval_sp_spinor", P)
        psiL = np.einsum("agm,mi->agi", L, Co[:n2c])
        psiS = np.einsum("agm,mi->agi", S, Co[n2c:]) * (0.5 / c)
        for k in range(3):
            ek = np.zeros(3)
            ek[k] = 1.0
            if giao:
                ph = P @ np.cross(ek[None, :], Rmu).T           # (ng, n2c): (e_k x R_mu).r
                dL = -0.5j * L * ph[None]
                dS = -0.5j * S * ph[None] * (0.5 / c)
                # sigma.(e_k x (r - R_mu)) chi_mu = sigma.(e_k x r) chi_mu - sigma.(e_k x R_mu) chi_mu
                vr = np.cross(ek[:, None], P.T, axis=0)
                t_r = _sigma_dot(vr, L)
                exR = np.cross(ek[None, :], Rmu)                 # (n2c, 3)
                M = np.einsum("kab,mk->abm", _SIG, exR)
                t_R = np.einsum("abm,bgm->agm", M, L)
                dS = dS + (0.25 / c) * (t_r - t_R)
                dpsiL_b = np.einsum("agm,mi->agi", dL, Co[:n2c])
                dpsiS_b = np.einsum("agm,mi->agi", dS, Co[n2c:])
            else:
                v = np.cross(ek[:, None], (P - O).T, axis=0)    # e_k x (r - O)
                dpsiL_b = None
                dpsiS_b = _sigma_dot(v, np.einsum("agm,mi->agi", L, Co[n2c:])) * (0.25 / c)
            dpsiL_c = np.einsum("agm,mi->agi", L, dCo[k, :n2c])
            dpsiS_c = np.einsum("agm,mi->agi", S, dCo[k, n2c:]) * (0.5 / c)
            for q in range(3):
                sq = _SIG[q]
                sS = np.einsum("ab,bgi->agi", sq, psiS)
                tb = np.einsum("agi,agi->g", psiL.conj(), np.einsum("ab,bgi->agi", sq, dpsiS_b))
                if dpsiL_b is not None:
                    tb = tb + np.einsum("agi,agi->g", dpsiL_b.conj(), sS)
                jb[k, g0:g0 + block, q] = 2 * c * np.real(tb)
                t1 = np.einsum("agi,agi->g", dpsiL_c.conj(), sS)
                t2 = np.einsum("agi,agi->g", psiL.conj(), np.einsum("ab,bgi->agi", sq, dpsiS_c))
                jc[k, g0:g0 + block, q] = 2 * c * np.real(t1 + t2)
    return (jb + jc, jb, jc) if parts else jb + jc


def biot_savart(j, coords, weights, R):
    """sigma_km (ppm) = alpha^2 int [(r - R) x j^(k)]_m / |r - R|^3 dr on a quadrature grid."""
    from pyscf.data import nist
    d = np.asarray(coords) - np.asarray(R)[None, :]
    r3 = np.linalg.norm(d, axis=1) ** 3
    out = np.zeros((3, 3))
    for k in range(3):
        cr = np.cross(d, j[k])
        out[k] = np.einsum("g,gm->m", weights / np.maximum(r3, 1e-30), cr)
    return out * nist.ALPHA ** 2 * 1e6


class DiracCurrentDensity:
    """J(r)[gamma, tau] = d j_gamma / d B_tau of a closed-shell 4c DHF state (RMB, London orbitals); the same
    interface as catrina.currents.CurrentDensity (plane maps, cubes, ring currents)."""

    label = "four-component DHF (Dirac-Coulomb), RMB London orbitals, spin-orbit coupling included"

    def __init__(self, mf):
        from pyscf.prop.nmr import dhf as N
        self.mf = mf
        m = N.NMR(mf)
        m.verbose = 0
        m.gauge_orig = None
        self.mo10 = m.solve_mo1()[0]

    def tensor(self, P, block=4000):
        J = current_density(self.mf, np.asarray(P, float).reshape(-1, 3), "giao", self.mo10, block=block)
        return np.transpose(J, (1, 2, 0))           # (p, gamma, tau)


def dirac_current(mol, d):
    """catrina-scf --method dhf --current-density: refusals as for shielding()."""
    if getattr(d, "interaction", "coulomb") != "coulomb" or \
            getattr(d, "nuclear_model", None) is not None or getattr(d, "ssss_approx", "full") != "full" or \
            mol.nelectron % 2:
        raise SystemExit("4c current density: closed-shell Dirac-Coulomb DHF or DKS with full (SS|SS), point or "
                         "Gaussian nuclei (no Gaunt/Breit, QED potentials or open shells)")
    xc = getattr(d, "xc", None)
    mf, chk = (_pyscf_dhf_from(mol, d, tol=1e-5, xc=xc, grid_level=getattr(getattr(d, "grids", None), "level", None))
               if xc else _pyscf_dhf_from(mol, d))
    if xc:
        from catrina.nmr4c_dks import DKSCurrentDensity
        J = DKSCurrentDensity(mf)
        J.consistency = chk
        return J
    J = DiracCurrentDensity(mf)
    J.consistency = chk
    return J
