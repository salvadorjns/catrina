"""Two-component (X2C) NMR shielding by finite fields, common gauge origin.

The one-electron Dirac matrix in the restricted-magnetic-balance basis is built at finite external field B and
nuclear magnetic moment mu (PySCF's integrals, common gauge origin O):
    h(B, mu) = h0 + sum_b B_b h10_b + sum_m mu_m h01_m + sum_bm B_b mu_m h11_bm,   S(B) = S0 + sum_b B_b s10_b,
(h10, s10: magnetic balance of the field; h01: the nuclear dipole; h11: the bilinear magnetic-balance term, as in
pyscf.prop.nmr.dhf). At every field point it is decoupled exactly (X2C: X from its positive-energy solutions,
renormalization R), so the two-component Hamiltonian carries the field and the nuclear moment through X(B, mu)
and R(B, mu) to all orders (the picture change of the magnetic operators is included, which the field-free
decoupling would miss). Electrons interact by the nonrelativistic Coulomb operator on the large-component basis
(X2C-1e; field-independent with a common origin). The shielding is the mixed derivative
    sigma_bm = d2E / dB_b dmu_m   (central differences; terms of order B^2 or mu^2 cancel exactly)
of the self-consistent two-component (Kramers-unrestricted) energy, in ppm with alpha^2 1e6.

For one electron X2C is exact, so the finite-field X2C shielding equals the four-component one-electron shielding
in the same basis (test); the four-component finite-field shielding of non-interacting electrons equals PySCF's
analytic response (test), which fixes the operators and signs.

The nuclear dipole couples strongly near the nucleus, so its finite step is 100 times smaller than the field's;
with equal steps the self-consistent energy is not bilinear and the result was 0.17 ppm off (found by comparing with
frozen orbitals). Checks: X2C = 4c analytic DHF (PySCF) to 0.009 ppm (F) and 0.05 ppm (Cl) at c = 1e3, the
difference scaling as 1/c^2 (x54 and x51 from c = 137 to 1e3); at the true c X2C-1e gives 94-130 % of the 4c
relativistic shift (HF 1.31 against 1.01 ppm, HCl 34.7 against 32.8 ppm), the rest being the two-electron
spin-orbit and picture-change terms that X2C-1e omits. Finite fields cannot check c -> infinity beyond c ~ 1e3
(the eigenvalues carry an absolute error ~ eps * 2c^2).
"""
from __future__ import annotations

import numpy as np


def magnetic_matrices(mol, nucleus, origin):
    """h0, S0 and the first-order matrices (RMB) of the 4c one-electron problem; origin=None: London orbitals
    (GIAO spinors, PySCF's integrals of pyscf.prop.nmr.dhf: make_h10giao + make_h10rmb one-electron parts,
    make_s10, dia)."""
    from pyscf import lib, scf
    from pyscf.prop.nmr import dhf as N
    c = lib.param.LIGHT_SPEED
    n2c = mol.nao_2c()
    n4c = 2 * n2c
    mf = scf.DHF(mol)
    h0 = mf.get_hcore()
    S0 = mf.get_ovlp()
    if origin is None:
        t1 = mol.intor("int1e_giao_sa10sp_spinor", 3)
        v1 = mol.intor("int1e_giao_sa10nucsp_spinor", 3)
        tg = mol.intor("int1e_spgsp_spinor", 3)
        vg = mol.intor("int1e_gnuc_spinor", 3)
        wg = mol.intor("int1e_spgnucsp_spinor", 3)
        s10 = N.make_s10(mol, None, "RMB")
        with mol.with_rinv_origin(mol.atom_coord(nucleus)):
            t01 = mol.intor("int1e_sa01sp_spinor", 3)
            t11 = mol.intor("int1e_giao_sa10sa01_spinor", 9) + mol.intor("int1e_spgsa01_spinor", 9)
        h10 = np.zeros((3, n4c, n4c), complex)
        for i in range(3):
            t1cc = t1[i] + t1[i].conj().T
            h10[i, :n2c, n2c:] += t1cc * .5 + tg[i].conj().T * .5
            h10[i, n2c:, :n2c] += t1cc * .5 + tg[i] * .5
            h10[i, :n2c, :n2c] += vg[i]
            h10[i, n2c:, n2c:] += -t1cc * .5 + (v1[i] + v1[i].conj().T) * (.25 / c ** 2) + wg[i] * (.25 / c ** 2) \
                - tg[i] * .5
        h01 = np.zeros((3, n4c, n4c), complex)
        for m in range(3):
            h01[m, :n2c, n2c:] = .5 * t01[m]
            h01[m, n2c:, :n2c] = .5 * t01[m].conj().T
        h11 = np.zeros((3, 3, n4c, n4c), complex)
        for i in range(9):
            h11[i // 3, i % 3, n2c:, :n2c] = t11[i] * .5
            h11[i // 3, i % 3, :n2c, n2c:] = t11[i].conj().T * .5
        return h0, S0, h10, s10, h01, h11
    with mol.with_common_origin(origin):
        t1 = mol.intor("int1e_cg_sa10sp_spinor", 3)
        v1 = mol.intor("int1e_cg_sa10nucsp_spinor", 3)
        s10 = N.make_s10(mol, origin, "RMB")
        with mol.with_rinv_origin(mol.atom_coord(nucleus)):
            t01 = mol.intor("int1e_sa01sp_spinor", 3)
            t11 = mol.intor("int1e_cg_sa10sa01_spinor", 9)
    h10 = np.zeros((3, n4c, n4c), complex)
    for i in range(3):
        t1cc = t1[i] + t1[i].conj().T
        h10[i, :n2c, n2c:] += t1cc * .5
        h10[i, n2c:, :n2c] += t1cc * .5
        h10[i, n2c:, n2c:] += -t1cc * .5 + (v1[i] + v1[i].conj().T) * (.25 / c ** 2)
    h01 = np.zeros((3, n4c, n4c), complex)
    for m in range(3):
        h01[m, :n2c, n2c:] = .5 * t01[m]
        h01[m, n2c:, :n2c] = .5 * t01[m].conj().T
    h11 = np.zeros((3, 3, n4c, n4c), complex)
    for i in range(9):
        h11[i // 3, i % 3, n2c:, :n2c] = t11[i] * .5
        h11[i // 3, i % 3, :n2c, n2c:] = t11[i].conj().T * .5
    return h0, S0, h10, s10, h01, h11


def x2c_decouple(h, S, n2c):
    """Exact decoupling of a 4c one-electron matrix pair: the 2c Hamiltonian in the metric S_LL."""
    from scipy.linalg import eigh
    from pyscf import lib
    # small-component functions scaled by 2c (S_SS = 2T instead of T/(2c^2)): the same eigenvalues and X2C
    # Hamiltonian, without the ill-conditioning that grows with c
    d = np.concatenate([np.ones(n2c), np.full(n2c, 2.0 * lib.param.LIGHT_SPEED)])
    h = h * d[:, None] * d[None, :]
    S = S * d[:, None] * d[None, :]
    e, C = eigh(h, S)
    Cp = C[:, n2c:]                                      # positive-energy solutions
    X = Cp[n2c:] @ np.linalg.inv(Cp[:n2c])
    SLL, SSS = S[:n2c, :n2c], S[n2c:, n2c:]
    St = SLL + X.conj().T @ SSS @ X
    w, U = np.linalg.eigh(SLL)
    Sm = U @ np.diag(w ** -0.5) @ U.conj().T
    Sp = U @ np.diag(w ** 0.5) @ U.conj().T
    M = Sm @ St @ Sm
    wm, Um = np.linalg.eigh(0.5 * (M + M.conj().T))
    R = Sm @ (Um @ np.diag(wm ** -0.5) @ Um.conj().T) @ Sp
    L = h[:n2c, :n2c] + h[:n2c, n2c:] @ X + X.conj().T @ h[n2c:, :n2c] + X.conj().T @ h[n2c:, n2c:] @ X
    return R.conj().T @ L @ R, e[n2c:]


def _field(mats, B, mu):
    h0, S0, h10, s10, h01, h11 = mats
    h = h0 + np.einsum("b,bij->ij", B, h10) + np.einsum("m,mij->ij", mu, h01) + \
        np.einsum("b,m,bmij->ij", B, mu, h11)
    S = S0 + np.einsum("b,bij->ij", B, s10)
    return 0.5 * (h + h.conj().T), 0.5 * (S + S.conj().T)


def _giao_g1(mol, D):
    """First-order (London) two-electron Fock matrices of the two-component Coulomb interaction (large-component
    spinor basis, X2C-1e) for a density D: g(B) = g + B (A_pqrs + A_rspq), A = int2e_g1_spinor (the field
    derivative of the bra pair), all four contractions. PySCF's CPHF contraction (_call_giao_vhf1) keeps only
    the bra-pair terms, enough at the field-free density; at a finite field and finite moment the density carries
    a current and the ket-pair terms enter the mixed derivative (without them sigma_xx of F in HF came out at
    4.6e5 ppm)."""
    from pyscf import lib
    from pyscf.scf import _vhf
    Dc = np.ascontiguousarray(D)
    # anti-Hermitian bra pair, Hermitian ket pair ('a4ij'): 2.5 times faster than no symmetry, the same numbers
    vx = _vhf.rdirect_mapdm("int2e_g1_spinor", "a4ij", ("lk->s2ij", "ji->s2kl", "jk->s1il", "li->s1kj"), Dc, 3,
                            mol._atm, mol._bas, mol._env)
    J = np.array([lib.hermi_triu(np.array(vx[0][k]), 1) + lib.hermi_triu(np.array(vx[1][k]), 1) for k in range(3)])
    K = vx[2] + vx[3]
    return J - K


def london_mp2(mol, C, e, nocc, B, frozen=0, max_block_mb=None):
    """MP2 correlation energy of two-component spinors at a finite field with London spinors: the
    antisymmetrized (ia|jb) from the two-electron integrals linearized in B,
        (pq|rs)(B) = (pq|rs) + sum_k B_k (A^k_pqrs + A^k_rspq),   A = int2e_g1_spinor,
    transformed in batches of shells of the first index (memory budget); E2 = 1/4 sum |<ij||ab>|^2 / D."""
    from catrina.nmr_london_fd import _transform
    ao_loc = mol.ao_loc_2c()
    Co, Cv = C[:, frozen:nocc], C[:, nocc:]
    eo, ev = e[frozen:nocc], e[nocc:]
    mb = None if max_block_mb is None else 0.5 * max_block_mb
    g = _transform(mol, "int2e_spinor", None, Co, Cv, Co, Cv, ao_loc, max_block_mb=mb)
    for k in range(3):
        if B[k] != 0:
            a = _transform(mol, "int2e_g1_spinor", k, Co, Cv, Co, Cv, ao_loc, max_block_mb=mb)
            g = g + B[k] * (a + a.transpose(2, 3, 0, 1))
    t = g - g.transpose(0, 3, 2, 1)                                   # <ij||ab> = (ia|jb) - (ib|ja)
    d = eo[:, None, None, None] - ev[None, :, None, None] + eo[None, None, :, None] - ev[None, None, None, :]
    return float(0.25 * np.real(np.sum(t * t.conj() / d)))


class LondonDF:
    """Density-fitted London two-electron term of the two-component Coulomb interaction:
        A^k_pqrs = sum_P L'^k_P,pq L_P,rs,   L = J^-1/2 (P|pq) (int3c2e_spinor),
        L'^k = -i J^-1/2 (P|pq)'_k (int3c2e_ig1_spinor, the field derivative of the London bra pair),
    the auxiliary functions carrying no London phase (their metric is field-free); J and K of both pair terms
    (A_pqrs + A_rspq) as in _giao_g1. Cost naux n^3 for the direction of the field only, instead of the n^4 of
    int2e_g1_spinor for all three; HF/6-31G: 1e-5 of the largest element (5e-6 relative)."""

    def __init__(self, mol, auxbasis=None):
        import scipy.linalg as sl
        from pyscf import df
        from pyscf.df import addons, incore
        aux = addons.make_auxmol(mol, auxbasis or df.make_auxbasis(mol))
        n = mol.nao_2c()
        c = sl.cholesky(aux.intor("int2c2e_sph", hermi=1), lower=True)

        def fit(a):
            return sl.solve_triangular(c, a.reshape(-1, a.shape[-1]).T, lower=True).reshape(-1, n, n)
        self.L = fit(incore.aux_e2(mol, aux, "int3c2e_spinor", aosym="s1"))
        raw = incore.aux_e2(mol, aux, "int3c2e_ig1_spinor", aosym="s1", comp=3)
        self.Lp = np.array([-1j * fit(raw[k]) for k in range(3)])
        self.naux, self.n = self.L.shape[0], n

    @staticmethod
    def need_mb(mol, auxbasis=None):
        from pyscf import df
        from pyscf.df import addons
        naux = addons.make_auxmol(mol, auxbasis or df.make_auxbasis(mol)).nao_nr()
        return 4 * naux * mol.nao_2c() ** 2 * 16 * 2 / 1e6

    def jk(self, D):
        """Field-free two-component Coulomb J - K from the same fit (exchange from the factor of D): every
        field point then uses the same fitted interaction, so the finite differences stay consistent."""
        L, n = self.L, self.n
        p = L.shape[0]
        Dh = 0.5 * (D + D.conj().T)
        w, U = np.linalg.eigh(Dh)
        keep = np.abs(w) > 1e-12 * max(1.0, np.abs(w).max())
        w, U = w[keep], U[:, keep]
        J = np.einsum("pij,p->ij", L, np.einsum("pkl,lk->p", L, Dh))
        X = (L.reshape(p * n, n) @ U).reshape(p, n, -1)                # (p, i, r)
        X2 = X.transpose(1, 0, 2).reshape(n, -1)
        K = (X2 * np.tile(w, p)) @ X2.conj().T
        return J - K

    def g1(self, D, k):
        L, A, n = self.L, self.Lp[k], self.n
        p = L.shape[0]
        J = np.einsum("pij,p->ij", A, np.einsum("pkl,lk->p", L, D)) + \
            np.einsum("pkl,p->kl", L, np.einsum("pij,ji->p", A, D))
        # exchange from the factor D = U w U^H (rank about N): K1 = sum_P (A_P U) w (L_P U)^H,
        # K2 = sum_P (L_P U) w (A_P^H U)^H (L_P Hermitian); p n^2 r instead of p n^3
        Dh = 0.5 * (D + D.conj().T)
        w, U = np.linalg.eigh(Dh)
        keep = np.abs(w) > 1e-12 * max(1.0, np.abs(w).max())
        w, U = w[keep], U[:, keep]
        r = len(w)

        def flat(M):
            return (M.reshape(p * n, n) @ U).reshape(p, n, r).transpose(1, 0, 2).reshape(n, p * r)
        Y, Xl = flat(A), flat(L)
        Z = flat(np.ascontiguousarray(A.conj().transpose(0, 2, 1)))
        wt = np.tile(w, p)
        K1 = (Y * wt) @ Xl.conj().T
        K2 = (Xl * wt) @ Z.conj().T
        return J - K1 - K2


def _london_two_electron(mol, D, B, dfo=None):
    """sum_k B_k g1_k(D): density-fitted (LondonDF) or exact (_giao_g1)."""
    if dfo is not None:
        return sum(B[k] * dfo.g1(D, k) for k in range(3) if B[k] != 0)
    return np.einsum("k,kij->ij", B, _giao_g1(mol, D))


def _want_df(mol, df):
    if df in (True, False):
        return df
    from catrina import memguard
    try:
        bud = memguard._STATE.get("budget_mb") or memguard.budget_mb()[0] or 2000.0
    except Exception:                                                  # noqa: BLE001
        bud = 2000.0
    return mol.nao_2c() > 60 and LondonDF.need_mb(mol) < 0.5 * bud


def shielding(mol, nucleus, origin=None, step=1e-2, step_mu=None, interacting=True, four_component=False, conv=1e-12, log=None,
              components=None, gauge="nucleus", amf=None, mp2=False, frozen=0, df="auto", hellmann_feynman=None):
    """Shielding tensor (ppm) of one nucleus. four_component=True (non-interacting only) gives the 4c reference by
    the same finite fields. gauge: "nucleus" (common origin at the nucleus, or origin), or "london" (GIAO
    spinors: origin-independent for molecules; the field also enters the two-electron integrals, through
    int2e_g1_spinor). amf: None, "amf" or "eamf": the field-free atomic mean-field picture-change correction
    (catrina.amfx2c) added to every two-component Hamiltonian. mp2: add the MP2 correlation energy of the
    field-dependent spinors at every field point (london_mp2; frozen = number of lowest spinors kept
    uncorrelated); the SCF is then converged tightly, since the MP2 energy is not stationary. df: density-fitted
    London two-electron term (LondonDF; "auto": above 60 spinor functions when it fits in memory).
    hellmann_feynman (default for HF): the SCF energy is variational and the nuclear moment enters only the
    decoupled one-electron matrix, so dE/dmu_l(B) = Tr[D(B) dh2(B)/dmu_l], with dh2/dmu by finite differences of
    the one-electron decoupling (no SCF); sigma_kl = d/dB_k of it, by central differences with Richardson
    extrapolation: 4 SCFs per field direction give all three columns (12 SCFs for the tensor instead of 72)."""
    from pyscf import lib
    from pyscf.data import nist
    if hellmann_feynman is None:
        hellmann_feynman = interacting and not mp2 and not four_component
    if mp2 and not interacting:
        raise ValueError("mp2 needs interacting electrons")
    london = gauge == "london"
    if london:
        origin = None
    else:
        origin = mol.atom_coord(nucleus) if origin is None else np.asarray(origin, float)
    mats = magnetic_matrices(mol, nucleus, origin)
    n2c = mol.nao_2c()
    nel = mol.nelectron
    mf2 = None
    dfo = LondonDF(mol) if (london and interacting and _want_df(mol, df)) else None
    dm_ref = None
    if interacting:
        if four_component:
            raise ValueError("four-component finite fields only for non-interacting electrons here")
        from pyscf.x2c import x2c
        S2 = np.ascontiguousarray(mats[1][:n2c, :n2c])
    dF = None
    if amf:
        from catrina import amfx2c
        _, dF, _ = amfx2c.build(mol, amf, log)

    last = {}

    def energy(B, mu):
        nonlocal dm_ref
        h, S = _field(mats, B, mu)
        if four_component:
            from scipy.linalg import eigh
            from pyscf import lib
            d = np.concatenate([np.ones(n2c), np.full(n2c, 2.0 * lib.param.LIGHT_SPEED)])
            e = eigh(h * d[:, None] * d[None, :], S * d[:, None] * d[None, :], eigvals_only=True)
            return float(np.sum(e[n2c:n2c + nel]))
        h2, e2 = x2c_decouple(h, S, n2c)
        if not interacting:
            return float(np.sum(e2[:nel]))
        mf = x2c.UHF(mol)
        mf.verbose = 0
        mf.conv_tol = conv
        if mp2 or hellmann_feynman:
            mf.conv_tol_grad = 1e-9          # both use the density (the MP2 energy and Tr D dh/dmu are not stationary)
        if dF is not None:
            h2 = h2 + dF
        h2 = np.ascontiguousarray(h2)
        S2b = np.ascontiguousarray(S[:n2c, :n2c]) if london else S2
        mf.get_hcore = lambda *a, **k: h2
        mf.get_ovlp = lambda *a, **k: S2b
        if dfo is not None:
            def get_veff(mol_=None, dm=None, *a, **k):
                # density-fitted J - K at every field point (the same fit everywhere), plus the London term
                v = dfo.jk(dm)
                return v + _london_two_electron(mol, dm, B, dfo) if np.any(B) else v
            mf.get_veff = get_veff
        elif london and np.any(B):
            veff0 = mf.get_veff

            def get_veff(mol_=None, dm=None, *a, **k):
                # full rebuild (no incremental dm_last / vhf_last: the field term would be added again every cycle)
                v = veff0(mol_ if mol_ is not None else mol, dm)
                return v + _london_two_electron(mol, dm, B, dfo)
            mf.get_veff = get_veff
        mf.kernel(dm0=dm_ref)
        last["D"] = mf.make_rdm1()
        if dm_ref is None:
            dm_ref = last["D"]
        e = float(mf.e_tot)
        if dF is not None:
            e -= float(0.5 * np.real(np.einsum("ij,ji->", dF, mf.make_rdm1())))
        if mp2:
            e += london_mp2(mol, mf.mo_coeff, mf.mo_energy, nel, B if london else np.zeros(3), frozen)
        return e
    if interacting:
        energy(np.zeros(3), np.zeros(3))

    # the nuclear dipole couples strongly near the nucleus (occupied-virtual elements ~40 au per unit mu): its
    # step must be much smaller than the field's for the self-consistent energy to stay bilinear
    step_m = (step if not interacting else 1e-2 * step) if step_mu is None else step_mu

    def mixed(b, m, hh):
        hm = hh * step_m / step
        v = 0.0
        for sb, sm in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            B = np.zeros(3)
            mu = np.zeros(3)
            B[b], mu[m] = sb * hh, sm * hm
            v += sb * sm * energy(B, mu)
        return v / (4 * hh * hm)
    sig = np.zeros((3, 3))
    if hellmann_feynman:
        def dEdmu(B):
            energy(B, np.zeros(3))
            D = last["D"]
            g = np.zeros(3)
            for m in range(3):
                e = np.zeros(3)
                e[m] = step_m
                hp, _ = x2c_decouple(*_field(mats, B, e), n2c)
                hm, _ = x2c_decouple(*_field(mats, B, -e), n2c)
                g[m] = float(np.real(np.einsum("ij,ji->", D, (hp - hm) / (2 * step_m))))
            return g

        def col(b, hh):
            e = np.zeros(3)
            e[b] = hh
            return (dEdmu(e) - dEdmu(-e)) / (2 * hh)
        for b in range(3):
            if components is not None and not any(c[0] == b for c in components):
                continue
            sig[b] = (4 * col(b, step / 2) - col(b, step)) / 3
            if log:
                log("  sigma[" + "xyz"[b] + "*] = " + " ".join(f"{x * nist.ALPHA ** 2 * 1e6:.4f}" for x in sig[b]) + " ppm")
        return sig * nist.ALPHA ** 2 * 1e6
    for b in range(3):
        for m in range(3):
            if components is not None and (b, m) not in components:
                continue
            # Richardson: the central mixed difference has an O(h^2) error; (4 s(h/2) - s(h)) / 3 removes it
            sig[b, m] = (4 * mixed(b, m, step / 2) - mixed(b, m, step)) / 3
            if log:
                log(f"  sigma[{'xyz'[b]}{'xyz'[m]}] = {sig[b, m] * nist.ALPHA ** 2 * 1e6:.4f} ppm")
    return sig * nist.ALPHA ** 2 * 1e6


# ---------------------------------------------------------------------------------------------- open shells
class OpenShellX2C:
    """Kramers-unrestricted X2C-1e (optionally with the amfX2C/eamfX2C correction) in London spinors at finite
    field B and nuclear moment mu, with an optional pin of the magnetization (penalty 1/2 Lambda sum_(a perp u)
    <sigma_a>^2, zero at the field-free state polarized along u; catrina.dirac_london_fd does the same in four
    components). The spin operator is the large-component sigma (int1e_sigma_spinor): the pin only has to hold
    the orientation, and it vanishes at the solution, so its picture change does not enter the energies."""

    def __init__(self, mol, nucleus, amf=None, conv=1e-11, log=None, df="auto"):
        from pyscf.x2c import x2c
        self.dfo = LondonDF(mol) if _want_df(mol, df) else None
        self.mol, self.nucleus, self.conv = mol, nucleus, conv
        self.n2c, self.nel = mol.nao_2c(), mol.nelectron
        self.mats = magnetic_matrices(mol, nucleus, None)
        self.sigma = mol.intor("int1e_sigma_spinor")
        self._mf = x2c.UHF(mol)
        self.dF = None
        if amf:
            from catrina import amfx2c
            _, self.dF, _ = amfx2c.build(mol, amf, log)

    def hamiltonian(self, B, mu):
        n2c = self.n2c
        h, S = _field(self.mats, B, mu)
        h2, _ = x2c_decouple(h, S, n2c)
        if self.dF is not None:
            h2 = h2 + self.dF
        return np.ascontiguousarray(h2), np.ascontiguousarray(S[:n2c, :n2c])

    def guess(self, axis=2):
        """Non-relativistic UHF density with the spin along axis (0, 1, 2 for x, y, z, or a direction vector),
        in the spinor basis."""
        from pyscf import scf
        mol = self.mol
        mf = scf.UHF(mol)
        mf.verbose = 0
        mf.kernel()
        da, db = mf.make_rdm1()
        nao = mol.nao_nr()
        Dg = np.zeros((2 * nao, 2 * nao), complex)
        Dg[:nao, :nao], Dg[nao:, nao:] = da, db
        tgt = np.eye(3)[axis] if np.ndim(axis) == 0 else np.asarray(axis, float) / np.linalg.norm(axis)
        if not np.allclose(tgt, [0, 0, 1]):
            from catrina.dirac_ukb import PAULI as P
            import math
            n = np.cross([0, 0, 1.0], tgt)
            if np.linalg.norm(n) < 1e-12:
                n = np.array([1.0, 0, 0])
            n /= np.linalg.norm(n)
            ang = math.acos(max(-1.0, min(1.0, float(tgt[2]))))
            u = math.cos(ang / 2) * np.eye(2) - 1j * math.sin(ang / 2) * np.einsum("k,kab->ab", n, P)
            U = np.kron(u, np.eye(nao))
            Dg = U @ Dg @ U.conj().T
        ca, cb = mol.sph2spinor_coeff()
        T = np.vstack([ca, cb])
        return T.conj().T @ Dg @ T

    def dEdmu(self, B, D, h=1e-4):
        """Hellmann-Feynman derivative Tr[D dh2(B)/dmu_l] (the moment enters only the decoupled one-electron
        matrix; the pin does not depend on it)."""
        g = np.zeros(3)
        for m in range(3):
            e = np.zeros(3)
            e[m] = h
            hp, _ = self.hamiltonian(B, e)
            hm, _ = self.hamiltonian(B, -e)
            g[m] = float(np.real(np.einsum("ij,ji->", D, (hp - hm) / (2 * h))))
        return g

    def _perp_ops(self, u):
        """sigma . e for two unit vectors e perpendicular to u."""
        u = np.asarray(u, float) / np.linalg.norm(u)
        t = np.eye(3)[int(np.argmin(np.abs(u)))]
        e1 = np.cross(u, t)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        return [np.einsum("k,kij->ij", e, self.sigma) for e in (e1, e2)]

    def magnetization(self, D):
        return np.real([np.einsum("ij,ji->", D, s) for s in self.sigma])

    def scf(self, B=np.zeros(3), mu=np.zeros(3), dm0=None, pin=None, max_cycle=300, mp2=False, frozen=0):
        """Returns (E, D); with mp2 the energy includes the MP2 correlation energy of the field-dependent
        spinors, evaluated with the physical Fock matrix (without the pin), semicanonical in the occupied and
        virtual spaces of the pinned solution: the pin's constraint force (of first order in the field) then
        enters only through the non-Brillouin singles, of second order."""
        B, mu = np.asarray(B, float), np.asarray(mu, float)
        h, S = self.hamiltonian(B, mu)
        london = np.any(B)
        w, U = np.linalg.eigh(S)
        keep = w > 1e-9 * w.max()
        X = U[:, keep] / np.sqrt(w[keep])
        nel = self.nel
        if pin is not None:
            u, lam = np.asarray(pin[0], float), float(pin[1])
            perp = self._perp_ops(u)

        def occupy(F):
            e, V = np.linalg.eigh(X.conj().T @ F @ X)
            C = X @ V[:, :nel]
            return C @ C.conj().T

        def fock(D):
            if self.dfo is not None:
                G = self.dfo.jk(D)
            else:
                vj, vk = self._mf.get_jk(self.mol, D, hermi=1)
                G = vj - vk
            if london:
                G = G + _london_two_electron(self.mol, D, B, self.dfo)
            F = h + G
            E = float(np.real(np.einsum("ij,ji->", D, h) + 0.5 * np.einsum("ij,ji->", D, G)))
            if pin is not None:
                for Sa in perp:
                    sa = float(np.real(np.einsum("ij,ji->", D, Sa)))
                    F = F + lam * sa * Sa
                    E += 0.5 * lam * sa * sa
            return F, E + float(self.mol.energy_nuc())
        D = occupy(h) if dm0 is None else dm0
        fs, es, E_old = [], [], None
        for _ in range(max_cycle):
            F, E = fock(D)
            err = X.conj().T @ (F @ D @ S - S @ D @ F) @ X
            if E_old is not None and abs(E - E_old) < self.conv and np.abs(err).max() < (1e-10 if mp2 else 1e-8):
                break
            fs.append(F)
            es.append(err)
            if len(fs) > 10:
                fs.pop(0)
                es.pop(0)
            nd = len(fs)
            M = -np.ones((nd + 1, nd + 1))
            M[nd, nd] = 0
            for i in range(nd):
                for j in range(nd):
                    M[i, j] = np.real(np.vdot(es[i], es[j]))
            rhs = np.zeros(nd + 1)
            rhs[nd] = -1
            try:
                cv = np.linalg.solve(M, rhs)[:nd]
                Fd = sum(c * f for c, f in zip(cv, fs))
            except np.linalg.LinAlgError:
                Fd = F
            D, E_old = occupy(Fd), E
        else:
            raise RuntimeError(f"open-shell X2C SCF did not converge (dE {abs(E - E_old):.1e})")
        if self.dF is not None:
            E -= float(0.5 * np.real(np.einsum("ij,ji->", self.dF, D)))   # amfX2C: counted once
        if mp2:
            ew, V = np.linalg.eigh(X.conj().T @ F @ X)
            C = X @ V
            Fp = F
            if pin is not None:
                for Sa in perp:
                    sa = float(np.real(np.einsum("ij,ji->", D, Sa)))
                    Fp = Fp - lam * sa * Sa
            Co, Cv = C[:, :nel], C[:, nel:]
            eo, Uo = np.linalg.eigh(Co.conj().T @ Fp @ Co)
            ev, Uv = np.linalg.eigh(Cv.conj().T @ Fp @ Cv)
            Cs = np.hstack([Co @ Uo, Cv @ Uv])
            E += london_mp2(self.mol, Cs, np.concatenate([eo, ev]), nel, B, frozen)
        return E, D


def spin_susceptibility(S, D, kT):
    """chi_uv = -d<S_v>/dh_u of H = S.D.S + h.S at h = 0, thermally averaged over the 2S+1 zero-field levels
    (D in Eh, traceless): the Curie term S(S+1)/(3kT) delta_uv for D = 0, and for a split multiplet the
    Boltzmann populations plus the Van Vleck (field-induced mixing) terms, as in the pNMR theory of Soncini and
    Van den Heuvel (J. Chem. Phys. 138, 021103 (2013)). Evaluated by exact diagonalization and a central
    difference in h (the matrix is (2S+1)-dimensional)."""
    from catrina.zfs_x2c import spin_matrices
    Sm = spin_matrices(S)
    H0 = sum(D[a, c] * Sm[a] @ Sm[c] for a in range(3) for c in range(3))

    def avg(hv):
        e, V = np.linalg.eigh(H0 + sum(hv[k] * Sm[k] for k in range(3)))
        w = np.exp(-(e - e.min()) / kT)
        w /= w.sum()
        return np.array([float(np.real(np.sum(w * np.einsum("in,ij,jn->n", V.conj(), Sm[v], V)))) for v in range(3)])
    h = 1e-4 * kT
    chi = np.zeros((3, 3))
    for u in range(3):
        e = np.zeros(3)
        e[u] = h
        chi[u] = -(avg(e) - avg(-e)) / (2 * h)
    return 0.5 * (chi + chi.T)


def paramagnetic_shielding(mol, nucleus, temperature=298.15, amf=None, b=5e-3, mu=5e-5, pin=100.0, log=None,
                           mp2=False, frozen=0, zfs="casci"):
    """X2C shielding of a doublet (Kramers pair, no zero-field splitting) with London spinors:

        sigma_kl = sigma_orb,kl - (1/kT) sum_u <dH/dB_k>_u <dH/dm_l>_u,

    as catrina.dirac_london_fd.paramagnetic_shielding in four components: three Kramers-unrestricted states
    polarized along x, y, z (the magnetization held by the pin); first derivatives by central finite fields (the
    pin's contribution is of second order); sigma_orb,kk by the mixed finite difference on the state magnetized
    along k, at the pin Lambda and 2 Lambda, extrapolated linearly in 1/Lambda. Returns also g (4 <dH/dB>) and A
    (MHz). The field enters X(B), R(B) and the two-electron integrals (int2e_g1_spinor); amf adds the atomic
    mean-field two-electron spin-orbit and picture-change correction (field-free). At the HF level the
    moment derivatives are Hellmann-Feynman (OpenShellX2C.dEdmu, no SCF): 3 + 18 + 12 SCFs instead of
    3 + 36 + 24. mp2: every energy, hence
    the orbital term, g, A and the Curie term, at the MP2 level (OpenShellX2C.scf(mp2=True)).

    S >= 1: the states are the pinned high-spin KU states (M_S = S along x, y, z), g_ku = 2 <dH/dB_k>_u / S and
    A'_lu = <dH/dm_l>_u / S, and the Curie term becomes sigma_kl = -sum_uv (g_ku/2) chi_uv A'_lv with chi from
    spin_susceptibility over the zero-field-split levels. zfs: "casci" (catrina.zfs_x2c.so_casci_zfs plus the
    ROHF spin-spin term), "meanfield", "none" (Curie law), or a 3x3 tensor in cm-1."""
    from pyscf.data import nist
    from pyscf.data.gyro import get_nuc_g_factor
    if mol.spin < 1:
        raise ValueError("paramagnetic_shielding: open shells (S >= 1/2)")
    log = log or (lambda s: None)
    Sspin = mol.spin / 2
    a2 = nist.ALPHA ** 2
    W = OpenShellX2C(mol, nucleus, amf=amf, log=log)
    states = []
    for k in range(3):
        u = np.eye(3)[k]
        E, D = W.scf(dm0=W.guess(k), pin=(u, pin))
        if mol.spin == 1:
            E, D = W.scf(dm0=D)                                       # free: a Kramers doublet stays along u
        mv = W.magnetization(D)
        log(f"  KU doublet along {'xyz'[k]}: E = {E:.10f}  <sigma> = " + " ".join(f"{x:+.5f}" for x in mv))
        states.append((D, E, mv))
    Mu, Nu = np.zeros((3, 3)), np.zeros((3, 3))
    for j, (D, _, _) in enumerate(states):
        pj = (np.eye(3)[j], pin)
        if not mp2:
            Nu[j] = W.dEdmu(np.zeros(3), D) * a2                      # Hellmann-Feynman: no SCF
        for k in range(3):
            e = np.eye(3)[k]
            Mu[j, k] = (W.scf(B=b * e, dm0=D, pin=pj, mp2=mp2, frozen=frozen)[0] - W.scf(B=-b * e, dm0=D, pin=pj, mp2=mp2, frozen=frozen)[0]) / (2 * b)
            if mp2:
                Nu[j, k] = (W.scf(mu=mu * e, dm0=D, pin=pj, mp2=mp2, frozen=frozen)[0]
                            - W.scf(mu=-mu * e, dm0=D, pin=pj, mp2=mp2, frozen=frozen)[0]) / (2 * mu) * a2
    orb = np.zeros((3, 3))
    orb_lam = np.zeros((2, 3))
    for k in range(3):
        e = np.eye(3)[k]
        D = states[k][0]
        for j, lam in enumerate((pin, 2 * pin)):
            if not mp2:
                gp = W.dEdmu(b * e, W.scf(B=b * e, dm0=D, pin=(e, lam))[1])[k]
                gm = W.dEdmu(-b * e, W.scf(B=-b * e, dm0=D, pin=(e, lam))[1])[k]
                orb_lam[j, k] = (gp - gm) / (2 * b) * a2 * 1e6
                continue
            v = {}
            for sb in (1, -1):
                for sm in (1, -1):
                    v[sb, sm] = W.scf(B=sb * b * e, mu=sm * mu * e, dm0=D, pin=(e, lam), mp2=mp2, frozen=frozen)[0]
            orb_lam[j, k] = (v[1, 1] - v[1, -1] - v[-1, 1] + v[-1, -1]) / (4 * b * mu) * a2 * 1e6
        orb[k, k] = 2 * orb_lam[1, k] - orb_lam[0, k]
        log(f"  sigma_orb[{'xyz'[k]}{'xyz'[k]}] = {orb[k, k]:.4f} ppm (Lambda, 2 Lambda: {orb_lam[0, k]:.4f}, "
            f"{orb_lam[1, k]:.4f})")
    kT = nist.BOLTZMANN * temperature / nist.HARTREE2J
    G = Mu / Sspin                              # G_uk = <dH/dB_k>_u / S = mu_B g_ku  (mu_B = 1/2)
    Ap = Nu / Sspin                             # A'_ul = <dH/dm_l>_u / S
    zinfo = None
    if mol.spin == 1:
        chi = np.eye(3) / (4 * kT)
    else:
        from catrina import zfs_x2c as ZX
        if isinstance(zfs, str) and zfs == "none":
            Dcm = np.zeros((3, 3))
        elif isinstance(zfs, str):
            r = (ZX.so_casci_zfs(mol, amf=amf, log=log) if zfs == "casci" else ZX.spin_orbit_zfs(mol, amf=amf, log=log))
            Dcm = np.asarray(r["tensor_cm1"]) + ZX.spin_spin_tensor(mol)
            zinfo = {"route": zfs, "D_cm1": ZX.D_E(Dcm)[0], "E_cm1": ZX.D_E(Dcm)[1], "tensor_cm1": Dcm.tolist()}
        else:
            Dcm = np.asarray(zfs, float)
        chi = spin_susceptibility(Sspin, Dcm / ZX.CM, kT)
        log(f"  spin susceptibility chi*kT (Curie law {Sspin * (Sspin + 1) / 3:.4f}): " +
            " ".join(f"{x:.4f}" for x in np.diag(chi) * kT))
    curie = -np.einsum("uk,uv,vl->kl", G, chi, Ap) * 1e6
    gN = get_nuc_g_factor(mol.atom_symbol(nucleus))
    mu_N = 0.5 * nist.E_MASS / nist.PROTON_MASS
    A = gN * mu_N * Ap.T * nist.HARTREE2J / nist.PLANCK / 1e6
    total = orb + curie
    return {"orbital": orb, "orbital_at_lambda": orb_lam.tolist(), "temperature_dependent": curie, "total": total,
            "g": 2.0 * G.T, "A_MHz": A, "isotropic_ppm": float(np.trace(total) / 3), "S": Sspin,
            "chi_kT": (chi * kT).tolist(), "zfs": zinfo,
            "E_ku": [e for _, e, _ in states], "magnetization": [list(m) for _, _, m in states],
            "temperature": temperature, "amf": amf, "mp2": mp2}
