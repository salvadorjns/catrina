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


def shielding(mol, nucleus, origin=None, step=1e-2, step_mu=None, interacting=True, four_component=False, conv=1e-12, log=None,
              components=None, gauge="nucleus", amf=None):
    """Shielding tensor (ppm) of one nucleus. four_component=True (non-interacting only) gives the 4c reference by
    the same finite fields. gauge: "nucleus" (common origin at the nucleus, or origin), or "london" (GIAO
    spinors: origin-independent for molecules; the field also enters the two-electron integrals, through
    int2e_g1_spinor). amf: None, "amf" or "eamf": the field-free atomic mean-field picture-change correction
    (catrina.amfx2c) added to every two-component Hamiltonian."""
    from pyscf import lib
    from pyscf.data import nist
    london = gauge == "london"
    if london:
        origin = None
    else:
        origin = mol.atom_coord(nucleus) if origin is None else np.asarray(origin, float)
    mats = magnetic_matrices(mol, nucleus, origin)
    n2c = mol.nao_2c()
    nel = mol.nelectron
    mf2 = None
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
        if dF is not None:
            h2 = h2 + dF
        h2 = np.ascontiguousarray(h2)
        S2b = np.ascontiguousarray(S[:n2c, :n2c]) if london else S2
        mf.get_hcore = lambda *a, **k: h2
        mf.get_ovlp = lambda *a, **k: S2b
        if london and np.any(B):
            veff0 = mf.get_veff

            def get_veff(mol_=None, dm=None, *a, **k):
                # full rebuild (no incremental dm_last / vhf_last: the field term would be added again every cycle)
                v = veff0(mol_ if mol_ is not None else mol, dm)
                g1 = _giao_g1(mol, dm)
                return v + np.einsum("k,kij->ij", B, g1)
            mf.get_veff = get_veff
        mf.kernel(dm0=dm_ref)
        if dm_ref is None:
            dm_ref = mf.make_rdm1()
        e = float(mf.e_tot)
        if dF is not None:
            e -= float(0.5 * np.real(np.einsum("ij,ji->", dF, mf.make_rdm1())))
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
    for b in range(3):
        for m in range(3):
            if components is not None and (b, m) not in components:
                continue
            # Richardson: the central mixed difference has an O(h^2) error; (4 s(h/2) - s(h)) / 3 removes it
            sig[b, m] = (4 * mixed(b, m, step / 2) - mixed(b, m, step)) / 3
            if log:
                log(f"  sigma[{'xyz'[b]}{'xyz'[m]}] = {sig[b, m] * nist.ALPHA ** 2 * 1e6:.4f} ppm")
    return sig * nist.ALPHA ** 2 * 1e6
