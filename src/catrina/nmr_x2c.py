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


# ---------------------------------------------------------------------------------------------- open shells
class OpenShellX2C:
    """Kramers-unrestricted X2C-1e (optionally with the amfX2C/eamfX2C correction) in London spinors at finite
    field B and nuclear moment mu, with an optional pin of the magnetization (penalty 1/2 Lambda sum_(a perp u)
    <sigma_a>^2, zero at the field-free state polarized along u; catrina.dirac_london_fd does the same in four
    components). The spin operator is the large-component sigma (int1e_sigma_spinor): the pin only has to hold
    the orientation, and it vanishes at the solution, so its picture change does not enter the energies."""

    def __init__(self, mol, nucleus, amf=None, conv=1e-11, log=None):
        from pyscf.x2c import x2c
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
        """Non-relativistic UHF density with the spin along axis (x, y or z), in the spinor basis."""
        from pyscf import scf
        mol = self.mol
        mf = scf.UHF(mol)
        mf.verbose = 0
        mf.kernel()
        da, db = mf.make_rdm1()
        nao = mol.nao_nr()
        Dg = np.zeros((2 * nao, 2 * nao), complex)
        Dg[:nao, :nao], Dg[nao:, nao:] = da, db
        if axis != 2:
            from catrina.dirac_ukb import PAULI as P
            import math
            n = [np.array([0, 1.0, 0]), np.array([-1.0, 0, 0])][axis]        # rotate z onto x (about y), y (about -x)
            u = math.cos(math.pi / 4) * np.eye(2) - 1j * math.sin(math.pi / 4) * np.einsum("k,kab->ab", n, P)
            U = np.kron(u, np.eye(nao))
            Dg = U @ Dg @ U.conj().T
        ca, cb = mol.sph2spinor_coeff()
        T = np.vstack([ca, cb])
        return T.conj().T @ Dg @ T

    def magnetization(self, D):
        return np.real([np.einsum("ij,ji->", D, s) for s in self.sigma])

    def scf(self, B=np.zeros(3), mu=np.zeros(3), dm0=None, pin=None, max_cycle=300):
        B, mu = np.asarray(B, float), np.asarray(mu, float)
        h, S = self.hamiltonian(B, mu)
        london = np.any(B)
        w, U = np.linalg.eigh(S)
        keep = w > 1e-9 * w.max()
        X = U[:, keep] / np.sqrt(w[keep])
        nel = self.nel
        if pin is not None:
            u, lam = np.asarray(pin[0], float), float(pin[1])
            perp = [a for a in range(3) if abs(u[a]) < 0.5]

        def occupy(F):
            e, V = np.linalg.eigh(X.conj().T @ F @ X)
            C = X @ V[:, :nel]
            return C @ C.conj().T

        def fock(D):
            vj, vk = self._mf.get_jk(self.mol, D, hermi=1)
            G = vj - vk
            if london:
                G = G + np.einsum("k,kij->ij", B, _giao_g1(self.mol, D))
            F = h + G
            E = float(np.real(np.einsum("ij,ji->", D, h) + 0.5 * np.einsum("ij,ji->", D, G)))
            if pin is not None:
                for a in perp:
                    sa = float(np.real(np.einsum("ij,ji->", D, self.sigma[a])))
                    F = F + lam * sa * self.sigma[a]
                    E += 0.5 * lam * sa * sa
            return F, E + float(self.mol.energy_nuc())
        D = occupy(h) if dm0 is None else dm0
        fs, es, E_old = [], [], None
        for _ in range(max_cycle):
            F, E = fock(D)
            err = X.conj().T @ (F @ D @ S - S @ D @ F) @ X
            if E_old is not None and abs(E - E_old) < self.conv and np.abs(err).max() < 1e-8:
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
        return E, D


def paramagnetic_shielding(mol, nucleus, temperature=298.15, amf=None, b=5e-3, mu=5e-5, pin=100.0, log=None):
    """X2C shielding of a doublet (Kramers pair, no zero-field splitting) with London spinors:

        sigma_kl = sigma_orb,kl - (1/kT) sum_u <dH/dB_k>_u <dH/dm_l>_u,

    as catrina.dirac_london_fd.paramagnetic_shielding in four components: three Kramers-unrestricted states
    polarized along x, y, z (the magnetization held by the pin); first derivatives by central finite fields (the
    pin's contribution is of second order); sigma_orb,kk by the mixed finite difference on the state magnetized
    along k, at the pin Lambda and 2 Lambda, extrapolated linearly in 1/Lambda. Returns also g (4 <dH/dB>) and A
    (MHz). The field enters X(B), R(B) and the two-electron integrals (int2e_g1_spinor); amf adds the atomic
    mean-field two-electron spin-orbit and picture-change correction (field-free)."""
    from pyscf.data import nist
    from pyscf.data.gyro import get_nuc_g_factor
    if mol.nelectron % 2 == 0:
        raise ValueError("paramagnetic_shielding: doublets (odd electron count)")
    log = log or (lambda s: None)
    a2 = nist.ALPHA ** 2
    W = OpenShellX2C(mol, nucleus, amf=amf, log=log)
    states = []
    for k in range(3):
        u = np.eye(3)[k]
        E, D = W.scf(dm0=W.guess(k), pin=(u, pin))
        E, D = W.scf(dm0=D)                                           # free: it stays along u
        mv = W.magnetization(D)
        log(f"  KU doublet along {'xyz'[k]}: E = {E:.10f}  <sigma> = " + " ".join(f"{x:+.5f}" for x in mv))
        states.append((D, E, mv))
    Mu, Nu = np.zeros((3, 3)), np.zeros((3, 3))
    for j, (D, _, _) in enumerate(states):
        pj = (np.eye(3)[j], pin)
        for k in range(3):
            e = np.eye(3)[k]
            Mu[j, k] = (W.scf(B=b * e, dm0=D, pin=pj)[0] - W.scf(B=-b * e, dm0=D, pin=pj)[0]) / (2 * b)
            Nu[j, k] = (W.scf(mu=mu * e, dm0=D, pin=pj)[0] - W.scf(mu=-mu * e, dm0=D, pin=pj)[0]) / (2 * mu) * a2
    orb = np.zeros((3, 3))
    orb_lam = np.zeros((2, 3))
    for k in range(3):
        e = np.eye(3)[k]
        D = states[k][0]
        for j, lam in enumerate((pin, 2 * pin)):
            v = {}
            for sb in (1, -1):
                for sm in (1, -1):
                    v[sb, sm] = W.scf(B=sb * b * e, mu=sm * mu * e, dm0=D, pin=(e, lam))[0]
            orb_lam[j, k] = (v[1, 1] - v[1, -1] - v[-1, 1] + v[-1, -1]) / (4 * b * mu) * a2 * 1e6
        orb[k, k] = 2 * orb_lam[1, k] - orb_lam[0, k]
        log(f"  sigma_orb[{'xyz'[k]}{'xyz'[k]}] = {orb[k, k]:.4f} ppm (Lambda, 2 Lambda: {orb_lam[0, k]:.4f}, "
            f"{orb_lam[1, k]:.4f})")
    kT = nist.BOLTZMANN * temperature / nist.HARTREE2J
    curie = -np.einsum("uk,ul->kl", Mu, Nu) / kT * 1e6
    gN = get_nuc_g_factor(mol.atom_symbol(nucleus))
    mu_N = 0.5 * nist.E_MASS / nist.PROTON_MASS
    A = 2.0 * gN * mu_N * Nu.T * nist.HARTREE2J / nist.PLANCK / 1e6
    total = orb + curie
    return {"orbital": orb, "orbital_at_lambda": orb_lam.tolist(), "temperature_dependent": curie, "total": total,
            "g": 4.0 * Mu.T, "A_MHz": A, "isotropic_ppm": float(np.trace(total) / 3),
            "E_ku": [e for _, e, _ in states], "magnetization": [list(m) for _, _, m in states],
            "temperature": temperature, "amf": amf}
