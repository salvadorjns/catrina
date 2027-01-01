"""London orbitals (GIAO) for the native four-component NMR shielding of molecules, with the Coulomb and the Gaunt
interaction, in the scalar-basis Dirac-Hartree-Fock of catrina.dirac_ukb (UKB or RKB small space).

Every large and small function carries its own London phase, chi_mu(B) = exp(-i/2 (B x (R_mu - O)) . r) chi_mu,
so the results do not depend on the gauge origin O. The shielding is

    sigma_kl = d/dm_l [ dE/dB_k ]_(B=0),

with the magnetic-field derivative analytic (the SCF energy is stationary, so only the explicit derivatives of the
integrals enter, as in a nuclear gradient) and the nuclear-moment derivative by central finite differences of
SCFs with a finite moment m (the basis does not depend on m):

    dE/dB_k = Tr(D h^(B_k)) + sum_pqrs A^(k)_pqrs Gamma_pqrs - Tr(W S^(B_k)),   W = D F D,
    Gamma_pqrs = D_qp D_sr - D_qr D_sp  (4c spin-orbital indices),

    S^(B_k)_pq  = (i/2) [(R_p - R_q) x <p| r |q>]_k                           (large-large and small-small)
    h^(B_k)     = (i/2) (R_p - R_q) x <p| r V |q>     (LL, SS; SS also with -2c^2 S)
                + c (i/2) (R_p - R_q) x <g_p| r sigma.p |h_q> + (c/2) <g_p| [(r - R_q) x sigma]_k |h_q>   (LS)
                + (i/2) (R_p - R_q) x <g_p| r h_m |h_q>                  (the finite moment operator, LS)
    A^(k)_pqrs  = (i/2) [(R_p - R_q) x (p r q|rs)]_k = -i (int2e_ig1)_k  (libcint; -1/2 (R_p - R_q) x (p r q|rs)),
                  over the Coulomb classes (LL|LL), (LL|SS), (SS|LL), (SS|SS) with spin-diagonal densities and the
                  Gaunt classes (LS|LS), (LS|SL), (SL|LS), (SL|SL) with -sum_x sigma_x(1) sigma_x(2).

The r-weighted one-electron integrals come from a "raised" copy of the Cartesian basis: (r - R_mu)_b chi_mu is
exactly the (l+1) Cartesian function of the same shell with the b exponent raised by one (checked against <r> to
2e-16). The two-electron London terms use libcint's int2e_ig1 (its convention was checked against explicit
(p r q|rs) to 2e-16).

Checks (tests/unit/test_dirac_london.py): RKB + London = PySCF's DHF GIAO shielding (mb='RKB'); the energy
evaluator of the two-electron term reproduces Tr(D G(D)) for Coulomb and Gaunt; an atom gives the common-gauge
value; the result does not move with the gauge origin.
"""
from __future__ import annotations

import numpy as np

from catrina.dirac_ukb import EPS, PAULI, DiracUKB

_COMMON = {0: 0.282094791773878143, 1: 0.488602511902919921}    # libcint's s and p normalization factors


def _cart_comps(l):
    return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]


def raised_basis(m):
    """Cartesian molecule m -> (copy with every shell l -> l+1 and no nuclear charges, idx) where idx[b, mu] is the
    AO of the copy that equals (r - R_mu)_b chi_mu."""
    from pyscf import gto
    r = m.copy()
    bas, env = r._bas.copy(), r._env.copy()
    done = set()                 # shells of equal atoms share their coefficients in env: scale each block once
    for ib in range(m.nbas):
        l = m.bas_angular(ib)
        bas[ib, gto.ANG_OF] = l + 1
        p0, npr, nct = bas[ib, gto.PTR_COEFF], bas[ib, gto.NPRIM_OF], bas[ib, gto.NCTR_OF]
        if p0 in done:
            continue
        done.add(p0)
        env[p0:p0 + npr * nct] *= _COMMON.get(l, 1.0) / _COMMON.get(l + 1, 1.0)
    r._bas, r._env = bas, env
    r._atm = r._atm.copy()
    r._atm[:, gto.CHARGE_OF] = 0
    r.cart = True
    ncart = lambda l: (l + 1) * (l + 2) // 2                                      # noqa: E731
    aol = np.cumsum([0] + [ncart(m.bas_angular(b)) * m.bas_nctr(b) for b in range(m.nbas)])
    aor = np.cumsum([0] + [ncart(m.bas_angular(b) + 1) * m.bas_nctr(b) for b in range(m.nbas)])
    idx = np.zeros((3, aol[-1]), int)
    for b in range(m.nbas):
        l = m.bas_angular(b)
        cl, cr = _cart_comps(l), {c: i for i, c in enumerate(_cart_comps(l + 1))}
        for ic in range(m.bas_nctr(b)):
            for i, c in enumerate(cl):
                for a in range(3):
                    cc = list(c)
                    cc[a] += 1
                    idx[a, aol[b] + ic * len(cl) + i] = aor[b] + ic * len(cr) + cr[tuple(cc)]
    return r, idx


def _ao_centers(m, cart=True):
    out = []
    for b in range(m.nbas):
        l = m.bas_angular(b)
        n = ((l + 1) * (l + 2) // 2 if cart else 2 * l + 1) * m.bas_nctr(b)
        out += [m.atom_coord(m.bas_atom(b))] * n
    return np.array(out)


def _london(R1, cP, cQ):
    """(i/2) [(R_p - R_q) x R1]_k for r-weighted matrices R1[b, p, q] (b = component of r): (3, nP, nQ)."""
    dR = cP[:, None, :] - cQ[None, :, :]                                         # (nP, nQ, 3)
    return 0.5j * np.einsum("kab,pqa,bpq->kpq", EPS, dR, R1)


class LondonUKB:
    """London-orbital magnetic-field gradient dE/dB at B = 0 for a converged DiracUKB state (any fixed finite
    perturbation, e.g. a nuclear moment)."""

    def __init__(self, d: DiracUKB):
        from pyscf.gto.mole import conc_mol
        self.d = d
        cm, Tt = d.cm, d._Tt
        nL, nS = d.nL, d.nS
        L, S = d.L, d.S
        mol = d.mol
        self.cL = _ao_centers(mol, cart=mol.cart)                                # centres of the (spherical) L AOs
        self.cS = _ao_centers(d.smol, cart=True)
        ccart = _ao_centers(cm, cart=True)                                       # centres of cm's Cartesian AOs
        rm, idx = raised_basis(cm)
        rc = conc_mol(rm, cm)
        nr = rm.nao_nr()
        nc = cm.nao_nr()
        sl = (0, rm.nbas, rm.nbas, rm.nbas + cm.nbas)

        def rweight(name, comp=None):
            """<(r_b) p | O | q> over cm's Cartesian AOs, brought to (L sph + S): (3, [comp,] n, n)."""
            raw = rc.intor(name, shls_slice=sl) if comp is None else rc.intor(name, comp=comp, shls_slice=sl)
            plain = cm.intor(name) if comp is None else cm.intor(name, comp=comp)
            out = []
            for b in range(3):
                x = raw[..., idx[b], :] + ccart[:, b][:, None] * plain
                out.append(np.einsum("...pq,pm,qn->...mn", x, Tt, Tt))
            return np.array(out)

        t1 = lambda a: Tt.T @ a @ Tt                                                  # noqa: E731
        cm.set_common_origin((0.0, 0.0, 0.0))
        r1 = np.array([t1(x) for x in cm.intor("int1e_r")])                     # <p| r_b |q>
        rV = rweight("int1e_nuc")                                                 # <p| r_b V |q>
        # <r_b p| -i d_c |q> = +i < d_c (r_b p) | q >
        rPi = 1j * rweight("int1e_ipovlp", comp=3)                                 # (b, c, n, n)
        ov = t1(cm.intor("int1e_ovlp"))
        self.r1, self.rV, self.rPi, self.ov = r1, rV, rPi, ov
        self._rc, self._rm, self._idx, self._ccart, self._sl = rc, rm, idx, ccart, sl
        c = d.c
        n4 = d.n4
        I2 = np.eye(2)
        # overlap and field-free one-electron London derivatives
        SB = np.zeros((3, n4, n4), complex)
        hB = np.zeros((3, n4, n4), complex)
        sLL = _london(r1[:, L, L], self.cL, self.cL)
        sSS = _london(r1[:, S, S], self.cS, self.cS)
        vLL = _london(rV[:, L, L], self.cL, self.cL)
        vSS = _london(rV[:, S, S], self.cS, self.cS)
        for k in range(3):
            SB[k, :2 * nL, :2 * nL] = np.kron(I2, sLL[k])
            SB[k, 2 * nL:, 2 * nL:] = np.kron(I2, sSS[k])
            hB[k, :2 * nL, :2 * nL] = np.kron(I2, vLL[k])
            hB[k, 2 * nL:, 2 * nL:] = np.kron(I2, vSS[k] - 2 * c ** 2 * sSS[k])
        # L-S: c (i/2) (R_p - R_q) x <g| r sigma.p |h>  +  (c/2) <g| (r - R_q) x sigma |h>
        #   sigma.p = sum_c sigma_c (-i d_c):  [(R_p - R_q) x r]_k sigma_c (-i d_c)
        lp = np.array([_london(rPi[:, cc, L, S], self.cL, self.cS) for cc in range(3)])   # (c, k, nL, nS)
        t_lon = c * np.einsum("ckmn,cst->ksmtn", lp, PAULI).reshape(3, 2 * nL, 2 * nS)
        rmR = r1[:, L, S] - self.cS.T[:, None, :] * ov[L, S][None]              # <g| (r - R_q)_a |h>
        t_a = 0.5 * c * np.einsum("kab,amn,bst->ksmtn", EPS, rmR, PAULI).reshape(3, 2 * nL, 2 * nS)
        hB[:, :2 * nL, 2 * nL:] += t_lon + t_a
        hB[:, 2 * nL:, :2 * nL] += np.conj(np.transpose(t_lon + t_a, (0, 2, 1)))
        self.SB, self.hB = SB, hB
        self._ig = None

    # ------------------------------------------------------------------ nuclear moment operator and its London part
    def moment(self, R):
        """(hm, hmB): hm[l] = (1/c) <g| [(r-R) x sigma]_l / |r-R|^3 |h> (as DiracUKB.h_moment) and its London
        derivative hmB[l, k] = (i/2) (R_p - R_q) x <g| r ... |h>, both (.., n4, n4)."""
        d = self.d
        nL, nS, L, S = d.nL, d.nS, d.L, d.S
        rc, idx, ccart, sl, Tt = self._rc, self._idx, self._ccart, self._sl, d._Tt
        cm = d.cm
        nr = self._rm.nao_nr()
        with rc.with_rinv_origin(R):
            full = rc.intor("int1e_iprinv", comp=3)                                 # <d p|1/|r-R||q> over rc
        with cm.with_rinv_origin(R):
            ipr = cm.intor("int1e_iprinv", comp=3)
        nc = cm.nao_nr()
        q_plain = ipr + np.transpose(ipr, (0, 2, 1))                               # <p|(r-R)_c/|r-R|^3|q>
        # raised bra: <d(r_b p)|..|q> + <(r_b p)|..|d q>
        rq = []
        for b in range(3):
            x = (full[:, idx[b], nr:] + np.transpose(full[:, nr:, idx[b]], (0, 2, 1))
                 + ccart[:, b][None, :, None] * q_plain)
            rq.append(np.einsum("cpq,pm,qn->cmn", x, Tt, Tt))
        rq = np.array(rq)                                                           # (b, c, n, n)
        qLS = np.einsum("cpq,pm,qn->cmn", q_plain, Tt, Tt)[:, L, S]
        c = d.c
        hm = np.zeros((3, d.n4, d.n4), complex)
        hmB = np.zeros((3, 3, d.n4, d.n4), complex)
        op = (1.0 / c) * np.einsum("lac,amn,cst->lsmtn", EPS, qLS, PAULI).reshape(3, 2 * nL, 2 * nS)
        hm[:, :2 * nL, 2 * nL:] = op
        hm[:, 2 * nL:, :2 * nL] = np.conj(np.transpose(op, (0, 2, 1)))
        for l in range(3):
            # (r x ... )_l: eps_lac q_a sigma_c, with every q_a r-weighted (component b)
            lon = np.array([_london(rq[:, a, L, S], self.cL, self.cS) for a in range(3)])   # (a, k, nL, nS)
            opB = (1.0 / c) * np.einsum("ac,akmn,cst->ksmtn", EPS[l], lon, PAULI).reshape(3, 2 * nL, 2 * nS)
            hmB[l, :, :2 * nL, 2 * nL:] = opB
            hmB[l, :, 2 * nL:, :2 * nL] = np.conj(np.transpose(opB, (0, 2, 1)))
        return hm, hmB

    # ------------------------------------------------------------------ two-electron London term
    def _ig1(self):
        """-i * int2e_ig1 over the classes (L sph, S cart): {class: (3, nP, nQ, nR, nS)}."""
        if self._ig is not None:
            return self._ig
        d = self.d
        try:
            from catrina import memguard
            nL, nS = d.nL, d.nS
            need = 3 * 16.0 * (nL ** 4 + 2 * nL ** 2 * nS ** 2 + nS ** 4 + ((nL * nS) ** 2 if d.gaunt else 0)) / 2 ** 20
            memguard.admit("London two-electron derivative integrals (int2e_ig1)", 2.0 * need,
                           memguard.budget_mb()[0], advice="a smaller basis", log=d.log)
        except SystemExit:
            raise
        except Exception:                                          # noqa: BLE001
            pass
        cm, mol = d.cm, d.mol
        nb = mol.nbas
        shL, shS = (0, nb), (nb, cm.nbas)
        cL = d._Tt[:d._Tt.shape[0] - d.nS, :d.nL]
        e = lambda a, b, cc, dd: cm.intor("int2e_ig1", comp=3, shls_slice=a + b + cc + dd)   # noqa: E731

        def sph(x, which):
            subs = "kpqrs"
            out = x
            for pos, isL in enumerate(which):
                if isL:
                    letters = list(subs)
                    new = letters.copy()
                    new[pos + 1] = "z"
                    out = np.einsum(f"{''.join(letters)},{letters[pos + 1]}z->{''.join(new)}", out, cL,
                                    optimize=True)
            return out
        ig = {"LLLL": sph(e(shL, shL, shL, shL), (1, 1, 1, 1)),
              "LLSS": sph(e(shL, shL, shS, shS), (1, 1, 0, 0)),
              "SSLL": sph(e(shS, shS, shL, shL), (0, 0, 1, 1)),
              "SSSS": e(shS, shS, shS, shS)}
        if d.gaunt:
            ig["LSLS"] = sph(e(shL, shS, shL, shS), (1, 0, 1, 0))
        self._ig = {k: -1j * v for k, v in ig.items()}
        return self._ig

    @staticmethod
    def _blocks4(d, D):
        nL, nS = d.nL, d.nS
        sz = {"L": (slice(0, 2 * nL), nL), "S": (slice(2 * nL, 2 * nL + 2 * nS), nS)}
        return {X + Y: D[sz[X][0], sz[Y][0]].reshape(2, sz[X][1], 2, sz[Y][1]) for X in "LS" for Y in "LS"}

    @staticmethod
    def e2(W, cls, spin, Db):
        """sum_pqrs W_4c(pq|rs) Gamma_pqrs for one class of scalar integrals W[p,q,r,s] (cls = 'LLSS' etc.);
        spin = 'coulomb' (delta delta) or 'gaunt' (-sum_x sigma_x sigma_x); Gamma = D_qp D_sr - D_qr D_sp."""
        cp, cq, cr, cs = cls
        if spin == "coulomb":
            dqp = np.einsum("aqap->qp", Db[cq + cp])
            dsr = np.einsum("asar->sr", Db[cs + cr])
            ej = np.einsum("pqrs,qp,sr->", W, dqp, dsr, optimize=True)
            ek = np.einsum("pqrs,aqcr,csap->", W, Db[cq + cr], Db[cs + cp], optimize=True)
            return ej - ek
        tot = 0.0
        for x in range(3):
            P = PAULI[x]
            dqp = np.einsum("ab,bqap->qp", P, Db[cq + cp])
            dsr = np.einsum("cd,dscr->sr", P, Db[cs + cr])
            ej = np.einsum("pqrs,qp,sr->", W, dqp, dsr, optimize=True)
            ek = np.einsum("pqrs,ab,cd,bqcr,dsap->", W, P, P, Db[cq + cr], Db[cs + cp], optimize=True)
            tot = tot - (ej - ek)
        return tot

    def e2_all(self, ints, D):
        """sum over the Coulomb (and Gaunt) classes for integral sets ints = {'LLLL':..,'LLSS':..,'SSLL':..,
        'SSSS':.., 'LSLS':..}; the (SL|..) Gaunt classes come from (LS|LS) by the p<->q / r<->s symmetry of the
        scalar integrals (sign flips given by the caller through ints['_pq_sign'], '_rs_sign')."""
        d = self.d
        Db = self._blocks4(d, D)
        tot = 0.0
        for cls in ("LLLL", "LLSS", "SSLL", "SSSS"):
            tot = tot + self.e2(ints[cls], cls, "coulomb", Db)
        if d.gaunt:
            W = ints["LSLS"]
            spq, srs = ints.get("_pq_sign", 1.0), ints.get("_rs_sign", 1.0)
            tot = tot + self.e2(W, "LSLS", "gaunt", Db)
            tot = tot + self.e2(spq * np.transpose(W, (1, 0, 2, 3)), "SLLS", "gaunt", Db)
            tot = tot + self.e2(srs * np.transpose(W, (0, 1, 3, 2)), "LSSL", "gaunt", Db)
            tot = tot + self.e2(spq * srs * np.transpose(W, (1, 0, 3, 2)), "SLSL", "gaunt", Db)
        return tot

    def plain_ints(self):
        d = self.d
        out = {"LLLL": d.eLLLL, "LLSS": d.eLLSS, "SSLL": np.transpose(d.eLLSS, (2, 3, 0, 1)), "SSSS": d.eSSSS}
        if d.gaunt:
            out["LSLS"] = d.eLSLS
        return out

    def gradient(self, D, h_total, hmB=None):
        """dE/dB_k (3,) at B = 0 for the 4c density D converged with the one-electron Hamiltonian h_total
        (h0 plus any finite perturbation); hmB[k]: London derivative of that perturbation."""
        d = self.d
        F = h_total + d.veff(D)
        W = D @ F @ D
        g = np.zeros(3)
        ig = self._ig1()
        for k in range(3):
            one = np.einsum("ij,ji->", D, self.hB[k])
            if hmB is not None:
                one = one + np.einsum("ij,ji->", D, hmB[k])
            ints = {cls: v[k] for cls, v in ig.items()}
            # int2e_ig1 is antisymmetric under p<->q (R_p - R_q) and symmetric under r<->s
            ints["_pq_sign"], ints["_rs_sign"] = -1.0, 1.0
            two = self.e2_all(ints, D)
            ovl = np.einsum("ij,ji->", W, self.SB[k])
            g[k] = float(np.real(one + two - ovl))
        return g


def shielding_london(mol, nucleus=0, gaunt=False, restrict="ukb", moment=0.2, log=print, components=(0, 1, 2),
                     conv=1e-15, richardson=True):
    """Shielding tensor (ppm) of `nucleus` with London orbitals: sigma_kl = d/dm_l (dE/dB_k) * 1e6, the moment
    derivative by central differences of Kramers-unrestricted SCFs at +-m and (richardson=True) +-m/2, combined as
    (4 s(m/2) - s(m)) / 3 (error O(m^4)); the field derivative analytic with London orbitals. Returns (tensor, info)."""
    d = DiracUKB(mol, gaunt=gaunt, restrict=restrict, log=log)
    e0 = d.kernel(conv=conv)
    D0 = d.dm
    lon = LondonUKB(d)
    hm, hmB = lon.moment(mol.atom_coord(nucleus))

    def central(mm):
        sig = np.zeros((3, 3))
        for l in components:
            gs = []
            for sgn in (1.0, -1.0):
                hp = sgn * mm * hm[l]
                d.kernel(hpert=hp, dm0=D0, conv=conv)
                gs.append(lon.gradient(d.dm, d.h0 + hp, hmB=sgn * mm * hmB[l]))
            sig[:, l] = (gs[0] - gs[1]) / (2 * mm) * 1e6
        return sig
    s1 = central(moment)
    if not richardson:
        sig = s1
    else:
        s2 = central(0.5 * moment)
        sig = (4 * s2 - s1) / 3
    return sig, {"e_tot": e0, "n_small": d.nS, "n_large": d.nL, "restrict": restrict, "gaunt": gaunt,
                 "gauge": "London orbitals", "moment": moment, "richardson": richardson}
