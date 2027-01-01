"""Correlated NMR shielding with London orbitals (GIAO) by finite fields: HF and MP2, closed shells,
non-relativistic.

The energy E(B, m) in a magnetic field B and with a nuclear moment m is computed with London orbitals
chi_mu(B) = exp(-i/2 (B x (R_mu - O)) . r) chi_mu, and sigma_kl = d2E / dB_k dm_l (ppm with alpha^2 in the
moment operator). Only the first derivatives of the integrals in B are needed for the first derivative of E in B
at B = 0, so the integrals are linearized in B:
    S(B)   = S + B . S^B,                  S^B_pq  = (i/2) (R_p - R_q) x <p|r|q>
    h(B,m) = h0 + m . hm + B . (hB + m . hBm)
        hm_l   = alpha^2 <p| (r_N x p)_l / r_N^3 |q>                             (paramagnetic spin-orbit)
        hB_k   = (i/2) (R_p - R_q) x <p| r (T + V) |q>  +  1/2 <p| [(r - R_q) x p]_k |q>
        hBm_kl = (i/2) (R_p - R_q) x <p| r hm_l |q>  +  (alpha^2/2) <p| [(r - R_q).(r - R_N) delta_kl
                                                           - (r - R_q)_l (r - R_N)_k] / |r - R_N|^3 |q>
    (pq|rs)(B) = (pq|rs) - i B . [ig1(pq|rs) + ig1(rs|pq)]      (libcint int2e_ig1)
(the London phases referenced to O make every matrix independent of O), and the central differences
    sigma_kl = [E(+b,+m) - E(+b,-m) - E(-b,+m) + E(-b,-m)] / (4 b m)
cancel the terms that the linearization drops (even in B). The SCF is a complex closed-shell RHF in the
non-orthogonal London basis; MP2 is evaluated with its complex orbitals. The r-weighted one-electron integrals come
from the raised Cartesian basis of catrina.dirac_london (exact).

Checks (tests/unit/test_nmr_london_fd.py): the HF shielding equals PySCF's analytic GIAO RHF shielding; the
result does not move when the molecule is translated.
"""
from __future__ import annotations

import numpy as np

from catrina.dirac_london import EPS, _ao_centers, _london, raised_basis

ALPHA2 = (1.0 / 137.035999084) ** 2


class LondonFD:
    def __init__(self, mol, nucleus, direct=None):
        from pyscf.gto.mole import conc_mol
        self.mol = mol
        # two-electron backend: the four-index tensors in memory when they fit (fastest for small molecules),
        # else integral-direct J/K (PySCF's libcint drivers, plain and London int2e_ig1 integrals) and MP2 from
        # (ia|jb) transformed in batches: no n^4 array at all (YbF/x2c-SVPall needed 7.2 GB in memory)
        n = mol.nao_nr()
        need = 16.0 * 5 * n ** 4 / 2 ** 20
        try:
            from catrina import memguard
            budget = memguard._STATE.get("budget_mb") or memguard.budget_mb()[0] or 0.0
        except Exception:                                      # noqa: BLE001
            budget = 0.0
        self.direct = bool(direct) if direct is not None else not (budget and need < 0.5 * budget)
        self._eri_cache = {}
        cm = mol.copy()
        cm.cart = True
        cm.build(False, False)
        self.c2s = np.eye(cm.nao_nr()) if mol.cart else mol.cart2sph_coeff()
        T = self.c2s
        t1 = lambda a: T.T @ a @ T                                                  # noqa: E731
        self.cen = _ao_centers(mol, cart=mol.cart)
        cc = _ao_centers(cm, cart=True)
        rm, idx = raised_basis(cm)
        rc = conc_mol(rm, cm)
        nr = rm.nao_nr()
        sl = (0, rm.nbas, rm.nbas, rm.nbas + cm.nbas)
        RN = mol.atom_coord(nucleus)

        def rw(name, comp=None, origin=None):
            """<(r_b) p| O |q> over the (spherical) AOs: (3, [comp,] n, n)."""
            def get(m, **kw):
                if origin is not None:
                    with m.with_rinv_origin(origin):
                        return m.intor(name, comp=comp, **kw) if comp else m.intor(name, **kw)
                return m.intor(name, comp=comp, **kw) if comp else m.intor(name, **kw)
            raw, plain = get(rc, shls_slice=sl), get(cm)
            out = []
            for b in range(3):
                x = raw[..., idx[b], :] + cc[:, b][:, None] * plain
                out.append(np.einsum("...pq,pm,qn->...mn", x, T, T))
            return np.array(out)

        cm.set_common_origin((0.0, 0.0, 0.0))
        r1 = np.array([t1(x) for x in cm.intor("int1e_r")])
        self.S0 = mol.intor("int1e_ovlp")
        self.h0 = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
        self.SB = _london(r1, self.cen, self.cen)
        rT = rw("int1e_kin") + rw("int1e_nuc")
        hB = _london(rT, self.cen, self.cen)
        # 1/2 <p|[(r - R_q) x p]_k|q>,  p = -i grad:  <p| r_a (-i d_b) |q> = i <d_b (r_a p)|q>
        rp = 1j * rw("int1e_ipovlp", comp=3)                                       # (a, b, n, n)
        Pq = 1j * np.array([t1(x) for x in cm.intor("int1e_ipovlp", comp=3)])    # <p|-i d_b|q>
        rxp = np.einsum("kab,abpq->kpq", EPS, rp) - np.einsum("kab,qa,bpq->kpq", EPS, self.cen, Pq)
        hB = hB + 0.5 * rxp
        # the exact first-order London matrix is Hermitian; the pieces above are not separately (r sits to the left
        # of T), and only their Hermitian part enters Re Tr(D h): keep that (the SCF needs a Hermitian Fock matrix)
        self.hB = 0.5 * (hB + np.conj(np.transpose(hB, (0, 2, 1))))
        # paramagnetic spin-orbit: <p| (r_N x p)_l / r_N^3 |q> = <p| (r_N)_a (-i d_b) / r_N^3 |q> eps_lab
        #   (r_N)_a / r_N^3 = -d_a (1/r_N) acting on nothing else: build from the (r-R)/|r-R|^3 integrals with p on q
        with cm.with_rinv_origin(RN):
            pso = cm.intor("int1e_prinvxp", comp=3)                               # <d p| 1/r_N x |d q> form
        self.pso_raw = np.array([t1(x) for x in pso])
        self.hm = None
        self._rc, self._cm, self._idx, self._cc, self._sl, self._RN = rc, cm, idx, cc, sl, RN
        self._rw = rw

    def set_moment_operators(self, sign_pso):
        """hm (3, n, n) and hBm (3, 3, n, n); sign_pso fixes libcint's convention for int1e_prinvxp against the
        analytic RHF shielding (PySCF: int1e_prinvxp = -Im[(r_N x p)/r_N^3])."""
        rw, RN = self._rw, self._RN
        self.hm = ALPHA2 * sign_pso * (-1j) * self.pso_raw
        rpso = ALPHA2 * sign_pso * (-1j) * rw("int1e_prinvxp", comp=3, origin=RN)     # (b, l, n, n)
        hBm = np.array([_london(rpso[:, l], self.cen, self.cen) for l in range(3)])   # (l, k, n, n)
        hBm = np.transpose(hBm, (1, 0, 2, 3))                                           # (k, l, n, n)
        # diamagnetic cross term with the ket origin R_q:
        #   (alpha^2/2) [ (r-R_q).(r-R_N) delta_kl - (r-R_q)_l (r-R_N)_k ] / |r-R_N|^3
        #   (r - R_q)_a = r_a - R_q,a ;  need <p| r_a (r-R_N)_b / r_N^3 |q> and <p|(r-R_N)_b/r_N^3|q>
        cm, rc, idx, cc, sl = self._cm, self._rc, self._idx, self._cc, self._sl
        T = self.c2s
        nr = self._rm_n = rc.nao_nr() - cm.nao_nr()
        with rc.with_rinv_origin(RN):
            full = rc.intor("int1e_iprinv", comp=3)
        with cm.with_rinv_origin(RN):
            ipr = cm.intor("int1e_iprinv", comp=3)
        qpl = ipr + np.transpose(ipr, (0, 2, 1))                                    # <p|(r-R_N)_b/r_N^3|q>
        rq = []
        for a in range(3):
            x = (full[:, idx[a], nr:] + np.transpose(full[:, nr:, idx[a]], (0, 2, 1))
                 + cc[:, a][None, :, None] * qpl)
            rq.append(np.einsum("bpq,pm,qn->bmn", x, T, T))
        rq = np.array(rq)                                                           # (a, b, n, n): r_a q_b
        q = np.einsum("bpq,pm,qn->bmn", qpl, T, T)
        Rq = self.cen                                                              # ket centres
        # M_ab = <p| (r - R_q)_a (r-R_N)_b / r_N^3 |q>
        M = rq - Rq.T[:, None, None, :] * q[None, :, :, :]
        tr = np.einsum("aapq->pq", M)
        dia = np.zeros((3, 3) + tr.shape)
        for k in range(3):
            for l in range(3):
                dia[k, l] = (tr if k == l else 0.0) - M[l, k]
        hBm = hBm + 0.5 * ALPHA2 * dia
        self.hBm = 0.5 * (hBm + np.conj(np.transpose(hBm, (0, 1, 3, 2))))

    def eri(self, b):
        """(pq|rs)(B) for the field vector b (3,)."""
        mol = self.mol
        e0 = mol.intor("int2e")
        if not np.any(b):
            return e0.astype(complex)
        ig = mol.intor("int2e_ig1", comp=3)
        d = np.einsum("k,kpqrs->pqrs", b, ig)
        return e0 - 1j * (d + np.transpose(d, (2, 3, 0, 1)))

    # ------------------------------------------------------------------ two-electron backends
    def jk(self, b, D):
        """J_pq = sum_rs g(b)_pqrs D_sr and K_pq = sum_rs g(b)_psrq D_sr for one complex matrix D (or a stack)."""
        b = np.asarray(b, float)
        Ds = np.asarray(D, complex)
        single = Ds.ndim == 2
        Ds = Ds[None] if single else Ds
        if not self.direct:
            key = tuple(np.round(b, 14))
            g = self._eri_cache.get(key)
            if g is None:
                self._eri_cache = {key: self.eri(b)}
                g = self._eri_cache[key]
            J = np.array([np.einsum("pqrs,sr->pq", g, d) for d in Ds])
            K = np.array([np.einsum("psrq,sr->pq", g, d) for d in Ds])
        else:
            from pyscf.scf import hf as _hf
            from pyscf.scf import jk as _jk
            mol = self.mol
            parts = [x for d in Ds for x in (d.real, d.imag)]
            vj, vk = _hf.get_jk(mol, np.array(parts), hermi=0)
            vj = vj.reshape(len(Ds), 2, *vj.shape[-2:])
            vk = vk.reshape(len(Ds), 2, *vk.shape[-2:])
            J = vj[:, 0] + 1j * vj[:, 1]
            K = vk[:, 0] + 1j * vk[:, 1]
            if np.any(b):
                scripts = ["ijkl,lk->ij", "ijkl,ji->kl", "ijkl,jk->il", "ijkl,li->kj"]
                dms, sc = [], []
                for x in parts:
                    dms += [x] * 4
                    sc += scripts
                out = _jk.get_jk(mol, dms, sc, intor="int2e_ig1", aosym="s1", comp=3, hermi=0)
                out = [np.asarray(o) for o in out]                      # each (3, n, n)
                for i_d in range(len(Ds)):
                    acc = []
                    for part in range(2):
                        base = (2 * i_d + part) * 4
                        jb = np.einsum("k,kpq->pq", b, out[base] + out[base + 1])
                        kb = np.einsum("k,kpq->pq", b, out[base + 2] + out[base + 3])
                        acc.append((jb, kb))
                    # g_B = -i b (ig1_pqrs + ig1_rspq); D = Dr + i Di
                    J[i_d] += -1j * (acc[0][0] + 1j * acc[1][0])
                    K[i_d] += -1j * (acc[0][1] + 1j * acc[1][1])
        return (J[0], K[0]) if single else (J, K)

    def ovov(self, b, Co1, Cv1, Co2, Cv2):
        """(ia|jb)(b) = sum g(b)_pqrs C1o*_pi C1v_qa C2o*_rj C2v_sb."""
        b = np.asarray(b, float)
        if not self.direct:
            key = tuple(np.round(b, 14))
            g = self._eri_cache.get(key)
            if g is None:
                self._eri_cache = {key: self.eri(b)}
                g = self._eri_cache[key]
            return np.einsum("pqrs,pi,qa,rj,sb->iajb", g, Co1.conj(), Cv1, Co2.conj(), Cv2, optimize=True)
        mol = self.mol
        loc = mol.ao_loc_nr()
        out = _transform(mol, "int2e", None, Co1, Cv1, Co2, Cv2, loc)
        for k in range(3):
            if b[k] != 0:
                t1 = _transform(mol, "int2e_ig1", k, Co1, Cv1, Co2, Cv2, loc)
                t2 = _transform(mol, "int2e_ig1", k, Co2, Cv2, Co1, Cv1, loc).transpose(2, 3, 0, 1)
                out = out - 1j * b[k] * (t1 + t2)
        return out

    def energy(self, b, m, mp2=True, dm0=None, conv=1e-12, frozen=0):
        """Complex closed-shell RHF (and MP2) energy for field b (3,) and moment m (3,)."""
        mol = self.mol
        b, m = np.asarray(b, float), np.asarray(m, float)
        S = self.S0 + np.einsum("k,kpq->pq", b, self.SB)
        h = (self.h0 + np.einsum("l,lpq->pq", m, self.hm) + np.einsum("k,kpq->pq", b, self.hB)
             + np.einsum("k,l,klpq->pq", b, m, self.hBm))
        nocc = mol.nelectron // 2
        w, U = np.linalg.eigh(S)
        X = U / np.sqrt(w)
        e, c = np.linalg.eigh(X.conj().T @ h @ X)
        C = X @ c
        D = C[:, :nocc] @ C[:, :nocc].conj().T if dm0 is None else dm0
        E_old = 0.0
        hist_F, hist_e = [], []
        for it in range(200):
            J, K = self.jk(b, D)
            F = h + 2 * J - K
            E = float(np.real(np.einsum("qp,pq->", D, h + F))) + mol.energy_nuc()
            err = X.conj().T @ (F @ D @ S - S @ D @ F) @ X
            hist_F.append(F)
            hist_e.append(err)
            hist_F, hist_e = hist_F[-8:], hist_e[-8:]
            nd = len(hist_F)
            Bm = -np.ones((nd + 1, nd + 1))
            Bm[nd, nd] = 0
            for i in range(nd):
                for j in range(nd):
                    Bm[i, j] = np.real(np.vdot(hist_e[i], hist_e[j]))
            rhs = np.zeros(nd + 1)
            rhs[nd] = -1
            cf = np.linalg.solve(Bm, rhs)[:nd]
            Fd = sum(x * y for x, y in zip(cf, hist_F))
            e, c = np.linalg.eigh(X.conj().T @ Fd @ X)
            C = X @ c
            Dn = C[:, :nocc] @ C[:, :nocc].conj().T
            if abs(E - E_old) < conv and np.abs(err).max() < 1e-9:
                break
            D, E_old = Dn, E
        J, K = self.jk(b, D)
        F = h + 2 * J - K
        e, c = np.linalg.eigh(X.conj().T @ F @ X)
        C = X @ c
        out = {"e_hf": E, "dm": D}
        if mp2:
            Co, Cv = C[:, frozen:nocc], C[:, nocc:]
            ov = self.ovov(b, Co, Cv, Co, Cv)
            eo, ev = e[frozen:nocc], e[nocc:]
            den = eo[:, None, None, None] - ev[None, :, None, None] + eo[None, None, :, None] - ev[None, None, None, :]
            t = ov / den
            e2 = np.einsum("iajb,iajb->", np.conj(t), 2 * ov - np.transpose(ov, (0, 3, 2, 1)))
            out["e_mp2_corr"] = float(np.real(e2))
            out["e_mp2"] = E + out["e_mp2_corr"]
        return out


    def energy_uhf(self, b, m, mp2=True, dm0=None, conv=1e-12, frozen=0):
        """Complex UHF (and UMP2) energy for field b and moment m: the orbital (spin-free) Hamiltonian only, no spin
        Zeeman or hyperfine terms, so d2E/dB dm is the orbital shielding of an open shell."""
        mol = self.mol
        b, m = np.asarray(b, float), np.asarray(m, float)
        S = self.S0 + np.einsum("k,kpq->pq", b, self.SB)
        h = (self.h0 + np.einsum("l,lpq->pq", m, self.hm) + np.einsum("k,kpq->pq", b, self.hB)
             + np.einsum("k,l,klpq->pq", b, m, self.hBm))
        na, nb = mol.nelec
        w, U = np.linalg.eigh(S)
        X = U / np.sqrt(w)
        if dm0 is None:
            e, c = np.linalg.eigh(X.conj().T @ h @ X)
            C = X @ c
            D = np.array([C[:, :na] @ C[:, :na].conj().T, C[:, :nb] @ C[:, :nb].conj().T])
        else:
            D = np.asarray(dm0, complex)
        E_old, hist_F, hist_e = 0.0, [], []
        for it in range(300):
            Jst, Kst = self.jk(b, np.array([D[0], D[1]]))
            J = Jst[0] + Jst[1]
            F = np.array([h + J - Kst[s_] for s_ in range(2)])
            E = float(np.real(0.5 * sum(np.einsum("qp,pq->", D[s_], h + F[s_]) for s_ in range(2)))) + mol.energy_nuc()
            err = np.array([X.conj().T @ (F[s_] @ D[s_] @ S - S @ D[s_] @ F[s_]) @ X for s_ in range(2)])
            hist_F.append(F)
            hist_e.append(err)
            hist_F, hist_e = hist_F[-8:], hist_e[-8:]
            nd = len(hist_F)
            Bm = -np.ones((nd + 1, nd + 1))
            Bm[nd, nd] = 0
            for i in range(nd):
                for j in range(nd):
                    Bm[i, j] = np.real(np.vdot(hist_e[i], hist_e[j]))
            rhs = np.zeros(nd + 1)
            rhs[nd] = -1
            cf = np.linalg.solve(Bm, rhs)[:nd]
            Fd = sum(x * y for x, y in zip(cf, hist_F))
            Dn, es, Cs = [], [], []
            for s_, n_ in ((0, na), (1, nb)):
                e, c = np.linalg.eigh(X.conj().T @ Fd[s_] @ X)
                C = X @ c
                Dn.append(C[:, :n_] @ C[:, :n_].conj().T)
            Dn = np.array(Dn)
            if abs(E - E_old) < conv and np.abs(err).max() < 1e-9:
                break
            D, E_old = Dn, E
        else:
            raise RuntimeError("complex UHF did not converge")
        Jst, Kst = self.jk(b, np.array([D[0], D[1]]))
        J = Jst[0] + Jst[1]
        out = {"e_hf": E, "dm": D}
        if mp2:
            Cs, es = [], []
            for s_ in range(2):
                e, c = np.linalg.eigh(X.conj().T @ (h + J - Kst[s_]) @ X)
                Cs.append(X @ c)
                es.append(e)
            nocc = (na, nb)
            ec = 0.0
            for s1 in range(2):
                for s2 in range(2):
                    Co1, Cv1 = Cs[s1][:, frozen:nocc[s1]], Cs[s1][:, nocc[s1]:]
                    Co2, Cv2 = Cs[s2][:, frozen:nocc[s2]], Cs[s2][:, nocc[s2]:]
                    ov = self.ovov(b, Co1, Cv1, Co2, Cv2)
                    eo1, ev1 = es[s1][frozen:nocc[s1]], es[s1][nocc[s1]:]
                    eo2, ev2 = es[s2][frozen:nocc[s2]], es[s2][nocc[s2]:]
                    den = (eo1[:, None, None, None] - ev1[None, :, None, None] + eo2[None, None, :, None]
                           - ev2[None, None, None, :])
                    if s1 == s2:
                        an = ov - np.transpose(ov, (0, 3, 2, 1))
                        ec += 0.25 * float(np.real(np.sum(np.abs(an) ** 2 / den)))
                    else:
                        ec += 0.5 * float(np.real(np.sum(np.abs(ov) ** 2 / den)))
            out["e_mp2_corr"] = ec
            out["e_mp2"] = E + ec
        return out


def shielding(mol, nucleus, b=2e-3, m=1.0, mp2=True, components=(0, 1, 2), frozen=0, sign_pso=1.0, log=print,
              reference=None, direct=None):
    """Shielding tensor (ppm) of `nucleus` at the HF and (mp2=True) MP2 levels with London orbitals; returns
    {'hf': (3,3), 'mp2': (3,3)} (only the requested diagonal/columns filled)."""
    L = LondonFD(mol, nucleus, direct=direct)
    L.set_moment_operators(sign_pso)
    if L.direct:
        log("London finite fields: integral-direct two-electron terms (the four-index tensors do not fit in memory)")
    sig = {"hf": np.zeros((3, 3)), "mp2": np.zeros((3, 3))}
    if reference is None:
        reference = "uhf" if mol.spin else "rhf"
    en = L.energy if reference == "rhf" else L.energy_uhf
    # start every field SCF from the converged real field-free state (PySCF's SCF with stability checks), not from
    # the core Hamiltonian: a core guess leads the complex UHF of NH2 to a state 72 mEh higher
    from pyscf import scf as _scf
    mf0 = (_scf.RHF(mol) if reference == "rhf" else _scf.UHF(mol))
    mf0.conv_tol = 1e-12
    mf0.kernel()
    if reference == "uhf":
        mo, st, _, _ = mf0.stability(return_status=True)
        if not st:
            mf0.kernel(dm0=mf0.make_rdm1(mo, mf0.mo_occ))
    dguess = mf0.make_rdm1()
    D0 = en(np.zeros(3), np.zeros(3), mp2=False, dm0=(dguess / 2 if reference == "rhf" else dguess))["dm"]
    for k in components:
        for l in components:
            if k != l and len(components) == 3 and not getattr(shielding, "full", False):
                continue
            E = {}
            for sb in (1, -1):
                for sm in (1, -1):
                    bv, mv = np.zeros(3), np.zeros(3)
                    bv[k], mv[l] = sb * b, sm * m
                    E[(sb, sm)] = en(bv, mv, mp2=mp2, dm0=D0, frozen=frozen)
            for lev, key in (("hf", "e_hf"), ("mp2", "e_mp2")):
                if lev == "mp2" and not mp2:
                    continue
                d = (E[(1, 1)][key] - E[(1, -1)][key] - E[(-1, 1)][key] + E[(-1, -1)][key]) / (4 * b * m)
                sig[lev][k, l] = d * 1e6
            log(f"sigma_{'xyz'[k]}{'xyz'[l]}: HF {sig['hf'][k, l]:.4f}" +
                (f"  MP2 {sig['mp2'][k, l]:.4f} ppm" if mp2 else " ppm"))
    return sig


def paramagnetic_shielding(mol, nucleus, temperature=298.15, g=None, mp2=False, log=print, **kw):
    """Shielding of a doublet (Moon and Patchkovskii): sigma = sigma_orb - 1e6 h mu_B / (g_N mu_N)
    S(S+1) / (3 k T) g . A^T, with sigma_orb from the London-orbital finite fields above (UHF, or UMP2 with
    mp2=True), A the UHF hyperfine tensor of PySCF (Fermi contact + spin dipolar, MHz, nuclear g factor
    included) and g the electronic g tensor (default: the free-electron value; pass a 3x3 tensor, e.g. from
    catrina's four-component EPR route). Returns a dict of tensors in ppm."""
    from pyscf import scf
    from pyscf.data import nist
    from pyscf.data.gyro import get_nuc_g_factor
    from pyscf.prop import hfc
    if mol.spin != 1:
        raise ValueError("paramagnetic_shielding: doublets (2S+1 = 2); higher spins need the zero-field splitting")
    S = 0.5
    orb = shielding(mol, nucleus, mp2=mp2, reference="uhf", log=log, **kw)
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    A = np.asarray(hfc.uhf.HFC(mf).kernel())[nucleus] * 1e6            # Hz
    gN = get_nuc_g_factor(mol.atom_symbol(nucleus))
    gt = np.eye(3) * nist.G_ELECTRON if g is None else np.asarray(g, float)
    muB, muN = nist.BOHR_MAGNETON, nist.NUC_MAGNETON
    kT = nist.BOLTZMANN * temperature
    sig_t = -1e6 * nist.PLANCK * muB / (gN * muN) * S * (S + 1) / (3 * kT) * (gt @ A.T)
    lev = "mp2" if mp2 else "hf"
    tot = orb[lev] + sig_t
    out = {"orbital": orb[lev], "temperature_dependent": sig_t, "total": tot, "A_MHz": A / 1e6, "g": gt,
           "temperature_K": temperature, "g_nuclear": gN}
    log(f"pNMR sigma_iso: orbital {np.trace(orb[lev]) / 3:.3f}, contact+pseudocontact {np.trace(sig_t) / 3:.3f}, "
        f"total {np.trace(tot) / 3:.3f} ppm at {temperature} K")
    return out


def _transform(mol, intor, comp, A, B, Cc, D, ao_loc, max_block_mb=None):
    """sum A*_pi B_qa C*_rj D_sb (pq|rs) over AO integrals computed in batches of shells of the first index
    (component comp of a 3-component intor, or None), block size from the memory budget."""
    if max_block_mb is None:
        try:
            from catrina import memguard
            bud = memguard._STATE.get("budget_mb") or memguard.budget_mb()[0] or 2000.0
            max_block_mb = max(100.0, min(2000.0, 0.2 * bud))
        except Exception:                                      # noqa: BLE001
            max_block_mb = 1000.0
    nbas = mol.nbas
    n = int(ao_loc[-1])
    out = np.zeros((A.shape[1], B.shape[1], Cc.shape[1], D.shape[1]), complex)
    per_row = n ** 3 * 8 * (3 if comp is not None else 1) / 1e6
    i0 = 0
    while i0 < nbas:
        i1 = i0 + 1
        while i1 < nbas and (ao_loc[i1 + 1] - ao_loc[i0]) * per_row <= max_block_mb:
            i1 += 1
        if comp is None:
            blk = mol.intor(intor, shls_slice=(i0, i1, 0, nbas, 0, nbas, 0, nbas))
        else:
            blk = mol.intor(intor, comp=3, shls_slice=(i0, i1, 0, nbas, 0, nbas, 0, nbas))[comp]
        a0, a1 = int(ao_loc[i0]), int(ao_loc[i1])
        blk = blk.reshape(a1 - a0, n, n, n)
        e = np.einsum("ijkl,ls->ijks", blk, D, optimize=True)
        del blk
        e = np.einsum("ijks,kr->ijrs", e, Cc.conj(), optimize=True)
        e = np.einsum("ijrs,jq->iqrs", e, B, optimize=True)
        out += np.einsum("iqrs,ip->pqrs", e, A[a0:a1].conj(), optimize=True)
        i0 = i1
    return out
