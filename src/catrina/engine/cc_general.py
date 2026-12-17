"""General-order (determinant-based) coupled cluster for spinor Hamiltonians: CCSD, CCSDT, CCSDTQ, ... up to
full CI (Olsen, J. Chem. Phys. 113, 7140 (2000); Kallay & Surjan, J. Chem. Phys. 115, 2945 (2001)).

The amplitude equations of CC truncated at excitation level n are solved in the space of determinants:

    |Psi> = e^T |0>           (T = sum t_mu tau_mu, all excitations of rank 1..n, tau_mu |0> = |mu>),
    Omega_mu = <mu| e^-T H e^T |0> = 0   for every mu of rank <= n,     E = <0| e^-T H e^T |0> = <0|H e^T|0>.

Since H lowers the excitation rank by at most two, e^T|0> is needed up to rank n + 2 and H e^T|0> up to rank n;
e^{+-T} is applied as a truncated power series of T (T raises the rank, so the series terminates). H acts
through the GAS-CI sigma routine of catrina.engine.gasci (complex spinors, Kramers-unrestricted). Amplitude
updates: Jacobi steps with orbital-energy denominators and DIIS.

The cost grows with the number of determinants of rank <= n + 2: a reference implementation for small
systems (and model spaces), exact for every truncation level; CCSDT for three electrons equals full CI.
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from catrina.engine import gasci as g

try:
    import numba as _nb
    njit = _nb.njit(cache=True, nogil=True)
except Exception:  # pragma: no cover
    def njit(f):
        return f


@njit
def _apply_string(lo, hi, ann, cre):
    """Apply a+_{cre[-1]} ... a+_{cre[0]} a_{ann[-1]} ... a_{ann[0]} (ann applied first, in order) to a determinant.
    Returns (ok, lo, hi, sign)."""
    sign = 1
    for k in range(ann.size):
        p = ann[k]
        if not g._test(lo, hi, p):
            return False, lo, hi, 0
        if g._count_below(lo, hi, p) % 2 == 1:
            sign = -sign
        lo, hi = g._flip(lo, hi, p)
    for k in range(cre.size):
        p = cre[k]
        if g._test(lo, hi, p):
            return False, lo, hi, 0
        if g._count_below(lo, hi, p) % 2 == 1:
            sign = -sign
        lo, hi = g._flip(lo, hi, p)
    return True, lo, hi, sign


@njit
def _apply_T(dets, vec, amp_ann, amp_cre, amp_rank, amp_sign, t, out):
    """out += T vec (both over the sorted determinant list dets; results outside the list are dropped)."""
    nd = dets.shape[0]
    na = t.size
    for I in range(nd):
        c = vec[I]
        if c == 0:
            continue
        lo = dets[I, 0]
        hi = dets[I, 1]
        for m in range(na):
            r = amp_rank[m]
            ok, l2, h2, s = _apply_string(lo, hi, amp_ann[m, :r], amp_cre[m, :r])
            if not ok:
                continue
            J = g._find(dets, l2, h2)
            if J >= 0:
                out[J] += amp_sign[m] * s * t[m] * c


class GeneralCC:
    def __init__(self, h, eri, nocc, level=3, ecore=0.0, log=print):
        self.h = np.ascontiguousarray(h, np.complex128)
        self.eri = np.ascontiguousarray(eri, np.complex128)
        self.norb, self.nocc, self.level = self.h.shape[0], int(nocc), int(level)
        self.ecore, self.log = float(ecore), log
        no, nv = self.nocc, self.norb - self.nocc
        top = min(self.level + 2, no, nv)
        spaces = [(no, no - top, no), (nv, no, no)] if nv else [(no, no, no)]
        self.dets = g.gas_determinants(self.norb, no, spaces)
        index = {(int(a), int(b)): k for k, (a, b) in enumerate(self.dets)}
        ref = 0
        for p in range(no):
            ref |= 1 << p
        self.i0 = index[(ref & (2 ** 64 - 1), ref >> 64)]
        # amplitudes: every excitation of rank 1..level; tau_mu = s_mu a+... a... with tau_mu|0> = +|mu>
        ann, cre, rank, sgn, det_of = [], [], [], [], []
        occ, vir = range(no), range(no, self.norb)
        for r in range(1, min(self.level, no, nv) + 1):
            for I in itertools.combinations(occ, r):
                for A in itertools.combinations(vir, r):
                    a_ = np.array(I, np.int64); c_ = np.array(A, np.int64)
                    ok, l2, h2, s = _apply_string(np.uint64(ref & (2 ** 64 - 1)), np.uint64(ref >> 64), a_, c_)
                    ann.append(list(I) + [0] * (self.level - r)); cre.append(list(A) + [0] * (self.level - r))
                    rank.append(r); sgn.append(s); det_of.append(index[(int(l2), int(h2))])
        self.amp_ann = np.array(ann, np.int64).reshape(-1, self.level)
        self.amp_cre = np.array(cre, np.int64).reshape(-1, self.level)
        self.amp_rank = np.array(rank, np.int64)
        self.amp_sign = np.array(sgn, np.float64)
        self.amp_det = np.array(det_of, np.int64)
        # rank = number of occupied spinors outside the reference occupied block
        occmask = ref
        self.rank_of_det = np.array([bin(((int(hi) << 64) | int(lo)) & ~occmask).count("1") for lo, hi in self.dets])
        f = self.h + np.einsum("pqii->pq", self.eri[:, :, :no, :no]) - np.einsum("piiq->pq", self.eri[:, :no, :no, :])
        self.eps = np.real(np.diag(f))
        D = []
        for m in range(len(rank)):
            r = rank[m]
            D.append(np.sum(self.eps[self.amp_ann[m, :r]]) - np.sum(self.eps[self.amp_cre[m, :r]]))
        self.D = np.array(D)
        self.log(f"general-order CC (level {self.level}): {len(rank)} amplitudes, {len(self.dets)} determinants")

    def _expT(self, t, sign=1.0, vec=None):
        """e^{sign T} vec (vec default |0>)."""
        if vec is None:
            vec = np.zeros(len(self.dets), complex)
            vec[self.i0] = 1.0
        out = vec.copy()
        term = vec.copy()
        for k in range(1, int(self.rank_of_det.max()) + 1):
            new = np.zeros_like(term)
            _apply_T(self.dets, term, self.amp_ann, self.amp_cre, self.amp_rank, self.amp_sign, sign * t, new)
            term = new / k
            if not np.any(term):
                break
            out += term
        return out

    def residual(self, t):
        psi = self._expT(t)
        S = np.zeros((len(self.dets), 1), complex)
        g._sigma(self.dets, self.h, self.eri, self.norb, np.ascontiguousarray(psi[:, None]), S)
        phi = S[:, 0]
        phi[self.rank_of_det > self.level] = 0.0
        om = self._expT(t, -1.0, phi)
        return om[self.amp_det], complex(phi[self.i0])

    def kernel(self, conv=1e-10, max_iter=200):
        from catrina.engine.ccsd import _DIIS
        t = np.zeros(len(self.D), complex)
        diis = _DIIS()
        e_old = 0.0
        t0 = time.perf_counter()
        for it in range(1, max_iter + 1):
            om, e = self.residual(t)
            res = float(np.max(np.abs(om)))
            if res < conv and abs(e - e_old) < conv:
                break
            e_old = e
            tn = t + om / self.D
            t = diis.update(tn, tn - t)
        else:
            raise RuntimeError(f"general-order CC did not converge (residual {res:.1e})")
        self.t, self.iterations = t, it
        self.e_corr = float(np.real(e)) - self._eref()
        self.e_tot = float(np.real(e)) + self.ecore
        self.log(f"CC level {self.level}: E = {self.e_tot:.12f} ({it} iterations, {time.perf_counter() - t0:.1f} s)")
        return self.e_tot

    def _eref(self):
        no = self.nocc
        o = np.arange(no)
        return float(np.real(np.trace(self.h[np.ix_(o, o)]) + 0.5 * (np.einsum("iijj", self.eri[np.ix_(o, o, o, o)])
                                                                         - np.einsum("ijji", self.eri[np.ix_(o, o, o, o)]))))
