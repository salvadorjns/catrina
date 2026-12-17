"""Selected configuration interaction for CATRINA's spinor Hamiltonians: heat-bath CI (HCI; Holmes, Tubman &
Umrigar, J. Chem. Theory Comput. 12, 3674 (2016)) with an Epstein-Nesbet second-order correction (the
deterministic version of Sharma, Holmes, Jeanmairet, Alavi & Umrigar, J. Chem. Theory Comput. 13, 1595 (2017)).

Variational stage: starting from the reference determinant, a determinant a outside the space V is added when
|H_ai c_i| > eps1 for some i in V; the CI problem in V is solved with the Davidson solver of
catrina.engine.gasci (complex Hermitian, Kramers-unrestricted determinants, any spinor Hamiltonian:
nonrelativistic, two-component or four-component no-pair). The cycle repeats until no determinant is added.

Perturbative stage:  E_PT2 = sum_{a not in V} |sum_i H_ai c_i|^2 / (E_var - H_aa),  over all single and double
excitations a of the variational determinants with |H_ai c_i| > eps2 (eps2 = 0: complete). As eps1 -> 0 the
variational energy tends to full CI.
"""
from __future__ import annotations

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
def _connected(lo, hi, h, eri, norb, ci_abs, thresh, out_lo, out_hi, out_v):
    """All single and double excitations J of determinant (lo, hi) with |<J|H|I>| * ci_abs > thresh;
    returns their count (arrays are filled from position 0)."""
    occ = np.empty(norb, dtype=np.int64)
    vir = np.empty(norb, dtype=np.int64)
    ne = g._occ_list(lo, hi, norb, occ)
    nv = 0
    for p in range(norb):
        if not g._test(lo, hi, p):
            vir[nv] = p
            nv += 1
    n = 0
    for x in range(ne):
        i = occ[x]
        s1 = g._count_below(lo, hi, i)
        l1, h1 = g._flip(lo, hi, i)
        for y in range(nv):
            a = vir[y]
            s2 = g._count_below(l1, h1, a)
            l2, h2 = g._flip(l1, h1, a)
            sign = 1.0 if ((s1 + s2) % 2 == 0) else -1.0
            v = h[a, i]
            for z in range(ne):
                kk = occ[z]
                if kk == i:
                    continue
                v += eri[a, i, kk, kk] - eri[a, kk, kk, i]
            v = sign * v
            if abs(v) * ci_abs > thresh:
                out_lo[n] = l2; out_hi[n] = h2; out_v[n] = v
                n += 1
    for x in range(ne):
        i = occ[x]
        si = g._count_below(lo, hi, i)
        l1, h1 = g._flip(lo, hi, i)
        for x2 in range(x + 1, ne):
            j = occ[x2]
            sj = g._count_below(l1, h1, j)
            l2, h2 = g._flip(l1, h1, j)
            for y in range(nv):
                b = vir[y]
                sb = g._count_below(l2, h2, b)
                l3, h3 = g._flip(l2, h2, b)
                for y2 in range(y + 1, nv):
                    a = vir[y2]
                    v = eri[a, i, b, j] - eri[a, j, b, i]
                    if abs(v) * ci_abs <= thresh:
                        continue
                    sa = g._count_below(l3, h3, a)
                    l4, h4 = g._flip(l3, h3, a)
                    sign = 1.0 if ((si + sj + sb + sa) % 2 == 0) else -1.0
                    out_lo[n] = l4; out_hi[n] = h4; out_v[n] = sign * v
                    n += 1
    return n


def _sorted_unique(dets):
    d = np.unique(dets[:, [1, 0]], axis=0)[:, [1, 0]]          # sort by (hi, lo)
    return np.ascontiguousarray(d, dtype=np.uint64)


class HeatBathCI:
    def __init__(self, h, eri, nelec, ecore=0.0, log=print):
        self.h = np.ascontiguousarray(h, dtype=np.complex128)
        self.eri = np.ascontiguousarray(eri, dtype=np.complex128)
        self.norb, self.nelec, self.ecore, self.log = self.h.shape[0], int(nelec), float(ecore), log
        if self.norb > g.MAX_ORB:
            raise ValueError("at most 128 spinors")
        ne, nv = self.nelec, self.norb - self.nelec
        self._buf = ne * nv + (ne * (ne - 1) // 2) * (nv * (nv - 1) // 2)

    def _excitations(self, det, cabs, thresh):
        lo = np.empty(self._buf, np.uint64); hi = np.empty(self._buf, np.uint64); v = np.empty(self._buf, np.complex128)
        n = _connected(np.uint64(det[0]), np.uint64(det[1]), self.h, self.eri, self.norb, cabs, thresh, lo, hi, v)
        return lo[:n], hi[:n], v[:n]

    def _solve(self, dets, guess=None, nroots=1):
        diag = g._diag(dets, self.h, self.eri, self.norb)

        def apply(C):
            C = np.ascontiguousarray(C, dtype=np.complex128)
            if C.ndim == 1:
                C = C[:, None]
            S = np.zeros_like(C)
            g._sigma(dets, self.h, self.eri, self.norb, C, S)
            return S
        e, X, conv = g.davidson(apply, diag, nroots, guess=guess, tol=1e-9, max_iter=300)
        return np.asarray(e), X

    def kernel(self, eps1=1e-4, eps2=1e-8, max_cycles=30, nroots=1):
        t0 = time.perf_counter()
        ref = np.zeros((1, 2), np.uint64)
        for p in range(self.nelec):
            if p < 64:
                ref[0, 0] |= np.uint64(1) << np.uint64(p)
            else:
                ref[0, 1] |= np.uint64(1) << np.uint64(p - 64)
        dets = ref
        c = np.ones((1, 1), complex)
        e = None
        for cyc in range(1, max_cycles + 1):
            new = [dets]
            for I in range(dets.shape[0]):
                lo, hi, _ = self._excitations(dets[I], float(np.max(np.abs(c[I]))), eps1)
                if lo.size:
                    new.append(np.stack([lo, hi], axis=1))
            cand = _sorted_unique(np.concatenate(new))
            added = cand.shape[0] - dets.shape[0]
            # previous coefficients as the guess
            guess = np.zeros((cand.shape[0], c.shape[1]), complex)
            pos = {(int(a), int(b)): k for k, (a, b) in enumerate(cand)}
            for I in range(dets.shape[0]):
                guess[pos[(int(dets[I, 0]), int(dets[I, 1]))]] = c[I]
            dets = cand
            e, c = self._solve(dets, guess=guess if cyc > 1 else None, nroots=nroots)
            self.log(f"HCI cycle {cyc}: {dets.shape[0]} determinants (+{added}), E_var = {e[0] + self.ecore:.12f}")
            if added == 0:
                break
        self.dets, self.ci, self.e_var = dets, c, e + self.ecore
        self.e_pt2 = self.pt2(eps2)
        self.e_tot = self.e_var[0] + self.e_pt2
        self.seconds = time.perf_counter() - t0
        self.log(f"HCI: E_var = {self.e_var[0]:.12f}, E_PT2 = {self.e_pt2:.12f}, E = {self.e_tot:.12f} "
                 f"({dets.shape[0]} determinants, {self.seconds:.1f} s)")
        return self.e_tot

    def pt2(self, eps2=1e-8, root=0):
        """Epstein-Nesbet second-order energy of the determinants outside the variational space."""
        dets, c, ev = self.dets, self.ci[:, root], self.e_var[root] - self.ecore
        L, Hh, V = [], [], []
        for I in range(dets.shape[0]):
            lo, hi, v = self._excitations(dets[I], abs(c[I]), eps2)
            L.append(lo); Hh.append(hi); V.append(v * c[I])
        lo, hi, v = np.concatenate(L), np.concatenate(Hh), np.concatenate(V)
        key = np.stack([hi, lo], axis=1)
        uk, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        num = np.zeros(len(uk), complex)
        np.add.at(num, inv, v)
        ext = np.ascontiguousarray(uk[:, [1, 0]], dtype=np.uint64)
        inside = np.array([g._find(dets, ext[k, 0], ext[k, 1]) >= 0 for k in range(len(ext))], bool)
        ext, num = ext[~inside], num[~inside]
        if not len(ext):
            return 0.0
        Haa = g._diag(ext, self.h, self.eri, self.norb)
        return float(np.sum(np.abs(num) ** 2 / (ev - Haa)))
