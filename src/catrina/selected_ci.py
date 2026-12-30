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
from catrina.engine.gasci import pnjit, prange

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


NSLOT = 4096                                         # hash slots; a batch is the slots with slot % nb == b


@njit
def _slot(lo, hi):
    x = (lo * np.uint64(0x9E3779B97F4A7C15)) ^ (hi * np.uint64(0xC2B2AE3D27D4EB4F))
    x ^= x >> np.uint64(31)
    return np.int64(x % np.uint64(NSLOT))


@pnjit
def _pt2_count(dets, cvec, h, eri, norb, thresh, bounds, nbuf):
    """Number of connections H_ai c_i to determinants a outside the variational space, per chunk of variational
    determinants and hash slot of a."""
    nch = bounds.shape[0] - 1
    counts = np.zeros((nch, NSLOT), np.int64)
    for ch in prange(nch):
        blo = np.empty(nbuf, np.uint64); bhi = np.empty(nbuf, np.uint64); bv = np.empty(nbuf, np.complex128)
        for I in range(bounds[ch], bounds[ch + 1]):
            m = _connected(dets[I, 0], dets[I, 1], h, eri, norb, abs(cvec[I]), thresh, blo, bhi, bv)
            for k in range(m):
                if g._find(dets, blo[k], bhi[k]) < 0:
                    counts[ch, _slot(blo[k], bhi[k])] += 1
    return counts


@pnjit
def _pt2_fill(dets, cvec, h, eri, norb, thresh, bounds, nbuf, nb, b, offsets, out_lo, out_hi, out_v):
    """The connections of batch b (slots with slot % nb == b), each chunk at its own offset."""
    nch = bounds.shape[0] - 1
    for ch in prange(nch):
        blo = np.empty(nbuf, np.uint64); bhi = np.empty(nbuf, np.uint64); bv = np.empty(nbuf, np.complex128)
        pos = offsets[ch]
        for I in range(bounds[ch], bounds[ch + 1]):
            cI = cvec[I]
            m = _connected(dets[I, 0], dets[I, 1], h, eri, norb, abs(cI), thresh, blo, bhi, bv)
            for k in range(m):
                if _slot(blo[k], bhi[k]) % nb != b:
                    continue
                if g._find(dets, blo[k], bhi[k]) >= 0:
                    continue
                out_lo[pos] = blo[k]
                out_hi[pos] = bhi[k]
                out_v[pos] = bv[k] * cI
                pos += 1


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
        if not conv:
            import os
            if os.environ.get("CATRINA_ALLOW_UNCONVERGED") != "1":
                raise RuntimeError(f"selected CI: Davidson did not converge in the space of {len(dets)} "
                                   f"determinants; CATRINA_ALLOW_UNCONVERGED=1 keeps the vectors")
        self.davidson_converged = bool(conv)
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
        """Epstein-Nesbet second-order energy of the determinants outside the variational space. The external
        determinants are processed in hash batches sized to the memory budget, in parallel over the variational
        determinants (SbH3 with 281,702 variational determinants: holding every connection at once was killed by
        the 256 GB limit)."""
        dets, c, ev = self.dets, np.ascontiguousarray(self.ci[:, root]), self.e_var[root] - self.ecore
        nd = dets.shape[0]
        nch = int(min(nd, 64 * max(1, _threads())))
        bounds = np.linspace(0, nd, nch + 1).astype(np.int64)
        counts = _pt2_count(dets, c, self.h, self.eri, self.norb, eps2, bounds, self._buf)
        ntot = int(counts.sum())
        if ntot == 0:
            return 0.0
        try:
            from catrina.engine.correlated import _budget_mb
            budget = _budget_mb() * 2 ** 20
        except Exception:
            budget = 4e9
        per = 32.0 * 4                                  # lo, hi, value and the sorting copies
        nb = 1
        while nb < NSLOT and ntot * per / nb > 0.5 * budget:
            nb *= 2
        if nb > 1:
            self.log(f"HCI PT2: {ntot} connections outside the variational space, in {nb} batches")
        slots = np.arange(NSLOT)
        e2 = 0.0
        for b in range(nb):
            per_chunk = counts[:, slots % nb == b].sum(axis=1)
            n = int(per_chunk.sum())
            if n == 0:
                continue
            offsets = np.concatenate([[0], np.cumsum(per_chunk)[:-1]]).astype(np.int64)
            lo = np.empty(n, np.uint64); hi = np.empty(n, np.uint64); v = np.empty(n, complex)
            _pt2_fill(dets, c, self.h, self.eri, self.norb, eps2, bounds, self._buf, nb, b, offsets, lo, hi, v)
            order = np.lexsort((lo, hi))
            lo, hi, v = lo[order], hi[order], v[order]
            del order
            start = np.ones(n, bool)
            start[1:] = (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
            idx = np.flatnonzero(start)
            num = np.add.reduceat(v, idx)
            ext = np.ascontiguousarray(np.stack([lo[idx], hi[idx]], axis=1), dtype=np.uint64)
            del lo, hi, v, start
            Haa = g._diag(ext, self.h, self.eri, self.norb)
            e2 += float(np.sum(np.abs(num) ** 2 / (ev - Haa)))
        return e2


def _threads():
    try:
        import numba
        return numba.get_num_threads()
    except Exception:
        return 1


class CIPSI(HeatBathCI):
    """Configuration interaction by perturbation with multiconfigurational zeroth-order wave functions selected
    iteratively (Huron, Malrieu & Rancurel, J. Chem. Phys. 58, 5745 (1973); Evangelista, J. Chem. Phys. 140, 124114
    (2014); Garniron et al., J. Chem. Theory Comput. 15, 3591 (2019), Quantum Package 2.0).

    Each iteration computes the Epstein-Nesbet contribution e_a = |sum_i H_ai c_i|^2 / (E_var - H_aa) of every
    single and double excitation a of the variational space, adds the determinants with the largest |e_a| until
    the space has grown by the factor ``growth``, and re-solves the CI problem; it stops when |E_PT2| < pt2_target
    or the space reaches max_det. The estimates (E_var, E_PT2) of the last iterations are extrapolated linearly to
    E_PT2 = 0, as Quantum Package does. Unlike HCI the selection criterion is the energy contribution itself."""

    def _externals(self, nkeep, root=0):
        """E_PT2 over all externals and the nkeep externals with the most negative contributions. The externals
        are generated in hash batches sized to the memory budget, as in HeatBathCI.pt2 (water/6-31G with every
        connection held at once exceeded 7 GB)."""
        dets, c = self.dets, np.ascontiguousarray(self.ci[:, root])
        ev = self.e_var[root] - self.ecore
        nd = dets.shape[0]
        nch = int(min(nd, 64 * max(1, _threads())))
        bounds = np.linspace(0, nd, nch + 1).astype(np.int64)
        counts = _pt2_count(dets, c, self.h, self.eri, self.norb, 0.0, bounds, self._buf)
        ntot = int(counts.sum())
        if ntot == 0:
            return 0.0, np.zeros((0, 2), np.uint64), np.zeros(0)
        try:
            from catrina.engine.correlated import _budget_mb
            budget = _budget_mb() * 2 ** 20
        except Exception:
            budget = 4e9
        nb = 1
        while nb < NSLOT and ntot * 128.0 / nb > 0.4 * budget:
            nb *= 2
        slots = np.arange(NSLOT)
        e2, keep_d, keep_e = 0.0, np.zeros((0, 2), np.uint64), np.zeros(0)
        for b in range(nb):
            per_chunk = counts[:, slots % nb == b].sum(axis=1)
            n = int(per_chunk.sum())
            if n == 0:
                continue
            offsets = np.concatenate([[0], np.cumsum(per_chunk)[:-1]]).astype(np.int64)
            lo = np.empty(n, np.uint64); hi = np.empty(n, np.uint64); v = np.empty(n, complex)
            _pt2_fill(dets, c, self.h, self.eri, self.norb, 0.0, bounds, self._buf, nb, b, offsets, lo, hi, v)
            order = np.lexsort((lo, hi))
            lo, hi, v = lo[order], hi[order], v[order]
            del order
            start = np.ones(n, bool)
            start[1:] = (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
            idx = np.flatnonzero(start)
            num = np.add.reduceat(v, idx)
            ext = np.ascontiguousarray(np.stack([lo[idx], hi[idx]], axis=1), dtype=np.uint64)
            del lo, hi, v, start
            e = np.abs(num) ** 2 / (ev - g._diag(ext, self.h, self.eri, self.norb))
            e2 += float(np.sum(e))
            keep_d, keep_e = np.concatenate([keep_d, ext]), np.concatenate([keep_e, e])
            if len(keep_e) > nkeep:
                sel = np.argpartition(keep_e, nkeep - 1)[:nkeep]
                keep_d, keep_e = keep_d[sel], keep_e[sel]
        return e2, keep_d, keep_e

    def kernel(self, pt2_target=1e-5, growth=2.0, max_det=200000, max_iter=40, nroots=1):
        t0 = time.perf_counter()
        ref = np.zeros((1, 2), np.uint64)
        for p in range(self.nelec):
            ref[0, p // 64] |= np.uint64(1) << np.uint64(p % 64)
        self.dets = ref
        e, c = self._solve(self.dets, nroots=nroots)
        self.e_var, self.ci = e + self.ecore, c
        self.history = []
        for it in range(1, max_iter + 1):
            nadd = int(max(1, min((growth - 1) * self.dets.shape[0], max_det - self.dets.shape[0])))
            e_pt2, ext, ea = self._externals(nadd)
            self.history.append({"ndet": int(self.dets.shape[0]), "e_var": float(self.e_var[0]), "e_pt2": e_pt2})
            self.log(f"CIPSI {it}: {self.dets.shape[0]} determinants, E_var = {self.e_var[0]:.12f}, "
                     f"E_PT2 = {e_pt2:.3e}")
            if abs(e_pt2) < pt2_target or ext.shape[0] == 0 or self.dets.shape[0] >= max_det:
                break
            pick = np.argsort(ea)[:nadd]                       # most negative contributions first
            new = _sorted_unique(np.concatenate([self.dets, ext[pick]]))
            guess = np.zeros((new.shape[0], self.ci.shape[1]), complex)
            pos = {(int(a), int(b)): k for k, (a, b) in enumerate(new)}
            for I in range(self.dets.shape[0]):
                guess[pos[(int(self.dets[I, 0]), int(self.dets[I, 1]))]] = self.ci[I]
            self.dets = new
            e, c = self._solve(new, guess=guess, nroots=nroots)
            self.e_var, self.ci = e + self.ecore, c
        self.e_pt2 = self.history[-1]["e_pt2"]
        self.e_tot = float(self.e_var[0] + self.e_pt2)
        h = self.history[-3:]
        if len(h) >= 2:
            x = np.array([q["e_pt2"] for q in h])
            y = np.array([q["e_var"] for q in h])
            self.e_extrapolated = float(np.polyval(np.polyfit(x, y, 1), 0.0))
        else:
            self.e_extrapolated = self.e_tot
        self.seconds = time.perf_counter() - t0
        return self.e_tot
