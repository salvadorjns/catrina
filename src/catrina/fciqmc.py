"""Initiator full configuration interaction quantum Monte Carlo (i-FCIQMC).

Booth, Thom & Alavi, J. Chem. Phys. 131, 054106 (2009) (FCIQMC); Cleland, Booth & Alavi, J. Chem. Phys. 132, 041103
(2010) (initiator approximation); Spencer, Blunt & Foulkes, J. Chem. Phys. 136, 054110 (2012) (the shift, the
projected energy and the plateau). Integer walkers on Slater determinants (alpha string x beta string), uniform
excitation generation, stochastic spawning / death-cloning / annihilation, the shift updated once the target
population is reached, and the projected energy on the Hartree-Fock determinant. Written in numba here (CATRINA's
own code; NECI and HANDE are the reference implementations, both open source).

Determinants are addressed in the full CI space (combinatorial rank of the alpha and beta strings), and the walker
populations are a dense vector over it: this is fast and exact in its bookkeeping but limits the space to about
1e8 determinants (memory); the stochastic sampling itself never enumerates H. With the initiator threshold set to
0 the method is unbiased (original FCIQMC) once the population is past the annihilation plateau.
"""
from __future__ import annotations

import numpy as np
import numba as nb


# ------------------------------------------------------------------------------------------ strings and ranks
def _binom_table(n):
    C = np.zeros((n + 2, n + 2), np.int64)
    for i in range(n + 2):
        C[i, 0] = 1
        for j in range(1, i + 1):
            C[i, j] = C[i - 1, j - 1] + C[i - 1, j]
    return C


@nb.njit(cache=True)
def _rank(s, norb, binom):
    r, k = 0, 0
    for o in range(norb):
        if (s >> o) & 1:
            k += 1
            r += binom[o, k]
    return r


def _strings(norb, n, binom):
    from pyscf.fci import cistring
    s = np.asarray(cistring.make_strings(range(norb), n), np.int64)
    out = np.empty_like(s)
    for x in s:
        out[_rank(int(x), norb, binom)] = x
    return out


# ------------------------------------------------------------------------------------------ matrix elements
@nb.njit(cache=True)
def _occ(s, norb, out):
    k = 0
    for o in range(norb):
        if (s >> o) & 1:
            out[k] = o
            k += 1
    return k


@nb.njit(cache=True)
def _parity(s, p):
    """(-1)^(number of occupied orbitals below p)."""
    m = s & ((np.int64(1) << p) - 1)
    c = 0
    while m:
        m &= m - 1
        c += 1
    return -1.0 if c & 1 else 1.0


@nb.njit(cache=True)
def _diag(sa, sb, norb, h, g, oa, ob):
    na = _occ(sa, norb, oa)
    nb_ = _occ(sb, norb, ob)
    e = 0.0
    for x in range(na):
        i = oa[x]
        e += h[i, i]
        for y in range(na):
            j = oa[y]
            e += 0.5 * (g[i, i, j, j] - g[i, j, j, i])
        for y in range(nb_):
            e += g[i, i, ob[y], ob[y]]
    for x in range(nb_):
        i = ob[x]
        e += h[i, i]
        for y in range(nb_):
            j = ob[y]
            e += 0.5 * (g[i, i, j, j] - g[i, j, j, i])
    return e


@nb.njit(cache=True)
def _single(s_same, s_other, i, a, norb, h, g, o1, o2):
    """<D'| H |D> for i -> a in one spin string; s_same before the excitation."""
    sg = _parity(s_same, i)
    t = s_same ^ (np.int64(1) << i)
    sg *= _parity(t, a)
    v = h[a, i]
    n1 = _occ(t, norb, o1)
    for x in range(n1):
        k = o1[x]
        v += g[a, i, k, k] - g[a, k, k, i]
    n2 = _occ(s_other, norb, o2)
    for x in range(n2):
        k = o2[x]
        v += g[a, i, k, k]
    return sg * v


@nb.njit(cache=True)
def _double_same(s, i, j, a, b, g):
    """i<j -> a<b in one string. H holds [(ai|bj) - (aj|bi)] a+_a a+_b a_j a_i = -[...] a+_b a+_a a_j a_i, and the
    phase walked below is that of a+_b a+_a a_j a_i."""
    sg = _parity(s, i)
    t = s ^ (np.int64(1) << i)
    sg *= _parity(t, j)
    t ^= np.int64(1) << j
    sg *= _parity(t, a)
    t |= np.int64(1) << a
    sg *= _parity(t, b)
    return -sg * (g[a, i, b, j] - g[a, j, b, i])


@nb.njit(cache=True)
def _double_opp(sa, sb, i, a, j, b, g):
    sg = _parity(sa, i) * _parity(sa ^ (np.int64(1) << i), a)
    sg *= _parity(sb, j) * _parity(sb ^ (np.int64(1) << j), b)
    return sg * g[a, i, b, j]


@nb.njit(cache=True)
def _element(sa, sb, ta, tb, norb, h, g, o1, o2):
    """<T|H|S> for determinants that differ by at most a double excitation (else 0)."""
    da, db = sa ^ ta, sb ^ tb
    na = 0
    m = da
    while m:
        m &= m - 1
        na += 1
    nb_ = 0
    m = db
    while m:
        m &= m - 1
        nb_ += 1
    na //= 2
    nb_ //= 2
    if na + nb_ > 2:
        return 0.0
    if na + nb_ == 0:
        return _diag(sa, sb, norb, h, g, o1, o2)
    holes = np.empty(2, np.int64)
    parts = np.empty(2, np.int64)
    if na == 1 and nb_ == 0:
        i = _lowbit(da & sa)
        a = _lowbit(da & ta)
        return _single(sa, sb, i, a, norb, h, g, o1, o2)
    if nb_ == 1 and na == 0:
        i = _lowbit(db & sb)
        a = _lowbit(db & tb)
        return _single(sb, sa, i, a, norb, h, g, o1, o2)
    if na == 1 and nb_ == 1:
        return _double_opp(sa, sb, _lowbit(da & sa), _lowbit(da & ta), _lowbit(db & sb), _lowbit(db & tb), g)
    s, d, t = (sa, da, ta) if na == 2 else (sb, db, tb)
    _bits2(d & s, holes)
    _bits2(d & t, parts)
    return _double_same(s, holes[0], holes[1], parts[0], parts[1], g)


@nb.njit(cache=True)
def _lowbit(m):
    k = 0
    while not (m >> k) & 1:
        k += 1
    return k


@nb.njit(cache=True)
def _bits2(m, out):
    k, c = 0, 0
    while c < 2:
        if (m >> k) & 1:
            out[c] = k
            c += 1
        k += 1


# ------------------------------------------------------------------------------------------ the propagation
@nb.njit(cache=True)
def _step(pop, pop0, occ_idx, strA, strB, nB, norb, nel_a, nel_b, h, g, Hdiag, binom, tau, shift, n_add, p_single,
          spawn, seed_state):
    """One imaginary-time step: spawning (into `spawn`), death/cloning (in place), with the initiator rule."""
    oa = np.empty(norb, np.int64)
    ob = np.empty(norb, np.int64)
    va = np.empty(norb, np.int64)
    vb = np.empty(norb, np.int64)
    w1 = np.empty(norb, np.int64)
    w2 = np.empty(norb, np.int64)
    N = nel_a + nel_b
    npairs = N * (N - 1) // 2
    for q in range(occ_idx.size):
        idx = occ_idx[q]
        n = pop[idx]
        sgn = 1 if n > 0 else -1
        an = abs(n)
        ia, ib = idx // nB, idx % nB
        sa, sb = strA[ia], strB[ib]
        initiator = an > n_add
        _occ(sa, norb, oa)
        _occ(sb, norb, ob)
        nva = 0
        nvb = 0
        for o in range(norb):
            if not (sa >> o) & 1:
                va[nva] = o
                nva += 1
            if not (sb >> o) & 1:
                vb[nvb] = o
                nvb += 1
        for _w in range(an):
            ta, tb = sa, sb
            hij = 0.0
            pgen = 0.0
            if np.random.random() < p_single:
                e = np.random.randint(N)
                if e < nel_a:
                    if nva == 0:
                        continue
                    i = oa[e]
                    a = va[np.random.randint(nva)]
                    ta = sa ^ (np.int64(1) << i) | (np.int64(1) << a)
                    hij = _single(sa, sb, i, a, norb, h, g, w1, w2)
                    pgen = p_single / N / nva
                else:
                    if nvb == 0:
                        continue
                    i = ob[e - nel_a]
                    a = vb[np.random.randint(nvb)]
                    tb = sb ^ (np.int64(1) << i) | (np.int64(1) << a)
                    hij = _single(sb, sa, i, a, norb, h, g, w1, w2)
                    pgen = p_single / N / nvb
            else:
                if npairs == 0:
                    continue
                e1 = np.random.randint(N)
                e2 = np.random.randint(N - 1)
                if e2 >= e1:
                    e2 += 1
                if e1 > e2:
                    e1, e2 = e2, e1
                if e2 < nel_a:                                   # alpha alpha
                    if nva < 2:
                        continue
                    i, j = oa[e1], oa[e2]
                    x = np.random.randint(nva)
                    y = np.random.randint(nva - 1)
                    if y >= x:
                        y += 1
                    a, b = va[min(x, y)], va[max(x, y)]
                    ta = sa ^ (np.int64(1) << i) ^ (np.int64(1) << j) | (np.int64(1) << a) | (np.int64(1) << b)
                    hij = _double_same(sa, i, j, a, b, g)
                    pgen = (1 - p_single) / npairs / (nva * (nva - 1) / 2)
                elif e1 >= nel_a:                                # beta beta
                    if nvb < 2:
                        continue
                    i, j = ob[e1 - nel_a], ob[e2 - nel_a]
                    x = np.random.randint(nvb)
                    y = np.random.randint(nvb - 1)
                    if y >= x:
                        y += 1
                    a, b = vb[min(x, y)], vb[max(x, y)]
                    tb = sb ^ (np.int64(1) << i) ^ (np.int64(1) << j) | (np.int64(1) << a) | (np.int64(1) << b)
                    hij = _double_same(sb, i, j, a, b, g)
                    pgen = (1 - p_single) / npairs / (nvb * (nvb - 1) / 2)
                else:                                            # alpha beta
                    if nva == 0 or nvb == 0:
                        continue
                    i, j = oa[e1], ob[e2 - nel_a]
                    a = va[np.random.randint(nva)]
                    b = vb[np.random.randint(nvb)]
                    ta = sa ^ (np.int64(1) << i) | (np.int64(1) << a)
                    tb = sb ^ (np.int64(1) << j) | (np.int64(1) << b)
                    hij = _double_opp(sa, sb, i, a, j, b, g)
                    pgen = (1 - p_single) / npairs / (nva * nvb)
            if hij == 0.0:
                continue
            ps = tau * abs(hij) / pgen
            ns = int(ps)
            if np.random.random() < ps - ns:
                ns += 1
            if ns == 0:
                continue
            jdx = _rank(ta, norb, binom) * nB + _rank(tb, norb, binom)
            if not initiator and pop0[jdx] == 0:
                continue                                         # initiator rule: no new determinants
            spawn[jdx] += -sgn * ns if hij > 0 else sgn * ns
        # death / cloning: |tau (H_ii - S)| N_i walkers removed (H_ii > S) or added (H_ii < S), stochastically rounded
        pd = tau * (Hdiag[idx] - shift)
        k = int(abs(pd) * an)
        if np.random.random() < abs(pd) * an - k:
            k += 1
        if pd > 0:
            pop[idx] -= sgn * k
        else:
            pop[idx] += sgn * k


@nb.njit(cache=True)
def _seed(s):
    np.random.seed(s)


@nb.njit(cache=True)
def _hdiag_all(strA, strB, norb, h, g):
    nA, nB = strA.size, strB.size
    out = np.empty(nA * nB)
    o1 = np.empty(norb, np.int64)
    o2 = np.empty(norb, np.int64)
    for x in range(nA):
        for y in range(nB):
            out[x * nB + y] = _diag(strA[x], strB[y], norb, h, g, o1, o2)
    return out


@nb.njit(cache=True)
def _proj_num(pop, occ_idx, strA, strB, nB, ra, rb, norb, h, g):
    """sum_{j != ref} <ref|H|j> N_j."""
    o1 = np.empty(norb, np.int64)
    o2 = np.empty(norb, np.int64)
    s = 0.0
    for q in range(occ_idx.size):
        idx = occ_idx[q]
        sa, sb = strA[idx // nB], strB[idx % nB]
        if sa == ra and sb == rb:
            continue
        s += _element(ra, rb, sa, sb, norb, h, g, o1, o2) * pop[idx]
    return s


class FCIQMC:
    """i-FCIQMC on an active Hamiltonian (h1, eri in the MO basis, `ecore` added to the energies)."""

    def __init__(self, h1, eri, norb, nelec, ecore=0.0, tau=None, target=20000, n_add=3.0, p_single=0.1,
                 damping=0.1, shift_every=10, seed=7, log=print):
        from pyscf import ao2mo
        self.norb = int(norb)
        if self.norb > 62:
            raise SystemExit("fciqmc: at most 62 spatial orbitals (64-bit strings)")
        self.na, self.nb = (int(nelec[0]), int(nelec[1]))
        self.h = np.ascontiguousarray(h1, float)
        self.g = np.ascontiguousarray(ao2mo.restore(1, eri, self.norb), float)
        self.ecore = float(ecore)
        binom = _binom_table(self.norb)
        self.binom = binom
        self.strA = _strings(self.norb, self.na, binom)
        self.strB = _strings(self.norb, self.nb, binom)
        dim = self.strA.size * self.strB.size
        if dim > 1.5e8:
            raise SystemExit(f"fciqmc: {dim:.2e} determinants exceed the dense walker store (1.5e8)")
        self.dim = dim
        self.tau, self.target, self.n_add, self.p_single = tau, int(target), float(n_add), float(p_single)
        self.damping, self.A, self.seed, self.log = float(damping), int(shift_every), int(seed), log

    def kernel(self, steps=20000, equilibrate=None):
        nB = self.strB.size
        Hd = _hdiag_all(self.strA, self.strB, self.norb, self.h, self.g)
        ref = int(np.argmin(Hd))
        ra, rb = self.strA[ref // nB], self.strB[ref % nB]
        e_ref = float(Hd[ref])
        Hd = Hd - e_ref                                          # energies relative to the reference
        if self.tau is None:                                     # tau from the spread of the diagonal
            self.tau = float(min(0.01, 0.5 / max(Hd.max(), 1.0)))
        tau = self.tau
        _seed(self.seed)
        pop = np.zeros(self.dim, np.int64)
        pop[ref] = 10
        spawn = np.zeros(self.dim, np.int64)
        shift, varying = 0.0, False
        nw_old = 10
        hist = []
        for it in range(int(steps)):
            occ = np.flatnonzero(pop)
            spawn[:] = 0
            _step(pop, pop.copy(), occ, self.strA, self.strB, nB, self.norb, self.na, self.nb, self.h, self.g, Hd, self.binom,
                  tau, shift, self.n_add, self.p_single, spawn, 0)
            pop += spawn
            nw = int(np.abs(pop).sum())
            if not varying and nw >= self.target:
                varying = True
                nw_old = nw
                t_var = it
            if varying and (it + 1) % self.A == 0:
                shift -= self.damping / (self.A * tau) * np.log(max(nw, 1) / max(nw_old, 1))
                nw_old = nw
            if (it + 1) % self.A == 0:
                occ = np.flatnonzero(pop)
                num = _proj_num(pop, occ, self.strA, self.strB, nB, ra, rb, self.norb, self.h, self.g)
                hist.append((it + 1, nw, shift, num, float(pop[ref]), varying))
            if (it + 1) % (self.A * 100) == 0:
                last = hist[-1]
                self.log(f"  FCIQMC step {it + 1:7d}  walkers {nw:9d}  shift {shift + e_ref + self.ecore:.8f}  "
                         f"E_proj {e_ref + self.ecore + (last[3] / last[4] if last[4] else 0.0):.8f}")
        H = np.array([(a, b, c, d, e) for a, b, c, d, e, f in hist if f])
        if H.size == 0:
            raise SystemExit("fciqmc: the target population was never reached; raise steps or lower target")
        n0 = len(H) // 4 if equilibrate is None else int(equilibrate)
        H = H[n0:]
        from catrina.methods_extra import blocking_error
        # projected energy as a ratio of means (Spencer et al.): numerator and denominator are averaged separately
        num, den = H[:, 3], H[:, 4]
        e_proj = float(num.mean() / den.mean())
        # error of the ratio by linearization (delta method): y_t = (num_t - E den_t) / <den>, blocked
        m_r, err_r, _ = blocking_error((num - e_proj * den) / den.mean())
        sh, err_sh, _ = blocking_error(H[:, 2])
        self.e_proj = e_ref + self.ecore + e_proj
        self.e_proj_error = err_r
        self.e_shift = e_ref + self.ecore + sh
        self.e_shift_error = err_sh
        self.e_reference = e_ref + self.ecore
        self.walkers = float(H[:, 1].mean())
        self.history = hist
        self.log(f"FCIQMC: E(projected) = {self.e_proj:.8f} +- {err_r:.8f}  E(shift) = {self.e_shift:.8f} +- "
                 f"{err_sh:.8f} Eh  ({self.walkers:.0f} walkers, tau {tau}, initiator n_add {self.n_add})")
        return self.e_proj
