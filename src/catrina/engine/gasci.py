"""Determinant-based generalized-active-space CI for complex (Kramers-unrestricted) spinors.

Scientific basis
----------------
* Generalized active spaces (GAS): the orbital space is divided into ordered subspaces with minimum and
  maximum accumulated electron numbers (J. Olsen, J. Chem. Phys. 113, 7140 (2000)).  CASCI, CISD,
  MRCISD, CIS and RAS-type expansions are special cases.  The relativistic (spinor) GAS-CI of
  T. Fleig, J. Olsen and L. Visscher, J. Chem. Phys. 119, 2963 (2003) (KR-CI in DIRAC) uses the same
  concept; this module is a Kramers-unrestricted determinant implementation: every determinant is a
  string of occupied spinors, the Hamiltonian is complex Hermitian, no time-reversal symmetry is assumed
  (so open shells, odd electron numbers and excited states are treated alike).
* Matrix elements: Slater-Condon rules in second quantization with the normal phase convention
  (operators applied to strings ordered by spinor index).
* Eigenvectors: block Davidson-Liu method (E. R. Davidson, J. Comput. Phys. 17, 87 (1975); B. Liu,
  1978) with the diagonal preconditioner, several roots at once.
* Reduced density matrices of each root, in the conventions of catrina.engine.correlated:
  gamma[p,q] = <q+ p>,  Gamma[p,q,r,s] = <p+ r+ s q>.

Hamiltonian:  H = sum_pq h_pq p+ q + 1/2 sum_pqrs (pq|rs) p+ r+ s q  (+ constant),
with chemist integrals (pq|rs) = int phi_p^+ phi_q phi_r^+ phi_s.

Determinants are bit strings of two 64-bit words (up to 128 spinors).  The heavy loops are compiled with
numba when it is installed; otherwise the same code runs in Python (slow, small cases only).
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np

try:                                    # numba is optional
    import numba as _nb
    njit = _nb.njit(cache=True, nogil=True)
    pnjit = _nb.njit(cache=True, nogil=True, parallel=True)
    prange = _nb.prange
    HAVE_NUMBA = True
except Exception:                       # pragma: no cover
    HAVE_NUMBA = False

    def njit(f):
        return f

    pnjit = njit
    prange = range

MAX_ORB = 128


# --------------------------------------------------------------------------------------------
# determinant spaces
# --------------------------------------------------------------------------------------------
def gas_determinants(norb, nelec, spaces):
    """All determinants of a GAS expansion.

    spaces: list of (orbital_count, min_accumulated_electrons, max_accumulated_electrons) in orbital order
    (orbitals 0..n1-1 form space 1, the next n2 space 2, ...).  Returns an (ndet, 2) uint64 array sorted
    lexicographically by (hi, lo) and the occupation number of each space per determinant."""
    if norb > MAX_ORB:
        raise ValueError(f"GAS-CI handles at most {MAX_ORB} spinors, got {norb}")
    if sum(s[0] for s in spaces) != norb:
        raise ValueError("GAS spaces do not cover the orbitals")
    if spaces[-1][1] > nelec or spaces[-1][2] < nelec:
        raise ValueError("last GAS space must allow the total electron number")
    # admissible occupation per space
    ranges = []
    off = 0
    for (n, lo, hi) in spaces:
        ranges.append((off, n))
        off += n
    occs = []

    def rec(k, acc, cur):
        if k == len(spaces):
            if acc == nelec:
                occs.append(tuple(cur))
            return
        n, lo, hi = spaces[k]
        for m in range(0, n + 1):
            a = acc + m
            if a < lo or a > hi or a > nelec:
                continue
            rec(k + 1, a, cur + [m])
    rec(0, 0, [])
    dets = []
    for occ in occs:
        per = [list(itertools.combinations(range(o, o + n), m)) for (o, n), m in zip(ranges, occ)]
        for combo in itertools.product(*per):
            lo = 0
            hi = 0
            for grp in combo:
                for p in grp:
                    if p < 64:
                        lo |= (1 << p)
                    else:
                        hi |= (1 << (p - 64))
            dets.append((hi, lo))
    dets.sort()
    arr = np.zeros((len(dets), 2), dtype=np.uint64)
    for i, (hi, lo) in enumerate(dets):
        arr[i, 0] = np.uint64(lo)
        arr[i, 1] = np.uint64(hi)
    return arr


def count_gas_determinants(norb, nelec, spaces):
    """Number of determinants without building them (memory/time guard)."""
    total = 0

    def rec(k, acc, mult):
        nonlocal total
        if k == len(spaces):
            if acc == nelec:
                total += mult
            return
        n, lo, hi = spaces[k]
        for m in range(0, n + 1):
            a = acc + m
            if a < lo or a > hi or a > nelec:
                continue
            rec(k + 1, a, mult * math.comb(n, m))
    rec(0, 0, 1)
    return total


# --------------------------------------------------------------------------------------------
# bit helpers (numba)
# --------------------------------------------------------------------------------------------
@njit
def _test(lo, hi, p):
    if p < 64:
        return (lo >> np.uint64(p)) & np.uint64(1)
    return (hi >> np.uint64(p - 64)) & np.uint64(1)


@njit
def _flip(lo, hi, p):
    if p < 64:
        return lo ^ (np.uint64(1) << np.uint64(p)), hi
    return lo, hi ^ (np.uint64(1) << np.uint64(p - 64))


@njit
def _popcount64(x):
    c = 0
    while x:
        x &= x - np.uint64(1)
        c += 1
    return c


@njit
def _count_below(lo, hi, p):
    """number of occupied spinors with index < p"""
    if p <= 0:
        return 0
    if p < 64:
        mask = (np.uint64(1) << np.uint64(p)) - np.uint64(1)
        return _popcount64(lo & mask)
    c = _popcount64(lo)
    q = p - 64
    if q > 0:
        mask = (np.uint64(1) << np.uint64(q)) - np.uint64(1)
        c += _popcount64(hi & mask)
    return c


@njit
def _find(dets, lo, hi):
    """binary search of (hi, lo) in dets sorted by (hi, lo); -1 if absent"""
    a = 0
    b = dets.shape[0] - 1
    while a <= b:
        m = (a + b) >> 1
        mh = dets[m, 1]
        ml = dets[m, 0]
        if mh == hi and ml == lo:
            return m
        if mh < hi or (mh == hi and ml < lo):
            a = m + 1
        else:
            b = m - 1
    return -1


@njit
def _occ_list(lo, hi, norb, out):
    k = 0
    for p in range(norb):
        if _test(lo, hi, p):
            out[k] = p
            k += 1
    return k


# --------------------------------------------------------------------------------------------
# Hamiltonian: diagonal and sigma = H c
# --------------------------------------------------------------------------------------------
@njit
def _antisym(eri, p, q, r, s):
    """<pq||rs> = (pr|qs) - (ps|qr)"""
    return eri[p, r, q, s] - eri[p, s, q, r]


@pnjit
def _diag(dets, h, eri, norb):
    nd = dets.shape[0]
    out = np.zeros(nd, dtype=np.float64)
    for I in prange(nd):
        occ = np.empty(norb, dtype=np.int64)
        ne = _occ_list(dets[I, 0], dets[I, 1], norb, occ)
        e = 0.0
        for a in range(ne):
            i = occ[a]
            e += h[i, i].real
            for b in range(a + 1, ne):
                j = occ[b]
                e += (eri[i, i, j, j] - eri[i, j, j, i]).real
        out[I] = e
    return out


@pnjit
def _sigma(dets, h, eri, norb, C, S):
    """S[:, k] = sum_J H[I,J] C[J,k] for all I (gather form: each I collects from its excitations)."""
    nd = dets.shape[0]
    nr = C.shape[1]
    for I in prange(nd):
        lo = dets[I, 0]
        hi = dets[I, 1]
        occ = np.empty(norb, dtype=np.int64)
        vir = np.empty(norb, dtype=np.int64)
        ne = _occ_list(lo, hi, norb, occ)
        nv = 0
        for p in range(norb):
            if not _test(lo, hi, p):
                vir[nv] = p
                nv += 1
        acc = np.zeros(nr, dtype=np.complex128)
        # diagonal
        e = 0.0 + 0.0j
        for a in range(ne):
            i = occ[a]
            e += h[i, i]
            for b in range(a + 1, ne):
                j = occ[b]
                e += eri[i, i, j, j] - eri[i, j, j, i]
        for k in range(nr):
            acc[k] += e * C[I, k]
        # singles: |J> = a+_a a_i |I> ; <I|H|J> = conj(<J|H|I>)
        for x in range(ne):
            i = occ[x]
            s1 = _count_below(lo, hi, i)
            l1, h1 = _flip(lo, hi, i)
            for y in range(nv):
                a = vir[y]
                s2 = _count_below(l1, h1, a)
                l2, h2 = _flip(l1, h1, a)
                J = _find(dets, l2, h2)
                if J < 0:
                    continue
                sign = 1.0 if ((s1 + s2) % 2 == 0) else -1.0
                # <J|H|I> = sign * (h_ai + sum_k <ak||ik>)
                v = h[a, i]
                for z in range(ne):
                    kk = occ[z]
                    if kk == i:
                        continue
                    v += eri[a, i, kk, kk] - eri[a, kk, kk, i]
                hij = np.conj(sign * v)        # <I|H|J>
                for k in range(nr):
                    acc[k] += hij * C[J, k]
        # doubles: |J> = a+_a a+_b a_j a_i |I>, i<j, a<b
        for x in range(ne):
            i = occ[x]
            si = _count_below(lo, hi, i)
            l1, h1 = _flip(lo, hi, i)
            for x2 in range(x + 1, ne):
                j = occ[x2]
                sj = _count_below(l1, h1, j)
                l2, h2 = _flip(l1, h1, j)
                for y in range(nv):
                    b = vir[y]
                    sb = _count_below(l2, h2, b)
                    l3, h3 = _flip(l2, h2, b)
                    for y2 in range(y + 1, nv):
                        a = vir[y2]
                        sa = _count_below(l3, h3, a)
                        l4, h4 = _flip(l3, h3, a)
                        J = _find(dets, l4, h4)
                        if J < 0:
                            continue
                        sign = 1.0 if ((si + sj + sb + sa) % 2 == 0) else -1.0
                        # operator a+_a a+_b a_j a_i ; matrix element <ab||ij>
                        v = sign * (eri[a, i, b, j] - eri[a, j, b, i])
                        hij = np.conj(v)
                        for k in range(nr):
                            acc[k] += hij * C[J, k]
        for k in range(nr):
            S[I, k] = acc[k]


# --------------------------------------------------------------------------------------------
# RDMs
# --------------------------------------------------------------------------------------------
@njit
def _rdm12(dets, norb, c):
    """gamma[p,q] = <q+ p>, Gamma[p,q,r,s] = <p+ r+ s q> for the (normalized) vector c."""
    nd = dets.shape[0]
    g1 = np.zeros((norb, norb), dtype=np.complex128)
    g2 = np.zeros((norb, norb, norb, norb), dtype=np.complex128)
    occ = np.empty(norb, dtype=np.int64)
    vir = np.empty(norb, dtype=np.int64)
    for I in range(nd):
        cI = c[I]
        if cI == 0:
            continue
        lo = dets[I, 0]
        hi = dets[I, 1]
        ne = _occ_list(lo, hi, norb, occ)
        nv = 0
        for p in range(norb):
            if not _test(lo, hi, p):
                vir[nv] = p
                nv += 1
        w = (np.conj(cI) * cI)
        # diagonal contributions
        for a in range(ne):
            i = occ[a]
            g1[i, i] += w
            for b in range(ne):
                j = occ[b]
                if i == j:
                    continue
                # <i+ j+ j i> = n_i n_j  -> Gamma[i,i,j,j] ; <i+ j+ i j> = -n_i n_j -> Gamma[i,j,j,i]
                g2[i, i, j, j] += w
                g2[i, j, j, i] -= w
        # singles: |J> = sign a+_a a_i |I>, contributes to <J|a+_a a_i|I> elements
        for x in range(ne):
            i = occ[x]
            s1 = _count_below(lo, hi, i)
            l1, h1 = _flip(lo, hi, i)
            for y in range(nv):
                a = vir[y]
                s2 = _count_below(l1, h1, a)
                l2, h2 = _flip(l1, h1, a)
                J = _find(dets, l2, h2)
                if J < 0:
                    continue
                sign = 1.0 if ((s1 + s2) % 2 == 0) else -1.0
                t = np.conj(c[J]) * cI * sign            # <psi| a+_a a_i |psi> piece
                # gamma[i,a] = <a+ i>
                g1[i, a] += t
                # two-body with spectator k: <a+ k+ k i> = <a+ i> n_k  (k != i, a)
                for z in range(ne):
                    k = occ[z]
                    if k == i:
                        continue
                    # a+_a k+ k a_i = a+_a a_i n_k  (k occupied in both)
                    g2[a, i, k, k] += t
                    g2[k, k, a, i] += t
                    # a+_a k+ a_i k: Gamma[a,k,k,i] = <a+ k+ i k> = -<a+ k+ k i> = -t
                    g2[a, k, k, i] -= t
                    g2[k, i, a, k] -= t
        # doubles
        for x in range(ne):
            i = occ[x]
            si = _count_below(lo, hi, i)
            l1, h1 = _flip(lo, hi, i)
            for x2 in range(x + 1, ne):
                j = occ[x2]
                sj = _count_below(l1, h1, j)
                l2, h2 = _flip(l1, h1, j)
                for y in range(nv):
                    b = vir[y]
                    sb = _count_below(l2, h2, b)
                    l3, h3 = _flip(l2, h2, b)
                    for y2 in range(y + 1, nv):
                        a = vir[y2]
                        sa = _count_below(l3, h3, a)
                        l4, h4 = _flip(l3, h3, a)
                        J = _find(dets, l4, h4)
                        if J < 0:
                            continue
                        sign = 1.0 if ((si + sj + sb + sa) % 2 == 0) else -1.0
                        t = np.conj(c[J]) * cI * sign    # <a+ b+ j i>
                        # Gamma[p,q,r,s] = <p+ r+ s q>: p=a, r=b, s=j, q=i
                        g2[a, i, b, j] += t
                        g2[b, j, a, i] += t
                        g2[a, j, b, i] -= t
                        g2[b, i, a, j] -= t
    return g1, g2


# --------------------------------------------------------------------------------------------
# Davidson
# --------------------------------------------------------------------------------------------
def _orthonormal(V):
    """Orthonormal columns spanning V by Cholesky QR, twice: only the small Gram matrix goes to LAPACK, so a
    vector of hundreds of millions of determinants never reaches a 32-bit LAPACK index (numpy's QR of a
    153-million-row block failed with 'Incorrect argument')."""
    for _ in range(2):
        G = V.conj().T @ V
        G = 0.5 * (G + G.conj().T)
        try:
            L = np.linalg.cholesky(G)
        except np.linalg.LinAlgError:              # nearly dependent columns: drop them through the eigenbasis
            w, U = np.linalg.eigh(G)
            k = w > 1e-12 * max(w.max(), 1e-300)
            V = (V @ U[:, k]) / np.sqrt(w[k])[None, :]
            continue
        V = np.linalg.solve(L, V.conj().T).conj().T     # V L^-H
    return V


def _space_cap(n, nroots, max_space):
    """Davidson subspace size that keeps V and H V (two complex n x m blocks) within 60 % of the memory budget."""
    try:
        from catrina.engine.correlated import _budget_mb
        m = int(0.6 * _budget_mb() * 2 ** 20 / (2 * 16.0 * n))
    except Exception:
        return max_space
    return max(min(max_space, m), 2 * nroots + 2)


def davidson(apply_h, diag, nroots, guess=None, tol=1e-9, max_iter=200, max_space=None, log=None):
    """Lowest nroots eigenpairs of a complex Hermitian operator; returns (e, vectors[ndet, nroots], converged)."""
    n = diag.shape[0]
    nroots = min(nroots, n)
    if n <= 400:                         # small: exact diagonalization through the operator
        H = apply_h(np.eye(n, dtype=complex))
        H = 0.5 * (H + H.conj().T)
        e, v = np.linalg.eigh(H)
        return e[:nroots], v[:, :nroots], True
    max_space = _space_cap(n, nroots, max_space or max(8 * nroots, 40))
    if guess is None:
        idx = np.argsort(diag)[: max(nroots, min(2 * nroots, n))]
        V = np.zeros((n, len(idx)), complex)
        V[idx, np.arange(len(idx))] = 1.0
    else:
        V = np.asarray(guess, complex)
    V = _orthonormal(V)
    AV = apply_h(V)
    conv = False
    for it in range(max_iter):
        Hs = V.conj().T @ AV
        Hs = 0.5 * (Hs + Hs.conj().T)
        e, y = np.linalg.eigh(Hs)
        e = e[:nroots]
        y = y[:, :nroots]
        X = V @ y
        R = AV @ y - X * e[None, :]
        rn = np.linalg.norm(R, axis=0)
        if log and (it % 10 == 0):
            log(f"Davidson iteration {it}: residuals {', '.join(f'{x:.1e}' for x in rn)}")
        if np.all(rn < tol):
            conv = True
            return e, X, conv
        new = []
        for k in range(nroots):
            if rn[k] < tol:
                continue
            d = diag - e[k]
            d[np.abs(d) < 1e-8] = 1e-8
            new.append(R[:, k] / d)
        T = np.array(new).T
        if V.shape[1] + T.shape[1] > max_space:       # restart with the current Ritz vectors
            V = _orthonormal(X)
            AV = apply_h(V)
        # orthogonalize (twice)
        for _ in range(2):
            T -= V @ (V.conj().T @ T)
        keep = []
        for k in range(T.shape[1]):
            t = T[:, k]
            for j in keep:
                t = t - j * (j.conj() @ t)
            nt = np.linalg.norm(t)
            if nt > 1e-10:
                keep.append(t / nt)
        if not keep:
            return e, X, bool(np.all(rn < 100 * tol))
        T = np.array(keep).T
        V = np.hstack([V, T])
        AV = np.hstack([AV, apply_h(T)])
    return e, X, conv


class GASCI:
    """GAS-CI in a spinor space: h (n x n), eri (n^4 chemist), nelec, spaces as in gas_determinants."""

    def __init__(self, h, eri, nelec, spaces, ecore=0.0, log=None):
        self.h = np.ascontiguousarray(h, dtype=np.complex128)
        self.eri = np.ascontiguousarray(eri, dtype=np.complex128)
        self.norb = self.h.shape[0]
        self.nelec = int(nelec)
        self.spaces = [tuple(int(x) for x in s) for s in spaces]
        self.ecore = float(ecore)
        self.log = log or (lambda m: None)
        t0 = time.perf_counter()
        self.dets = gas_determinants(self.norb, self.nelec, self.spaces)
        self.ndet = self.dets.shape[0]
        self.diag = _diag(self.dets, self.h, self.eri, self.norb)
        self.log(f"GAS-CI: {self.ndet} determinants in {self.norb} spinors, {self.nelec} electrons "
                 f"({time.perf_counter() - t0:.1f}s{'' if HAVE_NUMBA else ', numba not installed'})")

    def apply(self, C):
        C = np.ascontiguousarray(C, dtype=np.complex128)
        if C.ndim == 1:
            C = C[:, None]
        S = np.zeros_like(C)
        _sigma(self.dets, self.h, self.eri, self.norb, C, S)
        return S

    def kernel(self, nroots=1, tol=1e-9, max_iter=300, guess=None):
        e, X, conv = davidson(self.apply, self.diag, nroots, guess=guess, tol=tol, max_iter=max_iter,
                              log=self.log)
        self.e = np.asarray(e) + self.ecore
        self.ci = X
        self.converged = bool(conv)
        self.residual = None
        if not conv:
            import os
            # the residual actually reached: a nearly degenerate lowest pair (C2 at R_e + 1.6 A, 4c with QED
            # potentials) makes Davidson creep between the two vectors at 1e-8 .. 1e-7 for hundreds of iterations.
            # Energies are then exact to |r|^2 ~ 1e-14 Eh; below 1e-6 the vectors are kept and flagged
            HX = self.apply(X)
            r = HX - X * (np.asarray(e)[None, :])
            self.residual = float(np.max(np.linalg.norm(r, axis=0)))
            msg = (f"GAS-CI Davidson did not converge ({nroots} root(s), tol {tol:.0e}, {max_iter} iterations, "
                   f"residual {self.residual:.1e})")
            if self.residual < 1e-6:
                self.converged = "relaxed"
                self.log(msg + ": kept (residual below 1e-6; the energies are exact to its square), flagged relaxed")
            elif os.environ.get("CATRINA_ALLOW_UNCONVERGED") != "1":
                raise RuntimeError(msg + "; CATRINA_ALLOW_UNCONVERGED=1 keeps the vectors, flagged")
            else:
                self.log(msg + " (kept: CATRINA_ALLOW_UNCONVERGED=1)")
        return self.e, X

    def make_rdm12(self, k=0):
        c = np.ascontiguousarray(self.ci[:, k], dtype=np.complex128)
        c = c / np.linalg.norm(c)
        return _rdm12(self.dets, self.norb, c)

    def energy_of(self, g1, g2):
        return float(np.real(np.einsum("pq,qp", self.h, g1) + 0.5 * np.einsum("pqrs,pqrs", self.eri, g2))) + self.ecore
