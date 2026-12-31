"""Seniority-zero (pair) wave functions: orbital-optimized DOCI and Kramers-paired spinor DOCI.

Pair wave functions place every electron pair in one orbital (an antisymmetrized product of interacting geminals,
the space of AP1roG/pCCD; Limacher et al., J. Chem. Theory Comput. 9, 1394 (2013); Boguslawski et al., J. Chem.
Phys. 140, 214114 (2014)). Their quality depends on the orbitals, so the orbitals are optimized.

OO-DOCI (nonrelativistic, closed shell): the full CI of the pair configurations S (sets of doubly occupied spatial
orbitals) with the orbitals made stationary by the generalized-Fock gradient of its 1- and 2-RDM. The seniority-zero
2-RDM (spin-summed, chemists' order, E = sum h_pq g_pq + 1/2 sum (pq|rs) G_pqrs) is
    G_pppp = 2 <N_p>,  G_pprr = 4 <N_p N_r>,  G_prrp = -2 <N_p N_r>,  G_prpr = 2 <P_p^+ P_r>   (p != r),
with N_p the pair occupation and P_p^+ the pair creator. For two electrons OO-DOCI equals FCI (the singlet
two-electron function has a natural-orbital expansion in pairs; Loewdin & Shull, Phys. Rev. 101, 1730 (1956)).

Kramers-paired spinor DOCI (two-component X2C-1e or any spinor basis, closed shell, Kramers-even states): pairs of
time-reversal partners (p, Kp), P_p^+ = a_p^+ a_Kp^+. With the occupied spinors O = S u K(S),
    <S|H|S> = sum_{u in O} h_uu + 1/2 sum_{u,v in O} <uv||uv>,
    <S - p + q|H|S> = <q Kq||p Kp>,
a complex Hermitian matrix (spin-orbit coupling makes the pair-transfer elements complex). It reduces to spatial
DOCI for real spin-orbitals, and for two electrons in the natural spinors of the two-component FCI it equals that
FCI: a time-reversal-even two-electron function is a sum over Kramers pairs of its natural spinors (tests).
Orbital optimization of the spinor pairs (complex Kramers-restricted rotations) is not implemented: the spinor
DOCI is evaluated in the spinors given (Kramers-restricted X2C SCF spinors, natural spinors of a correlated
calculation, ...)."""
from __future__ import annotations

import itertools

import numpy as np


# ---------------------------------------------------------------------------------------------- pair-space CI --
def _configs(n, npair):
    confs = list(itertools.combinations(range(n), npair))
    return confs, {c: k for k, c in enumerate(confs)}


def pair_hamiltonian(diag_fn, hop, n, npair):
    """Sparse seniority-zero Hamiltonian: diag_fn(conf) -> <S|H|S>, hop[q, p] = <S-p+q|H|S>."""
    import scipy.sparse as sp
    confs, index = _configs(n, npair)
    hd = np.array([diag_fn(c) for c in confs])
    rows, cols, vals = [], [], []
    for k, c in enumerate(confs):
        s = set(c)
        for p in c:
            for q in range(n):
                if q in s:
                    continue
                rows.append(index[tuple(sorted(s - {p} | {q}))])
                cols.append(k)
                vals.append(hop[q, p])
    dt = np.result_type(hop.dtype, float)
    H = sp.csr_matrix((np.asarray(vals, dt), (rows, cols)), shape=(len(confs),) * 2) + sp.diags(hd.astype(dt))
    return H, confs


def lowest(H, nroots=1):
    import scipy.sparse.linalg as sla
    if H.shape[0] <= 600:
        w, v = np.linalg.eigh(H.toarray())
        return w[:nroots], v[:, :nroots]
    w, v = sla.eigsh(H, k=nroots, which="SA", tol=1e-13)
    o = np.argsort(w)
    return w[o], v[:, o]


def pair_rdms(c, confs, n):
    """<N_p>, <N_p N_r>, <P_p^+ P_r> of a pair-space vector."""
    w = np.abs(c) ** 2
    occ = np.zeros((len(confs), n))
    for k, s in enumerate(confs):
        occ[k, list(s)] = 1.0
    Np = w @ occ
    NN = occ.T @ (w[:, None] * occ)
    index = {s: k for k, s in enumerate(confs)}
    PP = np.zeros((n, n), dtype=c.dtype)
    for k, s in enumerate(confs):
        ss = set(s)
        for r in s:
            for p in range(n):
                if p in ss:
                    continue
                kk = index[tuple(sorted(ss - {r} | {p}))]
                PP[p, r] += np.conj(c[kk]) * c[k]
    np.fill_diagonal(PP, Np)
    return Np, NN, PP


# ------------------------------------------------------------------------------------------- spatial DOCI --
def doci_mo(h, g, npair, e_core=0.0):
    """DOCI in given MO integrals (h: (n,n), g: (n,n,n,n) chemists'). Returns E, vector, configurations."""
    n = h.shape[0]
    J = np.einsum("iijj->ij", g)
    K = np.einsum("ijij->ij", g)
    dJ, dK, hh = np.diag(J), np.diag(K), np.diag(h)

    def diag(c):
        c = np.array(c)
        return (np.sum(2 * hh[c] + dJ[c]) + 0.5 * np.sum(4 * J[np.ix_(c, c)] - 2 * K[np.ix_(c, c)])
                - 0.5 * np.sum(4 * dJ[c] - 2 * dK[c]))
    hop = K.copy()
    np.fill_diagonal(hop, 0.0)
    H, confs = pair_hamiltonian(diag, hop, n, npair)
    w, v = lowest(H)
    return float(w[0] + e_core), v[:, 0], confs


def doci_rdms(c, confs, n):
    """Spin-summed 1-RDM (n,n) and 2-RDM (n,n,n,n) (chemists' order) of a DOCI vector."""
    Np, NN, PP = pair_rdms(c, confs, n)
    PP = np.real(PP)
    g1 = np.diag(2 * Np)
    G = np.zeros((n,) * 4)
    for p in range(n):
        G[p, p, p, p] = 2 * Np[p]
        for r in range(n):
            if r == p:
                continue
            G[p, p, r, r] = 4 * NN[p, r]
            G[p, r, r, p] = -2 * NN[p, r]
            G[p, r, p, r] = 2 * PP[p, r]
    return g1, G


def _mo_integrals(mf, C, ncore):
    from pyscf import ao2mo
    mol = mf.mol
    h_ao = mf.get_hcore()
    Cc, Ca = C[:, :ncore], C[:, ncore:]
    dmc = 2 * Cc @ Cc.T
    e_core = mol.energy_nuc()
    if ncore:
        vc = mf.get_veff(mol, dmc)
        e_core += float(np.einsum("ij,ji->", h_ao + 0.5 * vc, dmc))
        h = Ca.T @ (h_ao + vc) @ Ca
    else:
        h = Ca.T @ h_ao @ Ca
    n = Ca.shape[1]
    g = ao2mo.restore(1, ao2mo.kernel(mol, Ca), n)
    return h, g, e_core


def oo_doci(mf, ncore=0, tol=1e-6, max_iter=60, log=None, C0=None):
    """Orbital-optimized DOCI of a closed-shell RHF object (frozen doubly occupied core of ncore orbitals).
    Newton steps in the frame of the current orbitals: the analytic generalized-Fock gradient, the orbital Hessian
    by central differences of that gradient, level-shifted to positive definite, and a backtracking line search
    (the energy must decrease); convergence on the largest gradient element. Returns dict(e_tot, mo_coeff,
    n_pair_occupations, gradient_max, iterations, converged, e_doci_initial)."""
    from scipy.linalg import expm
    C = np.array(mf.mo_coeff if C0 is None else C0, float)
    nel = mf.mol.nelectron - 2 * ncore
    if mf.mol.spin or nel % 2:
        raise ValueError("OO-DOCI needs a closed-shell electron count")
    npair = nel // 2
    n = C.shape[1] - ncore
    iu = np.triu_indices(n, 1)

    def evaluate(Cm):
        h, g, ec = _mo_integrals(mf, Cm, ncore)
        e, v, confs = doci_mo(h, g, npair, ec)
        g1, G = doci_rdms(v, confs, n)
        F = h @ g1 + np.einsum("prst,qrst->pq", g, G)
        return e, (2 * (F - F.T))[iu], g1

    def rotate(Cm, x):
        k = np.zeros((n, n))
        k[iu] = x
        k = k - k.T
        Cn = Cm.copy()
        Cn[:, ncore:] = Cm[:, ncore:] @ expm(k)
        return Cn

    e, grad, g1 = evaluate(C)
    e0, conv, it = e, False, 0
    for it in range(1, max_iter + 1):
        gmax = float(np.abs(grad).max())
        if log:
            log(f"  OO-DOCI {it:3d}  E = {e:.12f}  |g|max = {gmax:.2e}")
        if gmax < tol:
            conv = True
            break
        m = len(grad)
        hstep = 1e-4
        Hs = np.empty((m, m))
        for a in range(m):
            x = np.zeros(m)
            x[a] = hstep
            Hs[:, a] = (evaluate(rotate(C, x))[1] - evaluate(rotate(C, -x))[1]) / (2 * hstep)
        Hs = 0.5 * (Hs + Hs.T)
        w, V = np.linalg.eigh(Hs)
        shift = max(0.0, 1e-3 - w.min())
        dx = -V @ ((V.T @ grad) / (w + shift))
        mx = np.abs(dx).max()
        if mx > 0.5:
            dx *= 0.5 / mx
        lam = 1.0
        for _ in range(20):
            Cn = rotate(C, lam * dx)
            en, gn, g1n = evaluate(Cn)
            if en <= e + 1e-12:
                break
            lam *= 0.5
        else:
            break
        C, e, grad, g1 = Cn, en, gn, g1n
    return {"e_tot": float(e), "mo_coeff": C, "n_pair_occupations": (np.diag(g1) / 2).tolist(),
            "gradient_max": float(np.abs(grad).max()), "iterations": it, "converged": conv,
            "e_doci_initial": float(e0)}


# ------------------------------------------------------------------------------------ Kramers spinor DOCI --
def time_reversal(mol, c):
    """K c for spinor coefficient vectors c (columns) in PySCF's j-adapted spinor basis (K^2 = -1)."""
    tao = np.asarray(mol.time_reversal_map())
    idx = np.abs(tao) - 1
    sgn = np.sign(tao)
    c = np.asarray(c)
    out = np.empty_like(c, dtype=complex)
    out[idx] = (sgn[:, None] if c.ndim == 2 else sgn) * np.conj(c)
    return out


def kramers_pairs(mol, C, e, S, tol=1e-6):
    """Pair the spinors (columns of C, energies e, metric S) into Kramers partners: for each (near) degenerate group
    the vectors are rebuilt as {c, Kc} pairs, orthonormal in S. Returns (U, Ubar) with the unbarred and barred
    spinors as columns, ordered by energy."""
    order = np.argsort(e)
    C, e = C[:, order], np.asarray(e)[order]
    U, B = [], []
    k = 0
    while k < len(e):
        g = [k]
        while g[-1] + 1 < len(e) and abs(e[g[-1] + 1] - e[k]) < tol * max(1.0, abs(e[k])):
            g.append(g[-1] + 1)
        V = C[:, g]
        if len(g) % 2:
            raise ValueError(f"spinor group at {e[k]:.8f} has odd degeneracy {len(g)}: not Kramers paired")
        basis = []
        for j in range(len(g)):
            v = V[:, j].astype(complex)
            for b in basis:
                v = v - b * (b.conj() @ S @ v)
            nv = np.sqrt(np.real(v.conj() @ S @ v))
            if nv < 1e-6:
                continue
            v /= nv
            kv = time_reversal(mol, v)
            for b in basis:
                kv = kv - b * (b.conj() @ S @ kv)
            kv /= np.sqrt(np.real(kv.conj() @ S @ kv))
            basis += [v, kv]
            U.append(v)
            B.append(kv)
            if len(basis) == len(g):
                break
        k = g[-1] + 1
    return np.array(U).T, np.array(B).T


def spinor_doci(h, eri, npair, e_core=0.0):
    """Kramers-paired DOCI from spinor MO integrals ordered [p_1..p_n, Kp_1..Kp_n]: h (2n,2n), eri (2n)^4 chemists'
    (uv|wx). Returns (E, vector, configurations)."""
    n = h.shape[0] // 2
    bar = np.arange(n, 2 * n)

    def asym(u, v, w, x):                 # <uv||wx> = (uw|vx) - (ux|vw)
        return eri[u, w, v, x] - eri[u, x, v, w]

    def diag(c):
        occ = list(c) + [n + p for p in c]
        e1 = sum(np.real(h[u, u]) for u in occ)
        e2 = 0.0
        for u in occ:
            for v in occ:
                e2 += np.real(asym(u, v, u, v))
        return e1 + 0.5 * e2
    hop = np.zeros((n, n), complex)
    for q in range(n):
        for p in range(n):
            if p != q:
                hop[q, p] = asym(q, bar[q], p, bar[p])
    H, confs = pair_hamiltonian(diag, hop, n, npair)
    w, v = lowest(H)
    return float(w[0] + e_core), v[:, 0], confs


def x2c_spinor_integrals(mol, U, B, hcore=None):
    """X2C-1e one-electron Hamiltonian and two-electron integrals (no picture change of the 2e operator) in the
    Kramers-paired spinors [U | B]."""
    from pyscf.x2c import x2c as X
    C = np.hstack([U, B])
    hc = X.X2C(mol).get_hcore() if hcore is None else hcore
    h = C.conj().T @ hc @ C
    eri_ao = mol.intor("int2e_spinor")
    eri = np.einsum("pi,qj,pqrs,rk,sl->ijkl", C.conj(), C, eri_ao, C.conj(), C, optimize=True)
    return h, eri


def two_electron_spinor_fci(h, eri):
    """Exact two-electron CI in a spinor basis (all determinants |uv>, u < v): electronic energy and 1-RDM
    gamma_pq = <a_p^+ a_q>; the reference for the spinor DOCI of two electrons."""
    n2 = h.shape[0]
    dets = list(itertools.combinations(range(n2), 2))
    idx = {d: k for k, d in enumerate(dets)}
    H = np.zeros((len(dets),) * 2, complex)
    for I, (u, v) in enumerate(dets):
        for J, (w, x) in enumerate(dets):
            H[I, J] = (h[u, w] * (v == x) - h[u, x] * (v == w) - h[v, w] * (u == x) + h[v, x] * (u == w)
                       + eri[u, w, v, x] - eri[u, x, v, w])
    e, V = np.linalg.eigh(H)
    c = V[:, 0]
    D = np.zeros((n2, n2), complex)
    for J, (w, x) in enumerate(dets):
        occ = (w, x)
        for qi, q in enumerate(occ):
            other = occ[1 - qi]
            for p in range(n2):
                if p == other:
                    continue
                new = tuple(sorted((p, other)))
                sign = (-1) ** qi * (1 if (p, other) == new else -1)
                D[p, q] += np.conj(c[idx[new]]) * c[J] * sign
    return float(e[0]), D
