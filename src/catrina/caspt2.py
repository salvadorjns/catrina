"""Internally contracted CASPT2 (Andersson, Malmqvist, Roos, Sadlej & Wolinski, J. Phys. Chem. 94, 5483 (1990);
Andersson, Malmqvist & Roos, J. Chem. Phys. 96, 1218 (1992)) for CATRINA's spinor CAS wave functions, evaluated
in the determinant space of all at-most-double excitations out of the CAS.

First-order interacting space: V_SD = span{ a+_p a_q |Psi0>, a+_p a+_q a_s a_r |Psi0> } with at least one inactive
annihilation or virtual creation (the internal excitations stay in the CAS space and are excluded). Zeroth-order
Hamiltonian (Andersson's standard partitioning, IPEA shift 0):

    H0 = P0 F P0 + P_SD F P_SD (+ ...),   F = sum_pq f_pq a+_p a_q,   f = h + sum_rs gamma_rs [(pq|rs) - (ps|rq)]

with gamma the CAS one-body density (inactive spinors fully occupied). The first-order wave function solves
P_SD (F - E0_F) P_SD |Psi1> = - P_SD H |Psi0>,   E0_F = <Psi0|F|Psi0>,   E2 = <Psi0|H|Psi1>.

Implementation: every contracted function a+..a..|Psi0> lies in the block of determinants with one external
label (its inactive holes and virtual particles); the span of each block is orthonormalized (singular values
above ``ortho_thr``), which gives the projector P_SD exactly. The linear equations are solved by preconditioned
conjugate gradients with one-body F applications in determinant space. The result is invariant to rotations
within the inactive, active and virtual spaces. For a closed-shell singlet in a spin-orbital basis it equals
the spin-adapted IC-CASPT2 (the singlet part of the spin-orbital first-order space is the spin-adapted one).
Scope: small and medium spinor spaces (up to 128 spinors), like catrina.nevpt2.
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from catrina.engine import gasci as g
from catrina.engine.cc_general import _apply_string
from catrina.nevpt2 import _bits

try:
    import numba as _nb
    njit = _nb.njit(cache=True, nogil=True)
except Exception:  # pragma: no cover
    def njit(f):
        return f


@njit
def _apply_op(dets_src, coef, ann, cre, full, out_idx, out_val):
    """Apply one excitation operator to a sparse vector (dets_src, coef); results (index in full, value)."""
    m = 0
    for I in range(dets_src.shape[0]):
        ok, lo, hi, s = _apply_string(dets_src[I, 0], dets_src[I, 1], ann, cre)
        if not ok:
            continue
        J = g._find(full, lo, hi)
        if J >= 0:
            out_idx[m] = J
            out_val[m] = s * coef[I]
            m += 1
    return m


@njit
def _one_body_sigma(dets, f, norb, x, y):
    """y += F x for a one-body operator F = sum_pq f_pq a+_p a_q (determinants sorted)."""
    occ = np.empty(norb, dtype=np.int64)
    for I in range(dets.shape[0]):
        c = x[I]
        if c == 0:
            continue
        lo, hi = dets[I, 0], dets[I, 1]
        ne = g._occ_list(lo, hi, norb, occ)
        for a in range(ne):
            q = occ[a]
            y[I] += f[q, q] * c
            s1 = g._count_below(lo, hi, q)
            l1, h1 = g._flip(lo, hi, q)
            for p in range(norb):
                if p == q or g._test(l1, h1, p):
                    continue
                v = f[p, q]
                if v == 0:
                    continue
                s2 = g._count_below(l1, h1, p)
                l2, h2 = g._flip(l1, h1, p)
                J = g._find(dets, l2, h2)
                if J >= 0:
                    y[J] += (1.0 if (s1 + s2) % 2 == 0 else -1.0) * v * c


def ic_caspt2(h, eri, ncore, ncas, nelecas, ecore=0.0, root=0, nroots=1, ortho_thr=1e-10, tol=1e-9, max_iter=200,
              log=print):
    """IC-CASPT2 (IPEA shift 0) for the spinor Hamiltonian (h, chemists' eri) in an orthonormal spinor basis ordered
    inactive | active | virtual. Returns dict with E0, E2, E_total, the CAS energy and diagnostics."""
    from catrina.engine.correlated import SpinorHamiltonian
    t0 = time.perf_counter()
    h = np.asarray(h, complex)
    eri = np.asarray(eri, complex)
    nmo = h.shape[0]
    nvir = nmo - ncore - ncas
    nel = ncore + nelecas
    act = slice(ncore, ncore + ncas)
    H = SpinorHamiltonian(h, eri, nel, ecore)
    Hc = H.fold_core(ncore)
    Ha = SpinorHamiltonian(Hc.h[:ncas, :ncas], Hc.eri[:ncas, :ncas, :ncas, :ncas], nelecas, Hc.ecore)
    cas = g.GASCI(Ha.h, Ha.eri, nelecas, [(ncas, nelecas, nelecas)], ecore=Ha.ecore)
    E, X = cas.kernel(nroots=max(nroots, root + 1))
    E0, c0 = float(E[root]), X[:, root] / np.linalg.norm(X[:, root])
    g1a, _ = cas.make_rdm12(root)
    gam = np.zeros((nmo, nmo), complex)
    gam[:ncore, :ncore] = np.eye(ncore)
    gam[act, act] = g1a
    F = h + np.einsum("pqrs,sr->pq", eri, gam, optimize=True) - np.einsum("psrq,sr->pq", eri, gam, optimize=True)
    E0F = float(np.real(np.einsum("pq,qp", F, gam)))
    # determinant space of at most two inactive holes and two virtual particles
    spaces = [(ncore, max(0, ncore - 2), ncore), (ncas, max(0, nel - 2), nel)] + ([(nvir, nel, nel)] if nvir else [])
    if ncore == 0:
        spaces = spaces[1:]
    full = g.GASCI(h, eri, nel, spaces, ecore=ecore)
    dets = full.dets
    nd = len(dets)
    core_mask = sum(1 << p for p in range(ncore))
    # Psi0 in the full space
    src = np.zeros((len(cas.dets), 2), np.uint64)
    for k, d in enumerate(cas.dets):
        full_bits = core_mask | sum(1 << (p + ncore) for p in _bits(d[0], d[1]))
        src[k] = (full_bits & (2 ** 64 - 1), full_bits >> 64)
    order = np.lexsort((src[:, 0], src[:, 1]))
    src = np.ascontiguousarray(src[order])
    c0s = np.ascontiguousarray(c0[order].astype(complex))
    psi0 = np.zeros(nd, complex)
    for k in range(len(src)):
        psi0[g._find(dets, src[k, 0], src[k, 1])] = c0s[k]
    V = full.apply(psi0)[:, 0]
    if abs(float(np.real(np.vdot(psi0, V))) + ecore - E0) > 1e-8:
        raise RuntimeError("CAS energy not reproduced in the extended determinant space")
    # external label of every determinant
    ext = np.zeros(nd, dtype=object)
    incas = np.zeros(nd, bool)
    for i, d in enumerate(dets):
        occ = set(_bits(d[0], d[1]))
        holes = tuple(p for p in range(ncore) if p not in occ)
        parts = tuple(p for p in sorted(occ) if p >= ncore + ncas)
        ext[i] = (holes, parts)
        incas[i] = not holes and not parts
    V[incas] = 0.0
    # contracted functions grouped by external label
    cre_set = list(range(ncore, nmo))                   # active + virtual
    ann_set = list(range(0, ncore + ncas))              # inactive + active
    vir0 = ncore + ncas
    blocks = {}
    buf_i = np.empty(len(src), np.int64)
    buf_v = np.empty(len(src), complex)

    def add(ann, cre):
        m = _apply_op(src, c0s, np.array(ann, np.int64), np.array(cre, np.int64), dets, buf_i, buf_v)
        if m == 0:
            return
        idx, val = buf_i[:m].copy(), buf_v[:m].copy()
        if np.max(np.abs(val)) < 1e-14:
            return
        lab = ext[idx[0]]
        blocks.setdefault(lab, []).append((idx, val))
    for q in ann_set:
        for p in cre_set:
            if p != q and (q < ncore or p >= vir0):
                add([q], [p])
    for r, s in itertools.combinations(ann_set, 2):
        for p, q in itertools.combinations(cre_set, 2):
            if r < ncore or s < ncore or p >= vir0 or q >= vir0:
                add([r, s], [p, q])
    Q = {}
    nfun = 0
    for lab, vecs in blocks.items():
        idx = np.unique(np.concatenate([v[0] for v in vecs]))
        pos = {int(j): k for k, j in enumerate(idx)}
        M = np.zeros((len(idx), len(vecs)), complex)
        for col, (ii, vv) in enumerate(vecs):
            for j, val in zip(ii, vv):
                M[pos[int(j)], col] += val
        U, sv, _ = np.linalg.svd(M, full_matrices=False)
        keep = sv > np.sqrt(ortho_thr)
        Q[lab] = (idx, U[:, keep])
        nfun += len(vecs)
    dim = sum(q[1].shape[1] for q in Q.values())

    def P(x):
        y = np.zeros_like(x)
        for idx, U in Q.values():
            y[idx] = U @ (U.conj().T @ x[idx])
        return y

    fr = np.ascontiguousarray(F)
    diagF = np.zeros(nd)
    occbuf = np.empty(nmo, np.int64)
    fd = np.real(np.diag(F))
    for i, d in enumerate(dets):
        diagF[i] = sum(fd[p] for p in _bits(d[0], d[1]))
    den = diagF - E0F
    den[np.abs(den) < 1e-6] = 1e-6

    def A(x):
        y = np.zeros(nd, complex)
        _one_body_sigma(dets, fr, nmo, np.ascontiguousarray(P(x)), y)
        return P(y - E0F * P(x))
    b = -P(V)
    # preconditioned conjugate gradients in the projected space (A Hermitian, positive without intruders)
    x = P(b / den)
    r = b - A(x)
    z = P(r / den)
    p = z.copy()
    rz = np.vdot(r, z)
    it = 0
    for it in range(1, max_iter + 1):
        Ap = A(p)
        alpha = rz / np.vdot(p, Ap)
        x += alpha * p
        r -= alpha * Ap
        if np.linalg.norm(r) < tol:
            break
        z = P(r / den)
        rz_new = np.vdot(r, z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    else:
        raise RuntimeError(f"CASPT2 equations did not converge (residual {np.linalg.norm(r):.1e})")
    e2 = float(np.real(np.vdot(V, x)))
    del occbuf
    log(f"IC-CASPT2: {nd} determinants, {len(Q)} external labels, {nfun} contracted functions spanning {dim} "
        f"dimensions, {it} CG iterations, E2 = {e2:.12f} ({time.perf_counter() - t0:.1f} s)")
    return {"E0": E0, "E2": e2, "E_total": E0 + e2, "E0_fock": E0F, "ndet": int(nd), "dimension": int(dim),
            "iterations": it, "ipea_shift": 0.0}


def caspt2_from_gasscf(g_, root=0, log=print):
    """IC-CASPT2 on top of a converged catrina.mcscf2c.GASSCF (CAS spaces), any own 2c Hamiltonian."""
    C = g_.Cp_final if hasattr(g_, "Cp_final") else g_.Cp
    h = C.conj().T @ g_.h2c @ C
    B = g_._B(C, C)
    eri = np.einsum("Ppq,Prs->pqrs", B, B, optimize=True)
    return ic_caspt2(h, eri, g_.ni, g_.na, g_.nea, ecore=g_.enuc, root=root, nroots=g_.nroots, log=log)


def spin_squared(g1, g2, s_ops):
    """<S^2> from the spin-orbital RDMs (gamma[p,q] = <q+ p>, Gamma[p,q,r,s] = <p+ r+ s q>) and the spin matrices
    s_x, s_y, s_z in the same spin orbitals: S^2 = sum_pq (s.s)_pq a+_p a_q + sum_pqrs s_pq.s_rs a+_p a+_r a_s a_q."""
    A = sum(m @ m for m in s_ops)
    val = np.einsum("pq,qp->", A, g1)
    for m in s_ops:
        val += np.einsum("pq,rs,pqrs->", m, m, g2, optimize=True)
    return float(np.real(val))


def spin_matrices(C, S):
    """s_x, s_y, s_z over spin orbitals C (GHF layout: alpha AO rows then beta AO rows), AO overlap S."""
    n = S.shape[0]
    A, B = np.asarray(C[:n], complex), np.asarray(C[n:], complex)
    ab = A.conj().T @ S @ B
    sz = 0.5 * (A.conj().T @ S @ A - B.conj().T @ S @ B)
    sx = 0.5 * (ab + ab.conj().T)
    sy = 0.5 * (-1j * ab + 1j * ab.conj().T)
    return sx, sy, sz


def ms_caspt2(h, eri, ncore, ncas, nelecas, nstates, ecore=0.0, xms=True, shift=0.0, ortho_thr=1e-10, tol=1e-9,
              max_iter=300, log=print, spin=None, fock=None, h0="fock"):
    """Multi-state CASPT2 in CATRINA's determinant formulation: MS-CASPT2 (Finley, Malmqvist, Roos & Serrano-
    Andres, Chem. Phys. Lett. 288, 299 (1998)) or, with xms=True, XMS-CASPT2 (Granovsky, J. Chem. Phys. 134,
    214113 (2011); Shiozaki, Gyorffy, Celani & Werner, J. Chem. Phys. 135, 081106 (2011)).

    Zeroth-order operator: the state-averaged Fock operator F (CAS one-body density averaged over the nstates
    roots), always for XMS; for MS the default is each state's own Fock operator F_J (fock="state", Finley et al.
    1998 and OpenMolcas; fock="average" gives MS with the state-averaged one).
    h0="dyall": QD-NEVPT2 in its partially contracted (= fully internally contracted) form (Angeli, Borini,
    Cestari & Cimiraglia, J. Chem. Phys. 121, 4043 (2004); Prism, Sokolov group): the same internally contracted
    first-order space and effective Hamiltonian, with Dyall's H0 = f_cc + f_vv (state-averaged Fock blocks) +
    the active Hamiltonian with the core folded in; the model states are the CASCI roots (no rotation) and
    E0_J = <J|H_D|J>. With one state it is PC-NEVPT2. XMS first rotates the model states so that F is diagonal among them. For each
    (rotated) state J the first-order wave function lives in its own internally contracted space (single-state,
    single-reference contraction, as BAGEL's 'sssr') and solves  P_J (F - E0_J + shift) P_J |1_J> = -P_J H |J>,
    E0_J = <J|F|J>; the effective Hamiltonian H_IJ = <I|H|J> + (<I|H|1_J> + <1_I|H|J>)/2 is diagonalized.
    A real level shift is applied without the energy correction (as BAGEL). Returns the multi-state energies, the
    diagonal (single-state) energies, H_eff and the rotation."""
    t0 = time.perf_counter()
    from catrina.engine.correlated import SpinorHamiltonian
    h = np.asarray(h, complex)
    eri = np.asarray(eri, complex)
    nmo = h.shape[0]
    nvir = nmo - ncore - ncas
    nel = ncore + nelecas
    act = slice(ncore, ncore + ncas)
    H = SpinorHamiltonian(h, eri, nel, ecore)
    Hc = H.fold_core(ncore)
    Ha = SpinorHamiltonian(Hc.h[:ncas, :ncas], Hc.eri[:ncas, :ncas, :ncas, :ncas], nelecas, Hc.ecore)
    cas = g.GASCI(Ha.h, Ha.eri, nelecas, [(ncas, nelecas, nelecas)], ecore=Ha.ecore)
    if spin is None:
        E, X = cas.kernel(nroots=nstates)
    else:
        # spin-pure model states: (s_x, s_y, s_z over the active spin orbitals, target S(S+1)); the lowest roots
        # with <S^2> = S(S+1) (the spin-orbital CAS also holds the other multiplets)
        s_ops, s2t = spin
        ntry = min(cas.ndet, 4 * nstates + 4)
        E, X = cas.kernel(nroots=ntry)
        s2 = []
        for k in range(ntry):
            s2.append(spin_squared(*cas.make_rdm12(k), s_ops))
        keep = [k for k in range(ntry) if abs(s2[k] - s2t) < 1e-4][:nstates]
        if len(keep) < nstates:
            raise SystemExit(f"ms-caspt2: only {len(keep)} roots with S(S+1) = {s2t} among the lowest {ntry}")
        log(f"  model states: roots {[k + 1 for k in keep]} of the spin-orbital CAS (<S^2> = {s2t:g}; the others "
            f"are other multiplets)")
        E, X = np.asarray(E)[keep], X[:, keep]
        cas.ci, cas.e = X, E
    X = X[:, :nstates] / np.linalg.norm(X[:, :nstates], axis=0)
    gam = np.zeros((nmo, nmo), complex)
    gam[:ncore, :ncore] = np.eye(ncore)
    g1 = sum(cas.make_rdm12(k)[0] for k in range(nstates)) / nstates
    gam[act, act] = g1
    def fock_of(gm):
        return h + np.einsum("pqrs,sr->pq", eri, gm, optimize=True) - np.einsum("psrq,sr->pq", eri, gm, optimize=True)
    F = fock_of(gam)
    if h0 == "dyall":
        if xms:
            raise ValueError("QD-NEVPT2 uses the CASCI model states (no XMS rotation)")
        fock = "average"
    fock = ("average" if xms else "state") if fock is None else fock
    if xms and fock != "average":
        raise ValueError("XMS-CASPT2 uses the state-averaged Fock operator")
    F_state = []
    if fock == "state":
        for k in range(nstates):
            gk = np.zeros((nmo, nmo), complex)
            gk[:ncore, :ncore] = np.eye(ncore)
            gk[act, act] = cas.make_rdm12(k)[0]
            F_state.append(fock_of(gk))
    spaces = [(ncore, max(0, ncore - 2), ncore), (ncas, max(0, nel - 2), nel)] + ([(nvir, nel, nel)] if nvir else [])
    if ncore == 0:
        spaces = spaces[1:]
    full = g.GASCI(h, eri, nel, spaces, ecore=ecore)
    dets = full.dets
    nd = len(dets)
    core_mask = sum(1 << p for p in range(ncore))
    src = np.zeros((len(cas.dets), 2), np.uint64)
    for k, d in enumerate(cas.dets):
        bits = core_mask | sum(1 << (p + ncore) for p in _bits(d[0], d[1]))
        src[k] = (bits & (2 ** 64 - 1), bits >> 64)
    order = np.lexsort((src[:, 0], src[:, 1]))
    src = np.ascontiguousarray(src[order])
    pos = np.array([g._find(dets, src[k, 0], src[k, 1]) for k in range(len(src))])
    fr = np.ascontiguousarray(F)

    def Fx(x, Fm=None):
        y = np.zeros(nd, complex)
        _one_body_sigma(dets, fr if Fm is None else Fm, nmo, np.ascontiguousarray(x), y)
        return y
    HD = None
    if h0 == "dyall":
        hD = np.zeros_like(h)
        hD[:ncore, :ncore] = F[:ncore, :ncore]
        hD[ncore + ncas:, ncore + ncas:] = F[ncore + ncas:, ncore + ncas:]
        hD[act, act] = Hc.h[:ncas, :ncas]
        eD = np.zeros_like(eri)
        eD[act, act, act, act] = eri[act, act, act, act]
        HD = g.GASCI(hD, eD, nel, spaces, ecore=0.0)
        if HD.ndet != nd or np.any(HD.dets != dets):
            raise RuntimeError("internal: Dyall determinant space differs")
    psi = np.zeros((nstates, nd), complex)
    for J in range(nstates):
        psi[J, pos] = X[order, J]
    U = np.eye(nstates, dtype=complex)
    if xms:
        Fm = np.array([[np.vdot(psi[I], Fx(psi[J])) for J in range(nstates)] for I in range(nstates)])
        w, U = np.linalg.eigh(0.5 * (Fm + Fm.conj().T))
        psi = U.T @ psi                                          # rotated model states (rows)
    Hpsi = np.array([full.apply(psi[J])[:, 0] for J in range(nstates)])
    Hmod = psi.conj() @ Hpsi.T + ecore * np.eye(nstates)
    ext = []
    incas = np.zeros(nd, bool)
    for i, d in enumerate(dets):
        occ = set(_bits(d[0], d[1]))
        holes = tuple(p for p in range(ncore) if p not in occ)
        parts = tuple(p for p in sorted(occ) if p >= ncore + ncas)
        ext.append((holes, parts))
        incas[i] = not holes and not parts
    fd = np.real(np.diag(F))
    diagF = np.array([sum(fd[p] for p in _bits(d[0], d[1])) for d in dets])
    cre_set, ann_set, vir0 = list(range(ncore, nmo)), list(range(0, ncore + ncas)), ncore + ncas
    x1 = np.zeros((nstates, nd), complex)
    E0s, E2s = [], []
    for J in range(nstates):
        cJ = np.ascontiguousarray(psi[J, pos])
        blocks = {}
        bi = np.empty(len(src), np.int64)
        bv = np.empty(len(src), complex)

        def add(ann, cre):
            m = _apply_op(src, cJ, np.array(ann, np.int64), np.array(cre, np.int64), dets, bi, bv)
            if m == 0 or np.max(np.abs(bv[:m])) < 1e-14:
                return
            blocks.setdefault(ext[bi[0]], []).append((bi[:m].copy(), bv[:m].copy()))
        for q in ann_set:
            for p in cre_set:
                if p != q and (q < ncore or p >= vir0):
                    add([q], [p])
        for r, s in itertools.combinations(ann_set, 2):
            for p, q in itertools.combinations(cre_set, 2):
                if r < ncore or s < ncore or p >= vir0 or q >= vir0:
                    add([r, s], [p, q])
        Q = []
        for vecs in blocks.values():
            idx = np.unique(np.concatenate([v[0] for v in vecs]))
            pmap = {int(j): k for k, j in enumerate(idx)}
            M = np.zeros((len(idx), len(vecs)), complex)
            for col, (ii, vv) in enumerate(vecs):
                for j, val in zip(ii, vv):
                    M[pmap[int(j)], col] += val
            Uq, sv, _ = np.linalg.svd(M, full_matrices=False)
            Q.append((idx, Uq[:, sv > np.sqrt(ortho_thr)]))

        def P(x):
            y = np.zeros_like(x)
            for idx, Uq in Q:
                y[idx] = Uq @ (Uq.conj().T @ x[idx])
            return y
        FJ = np.ascontiguousarray(F_state[J]) if F_state else fr
        if HD is not None:
            diagFJ = np.real(HD.diag)
        elif F_state:
            fdJ = np.real(np.diag(F_state[J]))
            diagFJ = np.array([sum(fdJ[p] for p in _bits(d[0], d[1])) for d in dets])
        else:
            diagFJ = diagF
        if HD is not None:
            def Fx(x, Fm=None):                                  # noqa: F811 - Dyall's H0 replaces F
                return HD.apply(x)[:, 0]
        E0 = float(np.real(np.vdot(psi[J], Fx(psi[J], FJ))))
        V = Hpsi[J].copy()
        V[incas] = 0.0
        den = diagFJ - E0 + shift
        den[np.abs(den) < 1e-6] = 1e-6

        def A(x):
            px = P(x)
            return P(Fx(px, FJ) - (E0 - shift) * px)
        b = -P(V)
        x = P(b / den)
        r = b - A(x)
        z = P(r / den)
        pv = z.copy()
        rz = np.vdot(r, z)
        for it in range(1, max_iter + 1):
            Ap = A(pv)
            al = rz / np.vdot(pv, Ap)
            x += al * pv
            r -= al * Ap
            if np.linalg.norm(r) < tol:
                break
            z = P(r / den)
            rzn = np.vdot(r, z)
            pv = z + (rzn / rz) * pv
            rz = rzn
        else:
            raise RuntimeError(f"MS-CASPT2 equations of state {J} did not converge")
        x1[J] = x
        E0s.append(E0)
        E2s.append(float(np.real(np.vdot(V, x))))
    Heff = Hmod.copy()
    for I in range(nstates):
        for J in range(nstates):
            Heff[I, J] += 0.5 * (np.vdot(Hpsi[I], x1[J]) + np.vdot(x1[I], Hpsi[J]))
    Heff = 0.5 * (Heff + Heff.conj().T)
    e_ms, vec = np.linalg.eigh(Heff)
    e_ss = np.real(np.diag(Heff))
    log(f"{'QD-NEVPT2' if HD is not None else ('XMS' if xms else 'MS') + '-CASPT2'}: {nstates} states, {nd} determinants, E = "
        + ", ".join(f"{e:.10f}" for e in e_ms) + f" ({time.perf_counter() - t0:.1f} s)")
    return {"e_ms": e_ms.real.tolist(), "e_diagonal": e_ss.tolist(), "e_cas": [float(e) for e in E[:nstates]],
            "h_eff": Heff.tolist(), "rotation": U.tolist(), "mixing": vec.tolist(), "e2": E2s, "e0_fock": E0s,
            "xms": bool(xms), "shift": shift, "fock": fock, "h0": h0}
