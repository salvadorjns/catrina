"""Strongly contracted NEVPT2 (Angeli, Cimiraglia, Evangelisti, Leininger & Malrieu, J. Chem. Phys. 114, 10252
(2001); Angeli, Cimiraglia & Malrieu, J. Chem. Phys. 117, 9138 (2002)) for CATRINA's spinor CAS wave functions,
evaluated directly in the determinant space of all at-most-double excitations out of the CAS (no 3- or 4-body
density matrices are formed).

For every external label k (the set of inactive holes and virtual particles, each counted once per
orbital label), the strongly contracted perturber is |Psi_k> = P_k H |Psi_0>, with P_k the projector on the
determinants with that label. Then

    N_k = <Psi_k|Psi_k>,   E_k = <Psi_k|H_D|Psi_k> / N_k,   E2 = sum_k N_k / (E_0 - E_k),

with Dyall's Hamiltonian H_D = sum_i e_i i^+ i (inactive) + sum_r e_r r^+ r (virtual) + H_act + C, where e are the
diagonal elements of the generalized Fock operator in semicanonical inactive and virtual spinors, H_act the
active-space Hamiltonian with the inactive spinors folded in, and C the constant that makes H_D |Psi_0> =
E_0 |Psi_0>. H_D conserves the external label, so one application of H_D to H|Psi_0> gives every E_k.

Labels: by default the Kramers pairs (consecutive spinors with equal orbital energies) or single spinors; for
nonrelativistic spin-orbital bases ordered (phi_1 alpha, phi_1 beta, ...) the spatial-orbital labels reproduce
the spin-adapted SC-NEVPT2 of the literature exactly. Scope: small and medium spinor spaces (the space of
double excitations out of the CAS is enumerated explicitly; up to 128 spinors).
"""
from __future__ import annotations

import time

import numpy as np

from catrina.engine import gasci


def _bits(lo, hi):
    out = []
    for w, base in ((int(lo), 0), (int(hi), 64)):
        while w:
            b = w & -w
            out.append(base + b.bit_length() - 1)
            w ^= b
    return out


def kramers_labels(mo_energy, tol=1e-8):
    """Label consecutive degenerate spinor pairs together (Kramers pairs or spin-orbital pairs)."""
    e = np.asarray(mo_energy, float)
    lab, k, p = np.zeros(e.size, int), 0, 0
    while p < e.size:
        lab[p] = k
        if p + 1 < e.size and abs(e[p + 1] - e[p]) < tol:
            lab[p + 1] = k
            p += 2
        else:
            p += 1
        k += 1
    return lab


def sc_nevpt2(h, eri, ncore, ncas, nelecas, ecore=0.0, labels=None, nroots=1, root=0, log=print):
    """SC-NEVPT2 correction for root ``root`` of the CAS(nelecas, ncas) of the spinor Hamiltonian (h, eri) in an
    orthonormal spinor basis ordered inactive | active | virtual. Returns a dict with E0, E2, E_total and the
    contributions per excitation class (number of inactive holes, number of virtual particles)."""
    t0 = time.perf_counter()
    h = np.asarray(h, complex)
    eri = np.asarray(eri, complex)
    nmo = h.shape[0]
    nvir = nmo - ncore - ncas
    nel = ncore + nelecas
    act = slice(ncore, ncore + ncas)
    # CASCI with the inactive spinors folded in
    from catrina.engine.correlated import SpinorHamiltonian
    H = SpinorHamiltonian(h, eri, nel, ecore)
    Hc = H.fold_core(ncore)
    Ha = SpinorHamiltonian(Hc.h[:ncas, :ncas], Hc.eri[:ncas, :ncas, :ncas, :ncas], nelecas, Hc.ecore)
    cas = gasci.GASCI(Ha.h, Ha.eri, nelecas, [(ncas, nelecas, nelecas)], ecore=Ha.ecore)
    E, X = cas.kernel(nroots=max(nroots, root + 1))
    E0, c0 = float(E[root]), X[:, root] / np.linalg.norm(X[:, root])
    g1a, _ = cas.make_rdm12(root)
    # generalized Fock operator, semicanonical inactive and virtual spinors
    gam = np.zeros((nmo, nmo), complex)
    gam[:ncore, :ncore] = np.eye(ncore)
    gam[act, act] = g1a
    F = h + np.einsum("pqrs,sr->pq", eri, gam, optimize=True) - np.einsum("psrq,sr->pq", eri, gam, optimize=True)
    R = np.eye(nmo, dtype=complex)
    ec, uc = np.linalg.eigh(0.5 * (F[:ncore, :ncore] + F[:ncore, :ncore].conj().T)) if ncore else (np.zeros(0), np.zeros((0, 0)))
    ev, uv = np.linalg.eigh(0.5 * (F[ncore + ncas:, ncore + ncas:] + F[ncore + ncas:, ncore + ncas:].conj().T)) if nvir else (np.zeros(0), np.zeros((0, 0)))
    if ncore:
        R[:ncore, :ncore] = uc
    if nvir:
        R[ncore + ncas:, ncore + ncas:] = uv
    if labels is None:
        lab = np.concatenate([kramers_labels(ec), np.full(ncas, -1), kramers_labels(ev) + ncore + 1])
    else:
        # user labels: the spinors must already be semicanonical (no rotation, so that labels are kept)
        lab = np.asarray(labels).copy()
        R = np.eye(nmo, dtype=complex)
        for blk in (slice(0, ncore), slice(ncore + ncas, nmo)):
            Fb = F[blk, blk]
            off = Fb - np.diag(np.diag(Fb))
            if off.size and np.max(np.abs(off)) > 1e-6:
                raise ValueError("with labels, the inactive and virtual spinors must be semicanonical")
    h = R.conj().T @ h @ R
    eri = np.einsum("pqrs,pi,qj,rk,sl->ijkl", eri, R.conj(), R, R.conj(), R, optimize=True)
    # determinant space: at most two inactive holes and two virtual particles
    spaces = [(ncore, max(0, ncore - 2), ncore), (ncas, max(0, nel - 2), nel), (nvir, nel, nel)] if nvir else \
             [(ncore, max(0, ncore - 2), ncore), (ncas, nel, nel)]
    if ncore == 0:
        spaces = spaces[1:]
    full = gasci.GASCI(h, eri, nel, spaces, ecore=ecore)
    index = {(int(d[0]), int(d[1])): i for i, d in enumerate(full.dets)}
    core_lo, core_hi = 0, 0
    for p in range(ncore):
        if p < 64:
            core_lo |= 1 << p
        else:
            core_hi |= 1 << (p - 64)
    psi0 = np.zeros(full.ndet, complex)
    for k, d in enumerate(cas.dets):
        lo, hi = 0, 0
        for p in _bits(d[0], d[1]):
            q = p + ncore
            if q < 64:
                lo |= 1 << q
            else:
                hi |= 1 << (q - 64)
        psi0[index[(lo | core_lo, hi | core_hi)]] = c0[k]
    # the CAS phase convention: the active string is applied after the (fully occupied) inactive string, which
    # gives the same sign in both orderings because the inactive spinors precede the active ones
    V = full.apply(psi0)[:, 0]
    e_chk = float(np.real(np.vdot(psi0, V))) + ecore
    if abs(e_chk - E0) > 1e-8:
        raise RuntimeError(f"CAS energy in the extended determinant space {e_chk} != {E0}")
    # labels of the external part of each determinant
    keys = []
    incas = np.zeros(full.ndet, bool)
    for i, d in enumerate(full.dets):
        occ = _bits(d[0], d[1])
        holes = tuple(sorted(lab[p] for p in range(ncore) if p not in set(occ)))
        parts = tuple(sorted(lab[p] for p in occ if p >= ncore + ncas))
        keys.append((holes, parts))
        incas[i] = not holes and not parts
    V[incas] = 0.0
    # Dyall Hamiltonian in the same determinant space
    Fd = h + np.einsum("pqrs,sr->pq", eri, gam, optimize=True) - np.einsum("psrq,sr->pq", eri, gam, optimize=True)
    eps = np.real(np.diag(Fd))
    hD = np.zeros_like(h)
    hD[:ncore, :ncore] = np.diag(eps[:ncore])
    hD[ncore + ncas:, ncore + ncas:] = np.diag(eps[ncore + ncas:])
    hD[act, act] = Hc.h[:ncas, :ncas]
    eD = np.zeros_like(eri)
    eD[act, act, act, act] = eri[act, act, act, act]
    HD = gasci.GASCI(hD, eD, nel, spaces, ecore=0.0)
    C = E0 - float(np.real(np.vdot(psi0, HD.apply(psi0)[:, 0])))
    W = HD.apply(V)[:, 0]
    groups = {}
    for i, k in enumerate(keys):
        if not incas[i]:
            groups.setdefault(k, []).append(i)
    e2, classes = 0.0, {}
    for k, idx in groups.items():
        idx = np.asarray(idx)
        n = float(np.real(np.vdot(V[idx], V[idx])))
        if n < 1e-30:
            continue
        Ek = float(np.real(np.vdot(V[idx], W[idx]))) / n + C
        c = n / (E0 - Ek)
        e2 += c
        cls = f"{len(k[0])}h{len(k[1])}p"
        classes[cls] = classes.get(cls, 0.0) + c
    log(f"SC-NEVPT2: {full.ndet} determinants, {len(groups)} perturbers, E2 = {e2:.12f} "
        f"({time.perf_counter() - t0:.1f} s)")
    return {"E0": E0, "E2": e2, "E_total": E0 + e2, "classes": classes, "ndet": int(full.ndet),
            "nperturbers": len(groups)}


def nevpt2_from_gasscf(g, root=0, labels=None, log=print):
    """SC-NEVPT2 on top of a converged catrina.mcscf2c.GASSCF (CAS spaces) for any own 2c Hamiltonian."""
    C = g.Cp_final if hasattr(g, "Cp_final") else g.Cp
    n = g.n
    h = C.conj().T @ g.h2c @ C
    B = g._B(C, C)
    eri = np.einsum("Ppq,Prs->pqrs", B, B, optimize=True)
    return sc_nevpt2(h, eri, g.ni, g.na, g.nea, ecore=g.enuc, labels=labels, nroots=g.nroots, root=root, log=log)
