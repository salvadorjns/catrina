"""Pair coupled-cluster doubles (pCCD, also AP1roG) and doubly occupied CI (DOCI).

pCCD keeps only the pair excitations i(alpha) i(beta) -> a(alpha) a(beta) in T2 and projects the coupled-cluster
doubles equations onto the pair-excited determinants (Limacher, Ayers, Johnson, De Baerdemacker, Van Neck &
Bultinck, J. Chem. Theory Comput. 9, 1394 (2013); Stein, Henderson & Scuseria, J. Chem. Phys. 140, 214113
(2014)). Here the doubles residual is PySCF's CCD residual (``pyscf.cc.ccd``) evaluated with pair-only amplitudes
and masked to the pair components, so nothing of the CC algebra is re-derived. DOCI is the full CI in the
seniority-zero determinants (alpha string = beta string), from ``catrina.truncated_ci``. pCCD is exact (= DOCI) for
one electron pair and within a few mEh of DOCI near equilibrium; both are in the orbitals given (canonical RHF by
default; orbital optimization is not included)."""
from __future__ import annotations

import numpy as np


def pccd(mf, tol=1e-10, max_cycle=200, frozen=None):
    from pyscf.cc import ccd, ccsd
    cc = ccd.CCD(mf, frozen=frozen)
    cc.verbose = 0
    nocc, nmo = cc.nocc, cc.nmo
    nvir = nmo - nocc
    mask = np.zeros((nocc, nocc, nvir, nvir), bool)
    for i in range(nocc):
        for a in range(nvir):
            mask[i, i, a, a] = True
    eris = cc.ao2mo(cc.mo_coeff)
    t1 = np.zeros((nocc, nvir))
    t2 = np.zeros((nocc, nocc, nvir, nvir))
    e_old = 0.0
    for it in range(1, max_cycle + 1):
        _, t2n = ccsd.update_amps(cc, t1, t2, eris)
        t2n = np.where(mask, t2n, 0.0)
        e = float(cc.energy(t1, t2n, eris))
        dt = np.max(np.abs(t2n - t2))
        t2 = t2n
        if abs(e - e_old) < tol and dt < np.sqrt(tol):
            break
        e_old = e
    else:
        raise RuntimeError("pCCD did not converge")
    pairs = np.array([[t2[i, i, a, a] for a in range(nvir)] for i in range(nocc)])
    return {"e_corr": e, "e_tot": float(mf.e_tot + e), "iterations": it, "pair_amplitudes": pairs}


def doci(mf, nfrozen=0, nroots=1):
    """DOCI in the pair basis: configurations are sets S of doubly occupied orbitals,
    <S|H|S> = sum_{i in S} (2 h_ii + (ii|ii)) + sum_{i<j in S} (4 (ii|jj) - 2 (ij|ij)) + E_core,
    <S|H|S - i + a> = (ia|ia). Sparse Lanczos; checked against the seniority-zero-masked FCI."""
    import itertools
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
    from catrina import truncated_ci as TC
    h1, eri, e_core = TC.active_hamiltonian(mf, nfrozen)
    n = h1.shape[0]
    npair = (mf.mol.nelectron - 2 * nfrozen) // 2
    if mf.mol.spin:
        raise ValueError("DOCI needs a closed-shell electron count")
    J = np.einsum("iijj->ij", eri)
    K = np.einsum("ijij->ij", eri)
    confs = list(itertools.combinations(range(n), npair))
    index = {c: k for k, c in enumerate(confs)}
    hd = np.empty(len(confs))
    rows, cols, vals = [], [], []
    for k, c in enumerate(confs):
        c_ = np.array(c)
        hd[k] = (np.sum(2 * np.diag(h1)[c_] + np.diag(J)[c_])
                 + 0.5 * np.sum(4 * J[np.ix_(c_, c_)] - 2 * K[np.ix_(c_, c_)])
                 - 0.5 * np.sum(4 * np.diag(J)[c_] - 2 * np.diag(K)[c_]))
        sset = set(c)
        for i in c:
            for a in range(n):
                if a in sset:
                    continue
                c2 = tuple(sorted(sset - {i} | {a}))
                rows.append(k)
                cols.append(index[c2])
                vals.append(K[i, a])
    H = sp.csr_matrix((vals, (rows, cols)), shape=(len(confs),) * 2) + sp.diags(hd)
    if len(confs) <= 400:
        e = np.linalg.eigvalsh(H.toarray())[:nroots]
    else:
        e = np.sort(sla.eigsh(H, k=nroots, which="SA", tol=1e-12)[0])
    e = e + e_core
    return {"e_tot": float(e[0]), "e_roots": e.tolist(), "e_corr": float(e[0] - mf.e_tot), "dimension": len(confs)}
