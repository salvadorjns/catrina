"""PNO-LMP2: local MP2 with pair natural orbitals (closed shell).

Neese, Wennmohs & Hansen, J. Chem. Phys. 130, 114108 (2009) (LPNO); Riplinger & Neese, J. Chem. Phys. 138, 034106
(2013) and Pinski, Riplinger, Valeev & Neese, J. Chem. Phys. 143, 034108 (2015) (DLPNO-MP2: the PNO truncation,
the semicanonical PNO-incompleteness correction, pair prescreening).

Steps: (1) Pipek-Mezey localized occupied orbitals (frozen core excluded); (2) for every pair ij, semicanonical
amplitudes T_ij = -K_ij / (e_a + e_b - F_ii - F_jj) over the canonical virtuals, with K_ij^{ab} = (ia|jb);
(3) the pair density D_ij = (T~^T T + T~ T^T) / (1 + delta_ij), T~ = 2T - T^T, diagonalized; its eigenvectors with
occupation above T_CutPNO are the PNOs of the pair, canonicalized against the virtual Fock block; (4) the local MP2
equations solved in the PNO spaces, with the occupied Fock coupling and the PNO overlap matrices S_{ij,kl}:
    R_ij = K_ij + F_ij T_ij + T_ij F_ij - sum_k [ f_ik S_{ij,kj} T_kj S_{kj,ij} + f_kj S_{ij,ik} T_ik S_{ik,ij} ]
(5) E = sum_ij K_ij . (2 T_ij - T_ij^T), plus the semicanonical energy lost by the truncation (Delta E_PNO) and by
pairs dropped in the prescreening. The PNOs are built in the full canonical virtual space (no PAO domains): this is
the PNO idea without the domain machinery of DLPNO, so it is not linear scaling; with T_CutPNO -> 0 it is exactly
canonical MP2 (tests).
"""
from __future__ import annotations

import numpy as np


def pno_mp2(mf, frozen=0, t_cut_pno=1e-8, t_cut_pairs=0.0, maxiter=100, tol=1e-9, log=print):
    from pyscf import ao2mo, lo
    mol = mf.mol
    nocc = int(np.count_nonzero(mf.mo_occ > 0))
    C = mf.mo_coeff
    e = mf.mo_energy
    nf = int(frozen)
    Co, Cv = C[:, nf:nocc], C[:, nocc:]
    no, nv = Co.shape[1], Cv.shape[1]
    # localized occupied orbitals (Pipek-Mezey) and the occupied Fock block in them
    if no > 1:
        loc = lo.PipekMezey(mol, Co)
        loc.verbose = 0
        L = loc.kernel()
    else:
        L = Co
    U = Co.T @ mf.get_ovlp() @ L                                 # canonical -> local
    F = U.T @ np.diag(e[nf:nocc]) @ U
    ev = e[nocc:]
    # (ia|jb) with local i, j
    g = ao2mo.general(mol, (L, Cv, L, Cv), compact=False).reshape(no, nv, no, nv)
    K = g.transpose(0, 2, 1, 3)                                  # K[i,j] = (ia|jb) as a matrix (a,b)
    del g
    D0 = ev[:, None] + ev[None, :]
    pairs, e_dropped = [], 0.0
    T0, E_sc = {}, {}
    for i in range(no):
        for j in range(no):
            t = -K[i, j] / (D0 - F[i, i] - F[j, j])
            T0[i, j] = t
            E_sc[i, j] = float(np.sum(K[i, j] * (2 * t - t.T)))
    for i in range(no):
        for j in range(i, no):
            epair = E_sc[i, j] + (E_sc[j, i] if i != j else 0.0)
            if abs(epair) < t_cut_pairs:
                e_dropped += epair
            else:
                pairs.append((i, j))
    # PNOs per pair (i <= j); the pair ji uses the same space with the transposed amplitudes
    Q, eps, e_dpno, npno = {}, {}, 0.0, []
    for i, j in list(pairs):
        t = T0[i, j]
        tt = 2 * t - t.T
        Dp = (tt.T @ t + tt @ t.T) / (1.0 + (i == j))
        w, V = np.linalg.eigh(Dp)
        keep = w > t_cut_pno
        if not keep.any():                                       # no PNO left: the pair is dropped
            pairs.remove((i, j))
            e_dropped += E_sc[i, j] + (E_sc[j, i] if i != j else 0.0)
            continue
        Vk = V[:, keep]
        # canonicalize the PNOs (diagonal virtual Fock block)
        fv = Vk.T @ (ev[:, None] * Vk)
        we, Z = np.linalg.eigh(fv)
        Q[i, j] = Vk @ Z
        eps[i, j] = we
        npno.append(int(keep.sum()))
        # semicanonical energy inside the PNO space, against the full space: Delta E_PNO
        Kp = Q[i, j].T @ K[i, j] @ Q[i, j]
        tp = -Kp / (we[:, None] + we[None, :] - F[i, i] - F[j, j])
        e_in = float(np.sum(Kp * (2 * tp - tp.T)))
        e_full = E_sc[i, j]
        if i != j:
            Kq = Q[i, j].T @ K[j, i] @ Q[i, j]
            tq = -Kq / (we[:, None] + we[None, :] - F[i, i] - F[j, j])
            e_in += float(np.sum(Kq * (2 * tq - tq.T)))
            e_full += E_sc[j, i]
        e_dpno += e_full - e_in

    def key(i, j):
        return (i, j) if i <= j else (j, i)

    pairset = set(pairs)
    Kp, T = {}, {}
    for i, j in pairs:
        Kp[i, j] = Q[i, j].T @ K[i, j] @ Q[i, j]
        T[i, j] = -Kp[i, j] / (eps[i, j][:, None] + eps[i, j][None, :] - F[i, i] - F[j, j])
    S = {}

    def ovl(p, q):
        if (p, q) not in S:
            S[p, q] = Q[p].T @ Q[q]
        return S[p, q]

    def amp(i, j):
        """T_ij in the PNO basis of key(i, j) (T_ji = T_ij^T)."""
        return T[i, j] if i <= j else T[j, i].T

    energy = 0.0
    for it in range(maxiter):
        Rmax = 0.0
        newT = {}
        for i, j in pairs:
            p = (i, j)
            R = Kp[p] + eps[p][:, None] * T[p] + T[p] * eps[p][None, :] - (F[i, i] + F[j, j]) * T[p]
            for k in range(no):
                if k != i and abs(F[i, k]) > 1e-12 and key(k, j) in pairset:
                    q = key(k, j)
                    s = ovl(p, q)
                    R -= F[i, k] * s @ amp(k, j) @ s.T
                if k != j and abs(F[k, j]) > 1e-12 and key(i, k) in pairset:
                    q = key(i, k)
                    s = ovl(p, q)
                    R -= F[k, j] * s @ amp(i, k) @ s.T
            Rmax = max(Rmax, float(np.abs(R).max()))
            newT[p] = T[p] - R / (eps[p][:, None] + eps[p][None, :] - F[i, i] - F[j, j])
        T = newT
        en = 0.0
        for i, j in pairs:
            t = T[i, j]
            en += float(np.sum(Kp[i, j] * (2 * t - t.T)))
            if i != j:
                en += float(np.sum(Kp[i, j].T * (2 * t.T - t)))
        if Rmax < tol and abs(en - energy) < tol:
            energy = en
            break
        energy = en
    else:
        raise SystemExit("pno-mp2: the local MP2 equations did not converge")
    out = {"e_corr": energy + e_dpno + e_dropped, "e_corr_pno_space": energy, "delta_e_pno": e_dpno,
           "e_dropped_pairs": e_dropped, "pairs": len(pairs), "pairs_dropped": no * (no + 1) // 2 - len(pairs),
           "mean_pnos_per_pair": float(np.mean(npno)) if npno else 0.0, "virtuals": nv, "t_cut_pno": t_cut_pno,
           "t_cut_pairs": t_cut_pairs, "iterations": it + 1}
    log(f"PNO-LMP2: {len(pairs)} pairs, {out['mean_pnos_per_pair']:.1f} PNOs per pair (of {nv} virtuals), "
        f"E(PNO space) = {energy:.10f}, Delta E_PNO = {e_dpno:.2e}, E(corr) = {out['e_corr']:.10f} Eh")
    return out
