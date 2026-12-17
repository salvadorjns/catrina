"""Scalar (spin-free) Douglas-Kroll-Hess one-electron Hamiltonians, first and second order (DKH1, DKH2).

Douglas & Kroll (1974); Hess (1986); Jansen & Hess (1989); matrix formulation as in Reiher & Wolf,
Relativistic Quantum Chemistry (2nd ed. 2015), ch. 12, and the scalar implementation of CP2K (dkh_main.F).

All operators are expanded in the eigenbasis of p^2 in the (orthonormalized) basis: with t_i the eigenvalues
of the kinetic matrix T = p^2/2 (p_i^2 = 2 t_i),

    E_i = c sqrt(p_i^2 + c^2),   A_i = sqrt((E_i + c^2)/(2 E_i)),   K_i = c/(E_i + c^2),

the free-particle Foldy-Wouthuysen transformation gives the even operators

    DKH1:  h = E - c^2 + A V A + A K (pVp) K A,

and with the first DKH generator W1_ij = O1_ij/(E_i + E_j), O1 = A(R V - V R)A, R = K sigma.p, the second-order
term E2 = 1/2 [W1, O1]. In the spin-free form every sigma.p X sigma.p becomes pXp and products
sigma.p X Y sigma.p are resolved with the p^-2 insertion pX (A^2/p^2) Yp (the standard scalar DKH2).
With Vt_ij = V_ij/(E_i+E_j) and pVpt_ij = pVp_ij/(E_i+E_j):

    W1O1 = A[K pVpt A^2 K V - K pVpt (A^2/p^2) pVp K - Vt K^2 A^2 p^2 V + Vt K A^2 pVp K]A
    O1W1 = the same with (V, pVp) and (Vt, pVpt) exchanged,
    E2   = 1/2 [W1, O1] (upper block) = 1/2 (w o^+ + o w^+) = -1/2 (W1O1 + O1W1)
    (o = A(RV - VR)A the upper-right odd block, w_ij = o_ij/(E_i+E_j); Hermitian, checked).

V and pVp are the nuclear attraction <V> and <p.V p> (int1e_nuc, int1e_pnucp) of the molecule's nuclear model
or of an explicit catrina.nuclear_qed.NuclearModel.
"""
from __future__ import annotations

import numpy as np


def _light():
    from pyscf import lib
    return lib.param.LIGHT_SPEED


def dkh_hcore(mol, order: int = 2, nuclear_model=None, return_parts=False):
    if order not in (1, 2):
        raise ValueError("DKH order 1 or 2")
    c = _light()
    S = mol.intor_symmetric("int1e_ovlp")
    T = mol.intor_symmetric("int1e_kin")
    if nuclear_model is None:
        V = mol.intor_symmetric("int1e_nuc")
        W = mol.intor_symmetric("int1e_pnucp")
    else:
        V, W4 = nuclear_model.matrices()
        W = W4[3]
    # orthonormal basis (canonical), then the p^2 eigenbasis
    s, U = np.linalg.eigh(S)
    keep = s > 1e-12
    X = U[:, keep] / np.sqrt(s[keep])
    t, Z = np.linalg.eigh(X.T @ T @ X)
    t = np.maximum(t, 1e-300)
    C = X @ Z                                    # basis -> p^2 eigenbasis (orthonormal)
    p2 = 2.0 * t
    E = c * np.sqrt(p2 + c * c)
    A = np.sqrt((E + c * c) / (2 * E))
    K = c / (E + c * c)
    kin = p2 * c * c / (E + c * c)               # E - c^2 without cancellation
    v = C.T @ V @ C
    pvp = C.T @ W @ C
    h = np.diag(kin) + A[:, None] * v * A[None, :] + (A * K)[:, None] * pvp * (A * K)[None, :]
    e2 = None
    if order == 2:
        den = E[:, None] + E[None, :]
        vt, pvpt = v / den, pvp / den
        dA2 = A * A
        a, k = A, K

        def W1O1(Vt, PVPt, Vv, PVP):
            m = (k[:, None] * PVPt * (dA2 * k)[None, :]) @ Vv
            m -= (k[:, None] * PVPt) * (dA2 / p2)[None, :] @ (PVP * k[None, :])
            m -= (Vt * (k * k * dA2 * p2)[None, :]) @ Vv
            m += (Vt * (k * dA2)[None, :]) @ (PVP * k[None, :])
            return a[:, None] * m * a[None, :]
        w1o1 = W1O1(vt, pvpt, v, pvp)
        o1w1 = W1O1(v, pvp, vt, pvpt)
        e2 = -0.5 * (w1o1 + o1w1)
        herm = float(np.abs(e2 - e2.T).max() / max(np.abs(e2).max(), 1e-300))   # relative
        e2 = 0.5 * (e2 + e2.T)
        h = h + e2
    # back to the AO basis: h_AO = S C h C^T S (C^T S C = 1)
    B = S @ C
    hao = B @ h @ B.T
    if return_parts:
        return hao, {"hermiticity_defect_e2": herm if order == 2 else 0.0}
    return hao
