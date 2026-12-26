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

import os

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


# ------------------------------------------------------------------------------------------ arbitrary order
def _series_mul(a, b, n):
    """Product of two operator series (lists of matrices by order in V) truncated at order n."""
    out = [None] * (n + 1)
    for i, x in enumerate(a):
        if x is None:
            continue
        for j, y in enumerate(b):
            if y is None or i + j > n:
                continue
            m = x @ y
            out[i + j] = m if out[i + j] is None else out[i + j] + m
    return out


def _series_add(a, b, f=1.0):
    out = list(a) + [None] * max(0, len(b) - len(a))
    for i, y in enumerate(b):
        if y is None:
            continue
        out[i] = f * y if out[i] is None else out[i] + f * y
    return out


def _transform(H, W, k, n):
    """e^W H e^-W for W of order k (a single matrix), as a series truncated at order n:
    H + [W,H] + 1/2! [W,[W,H]] + ..."""
    Ws = [None] * (n + 1)
    Ws[k] = W
    out, term, m = list(H), list(H), 1
    while m * k <= n:
        comm = _series_add(_series_mul(Ws, term, n), _series_mul(term, Ws, n), -1.0)
        term = [None if x is None else x / m for x in comm]
        if all(x is None for x in term):
            break
        out = _series_add(out, term)
        m += 1
    return out


def dkh_arbitrary(mol, order: int, nuclear_model=None, return_parts=False):
    """Scalar DKH of any order n (1..5 validated) by matrix algebra in the p^2 eigenbasis.

    The spin-free Dirac matrix in the orthonormal momentum basis (large: p^2 eigenfunctions phi_i; small:
    sigma.p phi_i / |p_i|), with energies counted from the rest energy,

        H = [[V, c p], [c p, Vt - 2c^2]],     Vt_ij = (pVp)_ij / (p_i p_j),

    is first rotated by the free-particle Foldy-Wouthuysen transformation (exact, 2x2 per momentum), then by
    the DKH unitary transformations U_k = exp(W_k), k = 1..n-1, each W_k chosen to remove the odd (large-small)
    terms of order k in V: (W_k)_ij = (O_k)_ij / (E_i + E_j). All operators are kept as series by order in V and
    truncated at order n; DKHn is the large-large block through order n (Reiher & Wolf, J. Chem. Phys. 121,
    2037 and 10945 (2004); Peng & Hirao, J. Chem. Phys. 130, 044102 (2009)). With the exponential
    parametrization the even terms are parametrization-independent up to fifth order (Reiher & Wolf). n = 1 and 2
    reproduce the closed formulas of ``dkh_hcore``; as n grows the result approaches the exact decoupling
    (SFX2C) of the same basis.
    """
    n = int(order)
    if n < 1:
        raise ValueError("DKH order must be >= 1")
    if n > 5 and os.environ.get("CATRINA_DKH_EXPERIMENTAL", "0") != "1":
        # above fifth order the even terms depend on the parametrization of U (Reiher & Wolf 2004) and CATRINA
        # has validated only orders 1-5 against SFX2C; higher orders run only when asked for explicitly
        raise ValueError(f"DKH{n}: only orders 1-5 are validated (above 5 the result depends on the "
                         f"parametrization of the unitary transformations); set CATRINA_DKH_EXPERIMENTAL=1 to run it "
                         f"anyway, or use --hamiltonian x2c (the exact decoupling DKHn tends to)")
    c = _light()
    S = mol.intor_symmetric("int1e_ovlp")
    T = mol.intor_symmetric("int1e_kin")
    if nuclear_model is None:
        V = mol.intor_symmetric("int1e_nuc")
        Wp = mol.intor_symmetric("int1e_pnucp")
    else:
        V, W4 = nuclear_model.matrices()
        Wp = W4[3]
    s, Uo = np.linalg.eigh(S)
    keep = s > 1e-12
    X = Uo[:, keep] / np.sqrt(s[keep])
    t, Z = np.linalg.eigh(X.T @ T @ X)
    t = np.maximum(t, 1e-300)
    C = X @ Z
    p = np.sqrt(2.0 * t)
    m = len(p)
    E = c * np.sqrt(p * p + c * c)
    v = C.T @ V @ C
    vt = (C.T @ Wp @ C) / np.outer(p, p)
    # free-particle FW per momentum: eigenvectors of [[0, cp], [cp, -2c^2]] (positive-energy state first)
    A = np.sqrt((E + c * c) / (2 * E))
    R = c * p / (E + c * c)                      # = K p c in the usual notation
    # U0 = [[A, A R], [-A R, A]] maps (large, small) -> (positive, negative)
    U0 = np.block([[np.diag(A), np.diag(A * R)], [np.diag(-A * R), np.diag(A)]])
    H0 = np.diag(np.concatenate([p * p * c * c / (E + c * c), -(E + c * c)]))
    Vfull = np.block([[v, np.zeros((m, m))], [np.zeros((m, m)), vt]])
    H1 = U0 @ Vfull @ U0.T
    H = [H0, H1] + [None] * (n - 1)
    den = E[:, None] + E[None, :]
    for k in range(1, n):
        Hk = H[k]
        if Hk is None:
            continue
        O = Hk[:m, m:]
        Wls = O / den
        W = np.zeros((2 * m, 2 * m))
        W[:m, m:] = Wls
        W[m:, :m] = -Wls.T
        H = _transform(H, W, k, n)
    hLL = sum(x[:m, :m] for x in H if x is not None)
    odd_left = max((float(np.abs(x[:m, m:]).max()) for x in H[1:n] if x is not None), default=0.0)
    hLL = 0.5 * (hLL + hLL.T)
    B = S @ C
    hao = B @ hLL @ B.T
    if return_parts:
        return hao, {"max_odd_term_below_order": odd_left}
    return hao
