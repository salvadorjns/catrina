"""Direct RPA and RPA + SOSEX correlation energies through ring-CCD amplitudes (spin orbitals).

Direct ring CCD (Scuseria, Henderson & Sorensen, J. Chem. Phys. 129, 231101 (2008)) solves the Riccati equation
B + A T + T A + T B T = 0 with A_ia,jb = (e_a - e_i) d + (ia|jb) and B_ia,jb = (ia|jb), whose solution is
T = Y X^-1 from the RPA eigenvectors. Then

    E_c(dRPA)  = 1/2 sum T_ia,jb (ia|jb)                (= the plasmon formula 1/2 (sum w - tr A))
    E_c(SOSEX) = -1/2 sum T_ia,jb (ib|ja)               (second-order screened exchange,
                                                         Gruneis, Marsman, Harl, Schimka & Kresse,
                                                         J. Chem. Phys. 131, 154115 (2009))

RPA + SOSEX is free of one-electron self-correlation (zero for any one-electron system) and its second-order
term is MP2 exactly; both are checked in the tests."""
from __future__ import annotations

import numpy as np


def _ov_integrals(mf, scale=1.0):
    from pyscf import ao2mo
    mol = mf.mol
    C = mf.mo_coeff
    if getattr(C, "ndim", 0) == 2:
        Ca = Cb = C
        ea = eb = mf.mo_energy
        oa = mf.mo_occ > 1e-8
        ob = mf.mo_occ > 1.5 if mol.spin else oa
    else:
        Ca, Cb = C
        ea, eb = mf.mo_energy
        oa, ob = mf.mo_occ[0] > 0.5, mf.mo_occ[1] > 0.5
    blocks = []
    for Cs, e, o in ((Ca, ea, oa), (Cb, eb, ob)):
        blocks.append((Cs[:, o], Cs[:, ~o], e[o], e[~o]))
    # pair list (spin, i, a) and the ov-ov integrals (ia|jb) for all spin blocks
    de, coeffs = [], []
    for s, (Co, Cv, eo, ev) in enumerate(blocks):
        de.append((ev[None, :] - eo[:, None]).ravel())
        coeffs.append((Co, Cv))
    n = [len(d) for d in de]
    N = sum(n)
    K = np.zeros((N, N))
    J = np.zeros((N, N))                                              # (ib|ja) arranged as [ia, jb]
    off = np.cumsum([0] + n)
    for s in range(2):
        for t in range(2):
            Cos, Cvs = coeffs[s]
            Cot, Cvt = coeffs[t]
            g = ao2mo.general(mol, (Cos, Cvs, Cot, Cvt), compact=False).reshape(Cos.shape[1], Cvs.shape[1],
                                                                                   Cot.shape[1], Cvt.shape[1])
            K[off[s]:off[s + 1], off[t]:off[t + 1]] = g.reshape(n[s], n[t])
            if s == t:
                gx = ao2mo.general(mol, (Cos, Cvt, Cot, Cvs), compact=False).reshape(
                    Cos.shape[1], Cvt.shape[1], Cot.shape[1], Cvs.shape[1])          # (ib|ja)
                J[off[s]:off[s + 1], off[t]:off[t + 1]] = gx.transpose(0, 3, 2, 1).reshape(n[s], n[t])
    return np.concatenate(de), scale * K, scale * J


def ring_ccd(mf, scale=1.0):
    """Direct-ring-CCD amplitudes T (N_ov x N_ov), with the dRPA and SOSEX energies and the plasmon check."""
    de, K, J = _ov_integrals(mf, scale)
    A = np.diag(de) + K
    B = K
    # (A - B)^1/2 (A + B) (A - B)^1/2 Z = w^2 Z: A - B is diagonal here
    amb = np.sqrt(de)
    M = amb[:, None] * (A + B) * amb[None, :]
    w2, Z = np.linalg.eigh(M)
    if np.min(w2) <= 0:
        raise RuntimeError("RPA instability (imaginary frequencies)")
    w = np.sqrt(w2)
    # X + Y = (A-B)^1/2 Z w^-1/2,  X - Y = (A-B)^-1/2 Z w^1/2
    XpY = amb[:, None] * Z / np.sqrt(w)[None, :]
    XmY = Z * np.sqrt(w)[None, :] / amb[:, None]
    X, Y = 0.5 * (XpY + XmY), 0.5 * (XpY - XmY)
    T = Y @ np.linalg.inv(X)
    e_rpa = 0.5 * float(np.sum(T * K))
    e_sosex = -0.5 * float(np.sum(T * J))
    e_plasmon = 0.5 * float(np.sum(w) - np.trace(A))
    return {"e_drpa": e_rpa, "e_sosex": e_sosex, "e_rpa_sosex": e_rpa + e_sosex, "e_plasmon": e_plasmon,
            "riccati_residual": float(np.max(np.abs(B + A @ T + T @ A + T @ B @ T)))}
