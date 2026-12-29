"""Particle-particle random-phase approximation (pp-RPA) and ladder coupled-cluster doubles.

pp-RPA (van Aggelen, Yang & Yang, Phys. Rev. A 88, 030501 (2013)) couples the two-electron addition (pp) and
removal (hh) channels of a reference determinant:

    [ A   B ] [X]       [ 1  0 ] [X]     A_ab,cd = (e_a + e_b) d_ac d_bd + <ab||cd>     a<b, c<d virtual
    [ B+  C ] [Y] = w   [ 0 -1 ] [Y]     B_ab,kl = <ab||kl>                              k<l occupied
                                         C_ij,kl = -(e_i + e_j) d_ik d_jl + <ij||kl>

Positive-norm solutions give two-electron addition energies E(N+2)_n - E(N)_0, negative-norm ones removal
energies -(E(N-2)_n - E(N)_0). The correlation energy is E_c = sum_n w_n(N+2) - tr A, which equals that of ladder
coupled-cluster doubles (Peng, Steinmann, van Aggelen & Yang, J. Chem. Phys. 139, 104112 (2013); Scuseria,
Henderson & Bulik, J. Chem. Phys. 139, 104113 (2013)); ``ladder_ccd`` solves those amplitude equations
independently and is the check. Excitation energies of an N-electron system follow from the (N-2)-electron
reference as differences of addition energies; for two electrons (reference: the bare nuclei) pp-RPA is full CI.
Everything is in spin orbitals from an RHF/UHF/RKS/UKS mean field (orbital energies of that mean field)."""
from __future__ import annotations

import numpy as np


def spin_orbitals(mf):
    """(eps, occ, <pq||rs>) in the spin-orbital basis of the mean field (alpha orbitals first, then beta)."""
    from pyscf import ao2mo
    mol = mf.mol
    C = mf.mo_coeff
    if getattr(C, "ndim", 0) == 2:                                   # restricted
        Ca = Cb = C
        ea = eb = mf.mo_energy
        oa = (mf.mo_occ > 1e-8).astype(int)
        ob = (mf.mo_occ > 1.5).astype(int) if mol.spin else oa
    else:
        Ca, Cb = C
        ea, eb = mf.mo_energy
        oa, ob = (mf.mo_occ[0] > 0.5).astype(int), (mf.mo_occ[1] > 0.5).astype(int)
    n = Ca.shape[1]
    Cs = np.hstack([Ca, Cb])
    spin = np.r_[np.zeros(n, int), np.ones(n, int)]
    eri = ao2mo.restore(1, ao2mo.kernel(mol, Cs, compact=False), 2 * n).reshape((2 * n,) * 4)  # (pq|rs)
    same = (spin[:, None] == spin[None, :]).astype(float)
    eri = eri * same[:, :, None, None] * same[None, None, :, :]
    g = eri.transpose(0, 2, 1, 3)                                    # <pq|rs> = (pr|qs)
    G = g - g.transpose(0, 1, 3, 2)
    return np.r_[ea, eb], np.r_[oa, ob].astype(bool), G


def _pairs(idx):
    idx = list(idx)
    return [(idx[i], idx[j]) for i in range(len(idx)) for j in range(i + 1, len(idx))]


def pprpa(mf, nroots=None, tda=None):
    """pp-RPA of the mean-field reference. tda='pp' or 'hh' gives the Tamm-Dancoff halves (B = 0).
    Returns addition energies (Eh, ascending), removal energies (E(N-2) - E(N), ascending), E_c, dimensions."""
    eps, occ, G = spin_orbitals(mf)
    o, v = np.where(occ)[0], np.where(~occ)[0]
    pv, po = _pairs(v), _pairs(o)
    a1, a2 = (np.array([p[k] for p in pv], int) for k in (0, 1))
    i1, i2 = (np.array([p[k] for p in po], int) for k in (0, 1))
    nA, nC = len(pv), len(po)
    A = G[a1[:, None], a2[:, None], a1[None], a2[None]]
    A = A + np.diag(eps[a1] + eps[a2])
    C = G[i1[:, None], i2[:, None], i1[None], i2[None]] - np.diag(eps[i1] + eps[i2])
    B = G[a1[:, None], a2[:, None], i1[None], i2[None]] if nA and nC else np.zeros((nA, nC))
    if tda == "pp" or nC == 0:
        w = np.linalg.eigvalsh(A)
        add, rem = w, -np.linalg.eigvalsh(C)[::-1] if nC else np.array([])
        ec = float(np.sum(w) - np.trace(A)) if tda != "pp" else 0.0
        return {"addition": add, "removal": np.sort(rem), "e_corr": ec, "dim_pp": nA, "dim_hh": nC}
    if tda == "hh" or nA == 0:
        w = np.linalg.eigvalsh(C)
        return {"addition": np.linalg.eigvalsh(A) if nA else np.array([]), "removal": np.sort(-w), "e_corr": 0.0,
                "dim_pp": nA, "dim_hh": nC}
    M = np.block([[A, B], [B.T, C]])
    Mt = np.diag(np.r_[np.ones(nA), -np.ones(nC)])
    w, Z = np.linalg.eig(Mt @ M)
    if np.max(np.abs(w.imag)) > 1e-8:
        raise RuntimeError("pp-RPA instability: complex eigenvalues (the reference is not stable in the pp channel)")
    w = w.real
    Z = Z.real
    norm = np.einsum("ip,i,ip->p", Z, np.diag(Mt), Z)
    add = np.sort(w[norm > 0])
    rem = np.sort(-w[norm < 0])
    if len(add) != nA:
        raise RuntimeError("pp-RPA: could not separate addition and removal channels")
    ec = float(np.sum(add) - np.trace(A))
    return {"addition": add[:nroots] if nroots else add, "removal": rem[:nroots] if nroots else rem, "e_corr": ec,
            "dim_pp": nA, "dim_hh": nC}


def ladder_ccd(mf, tol=1e-10, max_cycle=500, damp=0.0):
    """Ladder CCD: only the pp ladder, the hh ladder and the quadratic ladder term
    0 = <ab||ij> + D t + 1/2 <ab||cd> t_ij^cd + 1/2 <kl||ij> t_kl^ab + 1/4 <kl||cd> t_ij^cd t_kl^ab.
    Its correlation energy 1/4 <ij||ab> t_ij^ab is the pp-RPA one."""
    eps, occ, G = spin_orbitals(mf)
    o, v = np.where(occ)[0], np.where(~occ)[0]
    eo, ev = eps[o], eps[v]
    D = eo[:, None, None, None] + eo[None, :, None, None] - ev[None, None, :, None] - ev[None, None, None, :]
    oovv = G[np.ix_(o, o, v, v)]
    vvvv = G[np.ix_(v, v, v, v)]
    oooo = G[np.ix_(o, o, o, o)]
    t = oovv / D
    e_old = 0.0
    for it in range(1, max_cycle + 1):
        r = (oovv + 0.5 * np.einsum("abcd,ijcd->ijab", vvvv, t) + 0.5 * np.einsum("klij,klab->ijab", oooo, t)
             + 0.25 * np.einsum("klcd,ijcd,klab->ijab", oovv, t, t, optimize=True))
        tn = r / D
        t = (1 - damp) * tn + damp * t
        e = 0.25 * np.einsum("ijab,ijab", oovv, t)
        if abs(e - e_old) < tol and np.max(np.abs(tn - t)) < 1e3 * tol:
            return float(e), it
        e_old = e
    raise RuntimeError("ladder CCD did not converge")


def excitations_from_n_minus_2(mf_nm2, nroots=5):
    """Excitation energies (Eh) of the N-electron system from the (N-2)-electron reference: differences of the
    two-electron addition energies, w_n - w_0, and the ground-state energy E(N-2) + w_0."""
    r = pprpa(mf_nm2)
    add = r["addition"]
    return {"ground_state_energy": float(mf_nm2.e_tot + add[0]), "excitation_energies": (add[1:nroots + 1] - add[0]),
            "addition": add}


def bare_reference(mol):
    """Zero-electron 'mean field' (core-Hamiltonian orbitals, no occupied orbitals) for two-electron systems."""
    from pyscf import scf
    m = mol.copy()
    m.charge = mol.charge + mol.nelectron
    m.spin = 0
    m.build()
    mf = scf.RHF(m)
    h = m.intor("int1e_kin") + m.intor("int1e_nuc")
    e, C = scf.hf.eig(h, m.intor("int1e_ovlp"))
    mf.mo_coeff, mf.mo_energy, mf.mo_occ = C, e, np.zeros(len(e))
    mf.e_tot = m.energy_nuc()
    mf.converged = True
    return mf
