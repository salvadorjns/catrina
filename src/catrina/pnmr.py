"""Paramagnetic NMR shielding from the EPR spin Hamiltonian (g, A, ZFS D) of the same state.

    H_spin = mu_B B . g . S + S . A . I + S . D . S,
    sigma_ab = (1 / (g_N mu_N)) d2F / dB_a dI_b  (F = -kT ln Tr exp(-H/kT), nuclear spin I classical, first order)
             = -(mu_B / (g_N mu_N)) (g . Z . A)_ab,
    Z_cd = (1/Q) sum_n exp(-E_n/kT) [ sum_{m: E_m = E_n} <n|S_c|m><m|S_d|n> / kT
                                     - 2 sum_{m: E_m != E_n} Re <n|S_c|m><m|S_d|n> / (E_n - E_m) ]
over the eigenstates of S . D . S (Van den Heuvel & Soncini, J. Chem. Phys. 138, 054113 (2013); Vaara, Rouf &
Mares, J. Chem. Theory Comput. 11, 4840 (2015)). Without ZFS, Z = S(S+1)/(3kT) 1 and the result is the
Moon-Patchkovskii formula (Moon & Patchkovskii, in Calculation of NMR and EPR Parameters, 2004). The orbital
shielding is added separately. Decomposition of the isotropic shift: contact = -(mu_B / g_N mu_N) g_e Z_iso A_iso
(isotropic g = g_e, Fermi contact only, Z_iso = Tr Z / 3); the rest of the isotropic value (g anisotropy and g
shift with the dipolar and contact A, and the ZFS anisotropy of Z) is reported as pseudocontact.

Units: A and D in MHz (H = h A ...), T in K; shieldings in ppm. mu_B / mu_N = m_p / m_e.
"""
from __future__ import annotations

import numpy as np

KB_MHZ = 20836.61912                 # k_B / h in MHz / K
MP_ME = 1836.15267343
G_E = 2.00231930436


def spin_operators(S):
    """S_x, S_y, S_z in the basis |S, M>, M = S, S-1, ..., -S."""
    M = np.arange(S, -S - 1, -1.0)
    d = len(M)
    Sz = np.diag(M).astype(complex)
    Sp = np.zeros((d, d), complex)
    for i in range(1, d):
        Sp[i - 1, i] = np.sqrt(S * (S + 1) - M[i] * (M[i] + 1))
    Sm = Sp.conj().T
    return np.array([(Sp + Sm) / 2, (Sp - Sm) / (2j), Sz])


def z_tensor(S, T, D=None, degeneracy_tol=1e-9):
    """Thermal spin dyadic Z (1/MHz) for spin S at temperature T (K) with the ZFS tensor D (MHz)."""
    Sop = spin_operators(S)
    H = np.zeros((len(Sop[0]),) * 2, complex) if D is None else np.einsum("cd,cij,djk->ik", np.asarray(D, float), Sop, Sop)
    E, U = np.linalg.eigh(H)
    Sm = np.einsum("in,cij,jm->cnm", U.conj(), Sop, U)
    kT = KB_MHZ * T
    w = np.exp(-(E - E.min()) / kT)
    Q = w.sum()
    Z = np.zeros((3, 3))
    for n in range(len(E)):
        for m in range(len(E)):
            prod = np.real(np.einsum("c,d->cd", Sm[:, n, m], Sm[:, m, n]))
            if abs(E[n] - E[m]) <= degeneracy_tol * max(1.0, abs(E).max()):
                Z += w[n] * prod / kT
            else:
                Z -= w[n] * 2 * prod / (E[n] - E[m])
    return Z / Q


def shielding(g, A_MHz, g_nuclear, T, S=0.5, D_MHz=None, sigma_orb_ppm=None):
    """Paramagnetic shielding tensor (ppm) of one nucleus; returns the total, the isotropic value and its contact
    and pseudocontact parts (and the orbital part when given)."""
    g = np.asarray(g, float)
    A = np.asarray(A_MHz, float)
    Z = z_tensor(S, T, D_MHz)
    pref = -(MP_ME / g_nuclear)                                  # mu_B / (g_N mu_N), sign of the formula
    sig = pref * (g @ Z @ A) * 1e6
    Ziso, Aiso = np.trace(Z) / 3, np.trace(A) / 3
    contact = pref * G_E * Ziso * Aiso * 1e6
    iso = float(np.trace(sig) / 3)
    out = {"sigma_para_ppm": sig, "isotropic_para_ppm": iso, "contact_ppm": float(contact),
           "pseudocontact_ppm": iso - float(contact), "Z_per_MHz": Z, "temperature_K": T, "spin": S}
    if sigma_orb_ppm is not None:
        so = np.asarray(sigma_orb_ppm, float)
        out["sigma_orb_ppm"] = so
        out["sigma_total_ppm"] = so + sig
        out["isotropic_total_ppm"] = float(np.trace(so + sig) / 3)
    out["shift_para_ppm"] = -iso                                 # delta = sigma_ref - sigma
    return out


def free_energy(S, T, g, A_MHz, D_MHz, B_tesla_mhz, I):
    """F (MHz) of H = mu_B B.g.S + S.A.I + S.D.S with the field given as mu_B B in MHz (vector) and a classical
    nuclear spin vector I: the thermodynamic definition the shielding formula is checked against."""
    Sop = spin_operators(S)
    H = np.einsum("a,ac,cij->ij", np.asarray(B_tesla_mhz, float), np.asarray(g, float), Sop)
    H = H + np.einsum("cij,cd,d->ij", Sop, np.asarray(A_MHz, float), np.asarray(I, float))
    if D_MHz is not None:
        H = H + np.einsum("cd,cij,djk->ik", np.asarray(D_MHz, float), Sop, Sop)
    E = np.linalg.eigvalsh(H)
    kT = KB_MHZ * T
    return float(-kT * np.log(np.sum(np.exp(-(E - E.min()) / kT))) + E.min())
