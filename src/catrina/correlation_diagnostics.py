"""Static (nondynamic) and dynamic correlation from natural occupation numbers and amplitudes.

Natural-occupation indices (any correlated one-body density: CASSCF, NEVPT2/CASPT2 reference, MRCI, FCI, HCI,
MP2, CISD, CCSD, the coupled-pair methods; spatial orbitals of rhf/uhf references or spinors of ghf/dhf
references, so they apply with every Hamiltonian, spin-orbit and four-component included):

    I_ND = 1/2 sum_{i,s} n(1-n),     I_D = 1/4 sum_{i,s} sqrt(n(1-n)) - 1/2 sum_{i,s} n(1-n),     I_T = I_ND + I_D
        Ramos-Cordoba, Salvador & Matito, Phys. Chem. Chem. Phys. 18, 24015 (2016); n the occupations of the
        spin(or) natural orbitals, in [0, 1]. I_ND measures nondynamic (static) correlation (the deviation of
        the 1-RDM from idempotency), I_D dynamic correlation.
    N_U = sum_{i,s} min(n, 1-n)  and  N_U,nl = 8 sum_{i,s} n^2 (1-n)^2   effectively unpaired electrons
        (Head-Gordon, Chem. Phys. Lett. 372, 508 (2003)).
    S = -sum_{i,s} [n ln n + (1-n) ln(1-n)]   occupation (Collins/von Neumann-type) entropy
    M = 1/2 [2 - n_DOMO + sum_SOMO |n - 1| + n_LUNO]   (spatial occupations, 0..2)
        Tishchenko, Zheng & Truhlar, J. Chem. Theory Comput. 4, 1208 (2008).
Amplitude diagnostics are added by the methods themselves: T1 (Lee & Taylor, Int. J. Quantum Chem. S23, 199
(1989)), D1 (Janssen & Nielsen, Chem. Phys. Lett. 290, 423 (1998)), D2 (Nielsen & Janssen, Chem. Phys. Lett.
310, 568 (1999)), the reference weight c0^2 of CI wave functions.

Usual warning levels (single-reference methods questionable above them): T1 > 0.02, D1 > 0.05, D2 > 0.18,
M > 0.10, c0^2 < 0.90 (Lee & Taylor 1989; Janssen & Nielsen 1998; Nielsen & Janssen 1999; Tishchenko et al.
2008). They are guides, not verdicts: CATRINA reports them as flags."""
from __future__ import annotations

import numpy as np

THRESHOLDS = {"T1_diagnostic": 0.02, "D1_diagnostic": 0.05, "D2_diagnostic": 0.18, "M_diagnostic": 0.10}


def spin_occupations(occ, kind="spatial", nelec=None):
    """Occupations of spin(or) natural orbitals in [0, 1].

    kind 'spatial': restricted spatial occupations in [0, 2] (each split into two equal spin occupations);
    kind 'spin' / 'spinor': already in [0, 1]; kind 'unrestricted': (n_alpha, n_beta) arrays."""
    if kind == "unrestricted":
        a, b = occ
        return np.clip(np.concatenate([np.asarray(a, float), np.asarray(b, float)]), 0.0, 1.0)
    n = np.asarray(occ, float).ravel()
    if kind == "spatial":
        n = np.repeat(n / 2.0, 2)
    return np.clip(n, 0.0, 1.0)


def occupation_indices(occ, kind="spatial", nalpha=None, nbeta=None):
    """I_ND, I_D, I_T, N_U, N_U,nl, entropy and (for spatial occupations with known nalpha/nbeta) M."""
    n = spin_occupations(occ, kind)
    q = n * (1.0 - n)
    ind = 0.5 * float(np.sum(q))
    it = 0.25 * float(np.sum(np.sqrt(q)))
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -float(np.nansum(np.where(n > 0, n * np.log(n), 0.0) + np.where(n < 1, (1 - n) * np.log1p(-n), 0.0)))
    out = {"I_ND": ind, "I_D": it - ind, "I_T": it, "N_U": float(np.sum(np.minimum(n, 1 - n))),
           "N_U_nonlinear": float(8 * np.sum(q ** 2)), "occupation_entropy": ent,
           "nondynamic_fraction": ind / it if it > 0 else 0.0}
    if kind == "spatial" and nalpha is not None and nbeta is not None:
        s = np.sort(np.asarray(occ, float).ravel())[::-1]
        nd, ns = int(nbeta), int(nalpha) - int(nbeta)
        m = 0.0
        if nd > 0:
            m += 2.0 - s[nd - 1]
        m += float(np.sum(np.abs(s[nd:nd + ns] - 1.0)))
        if nd + ns < len(s):
            m += s[nd + ns]
        out["M_diagnostic"] = 0.5 * m
    return out


def flags(d):
    """Diagnostics above their usual warning levels."""
    out = [f"{k} = {d[k]:.4f} > {v}" for k, v in THRESHOLDS.items() if k in d and d[k] is not None and d[k] > v]
    if d.get("c0_squared") is not None and d["c0_squared"] < 0.90:
        out.append(f"c0^2 = {d['c0_squared']:.4f} < 0.90")
    return out


def amplitude_density_occupations(t1, t2):
    """Natural occupations of the normalized CI-like density of T1 and T2 amplitudes (spin orbitals):
    gamma_ij = delta_ij - [sum t_i^a* t_j^a + 1/2 sum t_ik^ab* t_jk^ab] / Nrm,
    gamma_ab = [sum t_i^a t_i^b* + 1/2 sum t_ij^ac t_ij^bc*] / Nrm,  Nrm = 1 + |t1|^2 + |t2|^2/4.
    Exact for CISD without the singles-doubles cross terms; a second-order estimate for MP2 and the
    coupled-pair methods (the occupied-virtual block is dropped)."""
    t1 = np.asarray(t1)
    t2 = np.asarray(t2)
    nrm = 1.0 + np.linalg.norm(t1) ** 2 + 0.25 * np.linalg.norm(t2) ** 2
    no = t2.shape[0]
    goo = np.eye(no) - (t1.conj() @ t1.T + 0.5 * np.einsum("ikab,jkab->ij", t2.conj(), t2, optimize=True)) / nrm
    gvv = (t1.T @ t1.conj() + 0.5 * np.einsum("ijac,ijbc->ab", t2, t2.conj(), optimize=True)) / nrm
    return np.concatenate([np.linalg.eigvalsh(goo), np.linalg.eigvalsh(gvv)])[::-1]


def summarize(out, occ=None, kind="spatial", nalpha=None, nbeta=None):
    """The 'correlation_character' block of a correlated calculation."""
    d = {}
    for k in ("T1_diagnostic", "D1_diagnostic", "D2_diagnostic", "largest_t1", "largest_t2", "c0_squared"):
        if out.get(k) is not None:
            d[k] = out[k]
    if occ is not None and len(occ):
        d.update(occupation_indices(occ, kind, nalpha, nbeta))
        d["occupations_from"] = kind
    d["flags"] = flags(d)
    return d
