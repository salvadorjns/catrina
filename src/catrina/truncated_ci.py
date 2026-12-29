"""Truncated configuration interaction of any excitation level: CIS, CID, CISD, CISDT, CISDTQ, ... up to full CI,
in the determinant space of a closed-shell (or high-spin) reference, with a frozen core.

A determinant |alpha string, beta string> belongs to the space when its excitation level (the number of electrons
moved out of the reference occupied orbitals, alpha plus beta) is in the chosen set: {0, 1, 2} for CISD,
{0, 2} for CID, {0..3} for CISDT, {0..4} for CISDTQ. The Hamiltonian is applied in the full determinant space
(pyscf.fci.direct_spin1.contract_2e) and projected onto the truncated one, and the lowest roots are found by
Davidson iterations; the energy is variational and decreases monotonically to the full-CI limit.
References: Shavitt, in Methods of Electronic Structure Theory (Plenum 1977); Knowles & Handy, Chem. Phys. Lett.
111, 315 (1984) (determinant-based CI).
"""
from __future__ import annotations

import numpy as np

LEVELS = {"cis": (0, 1), "cid": (0, 2), "cisd": (0, 1, 2), "cisdt": (0, 1, 2, 3), "cisdtq": (0, 1, 2, 3, 4),
          "cisdtqp": (0, 1, 2, 3, 4, 5), "fci": tuple(range(0, 64))}


def _holes(strings, nocc):
    occmask = (1 << nocc) - 1
    return np.array([bin(occmask & ~int(s)).count("1") for s in strings])


def active_hamiltonian(mf, nfrozen=0):
    """h1 (effective, frozen core folded in), eri (active MO basis, 4-index) and the core energy."""
    from pyscf import ao2mo
    mol = mf.mol
    C = mf.mo_coeff
    Cc, Ca = C[:, :nfrozen], C[:, nfrozen:]
    h = mf.get_hcore()
    e_core = mol.energy_nuc()
    if nfrozen:
        dmc = 2 * Cc @ Cc.T
        vj, vk = mf.get_jk(mol, dmc)
        vc = vj - 0.5 * vk
        e_core += np.einsum("ij,ji", dmc, h) + 0.5 * np.einsum("ij,ji", dmc, vc)
        h = h + vc
    h1 = Ca.T @ h @ Ca
    n = Ca.shape[1]
    eri = ao2mo.restore(1, ao2mo.kernel(mol, Ca), n)
    return h1, eri, float(e_core)


def kernel(mf, level="cisd", nfrozen=0, nroots=1, tol=1e-10, max_cycle=200, davidson_q=True, seniority_zero=False):
    """Energies of the truncated-CI roots; returns a dict with e_tot, e_corr, the space size and +Q.
    seniority_zero: keep only determinants with identical alpha and beta strings (DOCI when level is 'fci')."""
    from pyscf import lib
    from pyscf.fci import cistring, direct_spin1
    allowed = set(LEVELS[level] if isinstance(level, str) else level)
    mol = mf.mol
    h1, eri, e_core = active_hamiltonian(mf, nfrozen)
    norb = h1.shape[0]
    na, nb = (mol.nelectron - 2 * nfrozen + mol.spin) // 2, (mol.nelectron - 2 * nfrozen - mol.spin) // 2
    sa, sb = cistring.make_strings(range(norb), na), cistring.make_strings(range(norb), nb)
    ha, hb = _holes(sa, na), _holes(sb, nb)
    lev = ha[:, None] + hb[None, :]
    mask = np.isin(lev, list(allowed))
    if seniority_zero:
        if na != nb:
            raise ValueError("seniority-zero CI needs a closed-shell electron count")
        mask &= (sa[:, None] == sb[None, :])
    h2e = direct_spin1.absorb_h1e(h1, eri, norb, (na, nb), 0.5)
    hdiag = direct_spin1.make_hdiag(h1, eri, norb, (na, nb)).reshape(len(sa), len(sb))
    idx = np.where(mask.ravel())[0]
    shape = (len(sa), len(sb))

    def op(x):
        c = np.zeros(shape[0] * shape[1])
        c[idx] = x
        return direct_spin1.contract_2e(h2e, c.reshape(shape), norb, (na, nb)).ravel()[idx]
    hd = hdiag.ravel()[idx]
    x0 = []
    order = np.argsort(hd)
    for k in range(nroots):
        v = np.zeros(len(idx))
        v[order[k]] = 1.0
        x0.append(v)
    conv, e, x = lib.davidson1(lambda xs: [op(v) for v in xs], x0, lambda r, e0, x0_: r / (hd - e0 + 1e-8),
                               tol=tol, max_cycle=max_cycle, nroots=nroots, max_space=40)
    e = np.atleast_1d(e) + e_core
    out = {"seniority_zero": bool(seniority_zero), "level": level if isinstance(level, str) else sorted(allowed), "dimension": int(len(idx)),
           "full_ci_dimension": int(shape[0] * shape[1]), "e_tot": e.tolist(), "e_corr": float(e[0] - mf.e_tot),
           "converged": bool(np.all(conv)), "nfrozen": nfrozen}
    v0 = np.asarray(x[0] if nroots > 1 else x).reshape(-1)
    ref = np.where(lev.ravel()[idx] == 0)[0]
    out["c0_squared"] = float(np.sum(v0[ref] ** 2))
    if davidson_q and allowed == {0, 1, 2}:                  # the Davidson correction is defined for CISD
        out["e_davidson_q"] = float(e[0] + (1 - out["c0_squared"]) * (e[0] - mf.e_tot))
    return out
