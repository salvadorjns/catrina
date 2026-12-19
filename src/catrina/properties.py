"""Molecular response properties for CATRINA's SCF states: dipole moment, static polarizability, electric field
gradients at the nuclei, Raman activities.

* Finite field (every method and Hamiltonian, catrina.perturbations.PerturbedNucleus): the field enters the
  Dirac/X2C/DKH/NR one-electron operator before any decoupling, so
      mu_k = -dE/dF_k,    alpha_kl = -d^2E/dF_k dF_l
  (central differences, h = 1e-3 au by default) are free of picture-change error.
* Analytic static polarizability of closed-shell RHF/RKS (linear response, catrina.tddft):
      alpha_kl = 4 mu_k^T (A + B)^{-1} mu_l     (mu in the occupied-virtual orbital basis).
* Electric field gradient V_ij = d^2 V / dx_i dx_j at nucleus A, V the electrostatic potential of all other
  charges (electrons of the state, other nuclei): the electronic part is the Hessian of the electrostatic
  potential of the density in the common 4c layout (fourth-order central differences of the analytic
  potential integrals), so it holds for NR, X2C (picture-changed) and four-component densities alike; the
  nuclear part is analytic. Nuclear quadrupole coupling: C_Q = e Q V_zz / h (V_zz the principal component).
* Raman activities (Placzek): S = 45 a'^2 + 7 g'^2 with a' and g' the isotropic and anisotropic parts of
  d alpha / dQ along each normal mode, in A^4/amu.
"""
from __future__ import annotations

import numpy as np

from catrina import electronic_state as es

BOHR_A = 0.529177210903


def state_energy(mol, spec, pert=None, conv=1e-11):
    st = es.run_state(mol, spec, conv=conv, nuclear_model=pert)
    if not st.converged:
        raise RuntimeError("SCF did not converge in a field")
    return st.e_tot + (pert.energy_classical() if pert is not None else 0.0)


def _field_energy(mol, spec, F, conv, base=None):
    """Energy in the field F; ``base`` (point charges, Fermi/Uehling nucleus) is kept underneath the field."""
    from catrina.perturbations import PerturbedNucleus
    charges = getattr(base, "charges", None)
    inner = getattr(base, "base", base) if charges is not None else base
    return state_energy(mol, spec, PerturbedNucleus(mol, field=F, charges=charges, base=inner), conv)


def dipole_finite_field(mol, spec, h=1e-3, conv=1e-11, base=None):
    if isinstance(spec, str):
        spec = es.parse_state_spec(spec)
    mu = np.zeros(3)
    for k in range(3):
        F = np.zeros(3); F[k] = h
        mu[k] = -(_field_energy(mol, spec, F, conv, base) - _field_energy(mol, spec, -F, conv, base)) / (2 * h)
    return mu


def polarizability_finite_field(mol, spec, h=2e-3, conv=1e-12, base=None):
    if isinstance(spec, str):
        spec = es.parse_state_spec(spec)
    E0 = _field_energy(mol, spec, np.zeros(3), conv, base)
    a = np.zeros((3, 3))
    for k in range(3):
        F = np.zeros(3); F[k] = h
        a[k, k] = -(_field_energy(mol, spec, F, conv, base) + _field_energy(mol, spec, -F, conv, base) - 2 * E0) / h ** 2
    for k in range(3):
        for l in range(k + 1, 3):
            vals = {}
            for sk in (1, -1):
                for sl in (1, -1):
                    F = np.zeros(3); F[k] = sk * h; F[l] = sl * h
                    vals[(sk, sl)] = _field_energy(mol, spec, F, conv, base)
            a[k, l] = a[l, k] = -(vals[1, 1] - vals[1, -1] - vals[-1, 1] + vals[-1, -1]) / (4 * h * h)
    return a


def polarizability_response(scf_obj, result):
    """Analytic static polarizability of a closed-shell RHF/RKS state from the response matrices."""
    from catrina.tddft import LinearResponse
    lr = LinearResponse(scf_obj, result, singlet=True, tda=False)
    A, B = lr.matrices()
    mu = np.einsum("xpq,pi,qa->xia", scf_obj.mol.intor("int1e_r"), lr.Co, lr.Cv, optimize=True).reshape(3, -1)
    U = np.linalg.solve(A + B, mu.T)
    return 4.0 * mu @ U


def efg(mol, dm4, atom, h=2e-3, return_contact=False):
    """Traceless electric field gradient tensor (au) at an atom. The full Hessian of the electronic potential has
    the trace 4 pi rho(R) (Poisson); the EFG that couples to a nuclear quadrupole is its traceless part, which
    is returned (with the contact trace when return_contact=True)."""
    from catrina.engine import density_descriptors as dd
    R = mol.atom_coord(atom)

    def v_el(P):
        P = np.atleast_2d(P)
        return dd.electrostatic_potential(mol, P, dm4=dm4, electronic_only=True)

    c = [(-2, -1.0 / 12), (-1, 16.0 / 12), (0, -30.0 / 12), (1, 16.0 / 12), (2, -1.0 / 12)]
    pts, idx = [], {}

    def need(d):
        key = tuple(np.round(d, 12))
        if key not in idx:
            idx[key] = len(pts); pts.append(R + np.array(d) * h)
        return idx[key]
    E = np.eye(3)
    plan = []
    for i in range(3):
        plan.append(("d", i, [(need(m * E[i]), w) for m, w in c]))
    d1 = [(-2, 1.0 / 12), (-1, -8.0 / 12), (1, 8.0 / 12), (2, -1.0 / 12)]
    for i in range(3):
        for j in range(i + 1, 3):
            plan.append(("m", (i, j), [(need(a * E[i] + b * E[j]), wa * wb) for a, wa in d1 for b, wb in d1]))
    vals = v_el(np.array(pts))
    Vt = np.zeros((3, 3))
    for kind, ij, terms in plan:
        s = sum(vals[k] * w for k, w in terms) / h ** 2
        if kind == "d":
            Vt[ij, ij] = s
        else:
            Vt[ij] = Vt[ij[::-1]] = s
    # other nuclei (point charges at the distances of the other atoms): V_ij = Z (3 x_i x_j - r^2 d_ij) / r^5
    for b in range(mol.natm):
        if b == atom:
            continue
        x = R - mol.atom_coord(b)
        r = np.linalg.norm(x)
        Vt += mol.atom_charge(b) * (3 * np.outer(x, x) - r * r * np.eye(3)) / r ** 5
    tr = float(np.trace(Vt))
    V0 = Vt - tr / 3 * np.eye(3)
    return (V0, tr) if return_contact else V0


def raman_activities(mol, spec, coords, modes_mw, masses_u, h=5e-3, alpha_fn=None):
    """Raman activities (A^4/amu) of mass-weighted normal modes (columns of modes_mw, unit vectors in
    sqrt(m_e)-weighted Cartesians as returned by catrina.geometry.harmonic)."""
    from catrina.geometry import AMU_ME, _mol_at
    m = np.repeat(np.asarray(masses_u), 3) * AMU_ME
    x0 = np.asarray(coords, float).reshape(-1)
    act = []
    for k in range(modes_mw.shape[1]):
        dx = modes_mw[:, k] / np.sqrt(m)                         # Cartesian displacement per unit Q (sqrt(m_e) bohr)
        da = []
        for s in (1, -1):
            mm = _mol_at(mol, x0 + s * h * dx)
            da.append(alpha_fn(mm))
        dadq = (da[0] - da[1]) / (2 * h) * np.sqrt(AMU_ME)      # bohr^3 per (sqrt(amu) bohr) -> per sqrt(amu)
        a = np.trace(dadq) / 3
        g2 = 0.5 * ((dadq[0, 0] - dadq[1, 1]) ** 2 + (dadq[1, 1] - dadq[2, 2]) ** 2 + (dadq[2, 2] - dadq[0, 0]) ** 2
                    + 6 * (dadq[0, 1] ** 2 + dadq[1, 2] ** 2 + dadq[0, 2] ** 2))
        act.append((45 * a * a + 7 * g2) * BOHR_A ** 4)
    return np.array(act)


def picture_changed_dipole_operator(mol, hamiltonian, nuclear_model=None):
    """Position operator r (3, 2n, 2n) in the spin-orbital AO basis of a two-component state, transformed to the
    two-component picture of the Hamiltonian:  r_2c = R^+ (r_LL + X^+ r_SS X) R, with r_SS the RKB small-component
    block <sigma.p chi|r|sigma.p chi>/(4c^2) and (X, R) the one-electron decoupling (X2C, sfX2C; for DKH the
    exact one-electron decoupling, as for the density). For 'nr' (and ZORA, whose orbital-wise normalization is
    not a linear map) the untransformed r is returned. Expectation values with this operator equal those of the
    four-component density of the state (common layout)."""
    from pyscf import lib
    import scipy.linalg
    from catrina.engine.density_descriptors import _sigma_dot_grids
    from catrina.scf_native import decoupling_spin_orbital
    n = mol.nao_nr()
    r = mol.intor("int1e_r")
    rL = np.array([scipy.linalg.block_diag(r[k], r[k]) for k in range(3)]).astype(complex)
    dec = None if hamiltonian in ("zora", "zora-so") else decoupling_spin_orbital(mol, hamiltonian, nuclear_model)
    if dec is None:
        return rL
    X, R = dec
    c = lib.param.LIGHT_SPEED
    sp = mol.intor("int1e_sprsp").reshape(3, 4, n, n)
    out = []
    for k in range(3):
        rS = _sigma_dot_grids(sp[k][:, None])[0] / (4 * c * c)
        out.append(R.conj().T @ (rL[k] + X.conj().T @ rS @ X) @ R)
    return np.array(out)
