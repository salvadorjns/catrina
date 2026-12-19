"""Real-space density descriptors beyond QTAIM: LOL, NCI (reduced density gradient and sign(lambda_2) rho),
IRI, IGMH, the molecular electrostatic potential and Fukui functions.

All functions take values already evaluated at the points (rho, gradient, Hessian, kinetic energy density G),
so the same code serves the four-component density of the engine (PhysicalDensity4C) and any other field.

Definitions (atomic units)
--------------------------
* LOL (Schmider & Becke 2000): t = D_0 / G with the Thomas-Fermi kinetic energy density
  D_0 = (3/10)(3 pi^2)^(2/3) rho^(5/3) (closed shell; spin-polarized: (3/10)(6 pi^2)^(2/3) sum_s rho_s^(5/3))
  and the positive-definite kinetic energy density G = 1/2 sum_i n_i |grad psi_i|^2; LOL = t / (1 + t), in [0, 1).
* Reduced density gradient (Johnson et al. 2010, NCI): s = |grad rho| / (2 (3 pi^2)^(1/3) rho^(4/3)).
  NCI plots use s against sign(lambda_2) rho, lambda_2 the middle eigenvalue of the density Hessian.
* IRI (Lu & Chen 2021): IRI = |grad rho| / rho^a with a = 1.1.
* IGMH (Lu & Chen 2022): delta g = sum_A |grad rho_A| - |sum_A grad rho_A| with the Hirshfeld atomic densities
  rho_A = w_A rho, w_A = rho_A^0 / sum_B rho_B^0 (rho^0: spherically averaged free-atom densities).
  delta g >= 0 by the triangle inequality and vanishes where all atomic gradients are parallel.
* Molecular electrostatic potential: V(r) = sum_A Z_A f_A(|r - R_A|) - int rho(r') / |r - r'| dr', with
  f_A(r) = erf(sqrt(zeta_A) r)/r for the Gaussian nucleus and 1/r for a point nucleus. For the 4c density in the
  restricted-kinetically-balanced basis (chi^S = (sigma.p) chi^L / (2c)) the electronic part is
  Tr[D_LL <chi^L|1/|r-C||chi^L>] + (1/4c^2) Tr[D_SS <sigma.p chi^L|1/|r-C||sigma.p chi^L>] (libcint
  int1e_grids and int1e_grids_spvsp), with the density convention rho = sum_ij D_ij phi_i phi_j^dagger
  (D = C C^dagger), so int rho O = Tr(D O).
* Fukui functions (Parr & Yang 1984), finite differences at fixed geometry: f+ = rho_{N+1} - rho_N,
  f- = rho_N - rho_{N-1}, f0 = (f+ + f-)/2, dual descriptor f2 = f+ - f-; condensed (Hirshfeld) values
  f_A = int w_A f.
"""
from __future__ import annotations

import numpy as np
from scipy.special import erf

CF = 0.3 * (3.0 * np.pi ** 2) ** (2.0 / 3.0)          # Thomas-Fermi constant (closed shell)
CF_SPIN = 0.3 * (6.0 * np.pi ** 2) ** (2.0 / 3.0)


def lol(rho, G, rho_spin=None):
    """Localized-orbital locator; rho_spin = (rho_a, rho_b) for the spin-polarized form."""
    rho = np.asarray(rho, float)
    if rho_spin is None:
        d0 = CF * np.maximum(rho, 0.0) ** (5.0 / 3.0)
    else:
        d0 = CF_SPIN * sum(np.maximum(r, 0.0) ** (5.0 / 3.0) for r in rho_spin)
    t = d0 / np.maximum(np.asarray(G, float), 1e-300)
    return np.where(rho > 1e-10, t / (1.0 + t), 0.0)


def reduced_density_gradient(rho, grad_norm):
    rho = np.asarray(rho, float)
    return np.where(rho > 1e-12, np.asarray(grad_norm) / (2.0 * (3.0 * np.pi ** 2) ** (1 / 3) * np.maximum(rho, 1e-300) ** (4 / 3)), 1e3)


def sign_lambda2_rho(rho, hessian):
    w = np.linalg.eigvalsh(0.5 * (hessian + np.swapaxes(hessian, -1, -2)))
    return np.sign(w[..., 1]) * np.asarray(rho, float)


def iri(rho, grad_norm, a=1.1):
    rho = np.asarray(rho, float)
    return np.where(rho > 1e-12, np.asarray(grad_norm) / np.maximum(rho, 1e-300) ** a, 0.0)


# ------------------------------------------------------------------------------------------------ ESP
def _nuclear_potential(mol, P):
    from pyscf import gto
    V = np.zeros(len(P))
    for ia in range(mol.natm):
        r = np.linalg.norm(P - mol.atom_coord(ia), axis=1)
        z = float(mol.atom_charge(ia))
        zeta = float(mol._env[mol._atm[ia, gto.PTR_ZETA]]) if mol._atm[ia, gto.NUC_MOD_OF] == gto.NUC_GAUSS else 0.0
        if zeta > 0:
            s = np.sqrt(zeta)
            with np.errstate(divide="ignore", invalid="ignore"):
                f = np.where(r > 1e-12, erf(s * r) / np.maximum(r, 1e-300), 2.0 * s / np.sqrt(np.pi))
        else:
            f = 1.0 / np.maximum(r, 1e-300)
        V += z * f
    return V


def _sigma_dot_grids(m4):
    """(g, 2n, 2n) spin-orbital matrices M_0 + i sigma.M from int1e_grids_spvsp components (x, y, z, 0)."""
    Mx, My, Mz, M0 = m4
    n = M0.shape[-1]
    out = np.zeros(M0.shape[:-2] + (2 * n, 2 * n), complex)
    out[..., :n, :n] = M0 + 1j * Mz
    out[..., n:, n:] = M0 - 1j * Mz
    out[..., :n, n:] = 1j * (Mx - 1j * My)
    out[..., n:, :n] = 1j * (Mx + 1j * My)
    return out


def electrostatic_potential(mol, P, dm=None, dm4=None, c=None, block=256, electronic_only=False):
    """MEP at points P (bohr). dm: nonrelativistic AO density (n x n, total); dm4: 4c density in the
    [L_alpha, L_beta, S_alpha, S_beta] layout of the scalar basis of ``mol`` with RKB small components."""
    P = np.asarray(P, float).reshape(-1, 3)
    V = np.zeros(len(P)) if electronic_only else _nuclear_potential(mol, P)
    n = mol.nao_nr()
    if c is None:
        from pyscf import lib
        c = lib.param.LIGHT_SPEED
    for i0 in range(0, len(P), block):
        Q = P[i0:i0 + block]
        G = mol.intor("int1e_grids", grids=Q)                      # (g, n, n)
        if dm4 is None:
            V[i0:i0 + len(Q)] -= np.einsum("gij,ji->g", G, np.asarray(dm), optimize=True).real
            continue
        D = np.asarray(dm4)
        dll, dss = D[:2 * n, :2 * n], D[2 * n:, 2 * n:]
        el = np.einsum("gij,ji->g", G, dll[:n, :n] + dll[n:, n:], optimize=True)
        Gs = mol.intor("int1e_grids_spvsp", grids=Q)               # (4, g, n, n)
        W = _sigma_dot_grids(Gs)
        el = el + np.einsum("gij,ji->g", W, dss, optimize=True) / (4.0 * c * c)
        V[i0:i0 + len(Q)] -= el.real
    return V


# ------------------------------------------------------------------------------------------------ Hirshfeld / IGMH
_FREE_ATOM_CACHE: dict = {}


def free_atom_density_matrices(mol):
    """Spherically averaged free-atom (ROHF, fractional occupation) density matrices per element, in the
    basis of ``mol`` (PySCF atom_hf), keyed by element symbol."""
    from pyscf.scf import atom_hf
    key = (mol.basis if isinstance(mol.basis, str) else repr(sorted(mol._basis.items())))
    out = {}
    res = atom_hf.get_atm_nrhf(mol)
    for sym, (_e, _mo_e, mo, occ) in res.items():
        out[sym] = (mo * occ) @ mo.T
    return out


def _atom_density(mol, ia, dmat, P, deriv=1):
    from pyscf import gto
    from pyscf.dft import numint
    sym = mol.atom_symbol(ia)
    atm = gto.Mole()
    atm.atom = [[sym, mol.atom_coord(ia)]]
    atm.unit = "Bohr"
    atm.basis = {sym: mol._basis[sym]}
    atm.spin = None
    atm.cart = mol.cart
    atm.verbose = 0
    atm.spin = int(mol.atom_charge(ia)) % 2
    atm.build()
    ao = numint.eval_ao(atm, P, deriv=deriv)
    return numint.eval_rho(atm, ao, dmat, xctype="GGA" if deriv else "LDA")


def hirshfeld_weights(mol, P, deriv=True):
    """Hirshfeld weights w_A(P) and, if deriv, their gradients (natm, p) and (natm, p, 3)."""
    dms = free_atom_density_matrices(mol)
    rho0 = []
    for ia in range(mol.natm):
        sym = mol.atom_symbol(ia)
        d = dms.get(sym) if sym in dms else dms[mol.atom_pure_symbol(ia)]
        rho0.append(_atom_density(mol, ia, d, P, deriv=1))
    rho0 = np.array(rho0)                                       # (natm, 4, p)
    tot = np.maximum(rho0[:, 0].sum(0), 1e-300)
    w = rho0[:, 0] / tot
    if not deriv:
        return w, None
    gtot = rho0[:, 1:4].sum(0)                                  # (3, p)
    gw = (rho0[:, 1:4] * tot - rho0[:, 0][:, None] * gtot) / tot ** 2
    return w, np.transpose(gw, (0, 2, 1))


def igmh(mol, P, rho, grad):
    """IGMH delta g = sum_A |grad (w_A rho)| - |grad rho| (Hirshfeld partition of the actual density)."""
    w, gw = hirshfeld_weights(mol, P, deriv=True)
    ga = w[:, :, None] * grad[None] + gw * np.asarray(rho)[None, :, None]
    return np.linalg.norm(ga, axis=2).sum(0) - np.linalg.norm(grad, axis=1)


# ------------------------------------------------------------------------------------------------ Fukui
def fukui(mol_builder, scf_runner, coords, weights=None, rho_runner=None):
    """Finite-difference Fukui functions at the points ``coords``.

    mol_builder(charge, spin) -> PySCF Mole; scf_runner(mol) -> AO density matrix (total, n x n) of the
    ground state; alternatively rho_runner(mol, coords) -> density values (any Hamiltonian). Returns f+, f-, f0, the dual descriptor and, with quadrature weights, their integrals
    (exactly +1 for f+/f-/f0 and 0 for the dual descriptor up to the quadrature error) and the condensed
    Hirshfeld values."""
    from pyscf.dft import numint
    mol0 = mol_builder(0, None)
    q0 = mol0.charge
    rhos = {}
    for dq in (-1, 0, 1):                       # dq = +1 removes an electron (cation)
        m = mol_builder(q0 + dq, None)
        if rho_runner is not None:               # any state: rho on the points directly (e.g. 4c, X2C)
            rhos[dq] = np.asarray(rho_runner(m, coords), float)
            continue
        dm = scf_runner(m)
        ao = numint.eval_ao(m, coords)
        rhos[dq] = numint.eval_rho(m, ao, dm)
    fp = rhos[-1] - rhos[0]
    fm = rhos[0] - rhos[1]
    out = {"f_plus": fp, "f_minus": fm, "f_zero": 0.5 * (fp + fm), "dual": fp - fm}
    if weights is not None:
        out["integrals"] = {k: float(weights @ v) for k, v in out.items() if k != "integrals"}
        w, _ = hirshfeld_weights(mol0, coords, deriv=False)
        out["condensed"] = {k: [float((weights * w[a]) @ out[k]) for a in range(mol0.natm)]
                            for k in ("f_plus", "f_minus", "f_zero", "dual")}
    return out
