"""ZORA (scalar and spin-orbit) one-electron Hamiltonians, first-order Pauli corrections and the screened
nuclear spin-orbit (SNSO) scaling of X2C spin-orbit integrals.

ZORA (Chang, Pelissier & Durand 1986; van Lenthe, Baerends & Snijders 1993, 1994)
-------------------------------------------------------------------------------
    h_ZORA = (sigma.p) K (sigma.p) + V,   K(r) = c^2 / (2c^2 - V(r))   (K -> 1/2 for c -> infinity),
           = p.K p + sigma.(grad K x p) + V   (= p.Kp + (K'/r) sigma.L + V for a spherical potential).
In the basis, <sigma.p chi_mu | K | sigma.p chi_nu> has the same four components as the X2C quantity W
(scalar part <grad mu . K grad nu>, spin-orbit part <grad mu x K grad nu>); they are integrated numerically on a
molecular (Becke) grid because K is not a Coulomb-type operator. The potential V in K is
  * 'nuclear': the nuclear attraction (finite Gaussian nuclei) - exact for one-electron ions;
  * 'model' (default for molecules, van Wullen 1998): nuclear attraction + Coulomb potential of spherically
    averaged free-atom densities (no exchange), fixed before the SCF, so that the ZORA kinetic operator is
    gauge-independent with respect to the SCF density and does not change during the iterations.
The spin-free variant keeps the scalar part only.

Pauli (first-order perturbation theory, Breit-Pauli one-electron terms)
---------------------------------------------------------------------
The Pauli Hamiltonian is not bounded from below and is used only to first order on a nonrelativistic state:
    E_MV = -(1/8c^2) sum_i n_i <nabla^2 psi_i | nabla^2 psi_i>          (mass velocity)
    E_D  =  (pi/2c^2) sum_A Z_A rho(R_A)                              (one-electron Darwin, point nucleus)
(the first-order spin-orbit energy of a closed-shell, spin-free state vanishes).

SNSO (Boettger 2000)
--------------------
Two-electron spin-orbit screening absent from X2C-1e is mimicked by scaling the spin-orbit part of W:
    W_SO(mu, nu) <- [1 - sqrt(Q(l_mu)/Z_mu) sqrt(Q(l_nu)/Z_nu)] W_SO(mu, nu),
Q(1) = 2, Q(2) = 10, Q(3) = 28, Q(l >= 4) = l(l+1)(2l+1)/3; s functions are not scaled.
"""
from __future__ import annotations

import math

import numpy as np


def _light():
    from pyscf import lib
    return lib.param.LIGHT_SPEED


# ------------------------------------------------------------------------------------------------ potentials
def nuclear_potential(mol, P):
    from catrina.engine.density_descriptors import _nuclear_potential
    return -_nuclear_potential(mol, P)                           # electron potential energy


_ATOM_CACHE = {}


def model_potential(mol, P):
    """van Wullen model potential: nuclear attraction + Coulomb potential of spherically averaged free-atom
    densities (each atom neutral, so the potential is short range)."""
    from scipy.integrate import cumulative_simpson
    from scipy.interpolate import CubicSpline
    from catrina.engine.density_descriptors import free_atom_density_matrices, _atom_density
    V = nuclear_potential(mol, P)
    dms = free_atom_density_matrices(mol)
    for ia in range(mol.natm):
        sym = mol.atom_symbol(ia)
        key = (sym, repr(mol._basis.get(sym)))
        if key not in _ATOM_CACHE:
            r = np.concatenate([[0.0], np.geomspace(1e-7, 60.0, 4000)])
            pts = np.zeros((len(r), 3)); pts[:, 2] = r
            pts += mol.atom_coord(ia)
            rho = np.asarray(_atom_density(mol, ia, dms[sym] if sym in dms else dms[mol.atom_pure_symbol(ia)],
                                           pts, deriv=0)).reshape(-1)
            q = cumulative_simpson(4 * math.pi * r ** 2 * rho, x=r, initial=0.0)
            c1 = cumulative_simpson(4 * math.pi * r * rho, x=r, initial=0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                vel = np.where(r > 0, q / np.maximum(r, 1e-300), 0.0) + (c1[-1] - c1)
            vel[0] = c1[-1]
            _ATOM_CACHE[key] = (r, CubicSpline(r, vel), float(q[-1]))
        r, sp, ne = _ATOM_CACHE[key]
        d = np.linalg.norm(P - mol.atom_coord(ia), axis=1)
        V += np.where(d < r[-1], sp(np.minimum(d, r[-1])), ne / np.maximum(d, 1e-300))
    return V


def _log_radial(n, *args, **kwargs):
    """Gauss-Legendre in ln r on [1e-9, 50] bohr: reaches the steepest relativistic core functions
    (exponents up to ~1e10) that the default molecular radial grids do not resolve."""
    x, w = np.polynomial.legendre.leggauss(n)
    a, b = math.log(1e-9), math.log(50.0)
    t = 0.5 * (b - a) * x + 0.5 * (b + a)
    r = np.exp(t)
    return r, 0.5 * (b - a) * w * r


def _grids(mol, level, n_rad=None, n_ang=302):
    """Molecular quadrature for the ZORA/Pauli operators: Becke partition, log-mapped radial grid
    (n_rad points, default 60 + 25 level) and Lebedev angular grid (n_ang points)."""
    from pyscf.dft import gen_grid
    g = gen_grid.Grids(mol)
    g.radi_method = _log_radial
    n_rad = n_rad or (60 + 25 * level)
    g.atom_grid = {mol.atom_symbol(i): (n_rad, n_ang) for i in range(mol.natm)}
    g.prune = None
    g.build()
    return g


def zora_w4(mol, potential="model", level=6, block=20000):
    """Four components [x, y, z, 0] of <sigma.p chi | K | sigma.p chi>, K = c^2/(2c^2 - V), in the scalar AO basis."""
    from pyscf.dft import numint
    c = _light()
    g = _grids(mol, level)
    n = mol.nao_nr()
    W = np.zeros((4, n, n))
    vf = model_potential if potential == "model" else nuclear_potential
    for i0 in range(0, len(g.weights), block):
        P, w = g.coords[i0:i0 + block], g.weights[i0:i0 + block]
        K = c * c / (2 * c * c - vf(mol, P))
        ao = numint.eval_ao(mol, P, deriv=1)
        gr = ao[1:4]
        wk = w * K
        W[3] += np.einsum("g,kgi,kgj->ij", wk, gr, gr, optimize=True)
        for k, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):
            W[k] += np.einsum("g,gi,gj->ij", wk, gr[a], gr[b], optimize=True) - np.einsum("g,gi,gj->ij", wk, gr[b], gr[a], optimize=True)
    return W


def settings(potential="model", level=6, n_ang=302):
    """The numerical choices of the ZORA operator, for the JSON of a run (audit 4.3)."""
    return {"potential": ("model: nuclear attraction + Coulomb potential of spherically averaged free-atom "
                          "densities (van Wullen), fixed during the SCF" if potential == "model" else
                          "bare nuclear attraction"),
            "quadrature": f"Becke partition, {60 + 25 * level} radial (log grid) x {n_ang} Lebedev points per atom",
            "radial_points": 60 + 25 * level, "angular_points": n_ang, "level": level,
            "note": "energies and near-nucleus properties depend on this grid and on the model potential; check "
                    "with a finer grid before reading differences below ~1e-5 Eh as relativistic effects"}


def zora_hcore(mol, spin_orbit=True, potential="model", level=6, nuclear_model=None):
    """ZORA core Hamiltonian: spin-orbital (2n, complex) with spin-orbit, or scalar (n, real) spin-free.
    V in the Hamiltonian is the nuclear attraction of the molecule (or of an explicit NuclearModel)."""
    from catrina.engine.density_descriptors import _sigma_dot_grids
    W = zora_w4(mol, potential, level)
    V = mol.intor_symmetric("int1e_nuc") if nuclear_model is None else nuclear_model.matrices()[0]
    if not spin_orbit:
        return W[3] + V
    import scipy.linalg
    return _sigma_dot_grids(W[:, None])[0] + scipy.linalg.block_diag(V, V).astype(complex)


# ------------------------------------------------------------------------------------------------ Pauli
def pauli_first_order(mol, dm, level=6, block=20000):
    """First-order mass-velocity and Darwin energies (Eh) of a nonrelativistic density matrix dm (total, n x n),
    point-nucleus Darwin term."""
    from pyscf.dft import numint
    c = _light()
    g = _grids(mol, level)
    # <lap psi|lap psi> summed over occupations = sum_ij D_ij <lap mu | lap nu>
    n = mol.nao_nr()
    L = np.zeros((n, n))
    for i0 in range(0, len(g.weights), block):
        P, w = g.coords[i0:i0 + block], g.weights[i0:i0 + block]
        ao = numint.eval_ao(mol, P, deriv=2)
        lap = ao[4] + ao[7] + ao[9]
        L += np.einsum("g,gi,gj->ij", w, lap, lap, optimize=True)
    e_mv = -float(np.einsum("ij,ji", L, dm)) / (8 * c * c)
    rho_n = numint.eval_rho(mol, numint.eval_ao(mol, mol.atom_coords()), dm)
    e_d = math.pi / (2 * c * c) * float(np.dot(mol.atom_charges(), rho_n))
    return {"mass_velocity": e_mv, "darwin": e_d, "total": e_mv + e_d}


# ------------------------------------------------------------------------------------------------ SNSO
Q_SNSO = {0: 0.0, 1: 2.0, 2: 10.0, 3: 28.0}


def snso_factors(mol):
    """Matrix of SNSO scaling factors f(mu, nu) = 1 - sqrt(Q(l_mu)/Z_mu) sqrt(Q(l_nu)/Z_nu) (scalar AO basis)."""
    n = mol.nao_nr()
    q = np.zeros(n)
    loc = mol.ao_loc_nr()
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        Z = float(mol.atom_charge(mol.bas_atom(ib)))
        Q = Q_SNSO.get(l, l * (l + 1) * (2 * l + 1) / 3.0)
        q[loc[ib]:loc[ib + 1]] = math.sqrt(min(Q / Z, 1.0)) if Z > 0 else 0.0
    return 1.0 - np.outer(q, q)
