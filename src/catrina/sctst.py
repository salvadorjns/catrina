"""Semiclassical transition-state theory (SCTST) of Miller and co-workers: multidimensional, anharmonic tunnelling
from second-order vibrational perturbation theory (VPT2) at the saddle point.

At the saddle point (one imaginary frequency omega_F = i Omega) the VPT2 energy of the bound modes k and of the
reaction mode F, with the action of the reaction mode written as n_F + 1/2 = i theta / pi, gives

    Delta E = V0 + sum_k w_k (n_k + 1/2) + sum_{k<=l} x_kl (n_k + 1/2)(n_l + 1/2) - E
            = Omega_eff theta/pi + x_FF theta^2/pi^2,     Omega_eff = Omega + sum_k y_kF (n_k + 1/2),  x_kF = i y_kF,

so that theta(E, n) = 2 pi Delta E / (Omega_eff + sqrt(Omega_eff^2 + 4 x_FF Delta E)),  P_n(E) = 1 / (1 + e^{2 theta}),
the cumulative reaction probability N(E) = sum_n P_n(E) and the thermal rate
k(T) = (2 pi hbar Q_R)^-1 int N(E) e^{-E/kT} dE (Miller, Hernandez, Handy, Jayatilaka & Willets, Chem. Phys. Lett.
172, 62 (1990); Nguyen, Stanton & Barker, Chem. Phys. Lett. 499, 9 (2010)). The anharmonic constants come from
the cubic and semi-diagonal quartic force constants in dimensionless normal coordinates (Mills' VPT2 formulas,
evaluated with the complex frequency of the reaction mode, which makes x_kF imaginary and x_FF real); the force
constants are finite differences of analytic (or finite-difference) gradients along the normal modes.

Where the discriminant Omega_eff^2 + 4 x_FF Delta E turns negative (deep tunnelling with x_FF < 0) theta is held at
its value at the turning point, the usual practical choice. Coriolis terms are not included: the implementation is
for potentials in Cartesian or internal coordinates without overall rotation (model surfaces, frozen-frame
molecules); for rotating molecules the Coriolis contribution to x_kl is missing.

Checks (tests): one dimension, symmetric Eckart barrier: SCTST against the exact quantum transmission; two
dimensions, the curved valley of catrina.crp: SCTST against the exact coupled-channel cumulative reaction
probability, compared with ZCT/SCT."""
from __future__ import annotations

import itertools

import numpy as np


def _hessian_from_grad(G, x, h=1e-4):
    """Central differences of the gradient G; h a scalar or one step per coordinate."""
    n = len(x)
    hv = np.broadcast_to(np.asarray(h, float), (n,))
    H = np.zeros((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = hv[i]
        H[:, i] = (G(x + e) - G(x - e)) / (2 * hv[i])
    return 0.5 * (H + H.T)


def _grad_from_energy(V, h=1e-4):
    def G(x):
        x = np.asarray(x, float)
        g = np.zeros_like(x)
        for i in range(len(x)):
            e = np.zeros_like(x)
            e[i] = h
            g[i] = (V(x + e) - V(x - e)) / (2 * h)
        return g
    return G


def _rigid_body_projector(x, m):
    """Projector on the internal (vibrational) space of a molecule in mass-weighted Cartesians (removes the three
    translations and three (two for linear) rotations)."""
    X = np.asarray(x, float).reshape(-1, 3)
    mm = np.asarray(m, float).reshape(-1, 3)[:, 0]
    sq = np.sqrt(mm)
    com = (mm[:, None] * X).sum(0) / mm.sum()
    Y = X - com
    vec = []
    for k in range(3):
        t = np.zeros_like(X)
        t[:, k] = sq
        vec.append(t.ravel())
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1
        vec.append((np.cross(e, Y) * sq[:, None]).ravel())
    B = np.array(vec).T
    U, sv, _ = np.linalg.svd(B, full_matrices=False)
    U = U[:, sv > 1e-6 * sv.max()]
    return np.eye(len(B)) - U @ U.T, U.shape[1]


def vpt2_saddle(V, x_ts, masses, grad=None, step=None, molecule=False, cart_step=None):
    """VPT2 at a first-order saddle point. V(x) energy (hartree), x_ts saddle (bohr), masses (au, one per
    coordinate), grad(x) optional analytic gradient. Returns dict(V0, omega (bound, au), Omega (|imag|, au),
    x (bound x bound anharmonic constants), y_F (x_kF / i), x_FF, phi3, phi4)."""
    x_ts = np.asarray(x_ts, float)
    m = np.asarray(masses, float)
    G = grad or _grad_from_energy(V)
    sm = 1 / np.sqrt(m)
    Gq = lambda q: G(x_ts + sm * q) * sm                              # gradient in mass-weighted coordinates
    # Hessian step in every Cartesian: 0.005 bohr for SCF gradients (about 1e-7 noise), 1e-4 for analytic models
    hc = (cart_step or (5e-3 if molecule else 1e-4)) * np.sqrt(m)
    H = _hessian_from_grad(Gq, np.zeros_like(x_ts), hc)
    if molecule:
        P, nrb = _rigid_body_projector(x_ts, m)
        w2a, La = np.linalg.eigh(P @ H @ P)
        keep = np.argsort(np.abs(w2a))[nrb:]                          # drop the rigid-body null space
        w2, L = w2a[keep], La[:, keep]
    else:
        w2, L = np.linalg.eigh(H)
    order = np.argsort(w2)
    w2, L = w2[order], L[:, order]
    if not (w2[0] < 0 and np.all(w2[1:] > 0)):
        raise ValueError(f"not a first-order saddle point: Hessian eigenvalues {w2}")
    n = len(w2)
    om = np.sqrt(w2.astype(complex))                                 # omega_F = i Omega
    hq = step or 0.02
    # Hessians in normal coordinates displaced along each mode Q_k (dimensionless step hq / sqrt|omega_k|)
    def Hn(qn):
        return L.T @ _hessian_from_grad(Gq, L @ qn, hc) @ L
    H0 = L.T @ H @ L                                                 # displacements stay in the internal space
    phi3 = np.zeros((n, n, n))
    phi4 = np.zeros((n, n, n, n))
    for k in range(n):
        d = hq / np.sqrt(abs(w2[k]))
        e = np.zeros(n)
        e[k] = d
        Hp, Hm = Hn(e), Hn(-e)
        phi3[:, :, k] = (Hp - Hm) / (2 * d)
        dd = (Hp - 2 * H0 + Hm) / d ** 2
        for i in range(n):
            phi4[i, i, k, k] = phi4[k, k, i, i] = dd[i, i]
    phi3 = (phi3 + phi3.transpose(1, 2, 0) + phi3.transpose(2, 0, 1)) / 3
    # dimensionless reduced force constants (hbar = 1): phi / sqrt(prod omega)
    f3 = np.einsum("ijk,i,j,k->ijk", phi3, om ** -0.5, om ** -0.5, om ** -0.5)
    f4 = np.einsum("ijkl,i,j,k,l->ijkl", phi4, om ** -0.5, om ** -0.5, om ** -0.5, om ** -0.5)
    X = np.zeros((n, n), complex)
    for k in range(n):
        s = 0
        for mm in range(n):
            s += f3[k, k, mm] ** 2 * (8 * om[k] ** 2 - 3 * om[mm] ** 2) / (om[mm] * (4 * om[k] ** 2 - om[mm] ** 2))
        X[k, k] = f4[k, k, k, k] / 16 - s / 16
    for k, l in itertools.combinations(range(n), 2):
        s1 = sum(f3[k, k, mm] * f3[l, l, mm] / om[mm] for mm in range(n))
        s2 = 0
        for mm in range(n):
            D = ((om[k] + om[l] + om[mm]) * (om[k] - om[l] - om[mm]) * (-om[k] + om[l] - om[mm])
                 * (-om[k] - om[l] + om[mm]))
            s2 += f3[k, l, mm] ** 2 * om[mm] * (om[mm] ** 2 - om[k] ** 2 - om[l] ** 2) / D
        X[k, l] = X[l, k] = f4[k, k, l, l] / 4 - s1 / 4 + s2 / 2
    return {"V0": float(V(x_ts)), "Omega": float(np.sqrt(-w2[0])), "omega": np.sqrt(w2[1:]),
            "x": X[1:, 1:].real, "y_F": (X[0, 1:] / 1j).real, "x_FF": float(X[0, 0].real),
            "x_complex": X, "modes": L, "phi3": phi3}


def theta(E, v, n=None):
    """Barrier-penetration integral theta(E) for bound-mode quantum numbers n (tuple, default all zero)."""
    nb = len(v["omega"])
    nq = np.zeros(nb) if n is None else np.asarray(n, float)
    h = nq + 0.5
    eb = v["V0"] + float(v["omega"] @ h) + float(sum(v["x"][k, l] * h[k] * h[l]
                                                     for k in range(nb) for l in range(k, nb)))
    Om = v["Omega"] + float(v["y_F"] @ h)
    xff = v["x_FF"]
    dE = eb - np.asarray(E, float)
    disc = Om ** 2 + 4 * xff * dE
    if xff < 0:
        dEmax = -Om ** 2 / (4 * xff)
        dE = np.minimum(dE, dEmax)
        disc = np.maximum(Om ** 2 + 4 * xff * dE, 0.0)
    return 2 * np.pi * dE / (Om + np.sqrt(disc))


def crp(E, v, nmax=6):
    """Cumulative reaction probability N(E) = sum over bound-mode states (n_k <= nmax) of 1 / (1 + e^{2 theta})."""
    E = np.atleast_1d(np.asarray(E, float))
    nb = len(v["omega"])
    out = np.zeros_like(E)
    for n in itertools.product(range(nmax + 1), repeat=nb):
        th = theta(E, v, n)
        out += 1.0 / (1.0 + np.exp(np.clip(2 * th, -700, 700)))
    return out


def thermal_numerator(v, T_list, e0, emax, ne=4000, nmax=6, kb=3.166811563e-6):
    """K(T) = int_{e0}^{emax} N(E) e^{-E/kT} dE (the same quantity as catrina.crp.CRP.thermal_numerator)."""
    E = e0 + (emax - e0) * np.linspace(0, 1, ne) ** 1.5 + 1e-12
    Nv = crp(E, v, nmax)
    return {float(T): float(np.trapezoid(Nv * np.exp(-(E - e0) / (kb * T)), E) * np.exp(-e0 / (kb * T)))
            for T in T_list}
