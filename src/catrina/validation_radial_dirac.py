"""Independent reference: one-electron radial Dirac equation for a finite (Gaussian) or point nucleus.

Used to validate the four-component Gaussian-basis machinery of CATRINA up to Z = 118 with a
method that shares nothing with it (no basis set, no integrals library): the radial equations are
integrated numerically and the eigenvalue found by shooting.

Radial equations (atomic units, energy eps relative to the rest energy, kappa the Dirac quantum
number, P large and Q small radial functions):

    P' = -(kappa/r) P + (eps - V + 2 c^2) Q / c
    Q' = +(kappa/r) Q - (eps - V) P / c

Gaussian nucleus (Visscher & Dyall 1997):  V(r) = -Z erf(sqrt(zeta) r) / r.
Point nucleus: analytic eigenvalue eps = c^2 (n_r + gamma) / sqrt(...) - c^2 with gamma = sqrt(kappa^2 - (Z/c)^2);
for 1s1/2, eps = c^2 (sqrt(1 - (Z/c)^2) - 1).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import erf

C_LIGHT = 137.035999084          # CODATA 2018 (PySCF's default param.LIGHT_SPEED is 137.03599967994)


def point_nucleus_energy(z: float, kappa: int = -1, n: int = 1, c: float = C_LIGHT) -> float:
    """Exact Dirac eigenvalue (minus rest energy) for a point nucleus."""
    a = z / c
    gam = math.sqrt(kappa * kappa - a * a)
    nr = n - abs(kappa)
    return c * c / math.sqrt(1.0 + (a / (nr + gam)) ** 2) - c * c


def _potential(z, zeta):
    if zeta is None:
        return lambda r: -z / r
    s = math.sqrt(zeta)
    return lambda r: -z * erf(s * r) / r


def _shoot(eps, z, zeta, kappa, c, r0, rm, rmax):
    V = _potential(z, zeta)

    def f(r, y):
        P, Q = y
        v = V(r)
        return [-(kappa / r) * P + (eps - v + 2 * c * c) * Q / c, (kappa / r) * Q - (eps - v) * P / c]

    # outward start (finite nucleus, kappa < 0: P ~ r^(-kappa), Q ~ r^(1-kappa))
    if zeta is None:
        raise ValueError("shooting is used for the finite nucleus; the point nucleus is analytic")
    v0 = -z * 2.0 * math.sqrt(zeta / math.pi)
    l = -kappa - 1 if kappa < 0 else kappa
    if kappa < 0:
        P0 = r0 ** (l + 1)
        Q0 = -(eps - v0) / (c * (2 * l + 3)) * r0 ** (l + 2)
    else:
        Q0 = r0 ** (l)
        P0 = (eps - v0 + 2 * c * c) / (c * (2 * l + 1)) * r0 ** (l + 1)
    out = solve_ivp(f, (r0, rm), [P0, Q0], method="DOP853", rtol=1e-12, atol=1e-300)
    lam = math.sqrt(-eps * (2.0 + eps / (c * c)))
    Pi = 1e-200
    Qi = -lam * c * Pi / (eps + 2 * c * c)
    inn = solve_ivp(f, (rmax, rm), [Pi, Qi], method="DOP853", rtol=1e-12, atol=1e-300)
    Po, Qo = out.y[0, -1], out.y[1, -1]
    Pn, Qn = inn.y[0, -1], inn.y[1, -1]
    # nodes of the outward large component
    nodes = int(np.sum(np.diff(np.sign(out.y[0])) != 0))
    return (Po * Qn - Pn * Qo) / (abs(Po * Qn) + abs(Pn * Qo)), nodes


def finite_nucleus_energy(z: float, zeta: float, kappa: int = -1, n: int = 1, c: float = C_LIGHT) -> float:
    """Lowest (n=1 for kappa=-1) eigenvalue for the Gaussian nucleus by shooting.

    The finite nucleus raises the energy above the point-nucleus value, so the root is searched
    between the point value and a bound well above it; only roots with n - |kappa| nodes are kept."""
    e_point = point_nucleus_energy(z, kappa, n, c)
    r_nuc = math.sqrt(1.5 / zeta)
    r0 = r_nuc * 1e-4
    rm = max(5.0 / z, 20 * r_nuc)
    rmax = 40.0 * n * n / z + 2.0
    want_nodes = n - abs(kappa) if kappa < 0 else n - kappa - 1
    lo, hi = e_point * 1.0000001, e_point * 0.2
    grid = np.linspace(lo, hi, 400)
    vals = [(e, *_shoot(e, z, zeta, kappa, c, r0, rm, rmax)) for e in grid]
    for (e1, f1, n1), (e2, f2, n2) in zip(vals, vals[1:]):
        if f1 * f2 < 0 and n1 == want_nodes:
            return brentq(lambda e: _shoot(e, z, zeta, kappa, c, r0, rm, rmax)[0], e1, e2, xtol=1e-12, rtol=1e-14)
    raise RuntimeError("no eigenvalue found in the search window")


# ------------------------------------------------------------------------------------------------ general potential
def _shoot_general(eps, V, v0, kappa, c, r0, rm, rmax):
    def f(r, y):
        P, Q = y
        v = V(r)
        return [-(kappa / r) * P + (eps - v + 2 * c * c) * Q / c, (kappa / r) * Q - (eps - v) * P / c]
    l = -kappa - 1 if kappa < 0 else kappa
    if kappa < 0:
        P0 = r0 ** (l + 1); Q0 = -(eps - v0) / (c * (2 * l + 3)) * r0 ** (l + 2)
    else:
        Q0 = r0 ** l; P0 = (eps - v0 + 2 * c * c) / (c * (2 * l + 1)) * r0 ** (l + 1)
    out = solve_ivp(f, (r0, rm), [P0, Q0], method="DOP853", rtol=1e-12, atol=1e-300)
    lam = math.sqrt(-eps * (2.0 + eps / (c * c)))
    Pi = 1e-200; Qi = -lam * c * Pi / (eps + 2 * c * c)
    inn = solve_ivp(f, (rmax, rm), [Pi, Qi], method="DOP853", rtol=1e-12, atol=1e-300)
    Po, Qo = out.y[0, -1], out.y[1, -1]; Pn, Qn = inn.y[0, -1], inn.y[1, -1]
    nodes = int(np.sum(np.diff(np.sign(out.y[0])) != 0))
    return (Po * Qn - Pn * Qo) / (abs(Po * Qn) + abs(Pn * Qo)), nodes


def energy_for_potential(z: float, V, v0: float, r_nuc: float, kappa: int = -1, n: int = 1, c: float = C_LIGHT,
                         window=None, npts: int = 500):
    """Eigenvalue (minus the rest energy) for an arbitrary spherical potential V(r) (electron potential energy,
    Hartree; finite at the origin with value v0) whose nuclear size is about r_nuc bohr."""
    e_point = point_nucleus_energy(z, kappa, n, c)
    r0 = r_nuc * 1e-4
    rm = max(5.0 / z, 20 * r_nuc)
    rmax = 40.0 * n * n / z + 2.0
    want = n - abs(kappa) if kappa < 0 else n - kappa - 1
    lo, hi = window if window is not None else (e_point * 1.02, e_point * 0.2)
    grid = np.linspace(lo, hi, npts)
    vals = [(e, *_shoot_general(e, V, v0, kappa, c, r0, rm, rmax)) for e in grid]
    for (e1, f1, n1), (e2, f2, n2) in zip(vals, vals[1:]):
        if f1 * f2 < 0 and n1 == want:
            return brentq(lambda e: _shoot_general(e, V, v0, kappa, c, r0, rm, rmax)[0], e1, e2, xtol=1e-13, rtol=1e-15)
    raise RuntimeError("no eigenvalue found in the search window")


# ------------------------------------------------------------------------------------------------ radial ZORA
def zora_energy(z: float, zeta: float, l: int = 0, sl: float = 0.0, n: int = 1, c: float = C_LIGHT, npts: int = 300):
    """Eigenvalue of the radial ZORA equation for a Gaussian nucleus (independent of any basis set):

        -[ (1/r^2)(r^2 K R')' - K l(l+1) R / r^2 ] + (K'/r) <sigma.L> R + V R = E R,
        K = c^2/(2c^2 - V),  V = -Z erf(sqrt(zeta) r)/r,

    sl = <sigma.L> = l for j = l + 1/2, -(l+1) for j = l - 1/2, 0 for the scalar (spin-free) equation.
    (from (sigma.p) K (sigma.p) = p.K p + (K'/r) sigma.L; K -> 1/2 for c -> infinity gives p^2/2).
    Integrated as R' = Q/K, Q' = -2Q/r + [K l(l+1)/r^2 + K' sl / r + (V - E)] R by outward/inward shooting."""
    s = math.sqrt(zeta)

    def V(r):
        return -z * erf(s * r) / r

    def dV(r):
        return z * erf(s * r) / r ** 2 - z * 2 * s / math.sqrt(math.pi) * math.exp(-zeta * r * r) / r

    def K(r):
        return c * c / (2 * c * c - V(r))

    def dK(r):
        return c * c * dV(r) / (2 * c * c - V(r)) ** 2

    def f(r, y, E):
        R, Q = y
        k = K(r)
        return [Q / k, -2 * Q / r + (k * l * (l + 1) / r ** 2 + dK(r) * sl / r + (V(r) - E)) * R]

    r_nuc = math.sqrt(1.5 / zeta)
    r0, rm, rmax = r_nuc * 1e-3, max(2.0 * n * n / z, 30 * r_nuc), 60.0 * n * n / z + 3.0

    def mismatch(E):
        out = solve_ivp(f, (r0, rm), [r0 ** l, K(r0) * l * r0 ** (l - 1) if l else 0.0], args=(E,),
                        method="DOP853", rtol=1e-11, atol=1e-300)
        lam = math.sqrt(-2 * E)
        inn = solve_ivp(f, (rmax, rm), [1e-200, -lam * K(rmax) * 1e-200], args=(E,), method="DOP853",
                        rtol=1e-11, atol=1e-300)
        Ro, Qo = out.y[:, -1]; Ri, Qi = inn.y[:, -1]
        nodes = int(np.sum(np.diff(np.sign(out.y[0])) != 0))
        return (Qo * Ri - Qi * Ro) / (abs(Qo * Ri) + abs(Qi * Ro)), nodes
    want = n - l - 1
    e_nr = -z * z / (2 * n * n)
    grid = np.linspace(e_nr * 1.6, e_nr * 0.5, npts)
    vals = [(e, *mismatch(e)) for e in grid]
    for (e1, f1, n1), (e2, f2, _n2) in zip(vals, vals[1:]):
        if f1 * f2 < 0 and n1 == want:
            return brentq(lambda e: mismatch(e)[0], e1, e2, xtol=1e-13, rtol=1e-15)
    raise RuntimeError("no ZORA eigenvalue found")
