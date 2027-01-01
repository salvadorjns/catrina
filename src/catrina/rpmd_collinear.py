"""Molecular RPMD rates for collinear atom-diatom reactions A + BC -> AB + C on an ab initio surface computed by
CATRINA, with the exact quantum rate on the same surface for comparison.

Surface. Energies on a grid of the two bond lengths (r1 = r_AB, r2 = r_BC) from any CATRINA/PySCF method (FCI for
H3, CCSD(T) or MRCI for heavier systems), interpolated by a bicubic spline; zero at the classical reactant asymptote
(BC at its minimum, A at infinity). Points beyond the grid are clamped to its edge (the reactant and product valleys
are flat there to the accuracy of the grid, checked by the caller).

Coordinates. Mass-scaled Jacobi coordinates of the reactant arrangement, x = a R, y = r / a, R = r1 + m_C/(m_B + m_C)
r2, r = r2, a = (mu_R / mu_r)^1/4, one mass mu = (mu_R mu_r)^1/2 (Delves): the kinetic energy is mu/2 (x'^2 + y'^2).

RPMD. catrina.rpmd.rpmd_rate_nd (above the crossover temperature) or rpmd_rate_nd_lowT (below): planes
perpendicular to the imaginary mode at the saddle point, the centroid free energy by mean-force integration from a
plane in the reactant valley, recrossing from ring-polymer trajectories. Those routines take the reactant plane's
transverse ring polymer as harmonic; here the exact n-bead ring-polymer partition function of the anharmonic
diatomic cut (Trotter product on a grid, exact for the discretized path integral) replaces it, because the BC
vibration is anharmonic (H2: the harmonic ring polymer overestimates the zero-point energy by ~0.2 kcal/mol).

Exact. catrina.crp_cap: N(E) = 4 Tr[eps_r G+ eps_p G] on the scaled grid with absorbing potentials at the ends of
both valleys; 2 pi hbar k Q_r = integral N(E) exp(-beta E) dE, the same quantity as the RPMD K.
"""
from __future__ import annotations

import math

import numpy as np

from catrina import rpmd as R

AMU = 1822.888486209


class CollinearSurface:
    def __init__(self, grid, energies, masses_amu, e_asymptote, grid2=None):
        """grid: 1D array of bond lengths (bohr) for r1 (and for r2 unless grid2 is given); energies[i, j] =
        E(r1 = grid[i], r2 = grid2[j]) in Eh (absolute); e_asymptote: E(A) + E(BC at r_e) (absolute). C may be
        a pseudo-atom (a polyatomic group at its centre of mass, catrina.rpmd_reduced)."""
        from scipy.interpolate import RectBivariateSpline
        self.g = np.asarray(grid, float)
        self.g2 = self.g if grid2 is None else np.asarray(grid2, float)
        self.E = np.asarray(energies, float) - e_asymptote
        self.spl = RectBivariateSpline(self.g, self.g2, self.E, kx=3, ky=3, s=0)
        mA, mB, mC = (np.asarray(masses_amu, float) * AMU)
        M = mA + mB + mC
        self.muR = mA * (mB + mC) / M
        self.mur = mB * mC / (mB + mC)
        self.mu = math.sqrt(self.muR * self.mur)
        self.a = (self.muR / self.mur) ** 0.25
        self.fC = mC / (mB + mC)

    # ---------------------------------------------------------------- coordinates
    def to_bonds(self, x, y):
        r2 = self.a * y
        r1 = x / self.a - self.fC * r2
        return r1, r2

    def to_scaled(self, r1, r2):
        return self.a * (r1 + self.fC * r2), r2 / self.a

    # ---------------------------------------------------------------- potential
    WALL = 1.0                                       # Eh/bohr^2: repulsive continuation below the grid

    def V_bonds(self, r1, r2):
        """Spline inside the grid; beyond its outer edge the value at the edge (flat asymptotes); below its inner
        edge a steep quadratic wall, so that no flat plateau can trap a minimizer or a sampler."""
        lo, hi, lo2, hi2 = self.g[0], self.g[-1], self.g2[0], self.g2[-1]
        a, b = np.clip(r1, lo, hi), np.clip(r2, lo2, hi2)
        wall = self.WALL * (np.clip(lo - r1, 0, None) ** 2 + np.clip(lo2 - r2, 0, None) ** 2)
        return self.spl.ev(a, b) + wall

    def V(self, q):
        q = np.asarray(q, float)
        r1, r2 = self.to_bonds(q[..., 0], q[..., 1])
        return self.V_bonds(r1, r2)

    def G(self, q):
        q = np.asarray(q, float)
        r1, r2 = self.to_bonds(q[..., 0], q[..., 1])
        lo, hi, lo2, hi2 = self.g[0], self.g[-1], self.g2[0], self.g2[-1]
        a, b = np.clip(r1, lo, hi), np.clip(r2, lo2, hi2)
        d1 = self.spl.ev(a, b, dx=1) * ((r1 >= lo) & (r1 <= hi)) - 2 * self.WALL * np.clip(lo - r1, 0, None)
        d2 = self.spl.ev(a, b, dy=1) * ((r2 >= lo2) & (r2 <= hi2)) - 2 * self.WALL * np.clip(lo2 - r2, 0, None)
        # r1 = x/a - fC a y, r2 = a y
        gx = d1 / self.a
        gy = -d1 * self.fC * self.a + d2 * self.a
        return np.stack([gx, gy], axis=-1)

    def hessian(self, q, h=1e-4):
        q = np.asarray(q, float)
        H = np.zeros((2, 2))
        for i in range(2):
            e = np.zeros(2)
            e[i] = h
            H[:, i] = (self.G(q + e) - self.G(q - e)) / (2 * h)
        return 0.5 * (H + H.T)

    def saddle(self, guess_bonds):
        """Saddle point (scaled coordinates) by Newton on the gradient from a guess (r1, r2)."""
        q = np.array(self.to_scaled(*guess_bonds), float)
        for _ in range(100):
            g = self.G(q)
            H = self.hessian(q)
            step = np.linalg.solve(H, g)
            q = q - step
            if np.abs(step).max() < 1e-9:
                break
        w, U = np.linalg.eigh(self.hessian(q))
        return q, float(self.V(q)), w, U

    # ---------------------------------------------------------------- reactant plane: exact n-bead transverse RP
    def transverse_rp_ratio(self, x_ts, n_vec, xi, T, nbeads, width=1.6, npts=241):
        """Q_n(exact) / Q_n(harmonic) of the 1D cut V(x_ts + xi n + u e) at temperature T, n beads, mass mu
        (e perpendicular to n): Trotter products of exact free-particle propagators on a grid."""
        n_vec = np.asarray(n_vec, float) / np.linalg.norm(n_vec)
        e = np.array([-n_vec[1], n_vec[0]])
        from scipy.optimize import minimize_scalar
        f = lambda u: float(self.V(np.asarray(x_ts) + xi * n_vec + u * e))               # noqa: E731
        us = np.linspace(-8, 8, 1601)
        u_start = us[int(np.argmin([f(t) for t in us]))]
        u0 = minimize_scalar(f, bracket=(u_start - 0.05, u_start + 0.05)).x
        hh = 1e-3
        k = (f(u0 + hh) - 2 * f(u0) + f(u0 - hh)) / hh ** 2
        u = u0 + np.linspace(-width, width, npts)
        Vu = np.array([f(t) for t in u]) - f(u0)
        Vh = 0.5 * k * (u - u0) ** 2
        beta = 1.0 / (R.KB_AU * T)
        bn = beta / nbeads
        du = u[1] - u[0]
        m = self.mu
        K = math.sqrt(m / (2 * math.pi * bn)) * np.exp(-m * (u[:, None] - u[None, :]) ** 2 / (2 * bn)) * du

        def logQ(Vg):
            A = np.exp(-0.5 * bn * Vg)[:, None] * K * np.exp(-0.5 * bn * Vg)[None, :]
            ev = np.linalg.eigvalsh(0.5 * (A + A.T))
            ev = ev[ev > 0]
            lmax = ev.max()
            return nbeads * math.log(lmax) + math.log(np.sum((ev / lmax) ** nbeads))
        return math.exp(logQ(Vu) - logQ(Vh)), {"u_min": float(u0), "k": float(k)}


def rpmd_rate(surf, T, nbeads, ts_guess, xi_reactant, lowT=None, seed=1, **kw):
    """RPMD numerator K = 2 pi hbar k Q_r (atomic units, per unit length of the scaled reactant coordinate) on a
    CollinearSurface, with the exact n-bead transverse ring polymer on the reactant plane. lowT: None = by the
    crossover temperature of the saddle point."""
    q_ts, v_ts, w, U = surf.saddle(ts_guess)
    nvec = U[:, 0]
    # orient n so that negative xi points into the reactant valley (A far: large r1)
    r1p, _ = surf.to_bonds(*(q_ts - 0.5 * nvec))
    r1m, _ = surf.to_bonds(*(q_ts + 0.5 * nvec))
    if r1m > r1p:
        nvec = -nvec
    omega_b = math.sqrt(-w[0] / surf.mu)
    Tc = omega_b / (2 * math.pi * R.KB_AU)
    if lowT is None:
        lowT = T < Tc
    masses = [surf.mu, surf.mu]
    H = surf.hessian(q_ts)
    if lowT:
        r = R.rpmd_rate_nd_lowT(surf.V, surf.G, q_ts, nvec, masses, T, nbeads, xi_reactant, hess_ts=H, seed=seed,
                                **kw)
    else:
        r = R.rpmd_rate_nd(surf.V, surf.G, q_ts, nvec, masses, T, nbeads, hess_ts=H, seed=seed,
                           xi_reactant=xi_reactant, **kw)
    ratio, info = surf.transverse_rp_ratio(q_ts, nvec, xi_reactant, T, nbeads)
    out = dict(r)
    out.update(K_harmonic_reactant=r["K"], K=r["K"] * ratio, anharmonic_reactant_ratio=ratio,
               crossover_temperature=Tc, saddle_scaled=q_ts.tolist(), saddle_bonds=list(surf.to_bonds(*q_ts)),
               barrier=v_ts, imag_freq_cm1=omega_b * 219474.6313632, low_temperature_route=bool(lowT))
    return out


def exact_numerator(surf, temperatures, energies, dx=0.05, r_cap=4.5, e_min=3e-4, vmax=0.15, r_min=0.9):
    """Exact 2 pi hbar k Q_r on the same surface: CAP Green's function N(E) on the scaled grid (catrina.crp_cap)
    with Manolopoulos' transmission-free absorbers starting at r1 = r_cap (reactant end) and r2 = r_cap (product
    end), reflection below ~1 % for asymptotic kinetic energies above e_min; grid points with V > vmax dropped,
    and the three-body corner where both absorbers overlap."""
    from catrina import crp_cap
    L = crp_cap.transmission_free_length(e_min, surf.mu)
    sr = surf.a                                                   # scaled length per unit r1 at fixed r2
    sp = math.sqrt((surf.a * surf.fC) ** 2 + 1.0 / surf.a ** 2)    # scaled length per unit r2 at fixed r1
    r1max, r2max = r_cap + L / sr, r_cap + L / sp
    corners = [surf.to_scaled(a, b) for a in (r_min, r1max) for b in (r_min, r2max)]
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    x = np.arange(min(xs), max(xs) + dx, dx)
    y = np.arange(min(ys), max(ys) + dx, dx)
    X, Y = np.meshgrid(x, y, indexing="ij")
    b1, b2 = surf.to_bonds(X, Y)
    inside = (b1 >= r_min) & (b2 >= r_min) & (b1 < r1max) & (b2 < r2max)
    Vg = np.where(inside, surf.V_bonds(b1, b2), 10.0)
    er = crp_cap.transmission_free(sr * (b1 - r_cap), e_min, surf.mu)
    ep = crp_cap.transmission_free(sp * (b2 - r_cap), e_min, surf.mu)
    # the corner where both absorbers act is the three-body (A + B + C) region: dropped, so that the flux
    # operator never couples the two absorbers directly (needed when that region lies below vmax)
    mask = inside & (Vg < vmax) & ~((er > 0) & (ep > 0))
    cap = crp_cap.CAP2D(Vg, surf.mu, x, y, er, ep, mask=mask)
    K, E, Nv = cap.thermal_numerator(temperatures, energies)
    return K, E, Nv, {"grid_points": int(cap.n), "dx": dx, "r_cap": r_cap, "e_min": e_min, "vmax": vmax,
                      "cap": "Manolopoulos transmission-free"}
