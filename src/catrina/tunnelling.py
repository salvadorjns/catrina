"""Nuclear tunnelling beyond one-dimensional Wigner/Eckart corrections (atomic units).

1. Exact one-dimensional quantum transmission P(E) for any barrier V(s) (transfer matrix of the Schroedinger
   equation over fine slabs) and the exact thermal transmission coefficient
       kappa(T) = beta exp(beta V0) int P(E) exp(-beta E) dE     (relative to classical TST over the top V0).
2. Semiclassical tunnelling along the reaction path (Truhlar, Isaacson & Garrett, in Theory of Chemical Reaction
   Dynamics (1985); Liu, Lu, Gonzalez-Lafont, Truhlar & Garrett, J. Am. Chem. Soc. 115, 2408 (1993)):
       theta(E) = int sqrt(2 mu_eff(s) (V(s) - E)) ds   between the turning points,
       P(E) = 1 / (1 + exp(2 theta)) below the top, P(E) = 1 - P(2 V0 - E) above it (uniform),
   on the vibrationally adiabatic ground-state potential V_a^G(s) = V_MEP(s) + sum_i hbar w_i(s)/2. ZCT: mu_eff = mu;
   SCT: the small-curvature effective mass
       mu_eff/mu = min(1, exp(-2 abar - abar^2 + (dt/ds)^2)),  abar = |kappa(s) t(s)|,  t = (hbar/(mu w_k))^1/2,
   with kappa the curvature of the mass-weighted path and w_k the frequency of the mode along the curvature.
   Check: for a parabolic barrier the uniform semiclassical P(E) is the exact one (Kemble), so kappa equals Bell's
   result exactly; for Eckart barriers it is compared with the exact quantum kappa.
3. One-dimensional ring-polymer instanton (Richardson & Althorpe, J. Chem. Phys. 131, 214106 (2009); Richardson,
   Int. Rev. Phys. Chem. 37, 171 (2018)): the half ring polymer of N/2 + 1 beads between the two turning points
   is optimized (Newton) to the stationary point of the discretized Euclidean action S_N; its energy E* fixes
   beta hbar = -2 dtheta/dE, and the rate is the steepest-descent evaluation of int P(E) exp(-beta E) dE around E*,
   the prefactor coming from d beta/dE*. Tested identities: S_N converges to 2 theta(E*) + beta hbar E* (WKB), and
   kappa_inst is within a few per cent of the exact kappa below the crossover temperature. The multidimensional
   instanton, LCT, microcanonical optimized tunnelling, RPMD and the quantum instanton are not implemented.
4. ZCT/SCT on a real reaction path: catrina.vtst.tunnelling_kappa (curvature from catrina.vtst.path_curvature_data).
"""
from __future__ import annotations

import math

import numpy as np

KB_AU = 3.166811563e-6
AMU_ME = 1822.888486209


# ----------------------------------------------------------------------------------------------- exact 1D
def transmission_exact(E, s, V, mass):
    """Exact transmission of a barrier V sampled on the uniform grid s (constant beyond both ends), energy E above
    the asymptotes: slabs of constant potential, (psi, psi') propagated with [[cos kd, sin(kd)/k], [-k sin kd,
    cos kd]] (regular at k = 0 and for evanescent slabs), second order in the slab width."""
    return float(transmission_exact_many([E], np.asarray(s, float), V, mass)[0])


def transmission_exact_many(E, s, V, mass):
    """transmission_exact for an array of energies. Stable in deep tunnelling: the outgoing wave (1, i kR) is
    propagated from the right end to the left through the inverse slab matrices (it grows into the barrier, so
    no precision is lost), split there into incident and reflected waves: T = (kR / kL) / |a_incident|^2."""
    E = np.atleast_1d(np.asarray(E, float))
    V = np.asarray(V, float)
    d = s[1] - s[0]
    kL = np.sqrt(2 * mass * (E - V[0]) + 0j)
    kR = np.sqrt(2 * mass * (E - V[-1]) + 0j)
    psi, dpsi = np.ones(len(E), complex), 1j * kR
    lognorm = np.zeros(len(E))
    for v in V[::-1]:
        k2 = 2 * mass * (E - v) + 0j
        kd = np.sqrt(k2) * d
        c = np.cos(kd)
        sk = np.sinc(kd / np.pi) * d
        psi, dpsi = c * psi - sk * dpsi, k2 * sk * psi + c * dpsi      # inverse of [[c, sk], [-k2 sk, c]]
        nrm = np.maximum(np.abs(psi), np.abs(dpsi) / np.maximum(np.abs(kL), 1e-300))
        nrm = np.where(nrm > 0, nrm, 1.0)
        psi, dpsi = psi / nrm, dpsi / nrm
        lognorm += np.log(nrm)
    with np.errstate(divide="ignore", invalid="ignore"):
        a_inc = 0.5 * (psi + dpsi / (1j * kL))
        logT = np.log(np.real(kR) / np.real(kL)) - 2 * (np.log(np.abs(a_inc)) + lognorm)
    ok = (np.abs(kL.imag) < 1e-12) & (np.abs(kR.imag) < 1e-12) & (np.real(kL) > 0) & (np.real(kR) > 0)
    return np.clip(np.where(ok, np.exp(np.minimum(np.nan_to_num(logT, nan=-1e300), 0.0)), 0.0), 0.0, 1.0)


def kappa_from_P(P, E, V0, T):
    """kappa(T) = beta exp(beta V0) int P(E) exp(-beta E) dE (trapezoid on the energy grid E)."""
    b = 1.0 / (KB_AU * T)
    w = np.exp(-b * (np.asarray(E) - V0))
    return float(b * np.trapezoid(np.asarray(P) * w, E))


def kappa_exact(s, V, mass, T, E=None):
    V0 = float(np.max(V))
    Emin = max(V[0], V[-1])
    E = np.linspace(Emin + 1e-6 * (V0 - Emin), V0 + 40 * KB_AU * T, 4000) if E is None else E
    return kappa_from_P(transmission_exact_many(E, s, V, mass), E, V0, T)


# ------------------------------------------------------------------------------------------ semiclassical
def theta(E, s, V, mu):
    """Barrier-penetration integral between the turning points (mu may be an array along s)."""
    V = np.asarray(V, float)
    mu = np.broadcast_to(np.asarray(mu, float), V.shape)
    f = np.sqrt(np.clip(2 * mu * (V - E), 0.0, None))
    return float(np.trapezoid(f, s))


def p_uniform(E, s, V, mu):
    V0 = float(np.max(V))
    if E <= V0:
        return 1.0 / (1.0 + math.exp(min(2 * theta(E, s, V, mu), 700.0)))
    return 1.0 - 1.0 / (1.0 + math.exp(min(2 * theta(2 * V0 - E, s, V, mu), 700.0)))


def kappa_semiclassical(s, V, mu, T, E0=None, nE=3000):
    """Thermal transmission coefficient of the uniform semiclassical P(E) from the lowest allowed energy E0
    (default: the higher asymptote of V) to well above the top."""
    V0 = float(np.max(V))
    E0 = max(V[0], V[-1]) if E0 is None else E0
    E = np.linspace(E0, 2 * V0 - E0, nE)
    P = np.array([p_uniform(e, s, V, mu) for e in E])
    b = 1.0 / (KB_AU * T)
    # above 2 V0 - E0, P = 1: analytic tail
    tail = math.exp(-b * (E[-1] - V0))
    return float(b * np.trapezoid(P * np.exp(-b * (E - V0)), E) + tail)


def bell_parabolic(omega, T):
    """Exact kappa of a parabolic barrier with no lower energy limit (Bell): (u/2)/sin(u/2), u = hbar w/kT < 2 pi."""
    u = omega / (KB_AU * T)
    if u >= 2 * math.pi:
        raise ValueError("below the crossover temperature the parabolic-barrier kappa diverges")
    return (u / 2) / math.sin(u / 2)


def sct_effective_mass(curvature, omega_k, mu=1.0, ds=None):
    """Small-curvature effective mass along the path (Liu et al. 1993, eq. of the centrifugal-dominant SCT):
    mu_eff/mu = min(1, exp(-2 abar - abar^2 + (dt/ds)^2)), abar = |kappa t|, t = sqrt(hbar/(mu w_k))."""
    kap = np.abs(np.asarray(curvature, float))
    t = np.sqrt(1.0 / (mu * np.maximum(np.asarray(omega_k, float), 1e-12)))
    abar = kap * t
    dt = np.gradient(t, ds) if ds is not None else 0.0
    return mu * np.minimum(1.0, np.exp(-2 * abar - abar ** 2 + dt ** 2))


# ------------------------------------------------------------------------------------- ring-polymer instanton
def instanton_1d(s, V, mass, T, nbeads=128):
    """One-dimensional ring-polymer instanton: the closed periodic orbit of imaginary time beta hbar in the inverted
    barrier, found as the stationary point of the discretized Euclidean action
        S/hbar = sum_j [ m (x_{j+1} - x_j)^2 / (2 beta_N hbar^2) + beta_N V(x_j) ],  beta_N = beta / N,
    by Newton iterations on the half ring between the turning points. Returns the action S/hbar, the energy E* of
    the orbit, the turning points, and the steepest-descent rate factor
        kappa_inst = beta exp(beta V0) sqrt(2 pi / |d2(2 theta)/dE2|) exp(-(2 theta(E*) + beta (E* - V0)))  ... (1D)
    whose ingredients come from the optimized polymer (theta from its path)."""
    from scipy.interpolate import CubicSpline
    from scipy.optimize import brentq
    V = np.asarray(V, float)
    s = np.asarray(s, float)
    sp = CubicSpline(s, V)
    i0 = int(np.argmax(V))
    V0 = V[i0]
    b = 1.0 / (KB_AU * T)
    omega_b = math.sqrt(max(-sp(s[i0], 2), 1e-30) / mass)
    if b * omega_b <= 2 * math.pi:
        raise ValueError(f"T = {T:.1f} K is above the crossover temperature "
                         f"{omega_b / (2 * math.pi * KB_AU):.1f} K: no instanton")
    N = nbeads
    bN = b / N
    # initial guess: harmonic orbit around the barrier top, amplitude from the barrier width
    tau = np.arange(N) / N
    amp = 0.3 * (s[-1] - s[0]) * 0.1
    x = s[i0] + amp * np.cos(2 * np.pi * tau)

    def grad_hess(x):
        xp, xm = np.roll(x, -1), np.roll(x, 1)
        g = mass * (2 * x - xp - xm) / (bN) + bN * sp(x, 1)      # dS/dx (hbar = 1)
        H = np.diag(2 * mass / bN + bN * sp(x, 2))
        idx = np.arange(N)
        H[idx, (idx + 1) % N] -= mass / bN
        H[idx, (idx - 1) % N] -= mass / bN
        return g, H
    for _ in range(200):                     # Newton to the saddle (stationary point) of S
        g, H = grad_hess(x)
        # project out the cyclic translation mode (zero mode of the instanton)
        w, U = np.linalg.eigh(H)
        keep = np.abs(w) > 1e-8 * np.max(np.abs(w))
        dx = -U[:, keep] @ ((U[:, keep].T @ g) / w[keep])
        step = np.max(np.abs(dx))
        if step > 0.2:
            dx *= 0.2 / step
        x = x + dx
        if np.max(np.abs(g)) < 1e-10:
            break
    S = float(np.sum(mass * (np.roll(x, -1) - x) ** 2 / (2 * bN) + bN * sp(x)))
    if np.ptp(x) < 1e-6:
        raise RuntimeError("the ring polymer collapsed to the barrier top (T too close to the crossover)")
    a, c = float(np.min(x)), float(np.max(x))
    # energy of the periodic orbit: V at the turning points
    Estar = float(0.5 * (sp(a) + sp(c)))
    return {"action": S, "E_star": Estar, "turning_points": (a, c), "beads": x, "V0": float(V0),
            "crossover_K": omega_b / (2 * math.pi * KB_AU), "omega_b": omega_b}


def kappa_instanton_1d(s, V, mass, T, nbeads=128, rel=0.02):
    """Thermal transmission coefficient of the one-dimensional ring-polymer instanton: the steepest-descent value
    of beta exp(beta V0) int exp(-W(E) - beta E) dE with W = 2 theta,
        kappa_inst = beta exp(beta V0) sqrt(2 pi / W''(E*)) exp(-S_RP),   W''(E*) = -d beta / d E*,
    with S_RP the optimized ring-polymer action and d beta/dE* from instantons at beta (1 -+ rel). Valid below
    the crossover temperature; it diverges as T approaches it from below (the steepest-descent breaks down)."""
    b = 1.0 / (KB_AU * T)
    r0 = instanton_1d(s, V, mass, T, nbeads)
    rp = instanton_1d(s, V, mass, 1.0 / (KB_AU * b * (1 + rel)), nbeads)
    rm = instanton_1d(s, V, mass, 1.0 / (KB_AU * b * (1 - rel)), nbeads)
    dEdb = (rp["E_star"] - rm["E_star"]) / (2 * rel * b)
    W2 = -1.0 / dEdb
    V0 = r0["V0"]
    return float(b * math.sqrt(2 * math.pi / W2) * math.exp(-(r0["action"] - b * V0))), r0


# ------------------------------------------------------------------------------------------------------ CLI
def eckart_profile(V0, omega, mu, n=4001, span=12.0):
    """Symmetric Eckart barrier V0 sech^2(s/a) with the given barrier frequency: a = sqrt(2 V0 / mu) / omega."""
    a = math.sqrt(2 * V0 / mu) / omega
    s = np.linspace(-span * a, span * a, n)
    return s, V0 / np.cosh(s / a) ** 2


def main(argv=None):
    """catrina-tunnel: one-dimensional tunnelling through a symmetric Eckart barrier (exact quantum kappa, uniform
    semiclassical ZCT kappa, Wigner, Bell and, below the crossover temperature, the ring-polymer instanton), and
    the transmission of a rectangular barrier by the Dirac equation (relativistic, with the Schroedinger result
    beside it). Multidimensional ZCT/SCT along an IRC: catrina-vtst --tunnelling zct,sct."""
    import argparse
    from catrina import dirac_scattering as D
    ap = argparse.ArgumentParser(prog="catrina-tunnel", description=main.__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("eckart", help="symmetric Eckart barrier")
    b.add_argument("--barrier", type=float, required=True, help="barrier height in kcal/mol")
    b.add_argument("--imag-freq", type=float, required=True, help="barrier frequency in cm-1 (absolute value)")
    b.add_argument("--mass", type=float, default=1.0, help="mass along the path in amu (1 for mass-weighted s)")
    b.add_argument("--temperatures", default="200,300,500")
    b.add_argument("--rpmd", type=int, default=0, metavar="BEADS", help="also the RPMD kappa with this many beads")
    d = sub.add_parser("dirac", help="rectangular barrier, Dirac equation")
    d.add_argument("--V0", type=float, required=True, help="barrier height in hartree")
    d.add_argument("--width", type=float, required=True, help="width in bohr")
    d.add_argument("--kinetic", default="0.5", help="kinetic energies E - m c^2 in hartree, comma separated")
    d.add_argument("--mass", type=float, default=1.0, help="particle mass in electron masses")
    d.add_argument("--c", type=float, default=D.C_AU, help="speed of light in atomic units (to scan the limit)")
    a = ap.parse_args(argv)
    if a.cmd == "eckart":
        V0 = a.barrier / 627.509474
        w = a.imag_freq / 219474.6313632
        mu = a.mass * AMU_ME
        s, V = eckart_profile(V0, w, mu)
        Tc = w / (2 * math.pi * KB_AU)
        print(f"Eckart barrier {a.barrier:.3f} kcal/mol, {a.imag_freq:.1f}i cm-1, mass {a.mass} amu; "
              f"crossover temperature {Tc:.1f} K")
        print(f"{'T/K':>8} {'exact':>12} {'ZCT (1D)':>12} {'Wigner':>10} {'Bell':>12} {'instanton':>12}"
              + (f" {'RPMD':>16}" if a.rpmd else ""))
        if a.rpmd:
            from catrina import rpmd as RP
            aa = math.sqrt(2 * V0 / mu) / w
            Ve = lambda q: V0 / np.cosh(q / aa) ** 2
            dVe = lambda q: -2 * V0 / aa * np.tanh(q / aa) / np.cosh(q / aa) ** 2
        for T in (float(t) for t in a.temperatures.split(",")):
            u = w / (KB_AU * T)
            ke = kappa_exact(s, V, mu, T)
            kz = kappa_semiclassical(s, V, mu, T)
            kb = f"{bell_parabolic(w, T):12.4g}" if u < 2 * math.pi else f"{'diverges':>12}"
            ki = f"{kappa_instanton_1d(s, V, mu, T)[0]:12.4g}" if T < 0.9 * Tc else f"{'(T > 0.9 Tc)':>12}"
            rp = ""
            if a.rpmd:
                r = RP.kappa_rpmd(Ve, dVe, 0.0, V0, mu, T, a.rpmd, ntraj=1000)
                rp = f" {r['kappa']:9.4g}+-{r['static_error'] * r['recrossing']:.1g}"
            print(f"{T:8.1f} {ke:12.4g} {kz:12.4g} {1 + u * u / 24:10.4f} {kb} {ki}{rp}")
    else:
        mc2 = a.mass * a.c * a.c
        print(f"Rectangular barrier V0 = {a.V0} Eh, width {a.width} bohr, mass {a.mass} m_e, c = {a.c}")
        print(f"{'E_kin/Eh':>10} {'T (Dirac)':>14} {'T (Schroedinger)':>18}")
        for ek in (float(t) for t in a.kinetic.split(",")):
            td, _ = D.rectangular_barrier(ek + mc2, a.V0, a.width, a.mass, a.c)
            print(f"{ek:10.4f} {td:14.6e} {D.schroedinger_rectangular(ek, a.V0, a.width, a.mass):18.6e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
