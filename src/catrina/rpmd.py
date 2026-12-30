"""Ring-polymer molecular dynamics rate theory (Craig & Manolopoulos, J. Chem. Phys. 122, 084106 (2005); 123,
034102 (2005); Suleimanov, Collepardo-Guevara & Manolopoulos, Comput. Phys. Commun. 182, 92 (2011), RPMDrate)
for one-dimensional barriers, in atomic units.

Bennett-Chandler factorization with the centroid as reaction coordinate:
    k_RPMD = k_QTST(q*) kappa_rc,    kappa = k_RPMD / k_TST(classical over the top V0).
Static factor: the centroid potential of mean force W(qbar) relative to the reactant asymptote,
    exp(-beta [W(qbar) - V(-inf)]) = < exp(-beta_n sum_j [V(q_j) - V(-inf)]) >_free ring polymer, centroid fixed,
is sampled exactly: with the centroid fixed the free ring polymer is a set of independent Gaussian normal modes
(frequencies w_k = 2 sin(k pi / n) / (beta_n hbar)), so no Markov chain and no equilibration are needed; for a
scattering problem in 1D, k_QTST Q_r = (2 pi beta m)^(-1/2) exp(-beta W(q*)) and the static part of kappa is
exp(-beta [W(q*) - V0]). Dynamical factor: ring-polymer trajectories started at qbar = q* (normal modes and
momenta thermal), integrated with the exact free ring-polymer propagator plus the potential force (velocity
Verlet split), kappa_rc = < p_c(0) h(qbar(t) - q*) > / < p_c(0) h(p_c(0)) > at the plateau.

Checks (tests): for a parabolic barrier RPMD is exact and kappa = Bell's (u/2)/sin(u/2) (static factor; no
recrossing); n = 1 gives the classical result; for the symmetric Eckart barrier kappa_RPMD is compared with the
exact quantum kappa of catrina.tunnelling (RPMD is known to lie within ~20-50 % below the crossover, Craig &
Manolopoulos 2005).
"""
from __future__ import annotations

import math

import numpy as np

KB_AU = 3.166811563e-6


def _modes(n):
    """Orthonormal real normal-mode transformation C (n x n): q = C @ Q, Q[0] the centroid times sqrt(n)."""
    C = np.zeros((n, n))
    j = np.arange(n)
    C[:, 0] = 1 / math.sqrt(n)
    for k in range(1, n):
        if k < n / 2:
            C[:, k] = math.sqrt(2 / n) * np.cos(2 * math.pi * j * k / n)
        elif k == n / 2:
            C[:, k] = math.sqrt(1 / n) * (-1) ** j
        else:
            C[:, k] = math.sqrt(2 / n) * np.sin(2 * math.pi * j * k / n)
    return C


def _omegas(n, beta_n):
    k = np.arange(n)
    return 2 * np.sin(k * math.pi / n) / beta_n


def centroid_factor(V, qbar, mass, T, n, samples=200000, seed=1, Vref=0.0, block=20000):
    """exp(-beta [W(qbar) - Vref]) and its standard error by exact sampling of the fixed-centroid free ring
    polymer. V: vectorized potential function."""
    beta = 1 / (KB_AU * T)
    bn = beta / n
    rng = np.random.default_rng(seed)
    C = _modes(n)
    w = _omegas(n, bn)
    vals = []
    for s0 in range(0, samples, block):
        m = min(block, samples - s0)
        Q = np.zeros((m, n))
        if n > 1:
            sd = 1.0 / np.sqrt(bn * mass * w[1:] ** 2)
            Q[:, 1:] = rng.standard_normal((m, n - 1)) * sd
        q = qbar + Q @ C.T
        vals.append(np.exp(-bn * np.sum(V(q) - Vref, axis=1)))
    v = np.concatenate(vals)
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))


def _free_step(Q, P, mass, w, dt):
    """Exact free ring-polymer propagation of the normal modes over dt (centroid: free particle)."""
    Qn, Pn = Q.copy(), P.copy()
    Qn[:, 0] = Q[:, 0] + P[:, 0] / mass * dt
    wk = w[1:]
    c, s = np.cos(wk * dt), np.sin(wk * dt)
    Qn[:, 1:] = c * Q[:, 1:] + s / (mass * wk) * P[:, 1:]
    Pn[:, 1:] = -mass * wk * s * Q[:, 1:] + c * P[:, 1:]
    return Qn, Pn


def recrossing(V, dV, qstar, mass, T, n, ntraj=2000, t_end=None, dt=None, seed=2):
    """Transmission (recrossing) factor of ring-polymer trajectories started at the centroid dividing surface."""
    beta = 1 / (KB_AU * T)
    bn = beta / n
    rng = np.random.default_rng(seed)
    C = _modes(n)
    w = _omegas(n, bn)
    # initial conditions: centroid at q*, internal modes from the constrained free ring polymer re-weighted by the
    # potential (importance weights), momenta thermal at beta_n
    Q = np.zeros((ntraj, n))
    if n > 1:
        Q[:, 1:] = rng.standard_normal((ntraj, n - 1)) / np.sqrt(bn * mass * w[1:] ** 2)
    Q[:, 0] = qstar * math.sqrt(n)
    q = Q @ C.T
    wt = np.exp(-bn * np.sum(V(q) - V(np.array([[qstar]]))[0, 0], axis=1))
    P = rng.standard_normal((ntraj, n)) * math.sqrt(mass / bn)
    pc0 = P[:, 0]
    if dt is None:
        dt = 0.05 * (2 * math.pi / max(w[-1], 1e-12)) if n > 1 else 1.0
        dt = min(dt, 5.0)
    t_end = t_end or 4000.0
    nsteps = int(t_end / dt)
    F = lambda Q: -(dV(Q @ C.T)) @ C                   # force in normal-mode coordinates
    f = F(Q)
    hist = []
    for it in range(nsteps):
        P = P + 0.5 * dt * f
        Q, P = _free_step(Q, P, mass, w, dt)
        f = F(Q)
        P = P + 0.5 * dt * f
        if it % 20 == 0 or it == nsteps - 1:
            side = (Q[:, 0] / math.sqrt(n) > qstar).astype(float)
            hist.append(float(np.sum(wt * pc0 * side) / np.sum(wt * pc0 * (pc0 > 0))))
    return hist[-1], hist


def kappa_rpmd(V, dV, qstar, V0, mass, T, n, Vref=0.0, samples=200000, ntraj=2000, dynamics=True, seed=1):
    """RPMD transmission coefficient relative to classical TST over the top V0."""
    beta = 1 / (KB_AU * T)
    f, err = centroid_factor(V, qstar, mass, T, n, samples, seed, Vref)
    static = f * math.exp(beta * (V0 - Vref))
    kr, hist = (recrossing(V, dV, qstar, mass, T, n, ntraj, seed=seed + 1) if dynamics else (1.0, []))
    return {"kappa": static * kr, "static": static, "static_error": err * math.exp(beta * (V0 - Vref)),
            "recrossing": kr, "beads": n}


# ------------------------------------------------------------------------------- multidimensional instanton
def _rp_action_parts(x, masses, bN, V, G, H):
    """S/hbar = beta_N U_N for a ring polymer x (N, D): spring sum_j m (x_{j+1}-x_j)^2 / (2 beta_N) + beta_N V."""
    N, D = x.shape
    dx = np.roll(x, -1, axis=0) - x
    S = float(np.sum(masses * dx ** 2) / (2 * bN) + bN * sum(V(xj) for xj in x))
    g = masses * (2 * x - np.roll(x, -1, axis=0) - np.roll(x, 1, axis=0)) / bN + bN * np.array([G(xj) for xj in x])
    Hm = np.zeros((N * D, N * D))
    for j in range(N):
        blk = slice(j * D, (j + 1) * D)
        Hm[blk, blk] = np.diag(2 * masses / bN) + bN * H(x[j])
        for jj in ((j + 1) % N, (j - 1) % N):
            Hm[blk, jj * D:(jj + 1) * D] -= np.diag(masses / bN)
    return S, g.ravel(), Hm


def instanton(V, G, H, x_ts, mode, masses, T, N=64, amp=0.3, max_iter=300, tol=1e-9):
    """Ring-polymer instanton of N beads in D dimensions (hbar = 1): the index-1 saddle of the discretized
    Euclidean action, found by Newton steps that maximize along the lowest Hessian mode and minimize along the
    others (the cyclic-permutation zero mode is projected out). Starts from the harmonic orbit x_ts + A cos
    (2 pi j / N) mode. Returns beads, S, the fluctuation spectrum and B_N = sum_j m |x_{j+1} - x_j|^2."""
    beta = 1 / (KB_AU * T)
    bN = beta / N
    masses = np.asarray(masses, float)
    D = len(masses)
    u = np.asarray(mode, float) / np.linalg.norm(mode)
    x = np.asarray(x_ts, float)[None, :] + amp * np.cos(2 * np.pi * np.arange(N) / N)[:, None] * u[None, :]
    for it in range(max_iter):
        S, g, Hm = _rp_action_parts(x, masses, bN, V, G, H)
        w, U = np.linalg.eigh(Hm)
        gm = U.T @ g
        keep = np.abs(w) > 1e-9 * np.max(np.abs(w))
        step = np.zeros_like(gm)
        step[keep] = -gm[keep] / np.where(np.arange(len(w))[keep] == 0, -np.abs(w[keep]), np.abs(w[keep]))
        dx = U @ step
        big = np.max(np.abs(dx))
        if big > 0.1:
            dx *= 0.1 / big
        x = x + dx.reshape(N, D)
        if np.max(np.abs(g)) < tol:
            break
    S, g, Hm = _rp_action_parts(x, masses, bN, V, G, H)
    mw = 1 / np.sqrt(np.tile(masses, N))
    w = np.linalg.eigvalsh(Hm * np.outer(mw, mw))          # mass-weighted Hessian of S = beta_N U_N
    B = float(np.sum(masses * (np.roll(x, -1, axis=0) - x) ** 2))
    if np.ptp(x[:, int(np.argmax(np.abs(u)))]) < 1e-6:
        raise RuntimeError("the ring polymer collapsed to the saddle point (T above the crossover?)")
    return {"beads": x, "S": S, "eta": w / bN, "B_N": B, "beta_N": bN, "grad_max": float(np.max(np.abs(g))),
            "iterations": it + 1}


def log_rp_partition_harmonic(Hx, masses, T, N, skip=0):
    """log of the harmonic ring-polymer partition function at a stationary point (potential energy excluded),
    prod_k (beta_N^2 eta_k)^(-1/2), eta_k the eigenvalues of the mass-weighted ring-polymer Hessian of U_N; the
    first ``skip`` (smallest) eigenvalues are left out (free translations treated separately)."""
    beta = 1 / (KB_AU * T)
    bN = beta / N
    masses = np.asarray(masses, float)
    D = len(masses)
    lam = np.linalg.eigvalsh(Hx / np.sqrt(np.outer(masses, masses)))
    k = np.arange(N)
    wk2 = (2 * np.sin(np.pi * k / N) / bN) ** 2
    eta = np.sort((wk2[:, None] + lam[None, :]).ravel())
    return float(-0.5 * np.sum(np.log(bN ** 2 * eta[skip:])))


def instanton_rate(inst, masses, T, logQr):
    """k Q_r of the instanton (ImF premise; Richardson & Althorpe, J. Chem. Phys. 131, 214106 (2009); Richardson,
    J. Chem. Phys. 148, 200901 (2018)), with the same normalization as log_rp_partition_harmonic:
        k Q_r = (1/beta_N) sqrt(B_N / (2 pi beta_N)) prod'_k (beta_N^2 |eta_k|)^(-1/2) exp(-S),
    the zero (cyclic) mode excluded (its integral is the orbit length N sqrt(B_N); the factor 2/beta of ImF and
    the 1/2 of the negative mode give 1/beta_N); returns log k (au of rate) given log Q_r, which must use the same
    normalization: log_rp_partition_harmonic for bound modes and the exact sqrt(m/(2 pi beta)) per unit length for
    a free translation (whose ring-polymer internal modes are already inside that value: counting them again made
    the first test N times too fast)."""
    bN = inst["beta_N"]
    eta = np.sort(inst["eta"])
    order = np.argsort(np.abs(eta))
    nz = order[0]                                         # the zero mode
    rest = np.delete(eta, nz)
    logk = (-math.log(bN) + 0.5 * math.log(inst["B_N"] / (2 * math.pi * bN))
            - 0.5 * np.sum(np.log(bN ** 2 * np.abs(rest))) - inst["S"])
    return float(logk - logQr)
