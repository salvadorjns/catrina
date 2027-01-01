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


# ------------------------------------------------------------------------------- RPMD in D dimensions
def _scan_start(V, x0, E, half=8.0, npts=161):
    """Start for the constrained minimum on a plane: the lowest point of coarse scans along each in-plane axis
    (a valley that crosses the planes obliquely lies far from x_ts + xi n on a plane far in the reactant region)."""
    best, u_best = float(V(x0)), np.zeros(E.shape[1])
    for a in range(E.shape[1]):
        for t in np.linspace(-half, half, npts):
            u = np.zeros(E.shape[1])
            u[a] = t
            v = float(V(x0 + E @ u))
            if v < best:
                best, u_best = v, u
    return u_best


def _full_hessian(V, x, D, h=1e-4):
    I = np.eye(D)
    return np.array([[(V(x + h * (I[i] + I[j])) - V(x + h * (I[i] - I[j])) - V(x - h * (I[i] - I[j]))
                       + V(x - h * (I[i] + I[j]))) / (4 * h * h) for j in range(D)] for i in range(D)])


def rpmd_rate_nd(V, G, x_ts, normal, masses, T, n, hess_ts=None, samples=100000, ntraj=2000, t_end=3000.0,
                 dt=None, dynamics=True, seed=1, xi_reactant=-4.0, replicas=1, xi_end=0.0):
    """With replicas > 1 the whole calculation is repeated with independent seeds and the error is the spread of
    the replicas (standard error of the mean of ln K): the single-run block error ignores the correlation between
    windows and was found too small by 2 (separable) to 10 times (curved valley) against the exact result.
    RPMD rate numerator K = 2 pi hbar k Q_r (Q_r per unit length of the reactant translation and with its
    internal states; the same quantity as integral N(E) exp(-beta E) dE) in D dimensions (Cartesian or any
    coordinates with a diagonal mass), planar centroid dividing surface n.(q_c - x_ts) = 0:
        k_QTST Q_r = (2 pi beta mu)^-1/2 rho_c,   1/mu = sum_d n_d^2 / m_d,
        rho_c = integral d^{D-1}u  prod_d sqrt(m_d / (2 pi beta)) < exp(-beta_n sum_j V(q_j)) >_internal,
    rho_c(0) by integrating the centroid mean force along the family of parallel planes n.(q_c - x_ts) = xi from
    xi_reactant (a separable reactant valley: harmonic transverse ring polymer, analytic) to the plane at the TS,
    as RPMDrate does with umbrella integration: d ln rho_c / d xi = -beta_n < sum_j n.grad V(q_j) >_xi; each
    window sampled by preconditioned Crank-Nicolson MCMC on many chains (Gaussian proposals with the harmonic
    ring-polymer covariance, re-centred on the chain mean, exact Metropolis-Hastings ratio; the chains move with
    the windows, so bent, stretched polymers below the crossover are followed continuously); kappa_rc from
    ring-polymer trajectories started from the chains on the TS plane. A first attempt that integrated in a
    coupling constant from the TS harmonic reference failed below the crossover with a curved valley (the bent
    polymer lies 16 standard deviations from that reference: 400 times too small at 2 beads, against quadrature).
    V(q): q (..., D) -> (...); G(q): (..., D) -> (..., D)."""
    if replicas > 1:
        runs = [rpmd_rate_nd(V, G, x_ts, normal, masses, T, n, hess_ts, samples, ntraj, t_end, dt, dynamics,
                             seed + 1000 * i, xi_reactant, 1, xi_end) for i in range(replicas)]
        lk = np.log([r["K_static"] for r in runs])
        kr = np.array([r["recrossing"] for r in runs])
        Ks, se = float(np.exp(lk.mean())), float(lk.std(ddof=1) / math.sqrt(replicas))
        return {"K": Ks * float(kr.mean()), "K_static": Ks, "static_rel_error": se,
                "static_rel_error_single_run": float(np.mean([r["static_rel_error"] for r in runs])),
                "recrossing": float(kr.mean()), "recrossing_error": float(kr.std(ddof=1) / math.sqrt(replicas)),
                "replicas": [{"K_static": r["K_static"], "recrossing": r["recrossing"], "xi_star": r["xi_star"]}
                             for r in runs], "xi_star": float(np.mean([r["xi_star"] for r in runs])), "beads": n}
    x_ts = np.asarray(x_ts, float)
    m = np.asarray(masses, float)
    D = len(m)
    nvec = np.asarray(normal, float)
    nvec = nvec / np.linalg.norm(nvec)
    beta = 1 / (KB_AU * T)
    bn = beta / n
    rng = np.random.default_rng(seed)
    C = _modes(n)
    w = _omegas(n, bn)
    # orthonormal complement of n
    Qf, _ = np.linalg.qr(np.column_stack([nvec, np.eye(D)]))
    E = Qf[:, 1:D]
    if hess_ts is None:
        h = 1e-4
        hess_ts = np.array([[(V(x_ts + h * (np.eye(D)[i] + np.eye(D)[j])) - V(x_ts + h * (np.eye(D)[i] - np.eye(D)[j]))
                              - V(x_ts - h * (np.eye(D)[i] - np.eye(D)[j])) + V(x_ts - h * (np.eye(D)[i] + np.eye(D)[j])))
                             / (4 * h * h) for j in range(D)] for i in range(D)])
    Kt = E.T @ np.asarray(hess_ts) @ E
    wK, UK = np.linalg.eigh(Kt)
    wK = np.maximum(wK, 1e-6)
    sd_u = 1.0 / np.sqrt(beta * wK)                         # classical widths of the transverse centroid
    Hp = E @ (UK * wK) @ UK.T @ E.T                          # transverse Hessian (zero along n), positive
    Vts = float(V(x_ts))

    # ---- centroid density on the plane by mean-force integration from the reactant valley (as RPMDrate):
    # d ln rho_c / d xi = -beta_n < sum_j n . grad V(q_j) >_xi ; at xi_R the transverse problem is harmonic
    # around the valley minimum, which gives rho_c(xi_R) analytically.
    from scipy.optimize import minimize as _min
    Ak = [bn * np.diag(m) * w[kk] ** 2 + bn * Hp for kk in range(1, n)]
    Lk = [np.linalg.cholesky(A) for A in Ak]

    def plane_min(xi, u0):
        r = _min(lambda u: float(V(x_ts + xi * nvec + E @ u)), u0, method="BFGS", options={"gtol": 1e-10})
        return r.x

    def log_rho_harmonic(xc):
        """rho_c of the harmonic ring polymer at the plane point xc (transverse Hessian there, free along n)."""
        h = 1e-4
        Hx = np.array([[(V(xc + h * (E[:, a] + E[:, b])) - V(xc + h * (E[:, a] - E[:, b]))
                         - V(xc - h * (E[:, a] - E[:, b])) + V(xc - h * (E[:, a] + E[:, b]))) / (4 * h * h)
                        for b in range(D - 1)] for a in range(D - 1)])
        wR, UR = np.linalg.eigh(Hx)
        if np.any(wR <= 0):
            raise RuntimeError("rpmd: the reactant end of the plane family is not a transverse minimum")
        # internal ring-polymer modes: the FULL D-dimensional Hessian (the beads are not confined to the plane);
        # when the reactant valley crosses the planes obliquely (A + BC in mass-scaled coordinates), its stiff
        # direction has a component along n, and the plane-projected Hessian would underestimate the quantum
        # confinement of the bead fluctuations (collinear H + H2: K_static 2x too large with 8 beads)
        HpR = _full_hessian(V, xc, D)
        val = 0.5 * np.sum(np.log(m / (2 * math.pi * beta))) - beta * float(V(xc))
        val += 0.5 * (D - 1) * math.log(2 * math.pi / beta) - 0.5 * float(np.sum(np.log(wR)))
        for kk in range(1, n):
            A0 = bn * np.diag(m) * w[kk] ** 2
            val += 0.5 * (np.linalg.slogdet(A0)[1] - np.linalg.slogdet(A0 + bn * HpR)[1])
        return val
    uR = plane_min(xi_reactant, _scan_start(V, x_ts + xi_reactant * nvec, E))
    log_rho_R = log_rho_harmonic(x_ts + xi_reactant * nvec + E @ uR)
    chains = max(200, min(2000, samples // 400))
    # state Z: (chains, n, D) normal modes, Z[:, 0] = transverse centroid displacement * sqrt(n) (in the plane)
    Sig_u = (UK * sd_u ** 2) @ UK.T                                  # transverse centroid proposal covariance
    Lu = np.linalg.cholesky(Sig_u + 1e-14 * np.eye(D - 1))

    def gdraw(mm):
        Zd = np.zeros((mm, n, D))
        Zd[:, 0, :] = (rng.standard_normal((mm, D - 1)) @ Lu.T) @ E.T * math.sqrt(n)
        for kk in range(1, n):
            Zd[:, kk, :] = np.linalg.solve(Lk[kk - 1].T, rng.standard_normal((mm, D)).T).T
        return Zd

    def log_g(Zd):
        """log of the proposal Gaussian N(0, Sigma) (up to a constant) of a displacement Zd."""
        uu = (Zd[:, 0, :] / math.sqrt(n)) @ E
        val = -0.5 * np.sum(np.linalg.solve(Lu, uu.T) ** 2, axis=0)
        for kk in range(1, n):
            val -= 0.5 * np.einsum("td,de,te->t", Zd[:, kk, :], Ak[kk - 1], Zd[:, kk, :])
        return val

    def log_pi(Z, xi):
        """free ring-polymer springs + potential at centroid plane xi (exact target, unnormalized)."""
        q = np.einsum("jk,tkd->tjd", C, Z) + (x_ts + xi * nvec) / 1.0
        val = -bn * np.sum(V(q), axis=1)
        for kk in range(1, n):
            val -= 0.5 * bn * np.sum(m * w[kk] ** 2 * Z[:, kk, :] ** 2, axis=1)
        return val, q

    def mean_force(q):
        return np.sum(G(q) @ nvec, axis=1)                         # sum_j n . grad V(q_j)
    # coordinates of a polymer for optimization: transverse centroid u (D-1) and internal modes (n-1, D)
    def pack(Zs):
        return np.concatenate([(Zs[0, :] / math.sqrt(n)) @ E, Zs[1:, :].ravel()])

    def unpack(v):
        Zs = np.zeros((n, D))
        Zs[0, :] = (E @ v[:D - 1]) * math.sqrt(n)
        Zs[1:, :] = v[D - 1:].reshape(n - 1, D)
        return Zs

    def neg_logpi_grad(v, xi):
        Zs = unpack(v)
        q = C @ Zs + (x_ts + xi * nvec)
        f = bn * float(np.sum(V(q))) + 0.5 * bn * float(np.sum(m * (w[1:, None] ** 2) * Zs[1:] ** 2))
        gq = bn * G(q)                                            # (n, D)
        gZ = C.T @ gq
        gZ[1:] += bn * m * (w[1:, None] ** 2) * Zs[1:]
        return f, np.concatenate([math.sqrt(n) * (gZ[0] @ E), gZ[1:].ravel()])

    def local_gaussian(Zstart, xi):
        """Constrained minimum of the ring-polymer potential on the plane xi and the inverse Hessian there
        (eigenvalues floored at the harmonic ring-polymer ones), used as the proposal covariance."""
        v0 = pack(Zstart)
        r = _min(lambda v: neg_logpi_grad(v, xi), v0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
        v = r.x
        dim = len(v)
        Hn = np.zeros((dim, dim))
        h = 1e-4
        for i in range(dim):
            e = np.zeros(dim)
            e[i] = h
            Hn[:, i] = (neg_logpi_grad(v + e, xi)[1] - neg_logpi_grad(v - e, xi)[1]) / (2 * h)
        Hn = 0.5 * (Hn + Hn.T)
        ev, U = np.linalg.eigh(Hn)
        floor = np.concatenate([beta * np.maximum(wK, 1e-6), np.tile(bn * m, n - 1) * np.repeat(w[1:] ** 2, D)])
        ev = np.maximum(ev, 0.2 * np.min(floor))
        return unpack(v), U * (1.0 / np.sqrt(ev))                   # (minimum, Cholesky-like factor of covariance)
    Zmin, Lfac = local_gaussian(np.zeros((n, D)) + np.concatenate([[(E @ uR) * math.sqrt(n)],
                                                                    np.zeros((n - 1, D))]), xi_reactant)
    Z = np.repeat(Zmin[None], chains, axis=0) + np.array([unpack(Lfac @ rng.standard_normal(Lfac.shape[1]))
                                                          for _ in range(chains)]) * 0.5
    nwin = 41
    xs = xi_reactant * (1 - np.sin(0.5 * math.pi * np.linspace(0, 1, nwin)))   # denser near the plane xi = 0
    if xi_end > 0:
        # windows past the saddle: the dividing plane goes to the maximum of the centroid free energy (the
        # RPMD-QTST optimum), which below the crossover need not be the plane through the saddle point
        xs = np.concatenate([xs, np.linspace(0.0, xi_end, 16)[1:]])
    Zsave = []
    lp, q = log_pi(Z, xs[0])
    fmeans, ferrs, rho_pcn = [], [], 0.3
    sm = np.sqrt(m)
    ew = (nvec / sm) / np.linalg.norm(nvec / sm)                 # reaction direction, mass-weighted unit vector
    kl = np.argsort(w)[1:1 + min(n - 1, 8)] if n > 1 else np.array([], int)   # lowest internal modes
    sd_low = 1.0 / np.sqrt(bn * w[kl] ** 2) if n > 1 else None
    rho_s = 0.5
    for wi, xi in enumerate(xs):
        if wi:
            # follow the constrained minimum: start from the lowest-energy chain, re-centre the chains by the shift
            lp, q = log_pi(Z, xi)
            best = Z[int(np.argmax(lp))]
            Zmin_new, Lfac = local_gaussian(best, xi)
            Z = Z + (Zmin_new - Zmin)[None]
            Zmin = Zmin_new
            lp, q = log_pi(Z, xi)
        nsweep = max(300, samples // chains)
        vals = []
        nvar = Lfac.shape[1]
        for it in range(nsweep):
            # random-walk Metropolis with the local inverse-Hessian covariance (symmetric proposal) ...
            steps = (rng.standard_normal((chains, nvar)) @ Lfac.T)
            dZ = np.zeros((chains, n, D))
            dZ[:, 0, :] = (steps[:, :D - 1] @ E.T) * math.sqrt(n)
            dZ[:, 1:, :] = steps[:, D - 1:].reshape(chains, n - 1, D)
            prop = Z + rho_pcn * dZ
            lpn, qn = log_pi(prop, xi)
            ok = np.log(rng.random(chains)) < lpn - lp
            Z[ok], lp[ok], q[ok] = prop[ok], lpn[ok], qn[ok]
            if n > 1:
                # prior-preserving refresh of the low internal modes along the reaction direction (mass-weighted):
                # Q_k.e <- sqrt(1 - r^2) Q_k.e + r N(0, 1/(beta_n w_k^2)), accepted with exp(-beta_n d sum V);
                # it lets the polymer stretch across and contract off the barrier, which local steps cannot do
                Qw = Z[:, kl, :] * sm[None, None, :]                    # mass-weighted low modes
                cpar = Qw @ ew                                           # (chains, nlow)
                newc = math.sqrt(1 - rho_s ** 2) * cpar + rho_s * rng.standard_normal(cpar.shape) * sd_low
                prop = Z.copy()
                prop[:, kl, :] += ((newc - cpar)[..., None] * ew[None, None, :]) / sm[None, None, :]
                lpn, qn = log_pi(prop, xi)
                # log_pi contains the springs; the refresh preserves them, so remove their change from the ratio
                dspr = -0.5 * bn * np.sum((w[kl] ** 2)[None, :] * (newc ** 2 - cpar ** 2), axis=1)
                ok2 = np.log(rng.random(chains)) < (lpn - lp) - dspr
                Z[ok2], lp[ok2], q[ok2] = prop[ok2], lpn[ok2], qn[ok2]
                a2 = ok2.mean()
                if it < nsweep // 3:
                    rho_s = float(np.clip(rho_s * (1.1 if a2 > 0.3 else 0.85), 0.01, 1.0))
            if it % 5 == 4 and n > 1:
                # exact cyclic relabelling of the beads (ring rotation: centroid and energy unchanged)
                sh = rng.integers(1, n, chains)
                qb = np.einsum("jk,tkd->tjd", C, Z)
                qb = np.stack([np.roll(qb[t], sh[t], axis=0) for t in range(chains)])
                Z = np.einsum("jk,tjd->tkd", C, qb)
                lp, q = log_pi(Z, xi)
            a = ok.mean()
            if it < nsweep // 3:
                rho_pcn = float(np.clip(rho_pcn * (1.1 if a > 0.3 else 0.85), 0.005, 2.0))
            else:
                vals.append(float(mean_force(q).mean()))
        vals = np.array(vals)
        nb_ = max(4, len(vals) // 20)
        blk = vals[: len(vals) // nb_ * nb_].reshape(nb_, -1).mean(axis=1)
        fmeans.append(float(vals.mean()))
        ferrs.append(float(blk.std(ddof=1) / math.sqrt(nb_)))
        Zsave.append(Z.copy())
    fm, fe = np.array(fmeans), np.array(ferrs)
    dxs = np.diff(xs)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (fm[1:] + fm[:-1]) * dxs)])
    cerr = np.concatenate([[0.0], np.sqrt(np.cumsum((0.5 * dxs) ** 2 * (fe[1:] ** 2 + fe[:-1] ** 2)))])
    log_rho_prof = log_rho_R - bn * cum
    if xi_end > 0:
        kstar = int(np.argmin(log_rho_prof))
    else:
        kstar = len(xs) - 1                                     # the plane through the saddle point
    xi_star = float(xs[kstar])
    log_rho = float(log_rho_prof[kstar])
    err_rel = float(bn * cerr[kstar])
    Zfinal = Zsave[kstar]
    X0 = np.zeros((1, n, D))
    X0[0, 0, :] = (x_ts + xi_star * nvec) * math.sqrt(n)
    mu = 1.0 / np.sum(nvec ** 2 / m)
    logK_static = math.log(2 * math.pi) - 0.5 * math.log(2 * math.pi * beta * mu) + log_rho
    kr, hist = 1.0, []
    if dynamics:
        idx = rng.integers(0, len(Zfinal), ntraj)                  # initial ring polymers from the lambda = 1 chains
        Qn = Zfinal[idx] + X0
        wt = np.ones(ntraj)
        P = rng.standard_normal((ntraj, n, D)) * np.sqrt(m / bn)
        xi_dot0 = (P[:, 0, :] / m) @ nvec
        if dt is None:
            dt = min(0.05 * 2 * math.pi / max(w[-1], 1e-12) if n > 1 else 5.0, 5.0)
        nsteps = int(t_end / dt)

        def force(Qn):
            q = np.einsum("jk,tkd->tjd", C, Qn)
            return -np.einsum("jk,tjd->tkd", C, G(q))
        f = force(Qn)
        den = float(np.sum(wt * xi_dot0 * (xi_dot0 > 0)))
        for it in range(nsteps):
            P = P + 0.5 * dt * f
            for d in range(D):
                Qn[:, :, d], P[:, :, d] = _free_step(Qn[:, :, d], P[:, :, d], m[d], w, dt)
            f = force(Qn)
            P = P + 0.5 * dt * f
            if it % 20 == 0 or it == nsteps - 1:
                xi = (Qn[:, 0, :] / math.sqrt(n) - x_ts) @ nvec
                hist.append(float(np.sum(wt * xi_dot0 * (xi > xi_star)) / den))
        kr = hist[-1]
    return {"K": math.exp(logK_static) * kr, "K_static": math.exp(logK_static), "static_rel_error": float(err_rel),
            "recrossing": kr, "recrossing_history": hist, "beads": n, "xi_star": xi_star,
            "profile_xi": xs.tolist(), "profile_log_rho": log_rho_prof.tolist()}


# ------------------------------------------------------------------------------- exact 1D centroid density
def centroid_density_1d_exact(V, mass, T, n, x_c=0.0, L=None, npts=None, kmax=None, nk=None):
    """Exact centroid density rho_c(x_c) of an n-bead ring polymer in one dimension (no sampling):
        rho_c(x_c) = int dx_1..dx_n delta(xbar - x_c) prod_j K(x_j, x_j+1) exp(-beta_n V(x_j)),
    K the free propagator of imaginary time beta_n (so a free particle gives sqrt(m / (2 pi beta)) per unit length).
    The delta function is written as (1/2 pi) int dk exp(ik(xbar - x_c)); for each k the ring is the trace of the
    n-th power of a symmetrized transfer matrix on a grid (eigenvalues). The free-particle part, whose transform is
    concentrated at k = 0, is subtracted analytically: rho_c(x_c) = sqrt(m / 2 pi beta) + (1/2pi) int dk e^{-ik x_c}
    [Tr M_V(k)^n - Tr M_0(k)^n], valid when V -> 0 well inside the box [-L, L].
    Limit: the result is a small difference of O(sqrt(m / 2 pi beta)) numbers, so in double precision it is
    reliable only while rho_c(x_c) / sqrt(m / 2 pi beta) >~ 1e-11 (e.g. the 0.02 Eh barrier of the tests at 300 K,
    not at 200 K): it checks samplers at high temperature, not below the crossover."""
    beta = 1.0 / (KB_AU * T)
    bn = beta / n
    if n == 1:
        return math.sqrt(mass / (2 * math.pi * beta)) * math.exp(-beta * float(V(x_c))), {"classical": True}
    sig = math.sqrt(bn / mass)                                 # width of one spring
    if L is None:
        L = 8.0
    if npts is None:
        npts = int(2 * L / (sig / 4)) + 1
    x = np.linspace(-L, L, npts)
    dx = x[1] - x[0]
    K = math.sqrt(mass / (2 * math.pi * bn)) * np.exp(-mass * (x[:, None] - x[None, :]) ** 2 / (2 * bn)) * dx
    Vx = np.asarray([float(V(xx)) for xx in x])
    if kmax is None:
        kmax = 12.0 / max(sig, 0.05) if n > 1 else 60.0
        kmax = min(kmax, 400.0)
    if nk is None:
        nk = 401
    ks = np.linspace(-kmax, kmax, nk)          # uniform trapezoid: spectrally accurate for this smooth, decaying integrand
    def tr(k, Vv):
        h = np.exp(-0.5 * bn * Vv + 0.5j * k * x / n)
        M = h[:, None] * K * h[None, :]
        return np.trace(np.linalg.matrix_power(M, n))
    vals = np.array([(tr(k, Vx) - tr(k, np.zeros_like(Vx))) * np.exp(-1j * k * x_c) for k in ks])
    delta = float(np.real(np.trapezoid(vals, ks)) / (2 * math.pi))
    return math.sqrt(mass / (2 * math.pi * beta)) + delta, {"L": L, "npts": npts, "kmax": kmax, "nk": nk,
                                                            "edge": float(abs(vals[0]) + abs(vals[-1]))}


# ------------------------------------------------------------- low-temperature RPMD in 1D (no importance weights)
def _pcn_chain(V, q0, mass, T, n, sweeps, burn=500, seed=1, step=0.5, thin=1):
    """Fixed-centroid ring-polymer configurations (sweeps // thin, n) from preconditioned Crank-Nicolson moves of
    the internal normal modes, Q' = sqrt(1 - s^2) Q + s xi sd: the free ring polymer is invariant under them, so
    the Metropolis acceptance involves only the potential and does not fall with the number of beads. The step s
    is adapted during the burn-in to about 40 % acceptance."""
    beta = 1.0 / (KB_AU * T)
    bn = beta / n
    rng = np.random.default_rng(seed)
    C = _modes(n)
    w = _omegas(n, bn)
    sd = 1.0 / np.sqrt(bn * mass * w[1:] ** 2)
    Q = rng.standard_normal(n - 1) * sd
    x = q0 + C[:, 1:] @ Q
    e = float(np.sum(V(x)))
    s, acc, tot, out = step, 0, 0, []
    for it in range(sweeps + burn):
        Qn = math.sqrt(1 - s * s) * Q + s * rng.standard_normal(n - 1) * sd
        xn = q0 + C[:, 1:] @ Qn
        en = float(np.sum(V(xn)))
        if en <= e or rng.random() < math.exp(-bn * (en - e)):
            Q, x, e = Qn, xn, en
            acc += 1
        tot += 1
        if it < burn and it % 50 == 49:
            s = float(np.clip(s * (1.3 if acc / tot > 0.4 else 0.75), 1e-3, 1.0))
            acc = tot = 0
        if it >= burn and (it - burn) % thin == 0:
            out.append(x.copy())
    return np.array(out)


def static_factor_1d_meanforce(V, dV, mass, T, n, x_far, x_c=0.0, nq=24, sweeps=4000, burn=500, seed=1, replicas=3):
    """log of the RPMD static factor rho_c(x_c) / rho_c(x_far) by thermodynamic integration of the centroid mean
    force, F(qbar) = -<(1/n) sum_j V'(q_j)>_qbar, from x_far (reactant side, where the polymer is free) to x_c with
    Gauss-Legendre points; each mean force from a _pcn_chain at fixed centroid. No importance weights enter, so it
    holds below the crossover temperature, where exp(-beta_n sum V) reweighting of free polymers fails. Returns
    (log factor, standard error over `replicas` independent seeds)."""
    beta = 1.0 / (KB_AU * T)
    gx, gw = np.polynomial.legendre.leggauss(nq)
    qs = 0.5 * (x_c - x_far) * gx + 0.5 * (x_c + x_far)
    ws = 0.5 * (x_c - x_far) * gw
    res = []
    for r in range(replicas):
        W = 0.0
        for j, (q0, wq) in enumerate(zip(qs, ws)):
            xs = _pcn_chain(V, q0, mass, T, n, sweeps, burn, seed=seed + 1000 * r + j)
            W += wq * float(np.mean(dV(xs)))                     # dW/dq = <(1/n) sum V'> = -F
        res.append(-beta * W)
    res = np.array(res)
    return float(res.mean()), (float(res.std(ddof=1) / math.sqrt(len(res))) if len(res) > 1 else float("nan"))


def recrossing_mc(V, dV, qstar, mass, T, n, ntraj=1000, t_end=None, dt=None, seed=2, thin=20, burn=1000):
    """Transmission factor of ring-polymer trajectories started at the centroid dividing surface, with the
    internal modes drawn from the fixed-centroid distribution by _pcn_chain (thinned) instead of reweighted free
    polymers: valid at low temperature. Momenta thermal at beta_n; flux-weighted side function at t_end."""
    beta = 1 / (KB_AU * T)
    bn = beta / n
    rng = np.random.default_rng(seed)
    C = _modes(n)
    w = _omegas(n, bn)
    xs = _pcn_chain(V, qstar, mass, T, n, ntraj * thin, burn, seed=seed, thin=thin)[:ntraj]
    Q = xs @ C                                        # normal-mode coordinates (C orthogonal)
    P = rng.standard_normal((len(Q), n)) * math.sqrt(mass / bn)
    pc0 = P[:, 0]
    if dt is None:
        dt = min(0.05 * (2 * math.pi / max(w[-1], 1e-12)), 5.0)
    t_end = t_end or 4000.0
    nsteps = int(t_end / dt)
    F = lambda Q: -(dV(Q @ C.T)) @ C                   # noqa: E731
    f = F(Q)
    hist = []
    for it in range(nsteps):
        P = P + 0.5 * dt * f
        Q, P = _free_step(Q, P, mass, w, dt)
        f = F(Q)
        P = P + 0.5 * dt * f
        if it % 20 == 0 or it == nsteps - 1:
            side = (Q[:, 0] / math.sqrt(n) > qstar).astype(float)
            hist.append(float(np.sum(pc0 * side) / np.sum(pc0 * (pc0 > 0))))
    return hist[-1], hist


def free_energy_profile_1d(V, dV, mass, T, n, x_far, x_end, npts=61, sweeps=3000, burn=500, seed=1, replicas=3):
    """Centroid free-energy profile W(q) - W(x_far) on a uniform grid from x_far to x_end by cumulative
    integration (trapezoid) of the mean force from _pcn_chain samples; mean and standard error over replicas."""
    qs = np.linspace(x_far, x_end, npts)
    prof = []
    for r in range(replicas):
        mf = np.array([float(np.mean(dV(_pcn_chain(V, q, mass, T, n, sweeps, burn, seed=seed + 1000 * r + j))))
                       for j, q in enumerate(qs)])
        Wq = np.concatenate([[0.0], np.cumsum(0.5 * (mf[1:] + mf[:-1]) * np.diff(qs))])
        prof.append(Wq)
    prof = np.array(prof)
    return qs, prof.mean(axis=0), (prof.std(axis=0, ddof=1) / math.sqrt(replicas) if replicas > 1 else 0 * qs)


def kappa_rpmd_lowT(V, dV, qstar, Vtop, mass, T, n, x_far, nq=24, sweeps=4000, ntraj=1000, t_end=None, seed=1,
                    replicas=3, x_end=None, npts=61):
    """RPMD transmission coefficient relative to classical TST over the top Vtop (V(x_far) = 0 on the reactant
    side), from the mean-force static factor and the MC-started recrossing factor (Craig & Manolopoulos,
    J. Chem. Phys. 123, 034102 (2005), Eqs. 46-48). qstar="auto": the dividing surface at the maximum of the
    centroid free-energy profile on [x_far, x_end] (the RPMD-QTST optimum), where the recrossing factor is closest
    to one and its flux estimator least noisy; the RPMD rate itself does not depend on the choice."""
    beta = 1.0 / (KB_AU * T)
    info = {}
    if isinstance(qstar, str) and qstar == "auto":
        qs, Wq, We = free_energy_profile_1d(V, dV, mass, T, n, x_far, x_end, npts, sweeps, seed=seed,
                                            replicas=replicas)
        k = int(np.argmax(Wq))
        if 0 < k < len(qs) - 1:                                    # parabolic refinement of the maximum
            y0, y1, y2 = Wq[k - 1], Wq[k], Wq[k + 1]
            h = qs[1] - qs[0]
            den = y0 - 2 * y1 + y2
            dq = 0.5 * h * (y0 - y2) / den if den != 0 else 0.0
            qstar = float(qs[k] + dq)
        else:
            qstar = float(qs[k])
        info = {"profile_q": qs.tolist(), "profile_W": Wq.tolist(), "profile_W_error": We.tolist()}
    lf, lerr = static_factor_1d_meanforce(V, dV, mass, T, n, x_far, qstar, nq, sweeps, seed=seed, replicas=replicas)
    static = math.exp(lf + beta * Vtop)
    kr, _ = recrossing_mc(V, dV, qstar, mass, T, n, ntraj, t_end=t_end, seed=seed + 7)
    return {"kappa": static * kr, "static": static, "static_rel_error": lerr, "recrossing": kr, "beads": n,
            "qstar": qstar, **info}


# ------------------------------------------------ low-temperature RPMD in D dimensions (pCN chains, as in 1D)
def _pcn_chains_nd(V, G, plane_point, nvec, E, masses, T, n, kdiag, chains, sweeps, burn, rng, state=None):
    """Fixed-centroid ring polymers in D dimensions with the centroid on the plane through plane_point normal to
    nvec (transverse centroid coordinates u along the columns of E). Internal normal modes: preconditioned
    Crank-Nicolson moves with the Gaussian prior of the free ring polymer plus the diagonal curvatures kdiag
    (invariant under the move; the Metropolis ratio contains only V minus that harmonic part). Transverse centroid:
    random-walk Metropolis. Returns (state, samples of the mean force sum_j n.grad V(q_j) / n, final positions)."""
    beta = 1.0 / (KB_AU * T)
    bn = beta / n
    m = np.asarray(masses, float)
    D = len(m)
    C = _modes(n)
    w = _omegas(n, bn)
    var = 1.0 / (bn * (m[None, :] * w[1:, None] ** 2 + np.maximum(kdiag, 0.0)[None, :]))      # (n-1, D)
    sd = np.sqrt(var)
    if state is None:
        Q = rng.standard_normal((chains, n - 1, D)) * sd
        u = np.zeros((chains, D - 1))
        s, su = 0.3, 0.05
    else:
        Q, u, s, su = state

    def pos(Q, u):
        return plane_point[None, None, :] + (u @ E.T)[:, None, :] + np.einsum("jk,tkd->tjd", C[:, 1:], Q)

    def phi(Q, x):
        return bn * np.sum(V(x), axis=1) - 0.5 * bn * np.sum(np.maximum(kdiag, 0.0)[None, None, :] * Q ** 2, axis=(1, 2))
    x = pos(Q, u)
    ph = phi(Q, x)
    mf = []
    for it in range(sweeps + burn):
        Qn = math.sqrt(1 - s * s) * Q + s * rng.standard_normal(Q.shape) * sd
        xn = pos(Qn, u)
        pn = phi(Qn, xn)
        ok = np.log(rng.random(chains)) < ph - pn
        Q[ok], x[ok], ph[ok] = Qn[ok], xn[ok], pn[ok]
        a1 = ok.mean()
        un = u + su * rng.standard_normal(u.shape)
        xn = pos(Q, un)
        pn = phi(Q, xn)
        ok2 = np.log(rng.random(chains)) < ph - pn
        u[ok2], x[ok2], ph[ok2] = un[ok2], xn[ok2], pn[ok2]
        if it < burn:
            s = float(np.clip(s * (1.05 if a1 > 0.35 else 0.93), 1e-3, 1.0))
            su = float(np.clip(su * (1.05 if ok2.mean() > 0.35 else 0.93), 1e-4, 5.0))
        else:
            mf.append(np.mean(G(x) @ nvec, axis=1))                  # (chains,) (1/n) sum_j n.grad V
    return (Q, u, s, su), np.array(mf), x


def rpmd_rate_nd_lowT(V, G, x_ts, normal, masses, T, n, xi_reactant, xi_end=0.0, hess_ts=None, npts=41, chains=64,
                      sweeps=1500, burn=400, ntraj=1000, t_end=3000.0, dt=None, seed=1, replicas=3):
    """RPMD rate numerator K = 2 pi hbar k Q_r (as rpmd_rate_nd) below the crossover temperature: the centroid free
    energy along parallel planes n.(q_c - x_ts) = xi by thermodynamic integration of the mean force from the
    reactant valley (harmonic there: analytic rho_c), every plane sampled by _pcn_chains_nd (the chains follow the
    planes); dividing plane at the maximum of the free energy on [xi_reactant, xi_end]; recrossing from the chains
    on that plane. replicas: independent seeds, error = spread of ln K_static."""
    m = np.asarray(masses, float)
    D = len(m)
    nvec = np.asarray(normal, float)
    nvec = nvec / np.linalg.norm(nvec)
    x_ts = np.asarray(x_ts, float)
    beta = 1.0 / (KB_AU * T)
    bn = beta / n
    Qf, _ = np.linalg.qr(np.column_stack([nvec, np.eye(D)]))
    E = Qf[:, 1:D]
    h = 1e-4
    if hess_ts is None:
        hess_ts = np.array([[(V(x_ts + h * (np.eye(D)[i] + np.eye(D)[j])) - V(x_ts + h * (np.eye(D)[i] - np.eye(D)[j]))
                              - V(x_ts - h * (np.eye(D)[i] - np.eye(D)[j])) + V(x_ts - h * (np.eye(D)[i] + np.eye(D)[j])))
                             / (4 * h * h) for j in range(D)] for i in range(D)])
    kdiag = np.diag(np.asarray(hess_ts, float)).copy()
    kdiag = kdiag - (kdiag @ (nvec ** 2)) * nvec ** 2                 # no curvature along the reaction direction
    from scipy.optimize import minimize as _min
    uR = _min(lambda uu: float(V(x_ts + xi_reactant * nvec + E @ uu)), _scan_start(V, x_ts + xi_reactant * nvec, E),
              method="BFGS").x
    xR = x_ts + xi_reactant * nvec + E @ uR
    Hx = np.array([[(V(xR + h * (E[:, a] + E[:, b])) - V(xR + h * (E[:, a] - E[:, b]))
                     - V(xR - h * (E[:, a] - E[:, b])) + V(xR - h * (E[:, a] + E[:, b]))) / (4 * h * h)
                    for b in range(D - 1)] for a in range(D - 1)])
    wR, UR = np.linalg.eigh(Hx)
    HpR = _full_hessian(V, xR, D)            # internal modes: full Hessian (see rpmd_rate_nd, log_rho_harmonic)
    C = _modes(n)
    w = _omegas(n, bn)
    log_rho_R = 0.5 * np.sum(np.log(m / (2 * math.pi * beta))) - beta * float(V(xR))
    log_rho_R += 0.5 * (D - 1) * math.log(2 * math.pi / beta) - 0.5 * float(np.sum(np.log(wR)))
    for kk in range(1, n):
        A0 = bn * np.diag(m) * w[kk] ** 2
        log_rho_R += 0.5 * (np.linalg.slogdet(A0)[1] - np.linalg.slogdet(A0 + bn * HpR)[1])
    xs = np.linspace(xi_reactant, xi_end, npts)
    mu = 1.0 / np.sum(nvec ** 2 / m)
    runs = []
    for r in range(replicas):
        rng = np.random.default_rng(seed + 1000 * r)
        state, fm, xsave = None, [], []
        u0 = uR.copy()
        for xi in xs:
            # plane point: the constrained valley minimum, followed from plane to plane
            u0 = _min(lambda uu: float(V(x_ts + xi * nvec + E @ uu)), u0, method="BFGS").x
            pp = x_ts + xi * nvec + E @ u0
            if state is not None:
                state = (state[0], np.zeros_like(state[1]), state[2], state[3])
            state, f, x = _pcn_chains_nd(V, G, pp, nvec, E, m, T, n, kdiag, chains, sweeps, burn, rng, state)
            fm.append(float(f.mean()))
            xsave.append(x.copy())
        fm = np.array(fm)
        from scipy.interpolate import CubicSpline
        anti = CubicSpline(xs, fm).antiderivative()            # the mean force varies fast near the barrier
        cum = anti(xs) - anti(xs[0])
        log_rho = log_rho_R - beta * cum
        k = int(np.argmin(log_rho))
        runs.append({"log_rho": log_rho, "k": k, "x": xsave[k]})
    lK = np.array([math.log(2 * math.pi) - 0.5 * math.log(2 * math.pi * beta * mu) + rr["log_rho"][rr["k"]] for rr in runs])
    kst = int(round(np.mean([rr["k"] for rr in runs])))
    xi_star = float(xs[kst])
    # recrossing from the chains of the replicas on the dividing plane (one MC configuration per chain, re-used)
    rng = np.random.default_rng(seed + 77)
    pool = np.concatenate([rr["x"] for rr in runs]) if all(rr["k"] == kst for rr in runs) else runs[0]["x"]
    idx = rng.integers(0, len(pool), ntraj)
    Qn = np.einsum("jk,tjd->tkd", C, pool[idx])
    P = rng.standard_normal((ntraj, n, D)) * np.sqrt(m / bn)
    xi_dot0 = (P[:, 0, :] / m) @ nvec
    if dt is None:
        dt = min(0.05 * 2 * math.pi / max(w[-1], 1e-12), 5.0)
    nsteps = int(t_end / dt)

    def force(Qn):
        q = np.einsum("jk,tkd->tjd", C, Qn)
        return -np.einsum("jk,tjd->tkd", C, G(q))
    f = force(Qn)
    den = float(np.sum(xi_dot0 * (xi_dot0 > 0)))
    plane0 = float(x_ts @ nvec) + xi_star
    for it in range(nsteps):
        P = P + 0.5 * dt * f
        for d in range(D):
            Qn[:, :, d], P[:, :, d] = _free_step(Qn[:, :, d], P[:, :, d], m[d], w, dt)
        f = force(Qn)
        P = P + 0.5 * dt * f
    side = ((Qn[:, 0, :] / math.sqrt(n)) @ nvec > plane0).astype(float)
    kr = float(np.sum(xi_dot0 * side) / den)
    Ks = float(np.exp(lK.mean()))
    return {"K": Ks * kr, "K_static": Ks, "static_rel_error": float(lK.std(ddof=1) / math.sqrt(len(lK))) if len(lK) > 1 else float("nan"),
            "recrossing": kr, "xi_star": xi_star, "beads": n, "profile_xi": xs.tolist(),
            "profile_log_rho": np.mean([rr["log_rho"] for rr in runs], axis=0).tolist()}
