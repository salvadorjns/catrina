"""Relativistic tunnelling and scattering: the one-dimensional Dirac equation for a barrier.

    H = c sigma_x p + sigma_z m c^2 + V(x)        (atomic units; m = particle mass, default electron)

Stationary scattering (transfer_matrix): V(x) is cut into slabs of constant potential; in each slab the
solutions are plane or evanescent waves with c^2 k^2 = (E - V)^2 - m^2 c^4 and spinor (1, c k / (E - V + m c^2));
both components are continuous at every interface (the equation is first order). Transmission and reflection come
from the probability current j = c psi^dagger sigma_x psi. In a slab with E - V < -m c^2 (Klein zone) the wave
belongs to the negative-energy branch: its group velocity c^2 k / (E - V) is opposite to k, which fixes the
outgoing solution. Checks (tests/unit/test_dirac_scattering.py): T + R = 1; the nonrelativistic limit is the
Schroedinger rectangular barrier; Klein's step (T = 4 kappa / (1 + kappa)^2 with the kinematic factor kappa,
Klein, Z. Phys. 53, 157 (1929)) including transmission through a supercritical step; a time-dependent wave
packet (split operator) transmits the momentum average of T.

time_dependent_transmission: split-operator propagation of a positive-energy wave packet (Braun, Su & Grobe,
Phys. Rev. A 59, 604 (1999) for the method)."""
from __future__ import annotations

import numpy as np

C_AU = 137.035999084


def _waves(E, V, m, c):
    """Wave number k (complex) of the right-going (or decaying to the right) solution and its spinor ratio."""
    q = (E - V) ** 2 - (m * c * c) ** 2
    if q >= 0:
        k = np.sqrt(q) / c
        if E - V < 0:                                   # negative-energy branch: group velocity opposite to k
            k = -k
    else:
        k = 1j * np.sqrt(-q) / c                        # evanescent, decaying to the right
    return k


def _spinor(E, V, m, c, k):
    return np.array([1.0 + 0j, c * k / (E - V + m * c * c)])


def transfer_matrix(E, x_edges, V_slabs, m=1.0, c=C_AU, V_left=0.0, V_right=0.0):
    """Transmission and reflection probabilities of a particle with total energy E (including m c^2) incident
    from the left on the slabs V_slabs[i] between x_edges[i] and x_edges[i+1]. Returns (T, R)."""
    x_edges = np.asarray(x_edges, float)
    pots = [V_left] + list(V_slabs) + [V_right]
    # solution in region j: a_j u+(x) + b_j u-(x); u+- = spinor(k) exp(+-...) built from k and -k
    def basis(Vj, x):
        k = _waves(E, Vj, m, c)
        up = _spinor(E, Vj, m, c, k) * np.exp(1j * k * x)
        um = _spinor(E, Vj, m, c, -k) * np.exp(-1j * k * x)
        return np.column_stack([up, um]), k
    M = np.eye(2, dtype=complex)                          # coefficients right of edge = M @ coefficients left
    for j, xe in enumerate(x_edges):
        BL, _ = basis(pots[j], xe)
        BR, _ = basis(pots[j + 1], xe)
        M = np.linalg.solve(BR, BL) @ M
    # left: (1, r); right: (t, 0)  ->  (t, 0) = M (1, r)
    r = -M[1, 0] / M[1, 1]
    t = M[0, 0] + M[0, 1] * r

    def current(Vj, k, amp):
        if abs(np.imag(k)) > 1e-14:
            return 0.0
        s = _spinor(E, Vj, m, c, k) * amp
        return float(np.real(c * 2 * np.real(np.conj(s[0]) * s[1])))
    kL = _waves(E, V_left, m, c)
    kR = _waves(E, V_right, m, c)
    j_in = current(V_left, kL, 1.0)
    j_r = -current(V_left, -kL, r)
    j_t = current(V_right, kR, t)
    return j_t / j_in, j_r / j_in


def rectangular_barrier(E, V0, width, m=1.0, c=C_AU):
    return transfer_matrix(E, [0.0, width], [V0], m, c)


def schroedinger_rectangular(e_kin, V0, width, m=1.0):
    """Exact nonrelativistic transmission of a rectangular barrier (kinetic energy e_kin < or > V0)."""
    k = np.sqrt(2 * m * e_kin + 0j)
    q = np.sqrt(2 * m * (e_kin - V0) + 0j)
    if abs(q) < 1e-14:
        return 1.0 / (1.0 + m * V0 * width * width / 2.0)
    s = np.sin(q * width)
    return float(np.real(1.0 / (1.0 + (k * k - q * q) ** 2 * s * np.conj(s) / (4 * k * k * q * np.conj(q)))))


def klein_step(E, V0, m=1.0, c=C_AU):
    """Klein's transmission of a potential step V0 (analytic): T = 4 kappa / (1 + kappa)^2 with
    kappa = (p_2 / p_1) (E + m c^2) / (E - V0 + m c^2), p = momenta; T = 0 where the wave is evanescent."""
    p1 = np.sqrt((E * E - (m * c * c) ** 2) + 0j) / c
    p2 = np.sqrt(((E - V0) ** 2 - (m * c * c) ** 2) + 0j) / c
    if abs(np.imag(p2)) > 0:
        return 0.0
    kap = float(np.real(p2 / p1 * (E + m * c * c) / (E - V0 + m * c * c)))
    kap = abs(kap)
    return 4 * kap / (1 + kap) ** 2


def time_dependent_transmission(V, x, E0, sigma_k, x0, m=1.0, c=C_AU, t_end=None, dt=None):
    """Split-operator propagation of a positive-energy Gaussian packet (central energy E0 incl. m c^2, momentum
    width sigma_k) on the grid x with potential V(x); returns the probability right of the barrier at t_end."""
    n = len(x)
    dx = x[1] - x[0]
    k = 2 * np.pi * np.fft.fftfreq(n, dx)
    p0 = np.sqrt(E0 * E0 - (m * c * c) ** 2) / c
    phik = np.exp(-(k - p0) ** 2 / (4 * sigma_k ** 2)) * np.exp(-1j * k * x0)
    ek = np.sqrt((c * k) ** 2 + (m * c * c) ** 2)
    # positive-energy free spinors: (E + mc^2, c k) / norm
    u = np.array([ek + m * c * c, c * k]) / np.sqrt(2 * ek * (ek + m * c * c))
    psi = np.fft.ifft(u * phik, axis=1)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2) * dx)
    v_group = c * c * p0 / E0
    t_end = t_end or 1.6 * (abs(x[-1] - x0) * 0.5 + abs(x0)) / v_group
    dt = dt or 0.02 / max(np.max(np.abs(V)), 1e-3 * m * c * c)     # the kinetic step is exact; split error ~ dt V
    nst = int(t_end / dt) + 1
    dt = t_end / nst
    # kinetic propagator exp(-i dt (c sigma_x k + sigma_z m c^2)) in k space (exact 2x2)
    a = ek * dt
    cs, sn = np.cos(a), np.sin(a) / np.where(ek > 0, ek, 1)
    Kxx = cs - 1j * sn * m * c * c
    Kyy = cs + 1j * sn * m * c * c
    Kxy = -1j * sn * c * k
    ph = np.exp(-0.5j * dt * V)
    for _ in range(nst):
        psi = psi * ph
        f = np.fft.fft(psi, axis=1)
        f = np.array([Kxx * f[0] + Kxy * f[1], Kxy * f[0] + Kyy * f[1]])
        psi = np.fft.ifft(f, axis=1) * ph
    nz = np.nonzero(np.abs(V) > 0)[0]
    right = x > (x[nz[-1]] if len(nz) else 0.0)
    return float(np.sum(np.abs(psi[:, right]) ** 2) * dx), float(np.sum(np.abs(psi) ** 2) * dx)
