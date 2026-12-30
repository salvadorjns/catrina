"""Exact cumulative reaction probability N(E) and thermal rate numerator for two-dimensional collinear models.

-1/(2m) (d2/dx2 + d2/dy2) psi + V(x, y) psi = E psi, with V separable at both ends (x -> -inf, +inf): reactant and
product channels are the eigenfunctions of -1/(2m) d2/dy2 + V(x_end, y). In a sinc-DVR basis in y (Colbert &
Miller, J. Chem. Phys. 96, 1982 (1992)) the equation is psi'' = Q(x) psi with Q = 2m (T_y + V(x) - E); it is
discretized in x by Numerov's method in the variable F_j = (1 - h^2 Q_j / 12) psi_j, which gives the block
three-term recursion F_{j+1} - W_j F_j + F_{j-1} = 0, W_j = (2 + 5 h^2 Q_j / 6) (1 - h^2 Q_j / 12)^-1. At both
ends the exact discrete plane waves of the channels (z^j, z + 1/z = w) close the system: incoming plus reflected
waves on the left, outgoing waves only on the right (closed channels decaying). The block-tridiagonal system is
solved by block elimination for all incoming channels at once. The discrete flux Im(F_j^+ F_{j+1}) is conserved
exactly by the recursion, so T_nm = |t_nm|^2 sin(theta_n) / sin(theta_m) and the unitarity sum_n (T_nm + R_nm)
= 1 is a check of the solution, not an assumption. Errors are O(h^4) (Numerov) and exponentially small in the DVR.

Thermal: 2 pi hbar k(T) Q_r = integral N(E) exp(-beta E) dE (Miller, J. Chem. Phys. 62, 1899 (1975)), independent
of how Q_r is normalized; CATRINA compares SCT, the instanton and RPMD with this numerator.
"""
from __future__ import annotations

import numpy as np


def sinc_dvr_kinetic(n, dy, mass):
    i = np.arange(n)
    d = i[:, None] - i[None, :]
    T = np.where(d == 0, np.pi ** 2 / 3, 2.0 * (-1.0) ** d / np.where(d == 0, 1, d) ** 2)
    return T / (2 * mass * dy * dy)


def _channels(Q, h):
    """Eigen-decomposition of the asymptotic Q and the discrete Numerov roots z (|z| = 1 open)."""
    q, U = np.linalg.eigh(Q)
    w = (2 + 5 * h * h * q / 6) / (1 - h * h * q / 12)
    openc = np.abs(w) < 2
    theta = np.where(openc, np.arccos(np.clip(w / 2, -1, 1)), 0.0)
    # closed: real root with |z| < 1 (decays to the right)
    zc = np.where(openc, 0.0, (w - np.sign(w) * np.sqrt(np.maximum(w * w - 4, 0))) / 2)
    return q, U, openc, theta, zc


class CRP2D:
    def __init__(self, V, mass, x, y):
        """V(X, Y) vectorized; x: uniform grid (both ends in the separable asymptotic regions); y: uniform grid."""
        self.V, self.m = V, float(mass)
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        self.h = self.x[1] - self.x[0]
        self.Ty = sinc_dvr_kinetic(len(self.y), self.y[1] - self.y[0], self.m)
        X, Y = np.meshgrid(self.x, self.y, indexing="ij")
        self.Vg = V(X, Y)                                          # (nx, ny)
        ev_l = np.linalg.eigvalsh(self.Ty + np.diag(self.Vg[0]))
        ev_r = np.linalg.eigvalsh(self.Ty + np.diag(self.Vg[-1]))
        self.thresholds = (ev_l, ev_r)

    def probabilities(self, E):
        """Transmission matrix T[n_right, m_left] over open channels, reflection R, and N(E)."""
        m, h = self.m, self.h
        ny = len(self.y)
        I = np.eye(ny)
        nx = len(self.x)
        Qs = [2 * m * (self.Ty + np.diag(self.Vg[j]) - E * I) for j in range(nx)]
        W = []
        for Q in Qs:
            W.append((2 * I + 5 * h * h * Q / 6) @ np.linalg.inv(I - h * h * Q / 12))
        qL, UL, oL, thL, zcL = _channels(Qs[0], h)
        qR, UR, oR, thR, zcR = _channels(Qs[-1], h)
        if not oL.any():
            return np.zeros((0, 0)), np.zeros((0, 0)), 0.0
        # left: reflected waves z_L = e^{-i theta} (open), closed: |z| > 1 (decays to the left) -> 1/zc
        zL = np.where(oL, np.exp(-1j * thL), 1.0 / np.where(oL, 1.0, zcL))
        AL = (UL * (1.0 / zL)) @ UL.T                              # F_{-1} = AL F_0 + incoming part
        zR = np.where(oR, np.exp(1j * thR), zcR)
        AR = (UR * zR) @ UR.T                                       # F_{N+1} = AR F_N
        mi = np.flatnonzero(oL)
        # incoming: F_j = U e^{i theta j} c -> contributes U (e^{-i theta} - 1/zL) c to F_{-1}
        rhs0 = -(UL[:, mi] * (np.exp(-1j * thL[mi]) - 1.0 / zL[mi]))
        # block elimination: D_j F_j + F_{j+1} = b_j (after eliminating F_{j-1})
        D = AL - W[0]
        b = rhs0.astype(complex)
        Ds, bs = [], []
        for j in range(1, nx):
            Di = np.linalg.inv(D)
            Ds.append(Di)
            bs.append(b)
            # row j: F_{j-1} - W_j F_j + F_{j+1} = 0, F_{j-1} = Di (b - F_j)
            D = -W[j] - Di
            b = -Di @ b
        D = D + AR
        F = np.linalg.solve(D, b)                                   # F_N
        FN = F
        # back substitution to F_0 for the reflection
        for j in range(nx - 2, -1, -1):
            F = Ds[j] @ (bs[j] - F)
        F0 = F
        t = UR.T @ FN                                               # outgoing amplitudes (|z| = 1: no phase)
        r = UL.T @ F0 - np.eye(ny)[:, mi]                           # F_0 = U (c + r)
        oRi = np.flatnonzero(oR)
        T = np.abs(t[oRi]) ** 2 * (np.sin(thR[oRi])[:, None] / np.sin(thL[mi])[None, :])
        R = np.abs(r[mi]) ** 2 * (np.sin(thL[mi])[:, None] / np.sin(thL[mi])[None, :])
        return T, R, float(T.sum())

    def N(self, energies):
        return np.array([self.probabilities(E)[2] for E in energies])

    def thermal_numerator(self, T_list, emax, ne=400, kb=3.166811563e-6):
        """K(T) = integral N(E) exp(-beta E) dE from the lowest asymptotic threshold to emax (trapezoid on a grid
        refined near the threshold), with N on that grid returned too."""
        e0 = max(self.thresholds[0][0], self.thresholds[1][0])
        E = e0 + (emax - e0) * np.linspace(0, 1, ne) ** 1.5 + 1e-9
        Nv = self.N(E)
        out = {}
        for T in T_list:
            beta = 1 / (kb * T)
            f = Nv * np.exp(-beta * (E - e0))
            out[float(T)] = float(np.trapezoid(f, E) * np.exp(-beta * e0))
        return out, E, Nv


# ------------------------------------------------------------------------------- a curved-path model
def curved_channel_model(c, b=1.0, k=0.6, V0=0.02, a=0.6):
    """V = V0 sech^2(x/a) + k/2 (y - c b^2 tanh^2(x/b))^2: an Eckart-like barrier along a valley whose centre
    bends with curvature 2c at the saddle point and levels off at y = c b^2 (bounded shift), so both asymptotic
    regions are separable and the exact CRP is well defined. Returns (Vgrid(X, Y), Vq(q[..., 2]), Gq, Hq)."""
    def Vgrid(X, Y):
        return V0 / np.cosh(X / a) ** 2 + 0.5 * k * (Y - c * b * b * np.tanh(X / b) ** 2) ** 2

    def Vq(q):
        q = np.asarray(q, float)
        return Vgrid(q[..., 0], q[..., 1])

    def Gq(q):
        q = np.asarray(q, float)
        x, y = q[..., 0], q[..., 1]
        th = np.tanh(x / b)
        yv = c * b * b * th ** 2
        dyv = 2 * c * b * th * (1 - th ** 2)
        u = y - yv
        dVb = -2 * V0 / np.cosh(x / a) ** 2 * np.tanh(x / a) / a
        return np.stack([dVb - k * u * dyv, k * u], axis=-1)

    def Hq(q, h=1e-5):
        q = np.asarray(q, float)
        out = np.zeros((2, 2))
        for i in range(2):
            e = np.zeros(2)
            e[i] = h
            out[:, i] = (Gq(q + e) - Gq(q - e)) / (2 * h)
        return 0.5 * (out + out.T)
    return Vgrid, Vq, Gq, Hq


def mep_points(Vq, Gq, Hq, mass, ds=0.0005, smax=2.0, every=20):
    """MEP (RK4 on the steepest descent in Cartesian coordinates with equal masses) and the points that
    catrina.vtst.tunnelling_kappa takes: s, V, omega_au of the transverse mode, curvature kappa_m."""
    out = [np.zeros(2)]
    for sign in (1, -1):
        q = np.array([sign * 1e-5, 0.0])
        pts = []

        def f(q):
            g = Gq(q)
            return -g / np.linalg.norm(g)
        for _ in range(int(smax / ds)):
            if np.linalg.norm(Gq(q)) < 1e-12:
                break
            k1 = f(q); k2 = f(q + ds / 2 * k1); k3 = f(q + ds / 2 * k2); k4 = f(q + ds * k3)
            q = q + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            pts.append(q.copy())
        out = (out + pts) if sign == 1 else (pts[::-1] + out)
    P = np.array(out)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    s -= s[np.argmin(np.linalg.norm(P, axis=1))]
    res = []
    for j in range(0, len(s), every):
        F, g = Hq(P[j]), Gq(P[j])
        nrm = np.linalg.norm(g)
        if nrm > 1e-10:
            t = g / nrm
            L = np.array([-t[1], t[0]])
            km = [-(L @ F @ g) / (g @ g)]
            w2 = L @ F @ L
        else:
            km, w2 = None, np.linalg.eigvalsh(F)[1]
        # s in amu^1/2 bohr as tunnelling_kappa expects (mass-scaled to 1 amu): equal masses -> s_phys sqrt(m/amu)
        res.append({"s": float(s[j]), "V": float(Vq(P[j])), "omega_au": [float(np.sqrt(w2 / mass))],
                    "kappa_m": km, "gradient_norm": float(nrm), "x": P[j].tolist()})
    return res
