"""Nonadiabatic dynamics on ab initio potentials and couplings.

The electronic structure: full CI (PySCF, spin-adapted singlets of one spatial symmetry) along the bond of a
diatomic. The nonadiabatic coupling d_12(R) = <psi_1 | d psi_2 / dR> comes from finite differences of the
overlaps of the CI states at R and R +- h, including the overlap of the moving orbitals and atomic basis
(Hammes-Schiffer & Tully, J. Chem. Phys. 101, 4657 (1994)); the states' phases are aligned along the grid.
For two states the curves define a strictly diabatic representation through the mixing angle
theta(R) = -int_R^inf d_12 dR' (Baer, Chem. Phys. Lett. 35, 112 (1975)), equal to the adiabatic one at large R,
in which the exact nuclear wave packet is propagated (split operator, catrina.qdynamics); fewest-switches surface
hopping and Ehrenfest run on the same adiabatic energies and couplings. Agreement of FSSH with the exact
branching on the same ab initio curves is the check; the diabatic matrix must give back the input d_12."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.integrate import cumulative_trapezoid

AMU = 1822.888486209


def _fci_states(symbols, R, basis, nroots, wfnsym):
    from pyscf import fci, gto, scf
    mol = gto.M(atom=f"{symbols[0]} 0 0 0; {symbols[1]} 0 0 {R}", unit="Bohr", basis=basis, verbose=0,
                symmetry=True)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    ci = fci.FCI(mf)
    ci.wfnsym = wfnsym
    ci.nroots = nroots
    ci.conv_tol = 1e-12
    ci = fci.addons.fix_spin_(ci, ss=0)
    e, c = ci.kernel()
    return mol, mf.mo_coeff, np.asarray(e), [np.asarray(x) for x in c]


def _overlap(mol_a, C_a, ca, mol_b, C_b, cb):
    from pyscf import fci, gto
    S = gto.intor_cross("int1e_ovlp", mol_a, mol_b)
    s = C_a.T @ S @ C_b
    norb = C_a.shape[1]
    nelec = mol_a.nelec
    return fci.addons.overlap(ca, cb, norb, nelec, s)


def ab_initio_curves(symbols, basis="6-31g", R=None, wfnsym="A1", h=2e-3, log=None):
    """Two lowest singlet states of one symmetry: E_1(R), E_2(R) and d_12(R) on a grid (bohr, Eh)."""
    log = log or (lambda s: None)
    R = np.linspace(2.0, 16.0, 57) if R is None else np.asarray(R, float)
    E, D = [], []
    ref = None
    for r in R:
        m0, C0, e0, c0 = _fci_states(symbols, r, basis, 2, wfnsym)
        if ref is not None:                                   # phases continuous along the grid
            for k in range(2):
                if _overlap(ref[0], ref[1], ref[2][k], m0, C0, c0[k]) < 0:
                    c0[k] = -c0[k]
        mp, Cp, _, cp = _fci_states(symbols, r + h, basis, 2, wfnsym)
        mm, Cm, _, cm = _fci_states(symbols, r - h, basis, 2, wfnsym)
        for cs, mo, mx in ((cp, Cp, mp), (cm, Cm, mm)):
            for k in range(2):
                if _overlap(m0, C0, c0[k], mx, mo, cs[k]) < 0:
                    cs[k] = -cs[k]
        d12 = (_overlap(m0, C0, c0[0], mp, Cp, cp[1]) - _overlap(m0, C0, c0[0], mm, Cm, cm[1])) / (2 * h)
        E.append(e0)
        D.append(d12)
        ref = (m0, C0, c0)
        log(f"  R = {r:6.3f}  E1 = {e0[0]:.8f}  E2 = {e0[1]:.8f}  d12 = {d12:+.5f}")
    return R, np.array(E), np.array(D)


class CurveModel:
    """Diabatic 2x2 model V(x), dV(x) built from adiabatic ab initio curves and their coupling."""

    def __init__(self, R, E, d12, pad_to=None):
        R, E, d12 = np.asarray(R, float), np.asarray(E, float), np.asarray(d12, float)
        if pad_to and pad_to > R[-1]:                 # asymptotic region: the last values, no coupling
            extra = np.arange(R[-1] + 1.0, pad_to + 1.0, 1.0)
            R = np.r_[R, extra]
            E = np.vstack([E, np.repeat(E[-1:], len(extra), 0)])
            d12 = np.r_[d12, np.zeros(len(extra))]
        self.R = R
        self.E1 = CubicSpline(R, E[:, 0])
        self.E2 = CubicSpline(R, E[:, 1])
        self.d = CubicSpline(R, d12)
        self.d12_input = d12
        th = -cumulative_trapezoid(d12[::-1], R[::-1], initial=0.0)[::-1]   # theta(R) = -int_R^Rmax d12
        self.theta = CubicSpline(R, th)

    def _U(self, x):
        t = self.theta(x)
        c, s = np.cos(t), np.sin(t)
        return c, s

    def V(self, x):
        c, s = self._U(x)
        e1, e2 = self.E1(x), self.E2(x)
        v11 = c * c * e1 + s * s * e2
        v22 = s * s * e1 + c * c * e2
        v12 = c * s * (e1 - e2)
        return np.array([[v11, v12], [v12, v22]])

    def dV(self, x, h=1e-4):
        return (self.V(x + h) - self.V(x - h)) / (2 * h)


def branching(model, mass, x0, k0, x_split, x_lo, x_hi, start_state=0, sigma=None, N=8192, t_end=None,
              ntraj=400, seed=1, dt_fssh=None):
    """Exact (split operator, diabatic) and FSSH/Ehrenfest final populations of the adiabatic states for a packet
    starting on adiabatic state ``start_state`` at x0 with momentum k0; outcomes counted where x > x_split."""
    from catrina import qdynamics as Q
    sigma = sigma or 0.25
    x = np.linspace(x_lo, x_hi, N, endpoint=False)
    dx = x[1] - x[0]
    kg = 2 * np.pi * np.fft.fftfreq(N, dx)
    v = model.V(x)
    lam = np.zeros((2, N))
    Ug = np.zeros((N, 2, 2))
    for i in range(N):
        w, u = np.linalg.eigh(v[:, :, i])
        lam[:, i], Ug[i] = w, u
    vel = k0 / mass
    t_end = t_end or 1.6 * (x_hi - x0) / vel
    dt = 0.05 * mass / max(k0, 1.0) * (dx * 10)
    nsteps = int(t_end / dt) + 1
    dt = t_end / nsteps
    wx, Ux = np.linalg.eigh(model.V(np.array(x0)))
    g = (2 * np.pi * sigma ** 2) ** -0.25 * np.exp(-(x - x0) ** 2 / (4 * sigma ** 2) + 1j * k0 * x)
    psi = np.array([Ux[0, start_state] * g, Ux[1, start_state] * g])
    ph = np.exp(-0.5j * dt * lam)
    kin = np.exp(-0.5j * dt * kg ** 2 / mass)
    edge = 0.08 * (x_hi - x_lo)
    absorb = np.ones(N)
    hi = x > x_hi - edge
    absorb[hi] = np.exp(-((x[hi] - (x_hi - edge)) / edge) ** 2 * dt * 0.0)

    def half_v(p):
        q = np.einsum("nji,jn->in", Ug, p)
        return np.einsum("nij,jn->in", Ug, ph * q)
    for _ in range(nsteps):
        psi = half_v(psi)
        psi = np.fft.ifft(kin * np.fft.fft(psi, axis=1), axis=1)
        psi = half_v(psi)
    mask = x > x_split
    exact = {}
    for st in (0, 1):
        comp = Ug[:, 0, st] * psi[0] + Ug[:, 1, st] * psi[1]          # local adiabatic projection
        exact[st] = float(np.sum(np.abs(comp[mask]) ** 2) * dx)
    exact["norm"] = float(np.sum(np.abs(psi) ** 2) * dx)
    # surface hopping on the same model
    out = {"exact": exact}
    rng = np.random.default_rng(seed)
    for eh in (False, True):
        pops = np.zeros(2)
        n = ntraj if not eh else max(ntraj // 4, 20)
        for _ in range(n):
            xx = rng.normal(x0, sigma)
            p = rng.normal(k0, 1 / (2 * sigma))
            r = Q.surface_hop_1d(model.V, model.dV, xx, p, mass, start_state, x_lo, x_hi, rng,
                                 dt=dt_fssh or 0.5, ehrenfest=eh)
            pops += r
        out["ehrenfest" if eh else "fssh"] = {0: pops[0] / n, 1: pops[1] / n}
    return out
