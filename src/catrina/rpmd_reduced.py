"""Molecular RPMD for reactions of more than three atoms in reduced coordinates, with exact quantum references on
the same reduced surfaces.

Model. A + B-X -> A-B + X with the atoms A, B and the centre of mass of the group X on a symmetry axis and X's
internal motion kept to the totally symmetric coordinates compatible with that axis. For X = CH3 (H + CH4 -> H2 +
CH3 along a C3 axis; also any A, B = H, D, Mu, ...) the four coordinates

    r1 = z_B - z_A,   r2 = z_X - z_B,   d = z_H3 - z_C   (umbrella: C to the plane of the three H),
    rho = radius of the H3 ring,

span every a1 (totally symmetric) motion of the C3v complex, and the kinetic energy is exactly diagonal in the
mass-scaled Jacobi coordinates of (r1, r2) plus d (mass m_C m_H3 / m_X) and rho (mass 3 m_H): the three H move
radially and axially only, the ring does not rotate. The e modes are not included (their zero-point energy along
the path is not added; stated wherever results are reported).

Surfaces.
  relaxed 2D:   V_rel(r1, r2) = min_s V(r1, r2, s)                       (catrina.rpmd_collinear.CollinearSurface)
  adiabatic 2D: V_rel + sum_i hbar omega_i(r1, r2) / 2 of the two spectators
  4D reaction-surface Hamiltonian (Carrington & Miller, J. Chem. Phys. 81, 3942 (1984)):
                V(r1, r2, s) = V_rel(r1, r2) + 1/2 (s - s*(r1, r2))^T K(r1, r2) (s - s*(r1, r2)),
with s* and K (the spectator Hessian) splined over (r1, r2). Dual level: s* and K from UMP2 on a coarse grid,
V_rel from UCCSD(T) at s*(r1, r2) on the fine grid (CCSD(T)//MP2), both with the same basis.

RPMD. The 2D surfaces go through catrina.rpmd_collinear.rpmd_rate (exact n-bead reactant ring polymer on the
stretch cut); the 4D surface through catrina.rpmd.rpmd_rate_nd / rpmd_rate_nd_lowT in D = 4 with one mass
(coordinates scaled to mu), and the same anharmonic correction of the reactant stretch (the cut at relaxed s).

Exact references. catrina.crp_cap on the 2D surfaces (exact for them). For the 4D surface no exact rate is
computed; the adiabatic 2D CAP result is the reference, and it neglects spectator excitation (non-adiabatic
coupling), so agreement is expected only to the accuracy of the adiabatic approximation, a few tens of per cent.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

from catrina import rpmd as R
from catrina import rpmd_collinear as RC

AMU = 1822.888486209
M_H, M_D, M_C = 1.00782503223, 2.01410177812, 12.0
BOHR_A = 0.529177210903


# ------------------------------------------------------------------------------------------------ geometry
class MethylAxial:
    """A + B-CH3 along the C3 axis; coordinates (r1, r2, d, rho) in bohr as in the module docstring."""

    def __init__(self, mA=M_H, mB=M_H, mC=M_C, mH=M_H):
        self.mA, self.mB, self.mC, self.mH = mA, mB, mC, mH
        self.m3 = 3 * mH
        self.mX = mC + self.m3
        self.spectator_masses_amu = np.array([mC * self.m3 / self.mX, self.m3])     # d, rho

    def atoms(self, r1, r2, s):
        d, rho = float(s[0]), float(s[1])
        zA, zB = 0.0, r1
        zX = r1 + r2
        zC = zX - self.m3 / self.mX * d
        z3 = zX + self.mC / self.mX * d
        out = [("H", (0.0, 0.0, zA * BOHR_A)), ("H", (0.0, 0.0, zB * BOHR_A)), ("C", (0.0, 0.0, zC * BOHR_A))]
        for k in range(3):
            ph = 2 * math.pi * k / 3
            out.append(("H", (rho * math.cos(ph) * BOHR_A, rho * math.sin(ph) * BOHR_A, z3 * BOHR_A)))
        return out

    def masses(self):
        return (self.mA, self.mB, self.mX)


def _energy_fn(level, basis):
    """energy(atoms) at UMP2 or UCCSD(T) (doublet, C3v symmetry, frozen 1s of C)."""
    from pyscf import cc, gto, mp, scf
    state = {"dm": None}

    def energy(atoms):
        mol = gto.M(atom=atoms, basis=basis, spin=1, verbose=0, symmetry=True)
        mf = scf.UHF(mol)
        mf.conv_tol = 1e-10
        mf.kernel(dm0=state["dm"] if state["dm"] is not None and state["dm"][0].shape[0] == mol.nao else None)
        if not mf.converged:
            mf = scf.newton(mf).run()
        state["dm"] = mf.make_rdm1()
        if level == "mp2":
            return float(mp.UMP2(mf, frozen=1).run().e_tot)
        c = cc.UCCSD(mf, frozen=1).run(conv_tol=1e-9)
        return float(c.e_tot + c.ccsd_t())
    return energy


def relax_spectators(model, energy, r1, r2, s0, h=0.02, tol=2e-4, max_iter=8):
    """Newton in (d, rho) from central-difference gradients and Hessians of the energy (9 points per step).
    Returns s*, E(s*), K (Hessian at s*, Eh/bohr^2)."""
    s = np.array(s0, float)
    for _ in range(max_iter):
        E = {}
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                if abs(i) + abs(j) <= 2:
                    E[i, j] = energy(model.atoms(r1, r2, s + h * np.array([i, j])))
        g = np.array([(E[1, 0] - E[-1, 0]) / (2 * h), (E[0, 1] - E[0, -1]) / (2 * h)])
        K = np.array([[(E[1, 0] - 2 * E[0, 0] + E[-1, 0]) / h ** 2,
                       (E[1, 1] - E[1, -1] - E[-1, 1] + E[-1, -1]) / (4 * h * h)], [0, 0]])
        K[1, 1] = (E[0, 1] - 2 * E[0, 0] + E[0, -1]) / h ** 2
        K[1, 0] = K[0, 1]
        w, U = np.linalg.eigh(K)
        step = -U @ ((U.T @ g) / np.maximum(w, 0.05))
        step = np.clip(step, -0.15, 0.15)
        s = s + step
        if np.abs(step).max() < tol:
            break
    return s, E[0, 0], K


def compute_grids(basis="6-31g**", r1_fine=None, r2_fine=None, r1_coarse=None, r2_coarse=None, model=None,
                  path="hch4_grids.json", log=print):
    """Coarse UMP2 relaxation grid (s*, K, E_MP2) and fine UCCSD(T) grid at the splined s*; checkpointed to path
    (rerunning continues)."""
    from scipy.interpolate import RectBivariateSpline
    model = model or MethylAxial()
    r1_coarse = r1_coarse or [0.9, 1.1, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 2.0, 2.2, 2.5, 2.8, 3.3, 4.0, 5.0, 6.0, 8.0,
                              10.0]
    r2_coarse = r2_coarse or [1.5, 1.7, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.6, 2.8, 3.0, 3.3, 3.7, 4.2, 5.0, 6.0, 8.0,
                              10.0]
    r1_fine = r1_fine or ([round(0.9 + 0.1 * k, 2) for k in range(27)] + [3.75, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0,
                                                                          10.0])
    r2_fine = r2_fine or ([round(1.5 + 0.1 * k, 2) for k in range(21)] + [3.75, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0,
                                                                          10.0])
    try:
        data = json.load(open(path))
    except (OSError, ValueError):
        data = {"basis": basis, "r1_coarse": r1_coarse, "r2_coarse": r2_coarse, "r1_fine": r1_fine,
                "r2_fine": r2_fine, "coarse": {}, "fine": {}, "masses_amu": [model.mA, model.mB, model.mC, model.mH]}
    e_low = _energy_fn("mp2", basis)
    t0 = time.time()
    # coarse: sweep r2 outward for each r1 from the far-H side, warm starts from the previous point
    s_prev_row = None
    for r1 in data["r1_coarse"][::-1]:
        s_prev = s_prev_row
        for j, r2 in enumerate(data["r2_coarse"]):
            key = f"{r1:.3f},{r2:.3f}"
            if key in data["coarse"]:
                s_prev = np.array(data["coarse"][key]["s"])
                if j == 0:
                    s_prev_row = s_prev
                continue
            guess = s_prev if s_prev is not None else np.array([0.68, 1.94])
            s, E, K = relax_spectators(model, e_low, r1, r2, guess)
            data["coarse"][key] = {"s": s.tolist(), "E": E, "K": K.tolist()}
            s_prev = s
            if j == 0:
                s_prev_row = s
        json.dump(data, open(path, "w"))
        log(f"coarse r1 = {r1}: done ({time.time() - t0:.0f} s)")
    c1, c2 = np.array(data["r1_coarse"]), np.array(data["r2_coarse"])
    S = np.array([[data["coarse"][f"{a:.3f},{b:.3f}"]["s"] for b in c2] for a in c1])
    spl = [RectBivariateSpline(c1, c2, S[:, :, k], kx=3, ky=3, s=0) for k in range(2)]
    e_high = _energy_fn("ccsd(t)", basis)
    for r1 in data["r1_fine"][::-1]:
        for r2 in data["r2_fine"]:
            key = f"{r1:.3f},{r2:.3f}"
            if key in data["fine"]:
                continue
            a, b = np.clip(r1, c1[0], c1[-1]), np.clip(r2, c2[0], c2[-1])
            s = [float(spl[0].ev(a, b)), float(spl[1].ev(a, b))]
            data["fine"][key] = {"s": s, "E": e_high(model.atoms(r1, r2, s))}
        json.dump(data, open(path, "w"))
        log(f"fine r1 = {r1}: done ({time.time() - t0:.0f} s)")
    # separated fragments for the asymptote: H atom + CH4 (r1 = 10 bohr row, interaction < 1e-6 Eh checked by
    # the caller against the r1 = 8 row)
    return data


# ------------------------------------------------------------------------------------------------ surfaces
def _row_minimum(g1, g2, E):
    """min over r2 of the bicubic spline of E at r1 = g1[-1] (the separated-reactant row)."""
    from scipy.interpolate import RectBivariateSpline
    from scipy.optimize import minimize_scalar
    spl = RectBivariateSpline(g1, g2, E, kx=3, ky=3, s=0)
    j = int(np.argmin(E[-1]))
    lo, hi = g2[max(j - 1, 0)], g2[min(j + 1, len(g2) - 1)]
    r = minimize_scalar(lambda t: float(spl.ev(g1[-1], t)), bounds=(lo, hi), method="bounded",
                        options={"xatol": 1e-8})
    return float(r.fun), float(r.x)


def bend_G(r1, r2, model):
    """Wilson G element (1/(amu bohr^2), in atomic units of mass) of the linear A-B-X bend: 1/(m_A r1^2) +
    1/(m_X r2^2) + (1/r1 + 1/r2)^2 / m_B (X the CH3 centre of mass)."""
    mA, mB, mX = (m * AMU for m in model.masses())
    return 1 / (mA * r1 ** 2) + 1 / (mX * r2 ** 2) + (1 / r1 + 1 / r2) ** 2 / mB


def rotor_zpe(omega, G, lmax=240):
    """Ground level of the linear-triatomic bend as a two-dimensional hindered rotor,
        H = (G/2) L^2 + k (1 - cos theta),   k = sign(omega) omega^2 / G   (m = 0 levels),
    in the Legendre basis (<l|cos|l+1> = (l+1)/sqrt((2l+1)(2l+3))): the harmonic bend pair (zero point
    hbar omega) for a stiff bend, the free rotor (zero point 0) when k -> 0, and a finite, lower level for a
    negative curvature (bent minimum) that the harmonic pair cannot describe. omega in Eh (negative =
    imaginary), G in atomic units; vectorized."""
    from scipy.linalg import eigh_tridiagonal
    om = np.atleast_1d(np.asarray(omega, float))
    Gv = np.broadcast_to(np.asarray(G, float), om.shape)
    l = np.arange(lmax + 1, dtype=float)
    off = (l[:-1] + 1) / np.sqrt((2 * l[:-1] + 1) * (2 * l[:-1] + 3))
    out = np.empty(om.shape)
    for i, (w, g) in enumerate(zip(om.ravel(), Gv.ravel())):
        k = np.sign(w) * w * w / g
        out.ravel()[i] = eigh_tridiagonal(0.5 * g * l * (l + 1) + k, -k * off, select="i",
                                          select_range=(0, 0), eigvals_only=True)[0]
    return out.reshape(np.shape(omega)) if np.ndim(omega) else float(out[0])


BEND_ANGLES = (0, 10, 20, 30, 45, 60, 75, 90, 110, 130, 150, 180)


def bend_scan(data, level="mp2", basis=None, angles=BEND_ANGLES, log=print):
    """V(theta) of the A-B-X bend at every coarse point: A moved on the circle of radius r1 about B (CH3 at
    the relaxed spectator geometry s*), energies relative to theta = 0; geometries with two nuclei closer than
    0.8 bohr are skipped (None; theta = 0 always computed). Stored as data['coarse'][key]['bend_V'] (Eh) with data['bend_angles']."""
    m = MethylAxial(*data["masses_amu"])
    energy = _energy_fn(level, basis or data.get("basis", "6-31g**"))
    for key, p in data["coarse"].items():
        if "bend_V" in p:
            continue
        r1, r2 = map(float, key.split(","))
        at = m.atoms(r1, r2, p["s"])
        zB = at[1][1][2]
        row = []
        for th in angles:
            t = math.radians(th)
            a = [at[0]] + list(at[1:])
            a[0] = ("H", (r1 * math.sin(t) * BOHR_A, 0.0, zB - r1 * math.cos(t) * BOHR_A))
            X = np.array([x[1] for x in a]) / BOHR_A
            dmin = min(np.linalg.norm(X[0] - X[j]) for j in range(1, len(X)))
            try:
                row.append(energy(a) if (dmin > 0.8 or th == 0) else None)
            except Exception:                                          # noqa: BLE001
                row.append(None)
        e0 = row[0]
        p["bend_V"] = [None if x is None else x - e0 for x in row]
        log(f"  bend scan {key}: " + " ".join("-" if x is None else f"{x * 219474.63:.0f}" for x in p["bend_V"]))
    data["bend_angles"] = list(angles)
    return data


def rotor_level(Vfun, G, lmax=160, nq=400):
    """Ground level of H = (G/2) L^2 + V(theta) (m = 0) in the normalized Legendre basis, V by Gauss-Legendre
    quadrature in x = cos theta."""
    from numpy.polynomial import legendre as Lg
    x, w = Lg.leggauss(nq)
    P = np.zeros((lmax + 1, nq))
    P[0], P[1] = 1.0, x
    for l in range(1, lmax):
        P[l + 1] = ((2 * l + 1) * x * P[l] - l * P[l - 1]) / (l + 1)
    P *= np.sqrt((2 * np.arange(lmax + 1) + 1) / 2)[:, None]
    l = np.arange(lmax + 1, dtype=float)
    H = (P * (w * Vfun(x))) @ P.T + np.diag(0.5 * G * l * (l + 1))
    return float(np.linalg.eigvalsh(H)[0])


def scanned_rotor_zpe(data, key, model):
    """Bend zero point from the scanned V(theta) (monotone interpolation in theta, held constant past the last
    computed angle) with the kinetic factor G_eff = omega_e^2 / V''(0): the e-mode frequency of the full
    curvilinear Hessian is kept exactly in the harmonic limit, and the coupling of the bend to the CH3 rock
    enters as a smaller G (at large r1 the rotor tends to CH4 tumbling, not to a point-mass CH3: the
    triatomic G is 2.1 times G_eff at r1 = 6 bohr). Points without a positive curvature use the triatomic G
    scaled by the median ratio."""
    from scipy.interpolate import PchipInterpolator
    p = data["coarse"][key]
    th = np.radians(np.array(data["bend_angles"], float))
    V = np.array([np.nan if v is None else v for v in p["bend_V"]], float)
    ok = np.isfinite(V)
    th, V = th[ok], V[ok]
    # the bend only: past the first angle where V falls by more than 50 cm-1 below its running maximum, A is
    # entering another channel (it binds to CH3 when r2 is long, or another UHF solution was found); V is
    # held at its maximum there (a wall for the bend)
    run = np.maximum.accumulate(V)
    bad = np.where(V < run - 50 / 219474.63)[0]
    if len(bad):
        th, V = th[:bad[0]], V[:bad[0]]
    f = PchipInterpolator(th, V, extrapolate=False)
    tmax, vmax = th[-1], float(V.max())

    def Vfun(x):
        t = np.arccos(np.clip(x, -1, 1))
        return np.where(t <= tmax, f(np.minimum(t, tmax)), vmax)
    r1, r2 = map(float, key.split(","))
    Gt = bend_G(r1, r2, model)
    k0 = 2 * V[1] / th[1] ** 2 if len(V) > 1 else 0.0
    w = float(p["e_curv"][0])
    ratio = (w * w / (k0 * Gt)) if (w > 0 and k0 > 0) else None
    return Vfun, Gt, ratio


class ReducedSurface:
    """Relaxed 2D, adiabatic 2D and 4D reaction-surface potentials from the grids of compute_grids (or any dict
    with the same keys). Units: bohr, Eh, atomic masses."""

    def __init__(self, data, model=None, e_modes=False, e_explicit=False, bend="harmonic"):
        """e_modes=True: the zero-point energy of the four e pairs (curvilinear UMP2 frequencies on the coarse
        grid, sum of hbar omega over the pairs, negative curvatures counted as zero) is added adiabatically to
        V_rel, i.e. to every surface built here; energies then count from the reactant with its e zero-point.
        bend: the H-H-C bend pair as a harmonic pair ("harmonic", zero point hbar omega, negative curvature
        counted as zero), as a two-dimensional hindered rotor in k (1 - cos theta) ("rotor", rotor_zpe with the
        A-B-X Wilson G), or as a rotor in the scanned bending potential ("scanned-rotor", bend_scan and
        scanned_rotor_zpe: the free rotation of H about CH4 at large r1, the e-mode harmonic pair near the
        saddle, anharmonic in between)."""
        from scipy.interpolate import RectBivariateSpline
        self.data = data
        mA, mB, mC, mH = data["masses_amu"]
        self.model = model or MethylAxial(mA, mB, mC, mH)
        self.r1f, self.r2f = np.array(data["r1_fine"], float), np.array(data["r2_fine"], float)
        self.Ef = np.array([[data["fine"][f"{a:.3f},{b:.3f}"]["E"] for b in self.r2f] for a in self.r1f])
        self.c1, self.c2 = np.array(data["r1_coarse"], float), np.array(data["r2_coarse"], float)
        cs = [[data["coarse"][f"{a:.3f},{b:.3f}"] for b in self.c2] for a in self.c1]
        self.e_modes = bool(e_modes)
        if bend not in ("harmonic", "rotor", "scanned-rotor"):
            raise ValueError("bend: harmonic, rotor or scanned-rotor")
        self.bend = bend
        rot = {}
        if bend == "scanned-rotor":
            if "bend_angles" not in data:
                raise ValueError("bend='scanned-rotor' needs bend_scan(data) first")
            info = {k: scanned_rotor_zpe(data, k, self.model) for k in data["coarse"]}
            rs = [v[2] for v in info.values() if v[2] is not None]
            med = float(np.median(rs))
            self.bend_G_ratio = {"median": med, "min": float(min(rs)), "max": float(max(rs))}
            for k, (Vf, Gt, ra) in info.items():
                rot[k] = rotor_level(Vf, Gt * float(np.clip(ra if ra is not None else med, 0.2, 1.5)))

        def bend_zpe(p, a, b):
            w = float(p["e_curv"][0])
            if bend == "scanned-rotor":
                return rot[f"{a:.3f},{b:.3f}"]
            if bend == "rotor":
                return rotor_zpe(w, bend_G(a, b, self.model))
            return max(w, 0.0)
        self.e_explicit = bool(e_explicit)
        if e_modes and e_explicit:
            raise ValueError("ReducedSurface: e modes either adiabatic (e_modes) or explicit (e_explicit)")
        self.ne = 6 if e_explicit else 0
        self.D = 4 + self.ne
        if e_explicit:
            # the three CH3 e pairs (rock, deformation, stretch: stiff everywhere) explicit; omega^2 floored at
            # (30 cm-1)^2 where the curvature is negative (three-fragment regions, far above every sampled
            # energy). The H-H-C bend pair becomes the free rotation of H about CH4 at large r1 (40 cm-1 at
            # 10 bohr): as a harmonic coordinate its ring polymers could not be sampled on the reactant planes
            # (K came out 13 times the harmonic estimate), so it stays adiabatic (its zero point added to V_rel).
            W = np.array([[np.sign(p["e_curv"]) * np.asarray(p["e_curv"]) ** 2 for p in row] for row in cs])
            W = np.maximum(W, (30.0 / 219474.6313632) ** 2)
            self.w2_spl = [RectBivariateSpline(self.c1, self.c2, W[:, :, i], kx=3, ky=3, s=0) for i in (1, 2, 3)]
            Zb = np.array([[bend_zpe(p, a, b) for p, b in zip(row, self.c2)] for row, a in zip(cs, self.c1)])
            self.zpe_bend = RectBivariateSpline(self.c1, self.c2, Zb, kx=3, ky=3, s=0)
            R1, R2 = np.meshgrid(np.clip(self.r1f, self.c1[0], self.c1[-1]),
                                 np.clip(self.r2f, self.c2[0], self.c2[-1]), indexing="ij")
            self.Ef = self.Ef + self.zpe_bend.ev(R1, R2)
        if e_modes:
            Z = np.array([[bend_zpe(p, a, b) + float(np.sum(np.clip(p["e_curv"][1:], 0, None))) for p, b in
                           zip(row, self.c2)] for row, a in zip(cs, self.c1)])
            self.zpe_e = RectBivariateSpline(self.c1, self.c2, Z, kx=3, ky=3, s=0)
            R1, R2 = np.meshgrid(np.clip(self.r1f, self.c1[0], self.c1[-1]),
                                 np.clip(self.r2f, self.c2[0], self.c2[-1]), indexing="ij")
            self.Ef = self.Ef + self.zpe_e.ev(R1, R2)
        S = np.array([[p["s"] for p in row] for row in cs])
        K = np.array([[p["K"] for p in row] for row in cs])
        self.s_spl = [RectBivariateSpline(self.c1, self.c2, S[:, :, k], kx=3, ky=3, s=0) for k in range(2)]
        self.K_spl = [[RectBivariateSpline(self.c1, self.c2, K[:, :, i, j], kx=3, ky=3, s=0) for j in range(2)]
                      for i in range(2)]
        self.e_asymptote, self.r2_e = _row_minimum(self.r1f, self.r2f, self.Ef)
        self.c2d = RC.CollinearSurface(self.r1f, self.Ef, self.model.masses(), self.e_asymptote, grid2=self.r2f)
        self.mu = self.c2d.mu
        self.ms = self.model.spectator_masses_amu * AMU
        self.cs = np.sqrt(self.ms / self.mu)                       # u_k = cs_k s_k (scaled to mass mu)

    # spectator properties on the coarse splines (clamped outside the grid)
    def _cl(self, r1, r2):
        return np.clip(r1, self.c1[0], self.c1[-1]), np.clip(r2, self.c2[0], self.c2[-1])

    def s_star(self, r1, r2, dx=0, dy=0):
        a, b = self._cl(r1, r2)
        inside = 1.0                           # clamped outside: no derivative across the clamped direction
        if dx:
            inside = (r1 >= self.c1[0]) & (r1 <= self.c1[-1])
        if dy:
            inside = (r2 >= self.c2[0]) & (r2 <= self.c2[-1])
        return np.stack([self.s_spl[k].ev(a, b, dx=dx, dy=dy) * inside for k in range(2)], axis=-1)

    def K(self, r1, r2, dx=0, dy=0):
        a, b = self._cl(r1, r2)
        inside = 1.0                           # clamped outside: no derivative across the clamped direction
        if dx:
            inside = (r1 >= self.c1[0]) & (r1 <= self.c1[-1])
        if dy:
            inside = (r2 >= self.c2[0]) & (r2 <= self.c2[-1])
        return np.stack([np.stack([self.K_spl[i][j].ev(a, b, dx=dx, dy=dy) * inside for j in range(2)], -1)
                         for i in range(2)], -2)

    def spectator_omegas(self, r1, r2):
        Kt = self.K(r1, r2) / np.sqrt(self.ms[:, None] * self.ms[None, :])
        w = np.linalg.eigvalsh(Kt)
        return np.sqrt(np.clip(w, 0, None))

    def adiabatic_surface(self, levels=(0, 0), zero="adiabatic"):
        """CollinearSurface of V_rel + sum_i (n_i + 1/2) hbar omega_i(r1, r2) (harmonic spectators in levels n,
        omega sorted ascending: umbrella-like first). zero: "adiabatic" (its own reactant asymptote) or
        "classical" (the reactant minimum of V_rel, common to every level and to the 4D surface)."""
        R1, R2 = np.meshgrid(self.r1f, self.r2f, indexing="ij")
        Ead = self.Ef + ((np.asarray(levels, float) + 0.5) * self.spectator_omegas(R1, R2)).sum(-1)
        e_as = _row_minimum(self.r1f, self.r2f, Ead)[0] if zero == "adiabatic" else self.e_asymptote
        return RC.CollinearSurface(self.r1f, Ead, self.model.masses(), e_as, grid2=self.r2f)

    # 4D reaction-surface Hamiltonian in coordinates q = (x, y, u1, u2), one mass mu; with e_explicit the six
    # coordinates of the CH3 e pairs follow (z = Q / sqrt(mu), Q the mass-weighted e normal coordinates, pairs
    # (x, y) in order of frequency): V += 1/2 mu sum_i omega_i^2(r1, r2) (z_ix^2 + z_iy^2) (harmonic e bath,
    # no Coriolis or curvature coupling to the a1 coordinates)
    def w2(self, r1, r2, dx=0, dy=0):
        a, b = self._cl(r1, r2)
        inside = 1.0
        if dx:
            inside = (r1 >= self.c1[0]) & (r1 <= self.c1[-1])
        if dy:
            inside = (r2 >= self.c2[0]) & (r2 <= self.c2[-1])
        return np.stack([sp.ev(a, b, dx=dx, dy=dy) * inside for sp in self.w2_spl], axis=-1)

    def _ez2(self, q):
        z = q[..., 4:]
        return z[..., 0::2] ** 2 + z[..., 1::2] ** 2                         # (..., 3) per pair

    def V(self, q):
        q = np.asarray(q, float)
        r1, r2 = self.c2d.to_bonds(q[..., 0], q[..., 1])
        dl = q[..., 2:4] / self.cs - self.s_star(r1, r2)
        Kq = self.K(r1, r2)
        v = self.c2d.V_bonds(r1, r2) + 0.5 * np.einsum("...i,...ij,...j->...", dl, Kq, dl)
        if self.ne:
            v = v + 0.5 * self.mu * np.sum(self.w2(r1, r2) * self._ez2(q), axis=-1)
        return v

    def G(self, q):
        q = np.asarray(q, float)
        sf = self.c2d
        r1, r2 = sf.to_bonds(q[..., 0], q[..., 1])
        dl = q[..., 2:4] / self.cs - self.s_star(r1, r2)
        Kq = self.K(r1, r2)
        Kd = np.einsum("...ij,...j->...i", Kq, dl)
        g2 = sf.G(q[..., :2])                                    # d V_rel / d(x, y)
        dV = []
        ez2 = self._ez2(q) if self.ne else None
        for dx, dy in ((1, 0), (0, 1)):
            ds = self.s_star(r1, r2, dx, dy)
            dK = self.K(r1, r2, dx, dy)
            t = -np.einsum("...i,...i->...", Kd, ds) + 0.5 * np.einsum("...i,...ij,...j->...", dl, dK, dl)
            if self.ne:
                t = t + 0.5 * self.mu * np.sum(self.w2(r1, r2, dx, dy) * ez2, axis=-1)
            dV.append(t)
        d1, d2 = dV
        gx = g2[..., 0] + d1 / sf.a
        gy = g2[..., 1] - d1 * sf.fC * sf.a + d2 * sf.a
        gu = Kd / self.cs
        parts = [gx[..., None], gy[..., None], gu]
        if self.ne:
            parts.append(self.mu * np.repeat(self.w2(r1, r2), 2, axis=-1) * q[..., 4:])
        return np.concatenate(parts, axis=-1)

    def hessian(self, q, h=1e-4):
        q = np.asarray(q, float)
        D = self.D
        H = np.zeros((D, D))
        for i in range(D):
            e = np.zeros(D)
            e[i] = h
            H[:, i] = (self.G(q + e) - self.G(q - e)) / (2 * h)
        return 0.5 * (H + H.T)

    def saddle(self, guess_bonds):
        q2, v, _, _ = self.c2d.saddle(guess_bonds)
        r1, r2 = self.c2d.to_bonds(*q2)
        q = np.concatenate([q2, self.cs * self.s_star(r1, r2), np.zeros(self.ne)])
        for _ in range(50):
            g = self.G(q)
            H = self.hessian(q)
            step = np.linalg.solve(H, g)
            q = q - step
            if np.abs(step).max() < 1e-9:
                break
        w, U = np.linalg.eigh(self.hessian(q))
        return q, float(self.V(q)), w, U


def reactant_point(surf, r1_ref):
    """Point of the 4D reactant valley at r1 = r1_ref: r2 at the reactant minimum, spectators at s*."""
    r2 = surf.r2_e
    return np.array([*surf.c2d.to_scaled(r1_ref, r2), *(surf.cs * np.asarray(surf.s_star(r1_ref, r2))),
                     *np.zeros(surf.ne)])


def rpmd_rate_4d(surf, T, nbeads, ts_guess, xi_reactant=None, lowT=None, seed=1, normal="tilted", tilt=0.5,
                 r1_ref=8.0, **kw):
    """RPMD K = 2 pi hbar k Q_r on the 4D reaction-surface Hamiltonian (same definition as
    catrina.rpmd_collinear.rpmd_rate). In the harmonic limit K = Q^TS exp(-beta V^TS) kappa / beta: the reactant
    partition function cancels, the spectators enter through the transition state.

    normal: the family of parallel centroid planes (the RPMD rate does not depend on the dividing surface, the
    recrossing factor compensates; the reference plane in the reactant valley does matter).
      "imaginary": along the saddle point's imaginary mode n_ts (as rpmd_collinear). For H + CH4 n_ts is nearly
        perpendicular to the reactant valley (n_x = 0.024): the reference plane cuts the valley almost lengthwise,
        its constrained minimum lies 20 to 100 bohr out, the chains cannot follow it, and K changed 8-fold
        between xi_reactant = -3 and -1.5.
      "tilted" (default): n = n_ts + tilt n_path, normalized, n_path the unit vector from the reactant-valley
        point at r1 = r1_ref to the saddle point; the reference plane passes through that point. The normal must
        still separate the product valley (checked: raises otherwise). The pure path direction (tilt -> inf) does
        not: reactants and products then lie on the same side (recrossing factor exactly 0, found)."""
    q_ts, v_ts, w, U = surf.saddle(ts_guess)
    n_ts = U[:, 0]
    r1p, _ = surf.c2d.to_bonds(*(q_ts[:2] - 0.5 * n_ts[:2]))
    r1m, _ = surf.c2d.to_bonds(*(q_ts[:2] + 0.5 * n_ts[:2]))
    if r1m > r1p:
        n_ts = -n_ts
    if normal == "tilted":
        qR = reactant_point(surf, r1_ref)
        n_path = (q_ts - qR) / np.linalg.norm(q_ts - qR)
        nvec = n_ts + tilt * n_path
        nvec /= np.linalg.norm(nvec)
        if xi_reactant is None:
            xi_reactant = float(nvec @ (qR - q_ts))
        # product side: the valley at r1 = 1.4 bohr, r2 = 6 bohr must lie at positive xi
        r1P = float(surf.r1f[int(np.argmin(surf.Ef[:, -1]))])
        qP = np.array([*surf.c2d.to_scaled(r1P, 6.0), *(surf.cs * np.asarray(surf.s_star(r1P, 6.0))),
                       *np.zeros(surf.ne)])
        if nvec @ (qP - q_ts) <= 0:
            raise ValueError("rpmd_rate_4d: the tilted planes do not separate the product valley; lower tilt")
    else:
        nvec = n_ts
        if xi_reactant is None:
            xi_reactant = -3.0
    omega_b = math.sqrt(-w[0] / surf.mu)
    Tc = omega_b / (2 * math.pi * R.KB_AU)
    if lowT is None:
        lowT = T < Tc
    masses = [surf.mu] * surf.D
    H = surf.hessian(q_ts)
    if lowT:
        r = R.rpmd_rate_nd_lowT(surf.V, surf.G, q_ts, nvec, masses, T, nbeads, xi_reactant, hess_ts=H, seed=seed,
                                **kw)
    else:
        r = R.rpmd_rate_nd(surf.V, surf.G, q_ts, nvec, masses, T, nbeads, hess_ts=H, seed=seed,
                           xi_reactant=xi_reactant, **kw)
    n2 = nvec[:2] / np.linalg.norm(nvec[:2])
    ratio, _ = surf.c2d.transverse_rp_ratio(q_ts[:2], n2, xi_reactant * np.linalg.norm(nvec[:2]), T, nbeads)
    out = dict(r)
    out.update(K_harmonic_reactant=r["K"], K=r["K"] * ratio, anharmonic_reactant_ratio=ratio,
               crossover_temperature=Tc, saddle=q_ts.tolist(), barrier=v_ts,
               imag_freq_cm1=omega_b * 219474.6313632, low_temperature_route=bool(lowT),
               plane_normal=nvec.tolist(), xi_reactant=xi_reactant, normal=normal)
    return out


# ------------------------------------------------------------------------------------------------ e modes
def _c3v_ops(n_axis=3):
    """Symmetry operations of the A-B-C(H3) complex: list of (3x3 matrix, permutation) with atoms 0..n_axis-1 on
    the z axis and the three ring atoms after them at phi = 0, 120, 240 degrees."""
    def rz(t):
        c, s = math.cos(t), math.sin(t)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    sxz = np.diag([1.0, -1.0, 1.0])
    ops = []
    for k in range(3):
        R = rz(2 * math.pi * k / 3)
        perm = list(range(n_axis)) + [n_axis + (j + k) % 3 for j in range(3)]
        ops.append((R, perm))
        # sigma_v = C3^k . sigma(xz): ring atom j -> -j (mod 3), then rotated by k
        perm_s = list(range(n_axis)) + [n_axis + ((-j) + k) % 3 for j in range(3)]
        ops.append((R @ sxz, perm_s))
    return ops


def e_mode_basis(X, masses):
    """Orthonormal mass-weighted displacement vectors (rows, 4 x 3N for A-B-CH3) spanning the internal e(x)
    coordinates: the e-row-x projection of all Cartesian displacements, with the x translation and the y rotation
    (same row) removed (Eckart)."""
    X = np.asarray(X, float)
    N = len(X)
    ops = _c3v_ops(N - 3)
    P = np.zeros((3 * N, 3 * N))
    for R, perm in ops:
        O = np.zeros((3 * N, 3 * N))
        for i in range(N):
            O[3 * perm[i]:3 * perm[i] + 3, 3 * i:3 * i + 3] = R
        P += R[0, 0] * O                              # Gamma_e(R)_xx = R_xx for the (x, y) representation
    P *= 2.0 / 6.0
    w, U = np.linalg.eigh(0.5 * (P + P.T))
    B = U[:, w > 0.5].T                                # e_x row, 6 vectors
    sm = np.repeat(np.sqrt(masses), 3)
    com = (masses[:, None] * X).sum(0) / masses.sum()
    Xc = X - com
    tx = np.zeros((N, 3)); tx[:, 0] = 1.0
    ry = np.zeros((N, 3)); ry[:, 0] = Xc[:, 2]; ry[:, 2] = -Xc[:, 0]
    ext = np.array([(tx.ravel() * sm), (ry.ravel() * sm)])
    ext, _ = np.linalg.qr(ext.T)
    Bp = B - (B @ ext) @ ext.T
    w, U = np.linalg.eigh(Bp.T @ Bp)
    return U[:, w > 0.5].T


def a1_internals(X, model):
    """(r1, r2, d, rho) of any geometry (bohr; atoms A, B, C, H, H, H) as curvilinear internals: r1 = |A - B|,
    r2 = |B - X| (X the CH3 centre of mass), d = signed distance of C from the plane of the three H, rho = mean
    distance of the three H from their centroid. On the axis they equal the model's coordinates."""
    X = np.asarray(X, float)
    A, B, C, H = X[0], X[1], X[2], X[3:6]
    cen = H.mean(0)
    Xc = (model.mC * C + model.mH * H.sum(0)) / model.mX
    nrm = np.cross(H[1] - H[0], H[2] - H[0])
    nrm /= np.linalg.norm(nrm)
    if nrm @ (Xc - B) < 0:
        nrm = -nrm
    d = float(nrm @ (cen - C))
    return np.array([np.linalg.norm(A - B), np.linalg.norm(Xc - B), d, float(np.linalg.norm(H - cen, axis=1).mean())])


def e_mode_frequencies(model, energy, r1, r2, s, h=0.4, curvilinear=True):
    """Harmonic frequencies (a.u., ascending; each doubly degenerate) of the four e modes at the a1 geometry
    (r1, r2, s), from a 4x4 Hessian in mass-weighted e(x) coordinates by central differences of energies
    (33 energies); negative curvature returned as -|omega|.

    curvilinear=True: every displaced geometry is brought back (to second order, by a1 displacements) to the
    same curvilinear a1 internals (a1_internals), so the Hessian is the one at fixed bond lengths. Plain
    Cartesian displacements lengthen the B-X distance to second order and, away from stationary points, add the
    a1 gradient times that curvature: at r1 = 10 bohr, r2 = 2.1 the lowest e mode came out 439i cm-1 instead of
    real (the known Cartesian artefact of reaction-path bend frequencies)."""
    atoms = model.atoms(r1, r2, s)
    sym = [a for a, _ in atoms]
    X = np.array([p for _, p in atoms]) / BOHR_A
    mass = {"H": model.mH, "C": model.mC}
    masses = np.array([mass[a] for a in sym]) * AMU
    masses[0], masses[1] = model.mA * AMU, model.mB * AMU
    Bv = e_mode_basis(X, masses)
    isq = np.repeat(1.0 / np.sqrt(masses), 3)
    q0 = np.array([r1, r2, float(s[0]), float(s[1])])

    def geom(c):
        return np.array([p for _, p in model.atoms(c[0], c[1], c[2:])]).ravel() / BOHR_A
    hh = 1e-4
    Tg = np.array([(geom(q0 + hh * e) - geom(q0 - hh * e)) / (2 * hh) for e in np.eye(4)])      # (4, 3N)

    def E(q):
        Y = X.ravel() + isq * (q @ Bv)
        if curvilinear:
            for _ in range(4):
                dq = q0 - a1_internals(Y.reshape(-1, 3), model)
                Y = Y + dq @ Tg
                if np.abs(dq).max() < 1e-12:
                    break
        return energy([(a, tuple(Y[3 * i:3 * i + 3] * BOHR_A)) for i, a in enumerate(sym)])
    n = len(Bv)
    e0 = E(np.zeros(n))
    Hm = np.zeros((n, n))
    ep = {}
    for i in range(n):
        for sgn in (1, -1):
            q = np.zeros(n); q[i] = sgn * h
            ep[i, sgn] = E(q)
        Hm[i, i] = (ep[i, 1] - 2 * e0 + ep[i, -1]) / h ** 2
    for i in range(n):
        for j in range(i + 1, n):
            v = 0.0
            for si, sj, f in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
                q = np.zeros(n); q[i] = si * h; q[j] = sj * h
                v += f * E(q)
            Hm[i, j] = Hm[j, i] = v / (4 * h * h)
    w = np.linalg.eigvalsh(Hm)
    return np.sign(w) * np.sqrt(np.abs(w)), Hm


def compute_e_modes(path="hch4_grids.json", basis=None, model=None, log=print):
    """Adds the four curvilinear e-mode frequencies (a.u., UMP2, at s*) to every coarse point of the grid file
    (key "e_curv"; checkpointed every 18 points)."""
    data = json.load(open(path))
    model = model or MethylAxial(*data["masses_amu"][:2], data["masses_amu"][2], data["masses_amu"][3])
    e_low = _energy_fn("mp2", basis or data["basis"])
    t0 = time.time()
    for k, p in data["coarse"].items():
        if "e_curv" in p:
            continue
        r1, r2 = map(float, k.split(","))
        w, H = e_mode_frequencies(model, e_low, r1, r2, p["s"])
        p["e_curv"] = w.tolist()
        if sum("e_curv" in v for v in data["coarse"].values()) % 18 == 0:
            json.dump(data, open(path, "w"))
    json.dump(data, open(path, "w"))
    log(f"e modes: {len(data['coarse'])} points ({time.time() - t0:.0f} s)")
    return data
