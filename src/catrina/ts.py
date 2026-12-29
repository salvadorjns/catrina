"""Transition states, minimum-energy paths and reaction paths at any level of CATRINA, relativistic included.

What it does (the tools of ORCA's OptTS/NEB-TS/IRC and Gaussian's Opt=(TS,QST2,QST3)/IRC):

* ``prfo``  — saddle-point optimization by the partitioned rational-function method (Baker, J. Comput. Chem. 7,
  385 (1986); Banerjee, Adams, Simons & Shepard, J. Phys. Chem. 89, 52 (1985)): uphill along one Hessian mode
  (the transition vector, followed by overlap from step to step), downhill along all the others, in the space
  without translations and rotations, with a trust radius and Bofill's Hessian update (J. Comput. Chem. 15, 1
  (1994)). Convergence: Gaussian's four criteria (max/rms force 4.5e-4/3.0e-4 Eh/bohr, max/rms step
  1.8e-3/1.2e-3 bohr).
* ``neb``   — nudged elastic band with the improved tangent and the climbing image (Henkelman & Jonsson, J. Chem.
  Phys. 113, 9978 (2000); Henkelman, Uberuaga & Jonsson, ibid. 9901), FIRE optimizer (Bitzek et al., Phys. Rev.
  Lett. 97, 170201 (2006)). Reactant and product are aligned (Kabsch) before the interpolation.
* ``find_ts`` — the QST2/QST3 and NEB-TS route: NEB-CI from reactant and product (and an optional guess as middle
  image), then P-RFO from the climbing image along the band tangent.
* ``irc``   — intrinsic reaction coordinate (Fukui, Acc. Chem. Res. 14, 363 (1981)) in mass-weighted Cartesians,
  both directions from the saddle point along the imaginary mode, second-order Runge-Kutta steps of fixed arc
  length, until the energy rises or the gradient vanishes.
* ``frequencies`` — harmonic analysis at the stationary point (a transition state has exactly one imaginary
  frequency).

Energies and gradients come from a *surface*. ``AnalyticSurface`` uses PySCF's analytic gradients for SCF
references (rhf, uhf, rks, uks) with the nonrelativistic or the spin-free X2C (sfx2c1e) Hamiltonian;
``catrina.geomdriver.FullSurface`` differentiates the energy of any complete catrina-scf step (four-component
DHF/DKS with Gaunt/Breit/QED, 2c, correlated methods, embedding) by central finite differences, so every
Hamiltonian of CATRINA can locate its own transition states — at 2 energies per active coordinate per gradient.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

BOHR_A = 0.529177210903
AMU_ME = 1822.888486209
HARTREE_CM = 219474.6313632
CONV = {"max_force": 4.5e-4, "rms_force": 3.0e-4, "max_step": 1.8e-3, "rms_step": 1.2e-3}


# ------------------------------------------------------------------------------------------------ surfaces
class AnalyticSurface:
    """Energy and analytic gradient of an SCF state (PySCF): rhf/uhf/rks/uks, Hamiltonian nr or sfx2c1e.
    The density of the previous geometry starts the next SCF."""

    def __init__(self, symbols, basis, method="rhf", xc=None, hamiltonian="nr", charge=0, spin=0, frozen=(),
                 conv=1e-10, log=None, ecp=None):
        self.symbols = list(symbols)
        self.basis, self.method, self.xc, self.ham = basis, method.lower(), xc, hamiltonian.lower()
        self.charge, self.spin, self.conv, self.ecp = charge, spin, conv, ecp
        self.frozen = sorted(set(frozen))
        n = 3 * len(self.symbols)
        self.active = [i for i in range(n) if i not in set(self.frozen)]
        self.log = log or (lambda s: None)
        self.calls = 0
        self._dm = None
        self._cache = {}
        if self.method not in ("rhf", "uhf", "rks", "uks"):
            raise ValueError("AnalyticSurface: rhf, uhf, rks or uks (others: geomdriver.FullSurface)")
        if self.ham not in ("nr", "sfx2c1e"):
            raise ValueError("AnalyticSurface: Hamiltonian nr or sfx2c1e (others: geomdriver.FullSurface)")

    def _mf(self, x):
        from pyscf import dft, gto, scf
        X = np.asarray(x, float).reshape(-1, 3)
        mol = gto.M(atom=[(s, tuple(r)) for s, r in zip(self.symbols, X)], unit="Bohr", basis=self.basis,
                    ecp=self.ecp, charge=self.charge, spin=self.spin, verbose=0)
        if self.method in ("rks", "uks"):
            mf = (dft.RKS if self.method == "rks" else dft.UKS)(mol)
            mf.xc = self.xc or "pbe0"
        else:
            mf = (scf.RHF if self.method == "rhf" else scf.UHF)(mol)
        if self.ham == "sfx2c1e":
            mf = mf.x2c()                                   # spin-free exact two-component (scalar relativity)
        mf.conv_tol = self.conv
        mf.max_cycle = 200
        return mf

    def _run(self, x):
        key = np.round(np.asarray(x, float), 10).tobytes()
        if key in self._cache:
            return self._cache[key]
        mf = self._mf(x)
        e = mf.kernel(dm0=self._dm)
        if not mf.converged:
            mf = mf.newton()
            e = mf.kernel(dm0=self._dm)
        if not mf.converged:
            raise RuntimeError("the SCF did not converge at this geometry")
        self._dm = mf.make_rdm1()
        g = mf.nuc_grad_method().kernel().reshape(-1)
        g[self.frozen] = 0.0
        self.calls += 1
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[key] = (float(e), g)
        return self._cache[key]

    def energy(self, x):
        return self._run(x)[0]

    def gradient(self, x):
        return self._run(x)[1].copy()

    def cleanup(self):
        self._cache.clear()


def surface_for(args, parser, log=None):
    """The fastest surface that gives the energy the user asked for: analytic SCF gradients when the step is a plain
    rhf/uhf/rks/uks with the nr or sfx2c1e Hamiltonian, else finite differences of the complete step."""
    from catrina import geomdriver as GD
    from catrina import scf_cli
    m0, mol0, _, _ = scf_cli.build(args)
    frozen = GD.parse_freeze(getattr(args, "freeze", ""), mol0.natm)
    plain = (args.method in ("rhf", "uhf", "rks", "uks") and args.hamiltonian in ("nr", "sfx2c1e")
             and not getattr(args, "correlation", None) and not scf_cli._full_level(args))
    if plain:
        basis = mol0.basis
        s = AnalyticSurface([mol0.atom_pure_symbol(i) for i in range(mol0.natm)], basis, args.method,
                            getattr(args, "xc", None), args.hamiltonian, mol0.charge, mol0.spin, frozen,
                            log=log, ecp=mol0.ecp or None)
        s.kind = "analytic PySCF gradients (%s, %s)" % (args.method, args.hamiltonian)
        return s, mol0
    s = GD.FullSurface(args, parser, log=log, frozen=frozen)
    s.kind = "central finite differences of the complete catrina-scf energy (any Hamiltonian, any method)"
    return s, mol0


# ------------------------------------------------------------------------------------------------ helpers
def _tr_basis(x, active):
    """Orthonormal columns spanning rigid translations and rotations, restricted to the active coordinates
    (empty when atoms are frozen: then they are not free motions)."""
    X = np.asarray(x, float).reshape(-1, 3)
    n = X.size
    if len(active) != n:
        return np.zeros((len(active), 0))
    c = X.mean(0)
    vecs = []
    for k in range(3):
        t = np.zeros_like(X); t[:, k] = 1.0
        vecs.append(t.reshape(-1))
    for k in range(3):
        ax = np.zeros(3); ax[k] = 1.0
        vecs.append(np.cross(ax, X - c).reshape(-1))
    A = np.array(vecs).T
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, s > 1e-6 * s.max()]


def _internal_space(x, active):
    """Columns spanning the active space without translations/rotations (n_active x n_internal)."""
    T = _tr_basis(x, active)
    n = len(active)
    if T.shape[1] == 0:
        return np.eye(n)
    P = np.eye(n) - T @ T.T
    w, V = np.linalg.eigh(P)
    return V[:, w > 0.5]


def hessian(surface, x, h=None):
    """Cartesian Hessian on the active coordinates: central differences of gradients (2 n gradients) for an
    analytic surface, of energies (2 n^2 energies, catrina.geomdriver.harmonic_active) otherwise."""
    x = np.asarray(x, float).reshape(-1)
    act = surface.active
    if isinstance(surface, AnalyticSurface) or not hasattr(surface, "h"):
        h = h or 5e-3
        H = np.zeros((len(act), len(act)))
        for a, i in enumerate(act):
            d = np.zeros_like(x); d[i] = h
            H[:, a] = (surface.gradient(x + d)[act] - surface.gradient(x - d)[act]) / (2 * h)
        return 0.5 * (H + H.T)
    from catrina import geomdriver as GD
    return GD.harmonic_active(surface, x, np.ones(len(x) // 3))["hessian_active"]


def bofill(H, dx, dg):
    """Bofill's update: a mix of Murtagh-Sargent (SR1) and Powell (PSB), weighted by how well SR1 fits; it keeps
    negative curvature, which BFGS would destroy (J. Comput. Chem. 15, 1 (1994))."""
    r = dg - H @ dx
    rr, dxdx, rdx = float(r @ r), float(dx @ dx), float(r @ dx)
    if dxdx < 1e-16:
        return H
    phi = rdx * rdx / (rr * dxdx) if rr > 1e-20 else 1.0
    ms = np.outer(r, r) / rdx if abs(rdx) > 1e-12 else 0.0
    psb = (np.outer(r, dx) + np.outer(dx, r)) / dxdx - rdx * np.outer(dx, dx) / dxdx ** 2
    return H + phi * ms + (1 - phi) * psb


def frequencies(H_act, x, masses_u, active):
    """Harmonic wavenumbers (cm-1, imaginary as negative) and Cartesian modes from an active-space Hessian."""
    x = np.asarray(x, float).reshape(-1)
    m = np.repeat(np.asarray(masses_u, float), 3)[active] * AMU_ME
    Hm = H_act / np.sqrt(np.outer(m, m))
    T = _tr_basis(x, active)
    if T.shape[1]:
        Tm = T * np.sqrt(m)[:, None]                      # rigid motions in mass-weighted coordinates
        Q, _ = np.linalg.qr(Tm)
        P = np.eye(len(m)) - Q @ Q.T
        Hm = P @ Hm @ P
    w, V = np.linalg.eigh(Hm)
    if T.shape[1]:
        keep = np.sort(np.argsort(np.abs(w))[T.shape[1]:])
        w, V = w[keep], V[:, keep]
    f = np.array([math.copysign(math.sqrt(abs(v)), v) for v in w]) * HARTREE_CM
    modes = np.zeros((len(x), len(w)))
    modes[active] = V / np.sqrt(m)[:, None]
    for k in range(modes.shape[1]):
        nk = np.linalg.norm(modes[:, k])
        if nk:
            modes[:, k] /= nk
    return f, modes


def _converged(g, dx):
    g, dx = np.asarray(g), np.asarray(dx)
    vals = {"max_force": float(np.abs(g).max()) if g.size else 0.0,
            "rms_force": float(np.sqrt(np.mean(g ** 2))) if g.size else 0.0,
            "max_step": float(np.abs(dx).max()) if dx.size else 0.0,
            "rms_step": float(np.sqrt(np.mean(dx ** 2))) if dx.size else 0.0}
    return all(vals[k] < CONV[k] for k in CONV), vals


# ------------------------------------------------------------------------------------------------ P-RFO
def prfo(surface, x0, H=None, mode=None, max_iter=100, trust=0.15, recalc=0, log=None, on_step=None):
    """Saddle point of index 1 from x0 (bohr). H: active-space Hessian at x0 (computed when None). mode: an active
    -space vector the transition vector should resemble (NEB tangent, a bond to break), or an integer index of
    the Hessian eigenvector to follow (0 = the lowest). recalc: recompute the exact Hessian every this many steps
    (0 = only at the start, then Bofill updates). Returns a dict with coords, energy, Hessian, history."""
    log = log or getattr(surface, "log", None) or (lambda s: None)
    x = np.asarray(x0, float).reshape(-1).copy()
    act = surface.active
    if H is None:
        log("TS search: Hessian at the starting point")
        H = hessian(surface, x)
    e = surface.energy(x)
    g = surface.gradient(x)
    target = None if mode is None or isinstance(mode, (int, np.integer)) else np.asarray(mode, float)
    idx0 = int(mode) if isinstance(mode, (int, np.integer)) else 0
    hist = []
    conv = False
    for it in range(1, max_iter + 1):
        Q = _internal_space(x, act)
        Hq = Q.T @ H @ Q
        gq = Q.T @ g[act]
        b, V = np.linalg.eigh(Hq)
        F = V.T @ gq
        if target is None:
            k = idx0 if it == 1 else int(np.argmax(np.abs(V.T @ (Q.T @ prev_mode))))
        else:
            k = int(np.argmax(np.abs(V.T @ (Q.T @ (target / (np.linalg.norm(target) or 1.0))))))
            target = None                                   # from now on: follow by overlap with the previous step
        # maximize along k
        lp = 0.5 * b[k] + 0.5 * math.sqrt(b[k] ** 2 + 4 * F[k] ** 2)
        s = np.zeros_like(F)
        s[k] = -F[k] / (b[k] - lp)
        # minimize along the others: RFO shift, the lowest eigenvalue of the augmented Hessian of that block
        rest = [i for i in range(len(b)) if i != k]
        if rest:
            A = np.zeros((len(rest) + 1, len(rest) + 1))
            A[:-1, :-1] = np.diag(b[rest])
            A[:-1, -1] = A[-1, :-1] = F[rest]
            ln = float(np.linalg.eigvalsh(A)[0])
            s[rest] = -F[rest] / (b[rest] - ln)
        dq = V @ s
        step = Q @ dq
        nst = float(np.linalg.norm(step))
        if nst > trust:
            step *= trust / nst
        dx = np.zeros_like(x)
        dx[act] = step
        prev_mode = np.zeros(len(act))
        prev_mode[:] = Q @ V[:, k]
        x_new = x + dx
        e_new = surface.energy(x_new)
        g_new = surface.gradient(x_new)
        # trust radius: a saddle search has no monotone energy; the ratio of predicted and actual change of the
        # gradient norm decides (shrink when the step went badly, grow when it went as predicted)
        pred = float(g[act] @ step + 0.5 * step @ H @ step)
        ratio = (e_new - e) / pred if abs(pred) > 1e-12 else 1.0
        if ratio < 0 or ratio > 4:
            trust = max(0.02, 0.5 * trust)
        elif 0.75 < ratio < 1.25 and nst >= 0.95 * trust:
            trust = min(0.5, 1.6 * trust)
        H = bofill(H, step, g_new[act] - g[act])
        if recalc and it % int(recalc) == 0:
            H = hessian(surface, x_new)
        x, e, g = x_new, e_new, g_new
        ok, vals = _converged(Q.T @ g[act], step)
        hist.append(dict(vals, iteration=it, energy=e, mode=k, eigenvalue=float(b[k]),
                         negative_eigenvalues=int(np.sum(b < 0)), trust=trust))
        log(f"TS step {it:3d}: E = {e:.10f}  max|F| = {vals['max_force']:.2e}  rms|F| = {vals['rms_force']:.2e}  "
            f"step {vals['max_step']:.2e}  b(TS mode) = {b[k]:+.4f}  negative eigenvalues {int(np.sum(b < 0))}")
        if on_step:
            on_step(x.reshape(-1, 3), e, it)
        if ok:
            conv = True
            break
    return {"coords_bohr": x.reshape(-1, 3), "energy": e, "gradient": g, "hessian_active": H, "converged": conv,
            "iterations": len(hist), "history": hist, "mode_active": prev_mode}


# ------------------------------------------------------------------------------------------------ NEB
def kabsch_align(ref, mob):
    """mob (n x 3) rotated and translated onto ref (n x 3), least squares (same atom order)."""
    A, B = np.asarray(ref, float), np.asarray(mob, float)
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((B - cb).T @ (A - ca))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return (B - cb) @ R + ca


def _tangent(E, X, i):
    """Improved tangent (Henkelman & Jonsson 2000) of image i."""
    tp, tm = X[i + 1] - X[i], X[i] - X[i - 1]
    ep, em, e0 = E[i + 1], E[i - 1], E[i]
    if ep > e0 > em:
        t = tp
    elif ep < e0 < em:
        t = tm
    else:
        dmax, dmin = max(abs(ep - e0), abs(em - e0)), min(abs(ep - e0), abs(em - e0))
        t = tp * dmax + tm * dmin if ep > em else tp * dmin + tm * dmax
    n = np.linalg.norm(t)
    return t / n if n else t


def neb(surface, xa, xb, images=8, guess=None, k=0.1, climb=True, max_iter=400, ftol=5e-4, log=None,
        on_iter=None):
    """Minimum-energy path between minima xa and xb (bohr, same atom order). images: interior images. guess: an
    approximate transition state used as middle image (QST3). Returns the band, energies and the climbing image."""
    log = log or getattr(surface, "log", None) or (lambda s: None)
    act = surface.active
    # rigid alignment only for a free molecule (with frozen atoms the frame is fixed by them)
    align = kabsch_align if not getattr(surface, "frozen", None) else (lambda ref, mob: np.asarray(mob, float))
    xa = np.asarray(xa, float).reshape(-1, 3)
    xb = align(xa, np.asarray(xb, float).reshape(-1, 3))
    if guess is not None:
        xg = align(xa, np.asarray(guess, float).reshape(-1, 3))
        h = images // 2 + 1
        path = [xa + (xg - xa) * t for t in np.linspace(0, 1, h + 1)][:-1]
        path += [xg + (xb - xg) * t for t in np.linspace(0, 1, images + 2 - h)]
    else:
        path = [xa + (xb - xa) * t for t in np.linspace(0, 1, images + 2)]
    X = [p.reshape(-1).copy() for p in path]
    N = len(X)
    # a straight line between the end points can drive atoms through each other (a linear molecule whose
    # hydrogen moves to the other end: HCN -> HNC); say so instead of climbing a band through the nuclei
    for i, x in enumerate(X[1:-1], 1):
        Y = x.reshape(-1, 3)
        d = np.sqrt(((Y[:, None] - Y[None]) ** 2).sum(-1)) + np.eye(len(Y)) * 1e9
        if d.min() < 1.2:                                       # bohr (0.63 A)
            log(f"WARNING: NEB image {i} of the starting band puts two atoms {d.min() * BOHR_A:.2f} A apart: the "
                f"straight line between reactant and product passes through a nucleus. Give a guess of the "
                f"transition state as the middle image (QST3: guess.xyz --reactant R --product P).")
            break
    N = len(X)
    E = [surface.energy(x) for x in X]
    G = [None] + [surface.gradient(X[i]) for i in range(1, N - 1)] + [None]
    v = [np.zeros_like(X[0]) for _ in X]
    dt, dtmax, alpha, npos = 0.1, 1.0, 0.1, 0
    ci = None
    for it in range(1, max_iter + 1):
        F = [np.zeros_like(X[0]) for _ in X]
        fmax = 0.0
        if climb and it > 15:
            ci = int(np.argmax(E[1:-1])) + 1
        for i in range(1, N - 1):
            t = _tangent(E, X, i)
            gperp = G[i] - (G[i] @ t) * t
            if i == ci:
                f = -G[i] + 2 * (G[i] @ t) * t
            else:
                fs = k * (np.linalg.norm(X[i + 1] - X[i]) - np.linalg.norm(X[i] - X[i - 1])) * t
                f = -gperp + fs
            f[[j for j in range(len(f)) if j not in set(act)]] = 0.0
            F[i] = f
            fmax = max(fmax, float(np.abs(f[act]).max()))
        if fmax < ftol and (not climb or ci is not None):
            log(f"NEB converged at iteration {it}: max |F| = {fmax:.2e}; climbing image {ci}")
            break
        # FIRE
        P = sum(float(F[i] @ v[i]) for i in range(1, N - 1))
        fn = math.sqrt(sum(float(F[i] @ F[i]) for i in range(1, N - 1))) or 1.0
        vn = math.sqrt(sum(float(v[i] @ v[i]) for i in range(1, N - 1)))
        for i in range(1, N - 1):
            v[i] = (1 - alpha) * v[i] + alpha * vn * F[i] / fn
        if P > 0:
            npos += 1
            if npos > 5:
                dt, alpha = min(dt * 1.1, dtmax), alpha * 0.99
        else:
            npos, dt, alpha = 0, dt * 0.5, 0.1
            for i in range(1, N - 1):
                v[i][:] = 0.0
        for i in range(1, N - 1):
            v[i] = v[i] + dt * F[i]
            dx = dt * v[i]
            n = np.linalg.norm(dx)
            if n > 0.2:
                dx *= 0.2 / n
            X[i] = X[i] + dx
            E[i] = surface.energy(X[i])
            G[i] = surface.gradient(X[i])
        if it % 10 == 0 or it == 1:
            log(f"NEB iteration {it:3d}: max |F| = {fmax:.2e}  highest image {int(np.argmax(E[1:-1])) + 1} "
                f"E = {max(E[1:-1]):.8f}  barrier {(max(E[1:-1]) - E[0]) * 627.509474:.2f} kcal/mol")
        if on_iter:
            on_iter(X, E, it)
    else:
        log(f"NEB: {max_iter} iterations, max |F| = {fmax:.2e} (not converged; the climbing image starts the TS "
            f"search anyway)")
    ci = int(np.argmax(E[1:-1])) + 1
    return {"images_bohr": [x.reshape(-1, 3) for x in X], "energies": [float(e) for e in E], "climbing_image": ci,
            "tangent": _tangent(E, X, ci), "converged": fmax < ftol, "iterations": it, "max_force": fmax}


# ------------------------------------------------------------------------------------------------ IRC
def irc(surface, x_ts, mode, masses_u, step=0.1, max_steps=60, gtol=3e-4, log=None, order=2, first_step=None,
        s_max=None):
    """Both branches of the intrinsic reaction coordinate from the saddle point x_ts along mode (Cartesian, the
    imaginary normal mode). step: arc length in amu^1/2 bohr. Returns {'forward': [...], 'backward': [...]} with
    coords (bohr), energies and the reaction coordinate s of every point.

    order=2 (default, Runge-Kutta 2) is enough for energies and generalized frequencies. Reaction-path curvature
    (small-curvature tunnelling) needs the path ON the minimum-energy path: a point a little off it sits where the
    steepest-descent field turns sharply back to the MEP, and the Hessian curvature formula then reports that
    turning (several times the true curvature near the saddle). For that use order=4 with a small first step
    (first_step, default = step) that grows by 1.5 per step up to step; s_max stops a branch at that arc length."""
    log = log or getattr(surface, "log", None) or (lambda s: None)
    x_ts = np.asarray(x_ts, float).reshape(-1)
    act = surface.active
    sm = np.sqrt(np.repeat(np.asarray(masses_u, float), 3))
    e_ts = surface.energy(x_ts)
    out = {}
    v0 = np.asarray(mode, float).reshape(-1) * sm                 # mass-weighted direction
    v0[[j for j in range(len(v0)) if j not in set(act)]] = 0.0
    v0 /= np.linalg.norm(v0)
    h0 = float(first_step or step)

    def gmw(x):
        g = surface.gradient(x) / sm
        g[[j for j in range(len(g)) if j not in set(act)]] = 0.0
        return g

    def f(q):
        g = gmw(q / sm)
        return -g / (np.linalg.norm(g) or 1.0)
    for name, sgn in (("forward", 1.0), ("backward", -1.0)):
        q = x_ts * sm + sgn * h0 * v0
        pts = [{"s": 0.0, "energy": e_ts, "coords_bohr": x_ts.reshape(-1, 3).tolist()}]
        e_prev = e_ts
        s_arc = h0
        h = h0
        for n in range(max_steps):
            x = q / sm
            e = surface.energy(x)
            g = gmw(x)
            pts.append({"s": sgn * s_arc, "energy": e, "coords_bohr": x.reshape(-1, 3).tolist(),
                        "max_gradient": float(np.abs(g).max())})
            near_saddle = first_step is not None and s_arc < 2 * step   # the gradient is small there by nature
            if (not near_saddle and (e > e_prev + 1e-7 or np.abs(g).max() < gtol)) or \
                    (s_max and s_arc >= s_max - 1e-12):
                why = "energy rises" if e > e_prev + 1e-7 else ("gradient below %.0e" % gtol
                                                                 if np.abs(g).max() < gtol else "s_max reached")
                log(f"IRC {name}: stopped after {n + 1} steps ({why}); E - E(TS) = {(e - e_ts) * 627.509474:.2f} "
                    f"kcal/mol")
                break
            e_prev = e
            h = min(step, 1.5 * h) if first_step else step
            if s_max:
                h = min(h, s_max - s_arc)
            k1 = -g / np.linalg.norm(g)
            if order == 4:
                k2 = f(q + 0.5 * h * k1)
                k3 = f(q + 0.5 * h * k2)
                k4 = f(q + h * k3)
                q = q + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            else:                                                  # second-order Runge-Kutta on dq/ds = -g/|g|
                q = q + h * f(q + 0.5 * h * k1)
            s_arc += h
        out[name] = pts
    return out


# ------------------------------------------------------------------------------------------------ drivers
def find_ts(surface, x_guess=None, x_react=None, x_prod=None, masses_u=None, images=8, irc_steps=0,
            mode=None, log=None, outdir=None, name="ts", symbols=None, max_iter=100, recalc=0, neb_ftol=3e-3,
            neb_max_iter=250):
    """The whole route. With reactant and product: NEB-CI (with the guess as middle image when given: QST3; without
    it: QST2), then P-RFO from the climbing image along the band tangent. With a guess only: P-RFO from it
    (OptTS / Opt=TS). Then the harmonic frequencies at the saddle point and, if irc_steps, the IRC."""
    log = log or getattr(surface, "log", None) or (lambda s: None)
    res = {"surface": getattr(surface, "kind", type(surface).__name__)}
    start, tangent = x_guess, None
    if x_react is not None and x_prod is not None:
        log(f"TS route: NEB with climbing image ({images} images), then P-RFO from the climbing image"
            + (" (the guess is the middle image: QST3)" if x_guess is not None else " (QST2)"))
        # the band only has to bring the climbing image into the quadratic region of the saddle point: P-RFO
        # converges it to Gaussian's criteria afterwards, so the band tolerance is loose
        band = neb(surface, x_react, x_prod, images=images, guess=x_guess, log=log, ftol=neb_ftol,
                   max_iter=neb_max_iter)
        res["neb"] = {k: v for k, v in band.items() if k not in ("images_bohr", "tangent")}
        res["neb"]["images_bohr"] = [b.tolist() for b in band["images_bohr"]]
        start = band["images_bohr"][band["climbing_image"]]
        tangent = band["tangent"][surface.active]
        if outdir and symbols:
            write_xyz_frames(Path(outdir) / f"{name}_neb.xyz", symbols, band["images_bohr"], band["energies"],
                             "NEB image")
    if start is None:
        raise ValueError("find_ts: give a guess, or a reactant and a product")
    opt = prfo(surface, start, mode=tangent if tangent is not None else (mode or 0), log=log, max_iter=max_iter,
               recalc=recalc)
    res["prfo"] = {k: v for k, v in opt.items() if k in ("energy", "converged", "iterations", "history")}
    x = opt["coords_bohr"].reshape(-1)
    log("TS search: Hessian at the saddle point (frequencies)")
    Hts = hessian(surface, x)
    f, modes = frequencies(Hts, x, masses_u if masses_u is not None else np.ones(len(x) // 3), surface.active)
    nimag = int(np.sum(f < -20.0))
    res.update({"coords_bohr": x.reshape(-1, 3).tolist(), "energy": opt["energy"], "converged": opt["converged"],
                "frequencies_cm1": f.tolist(), "n_imaginary": nimag,
                "imaginary_frequency_cm1": float(f[0]) if f.size and f[0] < 0 else None,
                "is_transition_state": bool(opt["converged"] and nimag == 1)})
    log(f"saddle point: E = {opt['energy']:.10f} Eh, converged = {opt['converged']}, imaginary frequencies: {nimag}"
        + (f" ({abs(f[0]):.1f}i cm-1)" if nimag else ""))
    if nimag != 1:
        log("WARNING: a transition state has exactly one imaginary frequency; this point has %d" % nimag)
    if irc_steps and nimag >= 1:
        path = irc(surface, x, modes[:, 0], masses_u, max_steps=irc_steps, log=log)
        res["irc"] = path
        if outdir and symbols:
            frames = [np.array(p["coords_bohr"]) for p in reversed(path["backward"][1:])] + \
                     [np.array(p["coords_bohr"]) for p in path["forward"]]
            ens = [p["energy"] for p in reversed(path["backward"][1:])] + [p["energy"] for p in path["forward"]]
            write_xyz_frames(Path(outdir) / f"{name}_irc.xyz", symbols, frames, ens, "IRC point")
    if outdir and symbols:
        write_xyz_frames(Path(outdir) / f"{name}_ts.xyz", symbols, [x.reshape(-1, 3)], [opt["energy"]],
                         "transition state")
        if nimag:
            amp = 0.3
            frames = [x.reshape(-1, 3) + amp * math.sin(2 * math.pi * t / 20) * modes[:, 0].reshape(-1, 3)
                      for t in range(20)]
            write_xyz_frames(Path(outdir) / f"{name}_ts_mode.xyz", symbols, frames, [opt["energy"]] * 20,
                             "imaginary mode %.1fi cm-1, frame" % abs(f[0]))
    return res


def write_xyz_frames(path, symbols, frames, energies, label):
    lines = []
    for k, (X, e) in enumerate(zip(frames, energies)):
        X = np.asarray(X, float).reshape(-1, 3) * BOHR_A
        lines += [str(len(symbols)), f"{label} {k}  E = {e:.10f} Eh"]
        lines += [f"{s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z) in zip(symbols, X)]
    Path(path).write_text("\n".join(lines) + "\n")
    return path


def profile_png(path, res):
    """Energy profile (kcal/mol relative to the first point) of the NEB band and the IRC."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7.2, 4.2))
    ax = fig.add_subplot(111)
    ref = None
    if "irc" in res:
        pts = list(reversed(res["irc"]["backward"][1:])) + res["irc"]["forward"]
        s = [p["s"] for p in pts]
        e = np.array([p["energy"] for p in pts])
        ref = e.min()
        ax.plot(s, (e - ref) * 627.509474, "-", color="#008E94", lw=2, label="IRC")
        ax.set_xlabel("reaction coordinate s (amu$^{1/2}$ bohr)")
    if "neb" in res:
        e = np.array(res["neb"]["energies"])
        ref = e.min() if ref is None else ref
        ax2 = ax.twiny() if "irc" in res else ax
        ax2.plot(range(len(e)), (e - ref) * 627.509474, "o--", color="#8A1538", label="NEB images")
        if ax2 is ax:
            ax.set_xlabel("NEB image")
    ax.set_ylabel("E (kcal/mol)")
    ax.grid(alpha=0.3)
    fig.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    return path


# ------------------------------------------------------------------------------------------------ CLI
def build_parser():
    import argparse
    p = argparse.ArgumentParser(
        prog="catrina-ts", add_help=False,
        description="Transition states (P-RFO), NEB-CI / QST2 / QST3 and IRC at any CATRINA level. Every other "
                    "option is a catrina-scf option (method, Hamiltonian, basis, correlation, ...).")
    p.add_argument("--reactant", help="reactant geometry (xyz): with --product, NEB-CI then P-RFO (QST2)")
    p.add_argument("--product", help="product geometry (xyz), same atom order as the reactant")
    p.add_argument("--images", type=int, default=8, help="interior NEB images (default 8)")
    p.add_argument("--irc", type=int, default=0, metavar="N", help="IRC: N steps per direction (0 = no IRC)")
    p.add_argument("--ts-mode", type=int, default=0, help="Hessian eigenvector to follow without a band (0 lowest)")
    p.add_argument("--ts-max-iter", type=int, default=100)
    p.add_argument("--recalc-hessian", type=int, default=0, metavar="N",
                   help="recompute the exact Hessian every N P-RFO steps (0 = only at the start; Bofill updates)")
    p.add_argument("-h", "--help", action="store_true")
    return p


def main(argv=None):
    import sys
    from catrina import scf_cli
    from catrina.geometry import masses
    argv = list(sys.argv[1:] if argv is None else argv)
    tp = build_parser()
    targs, rest = tp.parse_known_args(argv)
    if targs.help or not rest and not targs.reactant:
        tp.print_help()
        print("\ncatrina-scf options:")
        scf_cli.build_parser().print_help()
        return 0
    sp = scf_cli.build_parser()
    if not rest or rest[0].startswith("-"):
        rest = [targs.reactant] + rest                       # the reactant names the system
    args = sp.parse_args(rest)
    log_lines = []

    def log(s):
        print(s, flush=True)
        log_lines.append(s)
    surface, mol = surface_for(args, sp, log=log)
    log(f"catrina-ts: {len(surface.active)} active Cartesian coordinates; energies and gradients from "
        f"{surface.kind}")
    syms = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    m = np.asarray(masses(mol), float)

    def read(path):
        L = Path(path).read_text().split("\n")
        n = int(L[0])
        X = np.array([[float(v) for v in L[2 + i].split()[1:4]] for i in range(n)]) / BOHR_A
        if n != len(syms):
            raise SystemExit(f"{path}: {n} atoms, the system has {len(syms)}")
        return X
    guess = mol.atom_coords() if (targs.reactant is None or rest[0] != targs.reactant) else None
    xr = read(targs.reactant) if targs.reactant else None
    xp = read(targs.product) if targs.product else None
    outdir, name = scf_cli._outdir_name(args)
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        res = find_ts(surface, x_guess=guess, x_react=xr, x_prod=xp, masses_u=m, images=targs.images,
                      irc_steps=targs.irc, mode=targs.ts_mode, log=log, outdir=outdir, name=name, symbols=syms,
                      max_iter=targs.ts_max_iter, recalc=targs.recalc_hessian)
    finally:
        surface.cleanup()
    res.update(symbols=syms, masses_u=m.tolist(), method=args.method, hamiltonian=args.hamiltonian,
               basis=args.basis, energy_evaluations=surface.calls)
    jp = outdir / f"{name}_ts.json"
    jp.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    if "neb" in res or "irc" in res:
        profile_png(outdir / f"{name}_profile.png", res)
    (outdir / f"{name}_ts.log").write_text("\n".join(log_lines) + "\n")
    log(f"written: {jp}, {outdir / (name + '_ts.xyz')}" + (", the band and the profile" if "neb" in res else "")
        + (", the IRC" if "irc" in res else ""))
    return 0 if res.get("is_transition_state") else 2


if __name__ == "__main__":
    raise SystemExit(main())
