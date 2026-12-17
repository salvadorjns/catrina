"""Geometry optimization and harmonic frequencies for every CATRINA calculation, at any level.

The energy at a geometry is the energy of the whole step as the user wrote it: the SCF with its Hamiltonian
(NR ... four-component Dirac-Coulomb-Breit), nuclear model and effective QED potentials, environment, and the
correlation method on top (MP2 ... CCSD(T), CASSCF, NEVPT2, MRCISD, DMRG; spin-free, two- or four-component).
Derivatives are central finite differences of that energy, so no method needs its own gradient code; the price is
2 energies per active Cartesian coordinate for a gradient and 2 n^2 energies for an n-coordinate Hessian.

Frozen atoms / Cartesian components (--freeze "1,3" or "2x,2y"; %geom Constraints {C i C} end in a card) are kept
fixed: only the active coordinates are displaced, optimized and used in the (partial) Hessian, in which the frozen
atoms act as infinitely heavy; the electronic structure is always fully relaxed at each geometry.

Diatomic molecules use one coordinate, the internuclear distance R: Newton steps on E(R) from three-point
differences, and the harmonic wavenumber omega = sqrt(k/mu)/(2 pi c) from E''(R); 3 energies per step instead of
12, which matters for four-component correlated calculations of heavy dimers.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

BOHR_A = 0.529177210903
AMU_ME = 1822.888486209
HARTREE_CM = 219474.6313632

# property work that is not part of the energy (switched off at displaced geometries)
_PROPERTY_OFF = {"optimize": False, "frequencies": False, "raman": False, "nmr": False, "polarizability": False,
                 "efg": False, "gtensor": False, "hyperfine": False, "ibo": False, "fukui": False, "elf_basins": False,
                 "iqa": None, "natural_orbitals": "", "md": 0, "excited": 0, "molden": False}


def parse_freeze(spec, natm):
    """'1,3' (atoms, 1-based), '2x,2z' (components) or 'all' -> sorted list of frozen coordinate indices (0-based,
    3*atom + {0,1,2})."""
    if not spec:
        return []
    out = set()
    for tok in str(spec).replace(";", ",").split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok == "all":
            return list(range(3 * natm))
        comp = None
        if tok[-1] in "xyz":
            comp = "xyz".index(tok[-1])
            tok = tok[:-1]
        if "-" in tok:
            a, b = (int(t) for t in tok.split("-"))
            atoms = range(a, b + 1)
        else:
            atoms = [int(tok)]
        for a in atoms:
            if not 1 <= a <= natm:
                raise ValueError(f"--freeze: atom {a} outside 1..{natm}")
            for k in ([comp] if comp is not None else [0, 1, 2]):
                out.add(3 * (a - 1) + k)
    return sorted(out)


class FullSurface:
    """Energy of a complete catrina-scf step at any geometry (same argument namespace, properties off)."""

    def __init__(self, args, parser, log=None, step=None, frozen=()):
        from catrina import scf_cli
        self.scf_cli, self.parser = scf_cli, parser
        self.args = args
        self.log = log or (lambda s: None)
        self.correlated = bool(getattr(args, "correlation", None))
        # correlated energies converge less tightly than SCF energies: a larger step keeps noise/h small
        self.h = step or (2e-3 if self.correlated else 1e-3)
        m0, mol0, _, _ = scf_cli.build(args)
        self.mol = mol0
        self.symbols = list(m0.symbols)
        self.charge, self.mult = m0.charge, m0.multiplicity
        self.x0 = mol0.atom_coords().reshape(-1)
        self.frozen = sorted(set(frozen))
        self.active = [i for i in range(len(self.x0)) if i not in set(self.frozen)]
        self.calls = 0
        self.tmp = Path(tempfile.mkdtemp(prefix="catrina_geom_"))
        self.last = None

    def _args_at(self, coords):
        k = self.calls
        xyz = self.tmp / f"g{k:05d}.xyz"
        X = np.asarray(coords, float).reshape(-1, 3) * BOHR_A
        lines = [str(len(self.symbols)), f"CATRINA geometry point {k}"]
        lines += [f"{s} {x:.12f} {y:.12f} {z:.12f}" for s, (x, y, z) in zip(self.symbols, X)]
        xyz.write_text("\n".join(lines) + "\n")
        a = copy.copy(self.args)
        for key, val in _PROPERTY_OFF.items():
            if hasattr(a, key):
                setattr(a, key, val)
        a.structure = str(xyz)
        a.outdir = str(self.tmp / f"p{k:05d}")
        Path(a.outdir).mkdir(parents=True, exist_ok=True)
        a.conv = min(float(getattr(a, "conv", 1e-10) or 1e-10), 1e-11)
        a.charge, a.multiplicity = self.charge, self.mult
        return a

    def energy(self, coords, want_state=False):
        a = self._args_at(coords)
        ctx = {"log": lambda m: None}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.scf_cli._run(a, self.parser, ctx)
        out = ctx.get("out") or json.loads(Path(ctx["json"]).read_text())
        self.calls += 1
        if not out.get("converged", False):
            raise RuntimeError(f"the SCF did not converge at a displaced geometry (point {self.calls})")
        corr = out.get("correlation") or {}
        e = float(corr["e_total"]) if "e_total" in corr else float(out["e_tot"])
        self.last = out
        if want_state:
            st = SimpleNamespace(mo_energy=out.get("orbital_energies"), converged=True, e_tot=e)
            return e, st, None
        return e

    def gradient(self, coords):
        x = np.asarray(coords, float).reshape(-1)
        g = np.zeros_like(x)
        for i in self.active:
            d = np.zeros_like(x); d[i] = self.h
            g[i] = (self.energy(x + d) - self.energy(x - d)) / (2 * self.h)
        return g

    def dipole(self, coords):
        raise NotImplementedError

    def cleanup(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)


def optimize_active(surface, x0, gtol=3e-5, max_iter=100, on_step=None):
    """BFGS on the active coordinates only (frozen ones fixed at x0)."""
    from scipy.optimize import minimize
    x0 = np.asarray(x0, float).reshape(-1)
    act = surface.active
    hist = []

    def full(y):
        x = x0.copy(); x[act] = y
        return x

    def fun(y):
        x = full(y)
        e = surface.energy(x)
        g = surface.gradient(x)
        ga = g[act]
        hist.append({"energy": e, "max_gradient": float(np.abs(ga).max()) if len(ga) else 0.0})
        surface.log(f"optimization step {len(hist)}: E = {e:.10f}  max|g| = {hist[-1]['max_gradient']:.2e}"
                    f"  ({len(act)} active coordinates, {surface.calls} energies so far)")
        if on_step is not None:
            try:
                on_step(x.reshape(-1, 3), e, g, len(hist))
            except Exception as exc:
                surface.log(f"restart checkpoint not written: {exc}")
        return e, ga
    if not act:
        e = surface.energy(x0)
        return {"coords_bohr": x0.reshape(-1, 3), "energy": e, "converged": True, "iterations": 0, "history": [],
                "message": "every coordinate frozen: single point"}
    res = minimize(fun, x0[act], jac=True, method="BFGS", options={"gtol": gtol, "maxiter": max_iter, "norm": np.inf})
    conv = bool(res.success) or bool(hist and hist[-1]["max_gradient"] < gtol)
    return {"coords_bohr": full(res.x).reshape(-1, 3), "energy": float(res.fun), "converged": conv,
            "iterations": len(hist), "history": hist, "message": str(res.message)}


def harmonic_active(surface, x, masses_u):
    """Harmonic analysis on the active coordinates: Hessian from energies (2 n + 2 n(n-1) evaluations), mass
    weighted; with nothing frozen translations and rotations are projected out (Eckart), with frozen atoms the
    partial Hessian is diagonalized as it is (frozen atoms = infinitely heavy)."""
    from catrina.geometry import HARTREE_CM as HC
    x = np.asarray(x, float).reshape(-1)
    act = surface.active
    n = len(act)
    h = surface.h
    e0 = surface.energy(x)
    H = np.zeros((n, n))
    ep, em = {}, {}
    for a, i in enumerate(act):
        d = np.zeros_like(x); d[i] = h
        ep[a], em[a] = surface.energy(x + d), surface.energy(x - d)
        H[a, a] = (ep[a] + em[a] - 2 * e0) / h ** 2
    for a, i in enumerate(act):
        for b in range(a + 1, n):
            j = act[b]
            d = np.zeros_like(x)
            vals = {}
            for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                d[:] = 0; d[i] = si * h; d[j] = sj * h
                vals[(si, sj)] = surface.energy(x + d)
            H[a, b] = H[b, a] = (vals[(1, 1)] - vals[(1, -1)] - vals[(-1, 1)] + vals[(-1, -1)]) / (4 * h * h)
    m = np.repeat(np.asarray(masses_u, float), 3)[act] * AMU_ME
    Hm = H / np.sqrt(np.outer(m, m))
    nat = len(x) // 3
    nproj = 0
    X = x.reshape(nat, 3)
    fro = set(surface.frozen)
    whole = [a for a in range(nat) if {3 * a, 3 * a + 1, 3 * a + 2} <= fro]
    if surface.frozen and len(fro) == 3 * len(whole) and whole:
        # whole atoms frozen: rigid rotations about the frozen atom (one) or about their common line (collinear) are
        # still free motions of the active atoms; project them out of the partial Hessian
        P0 = X[whole]
        axes = []
        if len(whole) == 1:
            axes = [np.eye(3)[k] for k in range(3)]
        else:
            d = P0[1:] - P0[0]
            u = d[np.argmax(np.linalg.norm(d, axis=1))]
            u = u / np.linalg.norm(u)
            if np.all(np.linalg.norm(np.cross(d, u), axis=1) < 1e-6):
                axes = [u]
        vecs = []
        sm = np.sqrt(np.repeat(np.asarray(masses_u, float), 3) * AMU_ME)
        for ax in axes:
            v = np.cross(ax, X - P0[0]).reshape(-1) * sm
            v = v[act]
            if np.linalg.norm(v) > 1e-8:
                vecs.append(v)
        if vecs:
            Q, R = np.linalg.qr(np.array(vecs).T)
            Q = Q[:, np.abs(np.diag(R)) > 1e-6]
            nproj = Q.shape[1]
            P = np.eye(n) - Q @ Q.T
            Hm = P @ Hm @ P
    if not surface.frozen:
        X = x.reshape(nat, 3)
        mm = np.asarray(masses_u, float) * AMU_ME
        Xc = X - (mm[:, None] * X).sum(0) / mm.sum()
        vecs = []
        for k in range(3):
            t = np.zeros((nat, 3)); t[:, k] = 1.0
            vecs.append((t * np.sqrt(mm)[:, None]).reshape(-1))
        for k in range(3):
            ax = np.zeros(3); ax[k] = 1.0
            vecs.append((np.cross(ax, Xc) * np.sqrt(mm)[:, None]).reshape(-1))
        Q, R = np.linalg.qr(np.array(vecs).T)
        Q = Q[:, np.abs(np.diag(R)) > 1e-6]
        nproj = Q.shape[1]
        P = np.eye(n) - Q @ Q.T
        Hm = P @ Hm @ P
    w, V = np.linalg.eigh(Hm)
    if nproj:
        order = np.argsort(np.abs(w))
        keep = sorted(order[nproj:])
        w, V = w[keep], V[:, keep]
    freqs = np.array([math.copysign(math.sqrt(abs(v)), v) for v in w]) * HC
    modes = np.zeros((len(x), len(w)))
    modes[act] = V / np.sqrt(m)[:, None]
    # |omega| below 20 cm-1 with a negative curvature is reported, but counted as imaginary only beyond that
    # (finite-difference noise of the projected rigid motions)
    return {"frequencies_cm1": freqs, "modes_cartesian": modes, "hessian_active": H, "e0": e0,
            "n_imaginary": int(np.sum(freqs < -20.0)), "n_imaginary_small": int(np.sum((freqs < 0) & (freqs >= -20.0))),
            "partial": bool(surface.frozen), "projected_rigid_motions": int(nproj)}


def diatomic(surface, x0, masses_u, optimize=True, frequencies=True, rtol=1e-5, max_iter=40):
    """R-only optimization and frequency of a diatomic molecule (E(R) along the bond, the molecule rigidly
    re-centred). Returns (coords, result dict)."""
    x0 = np.asarray(x0, float).reshape(2, 3)
    u = x0[1] - x0[0]
    R = float(np.linalg.norm(u))
    u /= R
    mid = 0.5 * (x0[0] + x0[1])
    h = max(surface.h, 2e-3)

    def coords(r):
        return np.array([mid - 0.5 * r * u, mid + 0.5 * r * u]).reshape(-1)

    def e3(r):
        return surface.energy(coords(r - h)), surface.energy(coords(r)), surface.energy(coords(r + h))
    hist = []
    conv = not optimize
    if optimize:
        for it in range(max_iter):
            em, e0, ep = e3(R)
            g = (ep - em) / (2 * h)
            k = (ep + em - 2 * e0) / h ** 2
            hist.append({"R_bohr": R, "R_angstrom": R * BOHR_A, "energy": e0, "dE_dR": g, "d2E_dR2": k})
            surface.log(f"bond optimization step {it + 1}: R = {R * BOHR_A:.6f} A  E = {e0:.10f}  dE/dR = {g:.2e}  "
                        f"d2E/dR2 = {k:.4f}")
            if abs(g) < 3e-5:
                conv = True
                break
            step = -g / k if k > 0 else -np.sign(g) * 0.1
            step = float(np.clip(step, -0.3, 0.3))
            R += step
            if abs(step) < rtol:
                conv = True
                break
    res = {"converged": conv, "history": hist, "R_bohr": R, "R_angstrom": R * BOHR_A}
    if frequencies or not hist:
        em, e0, ep = e3(R)
        k = (ep + em - 2 * e0) / h ** 2
        mu = masses_u[0] * masses_u[1] / (masses_u[0] + masses_u[1]) * AMU_ME
        w = math.copysign(math.sqrt(abs(k) / mu), k) * HARTREE_CM
        res.update({"energy": e0, "force_constant_Eh_bohr2": k, "frequencies_cm1": [w],
                    "n_imaginary": int(w < 0), "reduced_mass_u": mu / AMU_ME})
        # anharmonicity from the 5-point quartic fit when frequencies are asked
        if frequencies:
            # third and fourth derivatives need a larger step than the force constant (round-off ~ 1e-10 / h^4)
            ha = 0.02
            ea = {j: surface.energy(coords(R + j * ha)) for j in (-2, -1, 1, 2)}
            ea[0] = e0
            k3 = (ea[2] - 2 * ea[1] + 2 * ea[-1] - ea[-2]) / (2 * ha ** 3)
            k4 = (ea[2] - 4 * ea[1] + 6 * ea[0] - 4 * ea[-1] + ea[-2]) / ha ** 4
            # Dunham: V = a0 xi^2 (1 + a1 xi + a2 xi^2), xi = (R - Re)/Re; a1 = Re k3/(3k), a2 = Re^2 k4/(12k);
            # omega_e x_e = -(3/2) B_e (a2 - 5 a1^2 / 4), B_e = 1/(2 mu Re^2)  (exact for a Morse potential)
            a1 = R * k3 / (3 * k) if k else float("nan")
            a2 = R * R * k4 / (12 * k) if k else float("nan")
            be = 1.0 / (2 * mu * R * R) * HARTREE_CM
            res.update({"d3E_dR3": k3, "d4E_dR4": k4, "B_e_cm1": be,
                        "omega_e_x_e_cm1": -1.5 * be * (a2 - 1.25 * a1 * a1)})
    else:
        res["energy"] = hist[-1]["energy"]
    return coords(R).reshape(2, 3), res
