"""Excited-state minima, fluorescence and phosphorescence energies, radiative rates (TDDFT/TDHF).

The excited-state surface is E_n(R) = E_0(R) + w_n(R) of linear-response TDDFT (or TDHF, or their Tamm-Dancoff
forms), with PySCF's analytic excited-state gradients (Furche & Ahlrichs, J. Chem. Phys. 117, 7433 (2002)),
followed by root index. Minimizing it gives the relaxed excited state; from it

    absorption (vertical, ground-state minimum)  w_abs = E_n(R_0) - E_0(R_0)
    emission (vertical, excited-state minimum)    w_em  = E_n(R_n) - E_0(R_n)
    adiabatic (minimum to minimum, no ZPE)        w_ad  = E_n(R_n) - E_0(R_0)
    Stokes shift                                  w_abs - w_em  (>= 0 by the variational ordering)

and the spontaneous-emission (Einstein A) rate of the n -> 0 transition, in atomic units
A = 2 w^2 f / c^3 with the emission oscillator strength f (Hilborn, Am. J. Phys. 50, 982 (1982)); the
fluorescence lifetime is 1/A when no other channel competes. For triplets the energy of phosphorescence is
given; its rate needs spin-orbit coupling and is not computed here."""
from __future__ import annotations

import numpy as np

AU_TIME_S = 2.4188843265857e-17
C_AU = 137.035999084
EV = 27.211386245988


def einstein_a(omega, f):
    """Spontaneous emission rate (s^-1) from the transition energy (Eh) and emission oscillator strength."""
    return 2 * omega ** 2 * f / C_AU ** 3 / AU_TIME_S


class ExcitedSurface:
    def __init__(self, mol, xc="pbe0", state=1, triplet=False, tda=False, nstates=None, conv=1e-10, log=None):
        self.mol, self.xc, self.state, self.triplet, self.tda = mol, xc, state, triplet, tda
        self.nstates = nstates or max(3, state + 2)
        self.conv = conv
        self.log = log or (lambda s: None)
        self.h = 1e-3
        self._cache = {}
        self._dm = None

    def _mol(self, x):
        m = self.mol.copy()
        m.set_geom_(np.asarray(x).reshape(-1, 3), unit="Bohr", inplace=True)
        return m

    def _run(self, x):
        key = tuple(np.round(np.asarray(x).reshape(-1), 10))
        if key in self._cache:
            return self._cache[key]
        from pyscf import dft, scf, tdscf
        m = self._mol(x)
        if self.xc.lower() == "hf":
            mf = scf.RHF(m)
        else:
            mf = dft.RKS(m)
            mf.xc = self.xc
            mf.grids.level = 4
        mf.conv_tol = self.conv
        mf.conv_tol_grad = 1e-9                     # w_n is linear in orbital errors, E_0 quadratic
        mf.verbose = 0
        mf.kernel(dm0=self._dm)
        self._dm = mf.make_rdm1()
        td = (tdscf.TDA if self.tda else tdscf.TDHF if self.xc.lower() == "hf" else tdscf.TDDFT)(mf)
        if self.tda and self.xc.lower() == "hf":
            td = tdscf.TDA(mf)
        td.nstates = self.nstates
        td.singlet = not self.triplet
        td.conv_tol = 1e-12
        td.max_cycle = 300
        td.verbose = 0
        td.kernel()
        w = np.asarray(td.e)
        f = np.zeros_like(w) if self.triplet else np.asarray(td.oscillator_strength(gauge="length"))
        out = {"mf": mf, "td": td, "e0": float(mf.e_tot), "w": w, "f": f}
        self._cache = {key: out}
        return out

    def energy(self, x):
        r = self._run(x)
        return r["e0"] + float(r["w"][self.state - 1])

    def gradient(self, x):
        r = self._run(x)
        g = r["td"].nuc_grad_method()
        g.verbose = 0
        return np.asarray(g.kernel(state=self.state)).reshape(-1)

    def ground_gradient(self, x):
        r = self._run(x)
        return np.asarray(r["mf"].nuc_grad_method().kernel()).reshape(-1)

    def excitation(self, x):
        r = self._run(x)
        return float(r["w"][self.state - 1]), float(r["f"][self.state - 1]), r["e0"]


def _bfgs(fun_grad, x0, gtol=3e-5, max_iter=150, log=None):
    from scipy.optimize import minimize
    hist = []

    def fg(x):
        e, g = fun_grad(x)
        hist.append((e, float(np.max(np.abs(g)))))
        if log:
            log(f"  step {len(hist):3d}  E = {e:.10f}  max|g| = {hist[-1][1]:.2e}")
        return e, g
    r = minimize(fg, np.asarray(x0, float).reshape(-1), jac=True, method="BFGS",
                 options={"gtol": gtol, "maxiter": max_iter, "norm": np.inf})
    return r.x, hist


def emission(mol, xc="pbe0", state=1, triplet=False, tda=False, optimize_ground=True, gtol=3e-5, log=None):
    log = log or (lambda s: None)
    s = ExcitedSurface(mol, xc, state, triplet, tda, log=log)
    x0 = mol.atom_coords().reshape(-1)
    if optimize_ground:
        log("ground-state minimum")
        x0, h0 = _bfgs(lambda x: (s._run(x)["e0"], s.ground_gradient(x)), x0, gtol, log=log)
    w_abs, f_abs, e0_min = s.excitation(x0)
    log(f"excited-state minimum (state {state}, {'triplet' if triplet else 'singlet'})")
    xn, hn = _bfgs(lambda x: (s.energy(x), s.gradient(x)), x0, gtol, log=log)
    w_em, f_em, e0_at_n = s.excitation(xn)
    gmax = float(np.max(np.abs(s.gradient(xn))))
    out = {"xc": xc, "state": state, "multiplicity": 3 if triplet else 1, "tda": tda,
           "ground_min_bohr": x0.reshape(-1, 3).tolist(), "excited_min_bohr": xn.reshape(-1, 3).tolist(),
           "e_ground_min": e0_min, "e_excited_min": e0_at_n + w_em,
           "absorption_ev": w_abs * EV, "emission_ev": w_em * EV, "adiabatic_ev": (e0_at_n + w_em - e0_min) * EV,
           "stokes_shift_ev": (w_abs - w_em) * EV, "reorganization_ground_ev": (e0_at_n - e0_min) * EV,
           "f_absorption": f_abs, "f_emission": f_em, "excited_gradient_max": gmax,
           "excited_steps": len(hn)}
    if not triplet:
        A = einstein_a(w_em, f_em)
        out["radiative_rate_s"] = A
        out["radiative_lifetime_ns"] = 1e9 / A if A > 0 else None
    else:
        out["note"] = "phosphorescence energy only: its rate needs spin-orbit coupling"
    return out
