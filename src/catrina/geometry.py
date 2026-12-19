"""Nuclear derivatives for every CATRINA SCF state: gradients, geometry optimization and harmonic frequencies.

The derivatives are finite differences of the SCF energy (central, step h), so they are available for every
method and Hamiltonian of catrina.electronic_state (NR, DKH, X2C, four-component DHF/DKS, Fermi/Uehling
nuclei) without method-specific derivative code. Errors: O(h^2) truncation plus SCF noise / h, so the SCF is
converged tightly (1e-11) and h = 1e-3 bohr by default (gradient error ~1e-7 Eh/bohr).

* Gradient: g_i = [E(x + h e_i) - E(x - h e_i)] / 2h.
* Optimization: quasi-Newton BFGS (scipy) on Cartesian coordinates with this gradient; convergence on
  max |g| (default 3e-5 Eh/bohr) .
* Harmonic analysis: Hessian H_ij = [g_j(x + h e_i) - g_j(x - h e_i)] / 2h, symmetrized, mass weighted,
  translations and rotations projected out (Eckart), eigenvalues -> wavenumbers
  omega = sqrt(lambda) / (2 pi c), converted to cm^-1. Masses: most abundant isotopes (PySCF table) or the
  mass numbers of the molecule.
* IR intensities (nonrelativistic and X2C states without picture change of the dipole): dipole derivatives by
  finite differences, I = (dmu/dQ)^2 in km/mol.
"""
from __future__ import annotations

import math

import numpy as np

from catrina import electronic_state as es

AMU_ME = 1822.888486209          # electron masses per dalton (CODATA 2018)
HARTREE_CM = 219474.6313632      # cm^-1 per hartree
AU_TO_KMMOL = 974.8801118        # (e^2 a0^2 / (amu a0^2)) -> km/mol for intensities (au units)


def _mol_at(mol, coords):
    m = mol.copy()
    m.set_geom_(np.asarray(coords).reshape(-1, 3), unit="Bohr", inplace=True)
    if getattr(mol, "_catrina_nuclear_model", None) is not None:
        from catrina import nuclear
        nuclear.apply_to_mole(m)
    return m


class Surface:
    """Energy surface of one state specification (catrina.electronic_state spec).

    Efficiency (every result identical to the plain finite-difference path):
    * every SCF starts from the converged density of the previous geometry (displacements of 1e-3 bohr: a few
      iterations instead of a full SCF from the atomic guess);
    * the states are cached by geometry, so the energy, gradient and dipole at one geometry share one SCF;
    * analytic gradients (PySCF, Pople et al. 1979 formulae) for RHF/UHF/RKS/UKS with the NR or sfX2C-1e
      Hamiltonian and exact integrals, without nuclear models, fields or solvent: the PySCF SCF of the same
      Hamiltonian starts from CATRINA's converged density and its energy must agree with CATRINA's to 1e-8 Eh,
      otherwise the finite-difference gradient is used. A Hessian then needs 6N gradients instead of 36N^2
      energies (ORCA's NumFreq scheme). CATRINA_ANALYTIC_GRADIENTS=0 forces finite differences.
    """

    def __init__(self, mol, spec, conv=1e-11, step=1e-3, log=None, nuclear_model_factory=None):
        if isinstance(spec, str):
            spec = es.parse_state_spec(spec)
        self.mol, self.spec, self.conv, self.h = mol, spec, conv, step
        self.log = log or (lambda s: None)
        self.nuclear_model_factory = nuclear_model_factory
        self.calls = 0
        self._dm_cache = None
        self._states = {}
        self.analytic = self._analytic_possible()
        self.analytic_used = 0

    def _analytic_possible(self):
        import os
        sp = self.spec
        if os.environ.get("CATRINA_ANALYTIC_GRADIENTS", "1") == "0" or self.nuclear_model_factory is not None:
            return False
        if getattr(self.mol, "_catrina_nuclear_model", None) is not None:
            return False
        return (sp.get("method") in ("rhf", "uhf", "rks", "uks") and sp.get("hamiltonian", "nr") in ("nr", "sfx2c1e")
                and sp.get("eri", "exact") == "exact" and not sp.get("interaction"))

    def _state(self, coords):
        x = np.asarray(coords, float).reshape(-1)
        key = np.round(x, 12).tobytes()
        if key in self._states:
            return self._states[key]
        m = _mol_at(self.mol, x)
        nm = self.nuclear_model_factory(m) if self.nuclear_model_factory else None
        st = es.run_state(m, self.spec, conv=self.conv, nuclear_model=nm, dm0=self._dm_cache)
        if not st.converged and self._dm_cache is not None:        # a bad start: once more from the atomic guess
            st = es.run_state(m, self.spec, conv=self.conv, nuclear_model=nm)
        if not st.converged:
            raise RuntimeError("SCF did not converge at a displaced geometry")
        self.calls += 1
        self._dm_cache = getattr(st, "scf_dm", None)
        if len(self._states) > 8:
            self._states.pop(next(iter(self._states)))
        self._states[key] = (st.e_tot, st, m)
        return self._states[key]

    def energy(self, coords, want_state=False):
        e, st, m = self._state(coords)
        return (e, st, m) if want_state else e

    def _analytic_gradient(self, coords):
        from pyscf import dft, scf
        e, st, m = self._state(coords)
        sp = self.spec
        meth, xc = sp["method"], sp.get("xc")
        mf = {"rhf": scf.RHF, "uhf": scf.UHF, "rks": dft.RKS, "uks": dft.UKS}[meth](m)
        if meth in ("rks", "uks"):
            mf.xc = xc
            mf.grids.level = 3
        if sp.get("hamiltonian", "nr") == "sfx2c1e":
            mf = mf.sfx2c1e()
        mf.conv_tol = 1e-12
        mf.verbose = 0
        mf.kernel(dm0=getattr(st, "scf_dm", None))
        if not mf.converged or abs(mf.e_tot - e) > 1e-8:
            self.log(f"analytic gradient not used: PySCF {mf.e_tot:.10f} vs CATRINA {e:.10f} Eh")
            self.analytic = False
            return None
        self.analytic_used += 1
        return np.asarray(mf.nuc_grad_method().kernel()).reshape(-1)

    def gradient(self, coords):
        x = np.asarray(coords, float).reshape(-1)
        if self.analytic:
            try:
                g = self._analytic_gradient(x)
                if g is not None:
                    return g
            except Exception as exc:
                self.log(f"analytic gradient not available ({type(exc).__name__}: {exc}); finite differences")
                self.analytic = False
        g = np.zeros_like(x)
        for i in range(len(x)):
            d = np.zeros_like(x); d[i] = self.h
            g[i] = (self.energy(x + d) - self.energy(x - d)) / (2 * self.h)
        return g

    def dipole(self, coords):
        """Dipole moment (au) of the state: nuclear part + electronic part from the large-component density
        (exact for NR states; for X2C/4c states the small-component contribution is added through the 4c
        density layout with <sigma.p chi| r |sigma.p chi>)."""
        e, st, m = self.energy(coords, want_state=True)
        return dipole_moment(m, st)


def dipole_moment(mol, st):
    """mu = sum_A Z_A R_A - int r rho; rho from the common 4c layout (LL block: scalar r integrals; SS block:
    the RKB small component through <sigma.p chi|r|sigma.p chi> = <p chi| r |p chi> + i sigma.<p chi x r p chi>,
    whose spin-free part dominates; evaluated here exactly with libcint int1e_sprsp)."""
    n = mol.nao_nr()
    r = mol.intor("int1e_r")                                    # (3, n, n)
    D = st.dm4
    DL = D[:n, :n] + D[n:2 * n, n:2 * n]
    el = np.einsum("xij,ji->x", r, DL, optimize=True).real
    DS = D[2 * n:, 2 * n:]
    if np.abs(DS).max() > 0:
        from pyscf import lib
        c = lib.param.LIGHT_SPEED
        sp = mol.intor("int1e_sprsp")                          # (3 x 4, n, n): r_x..r_z each with [x, y, z, 0] comps
        sp = sp.reshape(3, 4, n, n)
        from catrina.engine.density_descriptors import _sigma_dot_grids
        for k in range(3):
            W = _sigma_dot_grids(sp[k][:, None])[0]
            el[k] += (np.einsum("ij,ji->", W, DS) / (4 * c * c)).real
    nuc = mol.atom_charges() @ mol.atom_coords()
    return nuc - el


def optimize(surface, coords0, gtol=3e-5, max_iter=100, on_step=None):
    """BFGS minimum; ``on_step(coords_bohr, energy, gradient, step)`` is called after every step (CATRINA writes
    the restart checkpoint there, so a job killed by the time limit continues from its last geometry)."""
    from scipy.optimize import minimize
    hist = []

    def fun(x):
        e = surface.energy(x)
        g = surface.gradient(x)
        hist.append({"energy": e, "max_gradient": float(np.abs(g).max())})
        surface.log(f"optimization step {len(hist)}: E = {e:.10f}  max|g| = {np.abs(g).max():.2e}")
        if on_step is not None:
            try:
                on_step(np.asarray(x).reshape(-1, 3), e, g, len(hist))
            except Exception as exc:                      # a restart file never stops the optimization
                surface.log(f"restart checkpoint not written: {exc}")
        return e, g
    res = minimize(fun, np.asarray(coords0, float).reshape(-1), jac=True, method="BFGS",
                   options={"gtol": gtol, "maxiter": max_iter, "norm": np.inf})
    return {"coords_bohr": res.x.reshape(-1, 3), "energy": float(res.fun), "converged": bool(res.success)
            or (hist and hist[-1]["max_gradient"] < gtol), "iterations": len(hist), "history": hist,
            "message": str(res.message)}


# atomic masses (u) of common isotopes (AME2020, Wang et al., Chin. Phys. C 45, 030003 (2021))
ISOTOPE_MASSES = {("H", 1): 1.00782503223, ("H", 2): 2.01410177812, ("H", 3): 3.0160492779,
                  ("C", 12): 12.0, ("C", 13): 13.00335483507, ("N", 14): 14.00307400443, ("N", 15): 15.00010889888,
                  ("O", 16): 15.99491461957, ("O", 17): 16.99913175650, ("O", 18): 17.99915961286,
                  ("Cl", 35): 34.968852682, ("Cl", 37): 36.965902602, ("Br", 79): 78.9183376, ("Br", 81): 80.9162897}


def masses(mol, mass_numbers=None):
    """Atomic masses (u) for the vibrational analysis: the most abundant isotope of each element, or the
    isotope given per atom index in ``mass_numbers`` ({index: A}, e.g. {1: 2} for one deuterium). Isotopes not
    in ISOTOPE_MASSES use the mass number itself (error < 0.1 % beyond hydrogen; stated in the output)."""
    from pyscf.data.elements import COMMON_ISOTOPE_MASSES
    A_main = np.asarray(mol.atom_mass_list(isotope_avg=False), int)        # mass numbers of the main isotopes
    m = np.array([ISOTOPE_MASSES.get((mol.atom_pure_symbol(i), int(A_main[i])),
                                     COMMON_ISOTOPE_MASSES[int(mol.atom_charge(i))]) for i in range(mol.natm)], float)
    for i, A in (mass_numbers or {}).items():
        sym = mol.atom_pure_symbol(int(i))
        m[int(i)] = ISOTOPE_MASSES.get((sym, int(A)), float(A))
    return m


def harmonic(surface, coords, with_ir=True, mass_numbers=None):
    """Harmonic frequencies (cm^-1, imaginary ones negative) and normal modes; IR intensities (km/mol)."""
    x = np.asarray(coords, float).reshape(-1)
    nat = len(x) // 3
    H = np.zeros((len(x), len(x)))
    dmu = np.zeros((len(x), 3))
    for i in range(len(x)):
        d = np.zeros_like(x); d[i] = surface.h
        H[i] = (surface.gradient(x + d) - surface.gradient(x - d)) / (2 * surface.h)
        if with_ir:
            dmu[i] = (surface.dipole(x + d) - surface.dipole(x - d)) / (2 * surface.h)
    H = 0.5 * (H + H.T)
    mass = masses(surface.mol, mass_numbers)
    m = np.repeat(mass, 3) * AMU_ME
    Hm = H / np.sqrt(np.outer(m, m))
    # Eckart projection of translations and rotations
    X = x.reshape(nat, 3)
    mm = mass * AMU_ME
    com = (mm[:, None] * X).sum(0) / mm.sum()
    Xc = X - com
    vecs = []
    for k in range(3):
        t = np.zeros((nat, 3)); t[:, k] = 1.0
        vecs.append((t * np.sqrt(mm)[:, None]).reshape(-1))
    for k in range(3):
        axis = np.zeros(3); axis[k] = 1.0
        rv = np.cross(axis, Xc) * np.sqrt(mm)[:, None]
        vecs.append(rv.reshape(-1))
    Q, R = np.linalg.qr(np.array(vecs).T)
    keep = np.abs(np.diag(R)) > 1e-6
    Q = Q[:, keep]
    P = np.eye(len(x)) - Q @ Q.T
    w, V = np.linalg.eigh(P @ Hm @ P)
    order = np.argsort(w)
    w, V = w[order], V[:, order]
    nz = len(x) - Q.shape[1]
    idx = np.argsort(-np.abs(np.diag(V.T @ (Q @ Q.T) @ V)))[: Q.shape[1]]        # remove the projected modes
    vib = [k for k in range(len(w)) if k not in set(idx)]
    freqs = np.array([math.copysign(math.sqrt(abs(w[k])), w[k]) for k in vib]) * HARTREE_CM
    modes = V[:, vib]
    out = {"frequencies_cm1": freqs, "modes_mass_weighted": modes, "hessian": H, "n_vibrations": nz,
           "masses_u": mass.tolist()}
    if with_ir:
        dmudq = (dmu.T / np.sqrt(m)) @ modes                 # (3, nvib), au / sqrt(m_e)
        # (dmu/dQ)^2 with Q in sqrt(amu) bohr: factor AMU_ME from sqrt(m_e) -> sqrt(amu), then 974.88 km/mol
        out["ir_intensities_km_mol"] = np.sum(dmudq ** 2, axis=0) * AMU_ME * AU_TO_KMMOL
    return out
