"""Fermi nuclear charge distribution and the Uehling vacuum-polarization potential as one-electron operators.

Both potentials are written as short sums of Gaussian-charge potentials,

    U(r) = - sum_k c_k erf(sqrt(zeta_k) r) / r ,

because the matrix elements of erf(sqrt(zeta) |r - R|)/|r - R| are analytic Gaussian integrals (libcint,
int1e_rinv / int1e_sprinvsp with a Gaussian rinv charge). The same expansion therefore serves the
nonrelativistic, X2C (W = <sigma.p U sigma.p>) and four-component Hamiltonians. The coefficients are fitted by
linear least squares to r U(r) on a logarithmic grid; the fit residual is reported and tested.

Fermi distribution (two-parameter): rho(r) = rho_0 / (1 + exp((r - c)/a)), a = t / (4 ln 3) with the
skin thickness t = 2.30 fm, and c fixed by the root-mean-square radius <r^2>^(1/2) (same r_rms as the
Gaussian model, catrina.nuclear). Potential of a spherical charge (unit charge):
V(r) = (1/r) int_0^r 4 pi r'^2 rho dr' + int_r^inf 4 pi r' rho dr'.

Uehling potential of a finite nucleus (Uehling 1935; Fullerton & Rinker 1976; radial form as in Ginges &
Berengut, Phys. Rev. A 93, 052509 (2016), eq. 3), electron potential energy in atomic units (alpha = 1/c):

    U_Ueh(r) = -(2 alpha^2 Z / 3) (1/r) int_0^inf dr' r' rho(r') int_1^inf dt sqrt(t^2-1) (1/t^3 + 1/(2t^5))
                 [exp(-2 c t |r-r'|) - exp(-2 c t (r+r'))],

rho normalized as int 4 pi r^2 rho = 1; for a point nucleus this reduces to
U = -(2 alpha Z / 3 pi r) int_1^inf dt sqrt(t^2-1)(1/t^2 + 1/(2t^4)) exp(-2 c t r).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import integrate, optimize

from catrina import nuclear

T_SKIN_FM = 2.30


def _c():
    from pyscf import lib
    return lib.param.LIGHT_SPEED


# ------------------------------------------------------------------------------------------------ Fermi
def fermi_parameters(r_rms_fm: float, t_fm: float = T_SKIN_FM):
    """(c, a) in fm of the Fermi distribution with the given rms radius and skin thickness."""
    a = t_fm / (4.0 * math.log(3.0))

    def rms(cc):
        r = np.linspace(0, cc + 30 * a, 20001)
        w = r ** 2 / (1 + np.exp((r - cc) / a))
        return math.sqrt(np.trapezoid(w * r ** 2, r) / np.trapezoid(w, r))
    c = optimize.brentq(lambda cc: rms(cc) - r_rms_fm, 0.05, 3 * r_rms_fm + 10)
    return c, a


def fermi_density(r, c, a):
    """Normalized (int 4 pi r^2 rho = 1) Fermi density; r, c, a in the same length unit."""
    r = np.asarray(r, float)
    rr = np.linspace(0, c + 40 * a, 40001)
    norm = 4 * math.pi * np.trapezoid(rr ** 2 / (1 + np.exp(np.clip((rr - c) / a, -700, 700))), rr)
    return 1.0 / (1 + np.exp(np.clip((r - c) / a, -700, 700))) / norm


def spherical_potential(r_grid, rho):
    """Potential (unit charge, positive) of a spherical density tabulated on an increasing grid from 0
    (cumulative Simpson integration; use a fine uniform grid for accuracy)."""
    q = integrate.cumulative_simpson(4 * math.pi * r_grid ** 2 * rho, x=r_grid, initial=0.0)
    c1 = integrate.cumulative_simpson(4 * math.pi * r_grid * rho, x=r_grid, initial=0.0)
    outer = c1[-1] - c1
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(r_grid > 0, q / np.maximum(r_grid, 1e-300), 0.0) + outer
    v[0] = outer[0]
    return v


# ------------------------------------------------------------------------------------------------ Uehling
def _uehling_kernel_t():
    t = np.concatenate([1 + np.geomspace(1e-8, 1, 400)[:-1], np.geomspace(2, 2e4, 600)])
    w = np.sqrt(t * t - 1) * (1 / t ** 3 + 1 / (2 * t ** 5))
    return t, w


def uehling_point(r, z, c=None):
    """Electron potential energy of the point-nucleus Uehling potential (Hartree), r in bohr."""
    c = c or _c()
    alpha = 1.0 / c
    t, w = _uehling_kernel_t()
    r = np.atleast_1d(np.asarray(r, float))
    w2 = np.sqrt(t * t - 1) * (1 / t ** 2 + 1 / (2 * t ** 4))
    out = np.array([np.trapezoid(w2 * np.exp(-2 * c * t * x), t) for x in r])
    return -(2 * alpha * z / (3 * math.pi)) * out / r


def uehling_finite(r, z, rho_r, rho, c=None):
    """Electron potential energy of the Uehling potential of a spherical nucleus with normalized density
    rho tabulated on rho_r (bohr)."""
    c = c or _c()
    alpha = 1.0 / c
    t, w = _uehling_kernel_t()
    r = np.atleast_1d(np.asarray(r, float))
    out = np.empty(len(r))
    for i, x in enumerate(r):
        d1 = np.abs(x - rho_r)[:, None]
        d2 = (x + rho_r)[:, None]
        K = np.trapezoid(w[None, :] * (np.exp(-2 * c * t[None, :] * d1) - np.exp(-2 * c * t[None, :] * d2)), t, axis=1)
        out[i] = np.trapezoid(rho_r * rho * K, rho_r)
    return -(2 * alpha * alpha * z / 3.0) * out / r


# ------------------------------------------------------------------------------------------------ self-energy, WK
# Effective QED potentials beyond the Uehling term, as electron potential energies (Hartree, r in bohr), written
# with the potential of the finite nucleus Phi(r) = -U_nuc(r) in place of Z/r (as in DIRAC: Sunaga, Salman &
# Saue, J. Chem. Phys. 157, 164101 (2022), following Thierfelder & Schwerdtfeger).
#
# Flambaum-Ginges radiative potential (Phys. Rev. A 72, 052115 (2005), eqs. 7-12; natural units there,
# hbar = c = 1, 1/m = reduced Compton wavelength = alpha bohr):
#   electric, high frequency  U_f = + A(Z,r) (alpha/pi) Phi(r) K_e(2cr)
#       K_e(x) = int_1^inf dt e^{-xt}/sqrt(t^2-1) [ (1 - 1/(2t^2)) (ln(t^2-1) + 4 ln(1/(Z alpha) + 1/2)) - 3/2 + 1/t^2 ]
#       A(Z,r) = (1.071 - 1.976 x^2 - 2.128 x^3 + 0.169 x^4) cr/(cr + 0.07 (Z alpha)^2),  x = (Z - 80) alpha
#   electric, low frequency   U_l = + B(Z) Z^4 alpha^3 exp(-Z r),  B(Z) = 0.074 + 0.35 Z alpha
#   magnetic form factor      V_g = -(alpha^2/4pi) i gamma . grad[ Phi(r) (K_m(2cr) - 1) ],
#       K_m(x) = int_1^inf dt e^{-xt} / (t^2 sqrt(t^2-1))     (a 4x4 operator coupling large and small components)
#   Wichmann-Kroll (simple form, eq. 12, taken with the factor 2/3 of eq. 11)
#       U_WK = + (2/3) (2 alpha/3pi) Phi(r) 0.092 Z^2 alpha^2 / (1 + (1.62 c r)^4)
# Signs: the electron potential energy is minus the electrostatic potential of FG; U_f, U_l and U_WK raise the
# s levels (Lamb shift), the Uehling term lowers them.
# Pyykko-Zhao model self-energy (J. Phys. B 36, 1469 (2003)): U_PZ = B(Z) exp(-beta(Z) r^2), Hartree and bohr,
#   B = -48.6116 + 1.53666 Z + 0.0301129 Z^2,  beta = -12751.3 + 916.038 Z + 5.7797 Z^2, fitted for 29 <= Z <= 83.

def _cosh_grid(xmin, n=4000):
    """u grid for t = cosh(u) integrals: dense at u -> 0 (the 1/sqrt(t^2-1) end) and long enough that
    exp(-x cosh u) < 1e-30 for the smallest x."""
    umax = math.acosh(max(80.0 / max(xmin, 1e-12), 1.0 + 1e-9)) + 1.0
    u = np.concatenate([np.geomspace(1e-12, 1e-2, n // 4, endpoint=False), np.linspace(1e-2, umax, 3 * n // 4)])
    return u


def kernel_ke(x, z, c=None):
    """FG electric form-factor kernel K_e(x) (with t = cosh u: dt/sqrt(t^2-1) = du)."""
    c = c or _c()
    alpha = 1.0 / c
    x = np.atleast_1d(np.asarray(x, float))
    u = _cosh_grid(x.min())
    t = np.cosh(u)
    lt = 2.0 * np.log(np.sinh(u))                      # ln(t^2 - 1)
    br = (1 - 0.5 / t ** 2) * (lt + 4 * math.log(1.0 / (z * alpha) + 0.5)) - 1.5 + 1 / t ** 2
    out = np.empty(len(x))
    for i, xi in enumerate(x):
        out[i] = np.trapezoid(np.exp(-xi * t) * br, u)
    return out


def kernel_km(x):
    """FG magnetic form-factor kernel K_m(x) = int_1^inf e^{-xt}/(t^2 sqrt(t^2-1)) dt (K_m(0) = 1)."""
    x = np.atleast_1d(np.asarray(x, float))
    u = _cosh_grid(x.min())
    t = np.cosh(u)
    return np.array([np.trapezoid(np.exp(-xi * t) / t ** 2, u) for xi in x])


def fg_a(z, r, c=None):
    c = c or _c()
    alpha = 1.0 / c
    x = (z - 80) * alpha
    return (1.071 - 1.976 * x ** 2 - 2.128 * x ** 3 + 0.169 * x ** 4) * (c * r) / (c * r + 0.07 * (z * alpha) ** 2)


def fg_b(z, c=None):
    return 0.074 + 0.35 * z / (c or _c())


def se_fg_electric(r, z, phi, c=None):
    """U_f + U_l (Hartree) on r (bohr); phi = nuclear electrostatic potential Phi(r) (= Z/r for a point nucleus)."""
    c = c or _c()
    alpha = 1.0 / c
    r = np.asarray(r, float)
    uf = fg_a(z, r, c) * (alpha / math.pi) * phi * kernel_ke(2 * c * r, z, c)
    ul = fg_b(z, c) * z ** 4 * alpha ** 3 * np.exp(-z * r)
    return uf + ul


def fg_magnetic_f(r, z, phi, c=None):
    """F(r) = Phi(r) (K_m(2cr) - 1) of the FG magnetic term (V_g = -(alpha^2/4pi) i gamma . grad F)."""
    c = c or _c()
    return phi * (kernel_km(2 * c * np.asarray(r, float)) - 1.0)


def wichmann_kroll_simple(r, z, phi, c=None):
    """(2/3) x FG simple Wichmann-Kroll potential energy (Hartree)."""
    c = c or _c()
    alpha = 1.0 / c
    r = np.asarray(r, float)
    return (2.0 / 3.0) * (2 * alpha / (3 * math.pi)) * phi * 0.092 * (z * alpha) ** 2 / (1 + (1.62 * c * r) ** 4)


PZ_RANGE = (29, 83)


def se_pyykko_zhao(r, z):
    b = -48.6116 + 1.53666 * z + 0.0301129 * z * z
    beta = -12751.3 + 916.038 * z + 5.7797 * z * z
    return b * np.exp(-beta * np.asarray(r, float) ** 2)


# ------------------------------------------------------------------------------------------------ fitting
def fit_erf_expansion(r, rU, total, zetas=None, positive=False):
    """Coefficients c_k with sum_k c_k erf(sqrt(zeta_k) r) ~= -rU(r) and sum_k c_k = total.

    rU is r times the electron potential energy for unit charge. The residual is weighted by 1/|rU|, i.e. the
    fit controls the relative error of the potential itself at every r (inside the nucleus as well, where the
    1s density is probed). positive=True: non-negative coefficients (a positive charge distribution, as for
    the nucleus), renormalized to sum = total. Returns (zetas, coeffs, max relative error of U)."""
    from scipy.optimize import nnls
    from scipy.special import erf
    if zetas is None:
        zetas = np.geomspace(1e1, 1e14, 64)
    target = -np.asarray(rU, float)
    A = erf(np.sqrt(zetas)[None, :] * r[:, None])
    scale = np.maximum(np.abs(target), 1e-12 * np.abs(target).max())
    if positive:
        coef, _ = nnls(A / scale[:, None], target / scale, maxiter=50 * len(zetas))
        coef = coef * total / coef.sum()
    else:
        A1 = A[:, :-1] - A[:, -1:]
        b1 = target - total * A[:, -1]
        sol, *_ = np.linalg.lstsq(A1 / scale[:, None], b1 / scale, rcond=1e-14)
        coef = np.append(sol, total - sol.sum())
    fit = A @ coef
    err = float(np.max(np.abs(fit - target) / scale))
    return zetas, coef, err


_ELEMENT_CACHE = {}


class NuclearModel:
    """Per-element Fermi and/or Uehling expansions for a molecule (Gaussian rms radii of catrina.nuclear)."""

    def __init__(self, mol, fermi=True, uehling=False, mass_numbers=None, r_rms_fm=None, self_energy=None,
                 wichmann_kroll=False, magnetic=True):
        """self_energy: None, 'fg' (Flambaum-Ginges: electric + magnetic form factors) or 'pz' (Pyykko-Zhao);
        wichmann_kroll: add the simple FG Wichmann-Kroll potential; magnetic=False drops the FG magnetic term."""
        self.mol, self.fermi, self.uehling = mol, fermi, uehling
        self.self_energy = (self_energy or "").lower() or None
        if self.self_energy not in (None, "fg", "pz"):
            raise ValueError("self_energy must be None, 'fg' or 'pz'")
        self.wichmann_kroll = bool(wichmann_kroll)
        self.magnetic = bool(magnetic) and self.self_energy == "fg"
        self.terms = {}            # atom index -> (zetas, coeffs): U(r) = -Z sum c erf()/r (total model)
        self.mag_terms = {}        # atom index -> short-range part of the FG magnetic F(r)/Z (callable)
        self.n_nuc_terms = {}
        self.r_cut = {}
        self.exact, self.r_nuc = {}, {}
        self.report = []
        bohr_fm = nuclear.PYSCF_BOHR_IN_FM
        for ia in range(mol.natm):
            z = int(round(mol.atom_charge(ia)))
            sym = mol.atom_pure_symbol(ia)
            A = nuclear.mass_number(z, mass_numbers, sym)
            rrms = (r_rms_fm or {}).get(sym, nuclear.rms_radius_fm(A))
            key = (z, A, round(float(rrms), 10), bool(fermi), bool(uehling), self.self_energy, self.wichmann_kroll,
                   self.magnetic)
            hit = _ELEMENT_CACHE.get(key)
            if hit is not None:                  # radial data depend on the element only, not on the geometry
                zs_, cf_, exact_, entry_, rcut_, mag_, nn_ = hit
                self.terms[ia] = (zs_, cf_)
                self.exact[ia] = exact_
                self.r_nuc[ia] = rrms / bohr_fm
                self.r_cut[ia] = rcut_
                self.n_nuc_terms[ia] = nn_
                if mag_ is not None:
                    self.mag_terms[ia] = mag_
                e_ = dict(entry_); e_["atom"] = ia
                self.report.append(e_)
                continue
            r = np.geomspace(1e-9, 2.0, 1500)                     # bohr
            use_fermi = fermi
            if fermi:
                try:
                    cc, aa = fermi_parameters(rrms)
                except ValueError:                # light nuclei: r_rms below the minimum of the t = 2.30 fm Fermi shape
                    use_fermi = False
            if use_fermi:
                rr = np.linspace(0.0, cc + 40 * aa, 40001) / bohr_fm             # rho < 1e-17 rho_0 beyond
                rho = fermi_density(rr * bohr_fm, cc, aa) * bohr_fm ** 3
                vn = spherical_potential(rr, rho)
                from scipy.interpolate import CubicSpline
                rU = np.where(r < rr[-1], -CubicSpline(rr, vn)(np.minimum(r, rr[-1])) * r, -1.0)
                far = r > rr[-1]
                rU[far] = -1.0
            else:
                zeta = 1.5 / (rrms / bohr_fm) ** 2                 # = nuclear.gaussian_zeta(A) for the default radius
                from scipy.special import erf
                rU = -erf(np.sqrt(zeta) * r)
                rr = np.concatenate([[0.0], np.geomspace(1e-7, 20 / math.sqrt(zeta), 4000)])
                rho = (zeta / math.pi) ** 1.5 * np.exp(-zeta * rr ** 2)
                cc = aa = None
            if use_fermi:
                zn = nuclear.gaussian_zeta(A)
                # 40 exponents around the Gaussian-model exponent; relative error of the potential < 1e-5
                zs, cf, err = fit_erf_expansion(r, rU, 1.0, zetas=np.geomspace(zn / 30, zn * 300, 40))
            else:                                                  # the Gaussian nucleus is one exact term
                zs, cf, err = np.array([zeta]), np.array([1.0]), 0.0
            entry = {"atom": ia, "Z": z, "A": A, "r_rms_fm": rrms, "fermi_c_fm": cc, "fermi_a_fm": aa,
                     "charge_distribution": "fermi" if use_fermi else ("gaussian (Fermi not applicable to this "
                                                                       "light nucleus)" if fermi else "gaussian"),
                     "nuclear_fit_max_rel_error": err}
            zs_all, cf_all = list(zs), list(cf)
            self.n_nuc_terms[ia] = len(zs)
            exact = []                                             # exact radial potentials (unit charge) -> correction
            if use_fermi:
                from scipy.interpolate import CubicSpline as _CS
                _sp = _CS(rr, vn)
                _rmax = rr[-1]
                exact.append(lambda x, _sp=_sp, _rmax=_rmax: np.where(x < _rmax, -_sp(np.minimum(x, _rmax)),
                                                                       -1.0 / np.maximum(x, 1e-300)))
            else:
                exact.append(lambda x, zeta=zeta: -erf(math.sqrt(zeta) * x) / np.maximum(x, 1e-300))
            if uehling:
                ru = np.geomspace(1e-7, 0.05, 220)
                sub = max(1, len(rr) // 2000)                    # 2000 points suffice for the folding integral
                uu = uehling_finite(ru, 1.0, rr[::sub], rho[::sub])            # unit charge
                # short-ranged (Compton wavelength): integrated by quadrature around the nucleus (_correction),
                # no Gaussian-charge expansion (which would cost one libcint integral per exponent)
                entry["uehling"] = "radial quadrature (r < 0.05 bohr)"
                from scipy.interpolate import CubicSpline as _CS
                _su = _CS(np.log(ru), ru * uu)
                exact.append(lambda x, _su=_su, r0=ru[0], r1=ru[-1]: np.where(
                    x < r1, _su(np.log(np.clip(x, r0, r1))) / np.maximum(x, 1e-300), 0.0))
            r_cut = 0.05
            phi_of = (lambda x, f0=exact[0]: -float(z) * f0(np.asarray(x, float)))     # Phi(r) of the finite nucleus
            extra = []
            if self.self_energy == "fg":
                extra.append(("self_energy_fg_electric", lambda x: se_fg_electric(x, z, phi_of(x)), min(40.0 / z, 5.0)))
            elif self.self_energy == "pz":
                if not PZ_RANGE[0] <= z <= PZ_RANGE[1]:
                    entry["self_energy_pz"] = (f"not applied: the Pyykko-Zhao fit covers {PZ_RANGE[0]} <= Z <= "
                                               f"{PZ_RANGE[1]}")
                else:
                    beta = -12751.3 + 916.038 * z + 5.7797 * z * z
                    extra.append(("self_energy_pz", lambda x: se_pyykko_zhao(x, z), 8.0 / math.sqrt(beta)))
            if self.wichmann_kroll:
                extra.append(("wichmann_kroll", lambda x: wichmann_kroll_simple(x, z, phi_of(x)), 0.15))
            for label, fun, rmax in extra:
                rq = np.geomspace(1e-9, rmax, 600)
                uq = fun(rq) / z                                                    # unit-charge convention
                entry[label] = f"radial quadrature (r < {rmax:.3g} bohr)"
                from scipy.interpolate import CubicSpline as _CS
                _sq = _CS(np.log(rq), rq * uq)
                exact.append(lambda x, _sq=_sq, r0=rq[0], r1=rq[-1]: np.where(
                    x < r1, _sq(np.log(np.clip(x, r0, r1))) / np.maximum(x, 1e-300), 0.0))
                r_cut = max(r_cut, rmax)
            if self.magnetic:
                # F = Phi (K_m - 1) = -Phi + Phi K_m: the long-range part -Phi (the anomalous moment in the field of
                # the nucleus) uses the Gaussian-charge expansion of the nucleus, the short-range Phi K_m(2cr)
                # (Compton wavelength) is integrated by radial quadrature
                rm = np.geomspace(1e-9, 0.05, 600)
                fs = phi_of(rm) * kernel_km(2 * _c() * rm) / z
                from scipy.interpolate import CubicSpline as _CS
                _sm = _CS(np.log(rm), rm * fs)
                fshort = (lambda x, _sm=_sm, r0=rm[0], r1=rm[-1]: np.where(
                    x < r1, _sm(np.log(np.clip(x, r0, r1))) / np.maximum(x, 1e-300), 0.0))
                self.mag_terms[ia] = fshort
                entry["self_energy_fg_magnetic"] = "long range: nuclear charge expansion; short range: quadrature"
            if self.self_energy:
                entry["self_energy"] = self.self_energy
            if self.wichmann_kroll:
                entry["wichmann_kroll"] = "FG simple form x 2/3"
            self.terms[ia] = (np.array(zs_all), np.array(cf_all))
            self.exact[ia] = exact
            self.r_nuc[ia] = rrms / bohr_fm
            self.r_cut[ia] = r_cut
            self.report.append(entry)
            if len(_ELEMENT_CACHE) > 64:
                _ELEMENT_CACHE.clear()
            _ELEMENT_CACHE[key] = (self.terms[ia][0], self.terms[ia][1], exact, dict(entry), r_cut,
                                   self.mag_terms.get(ia), self.n_nuc_terms[ia])

    def exact_potential(self, ia, r):
        r = np.asarray(r, float)
        return self.mol.atom_charge(ia) * sum(f(r) for f in self.exact[ia])

    def _correction(self, ia, r_cut=None):
        """Matrix elements of (exact - fitted) potential of atom ia by direct quadrature (piecewise Gauss-Legendre
        radial x Lebedev 302): V (n, n) and W4 (4, n, n) in the scalar AO basis. The difference is the fit error of
        the nuclear charge distribution plus the short-ranged QED potentials (Uehling, self-energy, Wichmann-Kroll),
        which are integrated here in full; all are confined to the nucleus, the Compton-wavelength region or (FG
        low-frequency term) to r < 40/Z bohr."""
        from pyscf.dft import LebedevGrid
        mol = self.mol
        r_cut = self.r_cut.get(ia, 0.05) if r_cut is None else r_cut
        rs, ws = self._radial(ia, r_cut)
        ang = LebedevGrid.MakeAngularGrid(302)
        dU = self.exact_potential(ia, rs) - self.potential(ia, rs)
        n = mol.nao_nr()
        V = np.zeros((n, n))
        W4 = np.zeros((4, n, n))
        for P, wd, _ in self._grid_chunks(ia, rs, ws * dU, ang):
            ao = mol.eval_gto("GTOval_sph_deriv1", P)
            V += (ao[0] * wd[:, None]).T @ ao[0]
            g = ao[1:4]
            gw = g * wd[None, :, None]
            W4[3] += sum(gw[k].T @ g[k] for k in range(3))
            for k, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):     # (grad mu x grad nu)_k
                W4[k] += gw[a].T @ g[b] - gw[b].T @ g[a]
        return V, W4

    def potential(self, ia, r):
        from scipy.special import erf
        zs, cf = self.terms[ia]
        z = self.mol.atom_charge(ia)
        return -z * (erf(np.sqrt(zs)[None, :] * np.asarray(r)[:, None]) @ cf) / np.asarray(r)

    def matrices(self, spinor=False):
        """(V, W) one-electron matrices replacing the nuclear attraction of ``mol``: V = <U>, W = <sigma.p U sigma.p>
        (scalar AO basis: W as 4 components [x, y, z, 0] like int1e_spnucsp; spinor=True: j-adapted spinor basis)."""
        mol = self.mol
        nao = mol.nao_2c() if spinor else mol.nao_nr()
        V = np.zeros((nao, nao), complex if spinor else float)
        W = np.zeros((nao, nao), complex) if spinor else np.zeros((4, nao, nao))
        for ia, (zs, cf) in self.terms.items():
            z = mol.atom_charge(ia)
            with mol.with_rinv_at_nucleus(ia):
                for zeta, ck in zip(zs, cf):
                    if ck == 0:
                        continue
                    with mol.with_rinv_zeta(zeta):
                        if spinor:
                            V -= z * ck * mol.intor("int1e_rinv_spinor")
                            W -= z * ck * mol.intor("int1e_sprinvsp_spinor")
                        else:
                            V -= z * ck * mol.intor("int1e_rinv")
                            W -= z * ck * mol.intor("int1e_sprinvsp")
        if self.fermi or self.uehling or self.self_energy or self.wichmann_kroll:
            for ia in self.terms:
                dV, dW4 = self._correction(ia)
                if spinor:
                    from pyscf.symm import sph
                    from catrina.engine.density_descriptors import _sigma_dot_grids
                    ca, cb = sph.sph2spinor_coeff(mol)
                    U = np.vstack([ca, cb])
                    V += U.conj().T @ np.kron(np.eye(2), dV) @ U
                    W += U.conj().T @ _sigma_dot_grids(dW4[:, None])[0] @ U
                else:
                    V += dV
                    W += dW4
        return V, W

    # ---------------------------------------------------------------- FG magnetic form-factor term
    def magnetic_m(self):
        """M[k, l] = int mu (d_k F)(d_l nu) (3, 3, n, n) in the scalar AO basis for F = sum_A F_A(|r - R_A|) of the
        FG magnetic term, F_A = -Phi_A + Phi_A K_m(2cr): the long-range -Phi_A through the Gaussian-charge expansion
        of the nucleus (by parts: M = -<d_k mu|F|d_l nu> - <mu|F|d_k d_l nu>), the short-range part by quadrature."""
        mol = self.mol
        n = mol.nao_nr()
        M = np.zeros((3, 3, n, n))
        for ia, fshort in self.mag_terms.items():
            z = mol.atom_charge(ia)
            zs, cf = self._nuclear_terms(ia)
            with mol.with_rinv_at_nucleus(ia):
                for zeta, ck in zip(zs, cf):
                    if ck == 0:
                        continue
                    with mol.with_rinv_zeta(zeta):
                        a = mol.intor("int1e_iprinvip").reshape(3, 3, n, n)
                        b = mol.intor("int1e_ipiprinv").reshape(3, 3, n, n)
                    # F_long = -Phi = -Z c erf/r (the nuclear potential energy):  M = Z c (<d mu|R|d nu> + <mu|R|dd nu>)
                    M += z * ck * (a + b.transpose(0, 1, 3, 2))
            M += self._magnetic_quadrature(ia, fshort)
        return M

    def _nuclear_terms(self, ia):
        """Gaussian-charge expansion of the nuclear charge alone (first n_nuc terms of self.terms)."""
        zs, cf = self.terms[ia]
        k = self.n_nuc_terms.get(ia, len(zs))
        return zs[:k], cf[:k]

    def _magnetic_quadrature(self, ia, fshort, r_cut=0.05):
        """int mu (d_k F_s)(d_l nu) of the short-range part F_s = Z * fshort(r), plus the fit error of the nuclear
        potential in the long-range part (Fermi nuclei)."""
        from pyscf.dft import LebedevGrid
        mol = self.mol
        z = mol.atom_charge(ia)
        rs, ws = self._radial(ia, r_cut)
        h = 1e-6 * rs
        zs, cf = self._nuclear_terms(ia)
        nuc_exact = self.exact[ia][0]
        from scipy.special import erf
        def fit_nuc(y):
            return -(erf(np.sqrt(zs)[None, :] * y[:, None]) @ cf) / y
        # F_long = -Phi = +U_nuc (unit charge: nuclear potential energy U = -Phi/Z); fit error of U enters F
        def fcorr(y):
            return fshort(y) + (nuc_exact(y) - fit_nuc(y))
        dF = z * (fcorr(rs + h) - fcorr(rs - h)) / (2 * h)
        ang = LebedevGrid.MakeAngularGrid(302)
        out = np.zeros((3, 3, mol.nao_nr(), mol.nao_nr()))
        for P, wd, rhat in self._grid_chunks(ia, rs, ws * dF, ang):
            ao = mol.eval_gto("GTOval_sph_deriv1", P)
            out += np.einsum("g,gk,gi,lgj->klij", wd, rhat, ao[0], ao[1:4], optimize=True)
        return out

    def _radial(self, ia, r_cut):
        R = self.r_nuc[ia]
        edges = [0.0, 0.5 * R, 1.5 * R, 3 * R, 10 * R, 1e-3, 5e-3, 0.02, 0.05, 0.15, 0.4, 1.0, 2.5, 5.0, r_cut]
        edges = sorted(set(e for e in edges if e <= r_cut))
        xg, wg = np.polynomial.legendre.leggauss(48)
        rs, ws = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            rs.append(0.5 * (b - a) * xg + 0.5 * (b + a)); ws.append(0.5 * (b - a) * wg)
        return np.concatenate(rs), np.concatenate(ws)

    def _grid_chunks(self, ia, rs, wr, ang, block=20000):
        """(points, weights, radial unit vectors) in chunks of ~block points for the shells rs with radial weights wr."""
        cen = self.mol.atom_coord(ia)
        nang = len(ang)
        step = max(1, block // nang)
        for i in range(0, len(rs), step):
            r = rs[i:i + step]
            P = (r[:, None, None] * ang[None, :, :3]).reshape(-1, 3) + cen
            W = ((4 * math.pi * r ** 2 * wr[i:i + step])[:, None] * ang[None, :, 3]).reshape(-1)
            rhat = np.broadcast_to(ang[None, :, :3], (len(r), nang, 3)).reshape(-1, 3)
            yield P, W, rhat

    def magnetic_ls(self, spinor=False, spin_free=False):
        """Large-small block of the FG magnetic operator V_g = -(alpha^2/4pi) i gamma.grad F in the restricted
        kinetic-balance basis chi^S = (sigma.p) chi / (2c):
            <chi^L| V_g |chi^S> = -(alpha^2 / 8 pi c) [ tr M  +  i sigma . (eps M) ],   (eps M)_j = eps_jkl M_kl.
        Returns the spin-orbital matrix (2n x 2n, alpha block first), the j-adapted spinor matrix (spinor=True)
        or only the spin-free part -(alpha^2/8 pi c) tr M (spin_free=True, n x n). The small-large block is its
        adjoint."""
        from catrina.scf_native import _sigma_dot
        c = _c()
        pref = -1.0 / (8 * math.pi * c ** 3)                     # alpha^2/(8 pi c) with alpha = 1/c
        M = self.magnetic_m()
        m0 = pref * (M[0, 0] + M[1, 1] + M[2, 2])
        if spin_free:
            return m0
        mj = pref * np.array([M[1, 2] - M[2, 1], M[2, 0] - M[0, 2], M[0, 1] - M[1, 0]])
        so = _sigma_dot(np.array([mj[0], mj[1], mj[2], m0]))
        if not spinor:
            return so
        from pyscf.symm import sph
        ca, cb = sph.sph2spinor_coeff(self.mol)
        U = np.vstack([ca, cb])
        return U.conj().T @ so @ U
