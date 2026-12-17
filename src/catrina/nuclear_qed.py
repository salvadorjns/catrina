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


class NuclearModel:
    """Per-element Fermi and/or Uehling expansions for a molecule (Gaussian rms radii of catrina.nuclear)."""

    def __init__(self, mol, fermi=True, uehling=False, mass_numbers=None, r_rms_fm=None):
        self.mol, self.fermi, self.uehling = mol, fermi, uehling
        self.terms = {}            # atom index -> (zetas, coeffs): U(r) = -Z sum c erf()/r (total model)
        self.exact, self.r_nuc = {}, {}
        self.report = []
        bohr_fm = nuclear.PYSCF_BOHR_IN_FM
        for ia in range(mol.natm):
            z = int(round(mol.atom_charge(ia)))
            sym = mol.atom_pure_symbol(ia)
            A = nuclear.mass_number(z, mass_numbers, sym)
            rrms = (r_rms_fm or {}).get(sym, nuclear.rms_radius_fm(A))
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
                zu, cu, eu = fit_erf_expansion(ru, ru * uu, 0.0, zetas=np.geomspace(1e2, 1e13, 48))
                zs_all += list(zu); cf_all += list(cu)
                entry["uehling_fit_max_rel_error"] = eu
                from scipy.interpolate import CubicSpline as _CS
                _su = _CS(np.log(ru), ru * uu)
                exact.append(lambda x, _su=_su, r0=ru[0], r1=ru[-1]: np.where(
                    x < r1, _su(np.log(np.clip(x, r0, r1))) / np.maximum(x, 1e-300), 0.0))
            self.terms[ia] = (np.array(zs_all), np.array(cf_all))
            self.exact[ia] = exact
            self.r_nuc[ia] = rrms / bohr_fm
            self.report.append(entry)

    def exact_potential(self, ia, r):
        r = np.asarray(r, float)
        return self.mol.atom_charge(ia) * sum(f(r) for f in self.exact[ia])

    def _correction(self, ia, r_cut=0.05):
        """Matrix elements of (exact - fitted) potential of atom ia by direct quadrature (piecewise Gauss-Legendre
        radial x Lebedev 302): V (n, n) and W4 (4, n, n) in the scalar AO basis. The difference is confined to the
        nucleus and the Compton-wavelength region, so the fit error does not reach the integrals."""
        from pyscf.dft import LebedevGrid, numint
        mol = self.mol
        R = self.r_nuc[ia]
        edges = [0.0, 0.5 * R, 1.5 * R, 3 * R, 10 * R, 1e-3, 5e-3, r_cut]
        edges = sorted(set(e for e in edges if e <= r_cut))
        xg, wg = np.polynomial.legendre.leggauss(64)
        rs, ws = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            rs.append(0.5 * (b - a) * xg + 0.5 * (b + a)); ws.append(0.5 * (b - a) * wg)
        rs, ws = np.concatenate(rs), np.concatenate(ws)
        ang = LebedevGrid.MakeAngularGrid(302)
        P = (rs[:, None, None] * ang[None, :, :3]).reshape(-1, 3) + mol.atom_coord(ia)
        W = (4 * math.pi * rs ** 2 * ws)[:, None] * ang[None, :, 3]
        dU = (self.exact_potential(ia, rs) - self.potential(ia, rs))[:, None] * np.ones((1, len(ang)))
        wd = (W * dU).reshape(-1)
        ao = numint.eval_ao(mol, P, deriv=1)
        V = np.einsum("g,gi,gj->ij", wd, ao[0], ao[0])
        g = ao[1:4]                                               # (3, g, n)
        W4 = np.zeros((4,) + V.shape)
        W4[3] = np.einsum("g,kgi,kgj->ij", wd, g, g)
        for k, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):     # (grad mu x grad nu)_k
            W4[k] = np.einsum("g,gi,gj->ij", wd, g[a], g[b]) - np.einsum("g,gi,gj->ij", wd, g[b], g[a])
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
        if self.fermi or self.uehling:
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
