"""Variational and diffusion Monte Carlo with a Slater-Jastrow trial function (CATRINA's own, numpy).

Trial function: psi_T = D_up D_down exp(J), Slater determinants of the RHF/ROHF orbitals (Gaussian basis), and
    J = sum_{i<j} a_ij r_ij / (1 + b r_ij)  -  sum_{i,A} Z_A r_iA / (1 + c r_iA),
a_ij = 1/2 (antiparallel) or 1/4 (parallel) and the electron-nucleus term giving the Kato cusp that Gaussian
orbitals lack (slope -Z_A at every nucleus), so the local energy stays finite at the coalescences.

DMC: importance-sampled drift-diffusion with all-electron moves, Metropolis acceptance on the Green's function
(Reynolds, Ceperley, Alder & Lester, J. Chem. Phys. 77, 5593 (1982)), the drift limited near nodes and nuclei
(Umrigar, Nightingale & Runge, J. Chem. Phys. 99, 2865 (1993)), the effective timestep tau * acceptance in the
branching factor, integer branching with a population-controlling trial energy, fixed-node (moves that change the
sign of psi_T are rejected), and a linear extrapolation of the mixed estimator to tau -> 0. For nodeless ground
states (He, H2, two-electron singlets) fixed-node DMC is exact: the result is the exact nonrelativistic energy
within the statistical error, independent of the basis and the Jastrow. Open source references: QMCPACK, CASINO
(free for academics), CHAMP.
"""
from __future__ import annotations

import numpy as np


class SlaterJastrow:
    def __init__(self, mf, b=1.0, c=None):
        mol = mf.mol
        self.mol = mol
        if mol.has_ecp():
            raise SystemExit("dmc: all-electron calculations only (no pseudopotential nonlocality here)")
        self.Z = mol.atom_charges().astype(float)
        self.RA = mol.atom_coords()
        na, nb = mol.nelec
        self.na, self.nb, self.N = na, nb, na + nb
        C = mf.mo_coeff
        if isinstance(C, (tuple, list)) or (np.ndim(C) == 3):
            self.Ca, self.Cb = C[0][:, :na], C[1][:, :nb]
        else:
            self.Ca, self.Cb = C[:, :na], C[:, :nb]
        self.spin = np.array([0] * na + [1] * nb)
        same = self.spin[:, None] == self.spin[None, :]
        self.a = np.where(same, 0.25, 0.5)
        self.b = float(b)
        self.c = np.asarray(c if c is not None else 16.0 * self.Z, float) * np.ones_like(self.Z)
        self.vnn = float(mol.energy_nuc())

    # orbitals with gradients and laplacians at all electrons of all walkers
    def _orbitals(self, R):
        W, N, _ = R.shape
        ao = self.mol.eval_gto("GTOval_sph_deriv2", R.reshape(-1, 3))      # (10, W*N, nao)
        lap = ao[4] + ao[7] + ao[9]
        out = []
        for C, sl in ((self.Ca, slice(0, self.na)), (self.Cb, slice(self.na, self.N))):
            n = C.shape[1]
            if n == 0:
                out.append(None)
                continue
            v = np.einsum("dpa,ai->dpi", np.stack([ao[0], ao[1], ao[2], ao[3], lap]), C).reshape(5, W, N, n)[:, :, sl]
            out.append(v)
        return out

    def evaluate(self, R):
        """log|psi|, sign, grad log psi (W,N,3), local energy (W)."""
        W, N, _ = R.shape
        logp = np.zeros(W)
        sign = np.ones(W)
        grad = np.zeros((W, N, 3))
        lapD = np.zeros(W)
        for v, sl in zip(self._orbitals(R), (slice(0, self.na), slice(self.na, self.N))):
            if v is None:
                continue
            A = v[0]                                                 # (W, n_el, n_orb)
            s, ld = np.linalg.slogdet(A)
            logp += ld
            sign *= s
            Ai = np.linalg.inv(A)                                    # (W, n_orb, n_el)
            g = np.einsum("wji,dwij->wid", Ai, v[1:4])               # grad_i ln D
            grad[:, sl] += g
            lapD += np.einsum("wji,wij->w", Ai, v[4])
        # Jastrow
        lapJ = np.zeros(W)
        gJ = np.zeros((W, N, 3))
        Jv = np.zeros(W)
        iu, ju = np.triu_indices(N, 1)
        if N > 1:
            d = R[:, iu] - R[:, ju]
            r = np.linalg.norm(d, axis=-1)
            a = self.a[iu, ju]
            den = 1 + self.b * r
            Jv += np.sum(a * r / den, axis=1)
            up = a / den ** 2
            upp = -2 * a * self.b / den ** 3
            gv = (up / r)[..., None] * d
            np.add.at(gJ, (slice(None), iu), gv)
            np.add.at(gJ, (slice(None), ju), -gv)
            lapJ += 2 * np.sum(upp + 2 * up / r, axis=1)
        d = R[:, :, None, :] - self.RA[None, None]
        r = np.linalg.norm(d, axis=-1)                               # (W, N, A)
        den = 1 + self.c * r
        Jv += np.sum(-self.Z * r / den, axis=(1, 2))
        cp = -self.Z / den ** 2
        cpp = 2 * self.Z * self.c / den ** 3
        gJ += np.sum((cp / r)[..., None] * d, axis=2)
        lapJ += np.sum(cpp + 2 * cp / r, axis=(1, 2))
        logp += Jv
        # local kinetic energy: -1/2 sum_i [lap D/D + 2 grad lnD . grad J + lap J + |grad J|^2]
        gD = grad.copy()
        grad = gD + gJ
        T = -0.5 * (lapD + 2 * np.sum(gD * gJ, axis=(1, 2)) + lapJ + np.sum(gJ * gJ, axis=(1, 2)))
        V = -np.sum(self.Z / r, axis=(1, 2)) + self.vnn
        if N > 1:
            V += np.sum(1.0 / np.linalg.norm(R[:, iu] - R[:, ju], axis=-1), axis=1)
        return logp, sign, grad, T + V


def _limit(v, tau):
    """Umrigar's drift limit: v (-1 + sqrt(1 + 2 v^2 tau)) / (v^2 tau), per electron."""
    v2 = np.sum(v * v, axis=-1, keepdims=True)
    f = np.where(v2 * tau > 1e-12, (-1 + np.sqrt(1 + 2 * v2 * tau)) / np.maximum(v2 * tau, 1e-300), 1.0)
    return v * f


def _initial(trial, W, rng):
    """Electrons around the nuclei (by charge), 1 bohr Gaussian spread."""
    mol = trial.mol
    sites = np.repeat(np.arange(mol.natm), np.maximum(1, np.round(trial.Z).astype(int)))
    R = np.empty((W, trial.N, 3))
    for w in range(W):
        R[w] = trial.RA[rng.choice(sites, trial.N)] + rng.normal(size=(trial.N, 3)) * 0.7
    return R


def vmc(trial, R, steps, tau, rng):
    lp, sg, g, el = trial.evaluate(R)
    acc = 0.0
    E = []
    for _ in range(steps):
        vb = _limit(g, tau)
        Rn = R + tau * vb + np.sqrt(tau) * rng.normal(size=R.shape)
        lpn, sgn_, gn, eln = trial.evaluate(Rn)
        vbn = _limit(gn, tau)
        logG_f = -np.sum((Rn - R - tau * vb) ** 2, axis=(1, 2)) / (2 * tau)
        logG_b = -np.sum((R - Rn - tau * vbn) ** 2, axis=(1, 2)) / (2 * tau)
        ok = np.log(rng.random(len(R))) < 2 * (lpn - lp) + logG_b - logG_f
        R[ok], lp[ok], sg[ok], g[ok], el[ok] = Rn[ok], lpn[ok], sgn_[ok], gn[ok], eln[ok]
        acc += ok.mean()
        E.append(el.mean())
    return R, np.array(E), acc / steps


def dmc(trial, R, steps, tau, target, rng, e_trial):
    """Fixed-node DMC at one timestep; returns the mixed-estimator series (one value per step)."""
    lp, sg, g, el = trial.evaluate(R)
    E, ET = [], e_trial
    for it in range(steps):
        W = len(R)
        vb = _limit(g, tau)
        Rn = R + tau * vb + np.sqrt(tau) * rng.normal(size=R.shape)
        lpn, sgn_, gn, eln = trial.evaluate(Rn)
        vbn = _limit(gn, tau)
        logG_f = -np.sum((Rn - R - tau * vb) ** 2, axis=(1, 2)) / (2 * tau)
        logG_b = -np.sum((R - Rn - tau * vbn) ** 2, axis=(1, 2)) / (2 * tau)
        pacc = np.minimum(1.0, np.exp(np.minimum(0.0, 2 * (lpn - lp) + logG_b - logG_f)))
        pacc = np.where(sgn_ == sg, pacc, 0.0)                     # fixed node
        ok = rng.random(W) < pacc
        tau_eff = tau * max(pacc.mean(), 1e-3)
        # branching on the expected local energy (accepted and rejected moves weighted by their probability)
        el_mix = pacc * eln + (1 - pacc) * el
        el0 = el.copy()
        R[ok], lp[ok], sg[ok], g[ok], el[ok] = Rn[ok], lpn[ok], sgn_[ok], gn[ok], eln[ok]
        # local-energy cutoff (Umrigar et al.): |E_L - E_T| <= 2 / sqrt(tau)
        cut = 2.0 / np.sqrt(tau)
        e_new = np.clip(el_mix, ET - cut, ET + cut)
        e_old = np.clip(el0, ET - cut, ET + cut)
        w = np.exp(-tau_eff * (0.5 * (e_new + e_old) - ET))
        E.append(float(np.sum(w * el) / np.sum(w)))
        n = (w + rng.random(W)).astype(int)
        idx = np.repeat(np.arange(W), n)
        R, lp, sg, g, el = R[idx], lp[idx], sg[idx], g[idx], el[idx]
        if len(R) == 0:
            raise SystemExit("dmc: the population died out (timestep too large?)")
        ET = float(np.mean(E[-50:])) - np.log(len(R) / target) / (10 * tau)
    return R, np.array(E)


def optimize(mf, rng, log=print, walkers=400, steps=300):
    """Jastrow parameters by variance minimization on a grid: c_A = kappa Z_A (range of the cusp term), b."""
    best = None
    for kappa in (4.0, 8.0, 16.0, 32.0):
        for b in (0.5, 1.0, 2.0):
            T = SlaterJastrow(mf, b=b, c=kappa * mf.mol.atom_charges())
            r = np.random.default_rng(1234)
            R, E, _ = vmc(T, _initial(T, walkers, r), steps, 0.05, r)
            el = T.evaluate(R)[3]
            var = float(np.var(el))
            if best is None or var < best[0]:
                best = (var, kappa, b)
    log(f"Jastrow: kappa = {best[1]}, b = {best[2]} (VMC variance {best[0]:.4f} Eh^2)")
    return SlaterJastrow(mf, b=best[2], c=best[1] * mf.mol.atom_charges()), best


def run(mf, taus=(0.02, 0.01, 0.005), walkers=1000, steps=2000, seed=7, b=None, log=print):
    from catrina.methods_extra import blocking_error
    rng = np.random.default_rng(seed)
    trial, best = optimize(mf, rng, log)
    R = _initial(trial, walkers, rng)
    R, Ev, acc = vmc(trial, R, 600, 0.05, rng)
    e_vmc, err_vmc, _ = blocking_error(Ev[200:])
    log(f"VMC: E = {e_vmc:.6f} +- {err_vmc:.6f} Eh (acceptance {acc:.2f})")
    out = {"e_vmc": e_vmc, "e_vmc_error": err_vmc, "dmc": [], "jastrow_kappa": best[1], "jastrow_b": best[2],
           "vmc_variance": best[0]}
    for tau in sorted(taus, reverse=True):
        nst = int(steps * max(taus) / tau)
        R, E = dmc(trial, R.copy(), nst, tau, walkers, rng, e_vmc)
        eq = int(2.0 / tau) if 2.0 / tau < len(E) / 3 else len(E) // 3   # 2 hartree^-1 of equilibration
        m, err, _ = blocking_error(E[eq:])
        out["dmc"].append({"tau": tau, "e": m, "error": err, "steps": nst})
        log(f"DMC tau = {tau:.4f}: E = {m:.6f} +- {err:.6f} Eh ({nst} steps, {len(R)} walkers at the end)")
    t = np.array([d["tau"] for d in out["dmc"]])
    e = np.array([d["e"] for d in out["dmc"]])
    s = np.array([max(d["error"], 1e-9) for d in out["dmc"]])
    if len(t) >= 2:
        A = np.vstack([np.ones_like(t), t]).T / s[:, None]
        coef, *_ = np.linalg.lstsq(A, e / s, rcond=None)
        cov = np.linalg.inv(A.T @ A)
        out["e_dmc_extrapolated"] = float(coef[0])
        out["e_dmc_extrapolated_error"] = float(np.sqrt(cov[0, 0]))
        log(f"DMC tau -> 0: E = {coef[0]:.6f} +- {np.sqrt(cov[0, 0]):.6f} Eh")
    return out
