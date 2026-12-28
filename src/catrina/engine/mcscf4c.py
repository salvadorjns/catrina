"""Four-component (Kramers-unrestricted) CASSCF and state-averaged CASSCF on the DCB Hamiltonian.

Scientific basis
----------------
* Four-component MCSCF: H. J. Aa. Jensen, K. G. Dyall, T. Saue, K. Faegri, J. Chem. Phys. 104, 4083 (1996);
  J. Thyssen, T. Fleig, H. J. Aa. Jensen, J. Chem. Phys. 129, 034109 (2008) (KR-MCSCF in DIRAC);
  J. E. Bates, T. Shiozaki, J. Chem. Phys. 142, 044112 (2015); R. D. Reynolds, T. Yoshizawa, T. Shiozaki,
  J. Chem. Phys. 149, 014106 (2018).  The energy is minimized with respect to rotations among the
  electronic (positive-energy) spinors and maximized with respect to electron-positron rotations
  (minimax); the electron-positron rotations re-optimize the no-pair projector.  The electron-positron
  Hessian is dominated by its diagonal (about -2 n_q (e_q - e_x), with e_x near -2c^2), so these rotations
  are converged by Newton steps with the diagonal Hessian, as in Jensen et al. 1996; the electronic
  rotations use a quasi-Newton (BFGS) update started from a diagonal Hessian.
* Hamiltonian: the one-electron Dirac operator and the two-electron interaction of the SCF (Coulomb,
  Gaunt or Breit) over all four components, so that the CASSCF energy of a single determinant equals the
  DHF energy.  Kramers-unrestricted: no time-reversal symmetry is imposed, so open shells, odd electron
  numbers and excited states are treated alike.
* Orbital gradient: for C -> C exp(kappa) (kappa anti-Hermitian),
      dE = sum_pq kappa_pq G_pq,   G = (gamma h - h gamma)^T - W + V,
      W_pa = sum_qrs (aq|rs) Gamma_pqrs,   V_bq = sum_prs (pb|rs) Gamma_pqrs,
  with gamma[p,q] = <q+ p>, Gamma[p,q,r,s] = <p+ r+ s q>.  It needs integrals with one general index and
  three occupied (core + active) indices only.  Checked against finite differences in the self-test.
* State averaging (excited states): E_SA = sum_k w_k E_k with the state-averaged RDMs in the gradient;
  each root keeps its own RDMs for the analysis.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.linalg

from catrina.engine import correlated as _c
from catrina.engine import gasci


class CASSCF4c:
    def __init__(self, mol, C_pos, eps_pos, C_neg, eps_neg, nelec, nfrozen, ninact, ncas, necas, *,
                 interaction="breit", c=137.035999084, nroots=1, weights=None, ep_rotations=True,
                 log=print, blocks=None):
        self.mol = mol
        self.c = float(c)
        self.Cp = np.asarray(C_pos, complex)
        self.Cn = np.asarray(C_neg, complex) if (ep_rotations and C_neg is not None) else np.zeros((C_pos.shape[0], 0), complex)
        self.ep = bool(ep_rotations and self.Cn.shape[1] > 0)
        self.eps = np.concatenate([np.asarray(eps_pos, float), np.asarray(eps_neg, float)[: self.Cn.shape[1]]])
        self.nelec = int(nelec)
        self.nf, self.ni, self.na, self.nea = int(nfrozen), int(ninact), int(ncas), int(necas)
        self.nocc = self.nf + self.ni + self.na
        if self.nf + self.ni + self.nea != self.nelec:
            raise ValueError("frozen + inactive + active electrons must equal the electron number")
        if self.nocc > self.Cp.shape[1]:
            raise ValueError("active space larger than the positive-energy space")
        self.nroots = int(nroots)
        w = np.ones(self.nroots) if weights is None else np.asarray(weights, float)
        self.w = w / w.sum()
        self.log = log
        self.blocks = blocks if blocks is not None else _c.ao_blocks_or_batched(mol, interaction)
        from pyscf.scf import dhf
        self.h4 = dhf.get_hcore(mol)
        self.enuc = float(mol.energy_nuc())

    # ------------------------------------------------------------------ pieces
    def _all(self, Cp, Cn):
        return np.hstack([Cp, Cn]) if Cn.shape[1] else Cp

    def evaluate(self, Cp, Cn, gradient=True, guess=None):
        """Energy, RDMs (state-averaged and per root) and orbital gradient for orbitals (Cp, Cn)."""
        CO = Cp[:, : self.nocc]
        Call = self._all(Cp, Cn)
        hOO = CO.conj().T @ self.h4 @ CO
        Y = _c.mo_integrals(self.mol, self.blocks, Call, CO, CO, CO, self.c) if gradient else \
            _c.mo_integrals(self.mol, self.blocks, CO, CO, CO, CO, self.c)
        eriO = Y[: self.nocc]
        H = _c.SpinorHamiltonian(hOO, eriO, self.nelec, self.enuc)
        Hc = H.fold_core(self.nf + self.ni)
        ci = gasci.GASCI(Hc.h, Hc.eri, Hc.nelec, [(self.na, self.nea, self.nea)], ecore=Hc.ecore)
        e, X = ci.kernel(nroots=self.nroots, guess=guess)
        roots = []
        g1 = np.zeros((self.nocc, self.nocc), complex)
        g2 = np.zeros((self.nocc,) * 4, complex)
        for k in range(self.nroots):
            d1a, d2a = ci.make_rdm12(k)
            d1, d2 = _c.embed(np.asarray(d1a, complex), np.asarray(d2a, complex), self.nf + self.ni, self.nocc)
            roots.append({"e_total": float(e[k]), "dm1": d1, "dm2": d2,
                          "largest_ci_weight": float(np.max(np.abs(X[:, k]) ** 2))})
            g1 += self.w[k] * d1
            g2 += self.w[k] * d2
        E = float(np.dot(self.w, e[: self.nroots]))
        out = {"E": E, "roots": roots, "dm1": g1, "dm2": g2, "ci_vectors": X, "H": H}
        if not gradient:
            return out
        nall = Call.shape[1]
        hAO = Call.conj().T @ self.h4 @ CO                 # h[p, t], p all, t occupied
        G = np.zeros((nall, nall), complex)
        o = slice(0, self.nocc)
        # (gamma h - h gamma)^T [p,q] = (gamma h)_{qp} - (h gamma)_{qp}
        gh = g1 @ hAO.conj().T                              # (gamma h)[q in O, p all]
        G[:, o] += gh.T
        hg = hAO @ g1                                       # (h gamma)[q all, p in O]
        G[o, :] -= hg.T
        W = np.einsum("aqrs,pqrs->pa", Y, g2, optimize=True)       # [p in O, a all]
        V = np.einsum("bpsr,pqrs->bq", Y.conj(), g2, optimize=True)  # [b all, q in O]
        G[o, :] -= W
        G[:, o] += V
        out["G"] = G
        return out

    def _pairs(self):
        """Non-redundant rotations (p, q): p > q in the combined index, q occupied (not frozen)."""
        nf, ni, na = self.nf, self.ni, self.na
        npos = self.Cp.shape[1]
        nneg = self.Cn.shape[1]
        inact = range(nf, nf + ni)
        act = range(nf + ni, nf + ni + na)
        virt = range(nf + ni + na, npos)
        neg = range(npos, npos + nneg)
        el, ep = [], []
        for q in inact:
            for p in list(act) + list(virt):
                el.append((p, q))
        for q in act:
            for p in virt:
                el.append((p, q))
        for q in list(inact) + list(act):
            for p in neg:
                ep.append((p, q))
        return el, ep

    @staticmethod
    def _grad_vec(G, pairs):
        g = np.zeros(2 * len(pairs))
        for k, (p, q) in enumerate(pairs):
            g[2 * k] = np.real(G[p, q] - G[q, p])
            g[2 * k + 1] = -np.imag(G[p, q] + G[q, p])
        return g

    @staticmethod
    def _kappa(x, pairs, n):
        K = np.zeros((n, n), complex)
        for k, (p, q) in enumerate(pairs):
            z = x[2 * k] + 1j * x[2 * k + 1]
            K[p, q] += z
            K[q, p] -= np.conj(z)
        return K

    def _hdiag(self, pairs, occ):
        hd = np.zeros(2 * len(pairs))
        for k, (p, q) in enumerate(pairs):
            v = 2.0 * (occ[q] - occ[p]) * (self.eps[p] - self.eps[q])
            hd[2 * k] = hd[2 * k + 1] = v
        return hd

    # ------------------------------------------------------------------ driver
    def kernel(self, max_iter=100, gtol=1e-6, etol=1e-10):
        t0 = time.perf_counter()
        Cp, Cn = self.Cp.copy(), self.Cn.copy()
        npos, nall = Cp.shape[1], Cp.shape[1] + Cn.shape[1]
        el, ep = self._pairs()
        pairs = el + ep
        nel = len(el)
        hist_s, hist_y = [], []
        res = self.evaluate(Cp, Cn)
        E_old = res["E"]
        self.e_first = E_old
        guess = None
        conv = False
        it = 0
        ehist, gp_hist = [], []
        ep_on = True
        Cp_ep, Cn_ep = Cp, Cn
        self.convergence = "strict"
        self.ep_frozen_at = None
        for it in range(1, max_iter + 1):
            occ = np.zeros(nall)
            occ[: self.nocc] = np.real(np.diag(res["dm1"]))
            g = self._grad_vec(res["G"], pairs)
            ge, gp = g[: 2 * nel], g[2 * nel:]
            gmax = float(np.max(np.abs(g))) if g.size else 0.0
            self.log(f"CASSCF iteration {it - 1}: E = {res['E']:.12f}  max|g| electronic {np.max(np.abs(ge)) if ge.size else 0:.2e}"
                     f"  electron-positron {np.max(np.abs(gp)) if gp.size else 0:.2e}")
            if gmax < gtol and (it > 1 and abs(res["E"] - E_old) < max(etol, 1e-3 * gtol)):
                conv = True
                break
            ehist.append(res["E"])
            # slow first-order tail (stretched bonds: |g| 5e-6 after 100 iterations, E fixed to 1e-9): accepted
            # below 100 gtol when the energy has not moved by 1e-9 in 8 iterations; flagged relaxed
            if (it > 20 and gmax < 100 * gtol and len(ehist) > 8
                    and max(ehist[-8:]) - min(ehist[-8:]) < 1e-9):
                conv = True
                self.convergence = "relaxed"
                self.log(f"CASSCF: energy fixed to 1e-9 Eh for 8 iterations with max|g| {gmax:.1e} (< {100 * gtol:.0e}):"
                         f" accepted (relaxed)")
                break
            gpm = float(np.max(np.abs(gp))) if gp.size else 0.0
            if ep_on and gp.size:
                gp_hist.append(gpm)
                # the electron-positron rotations must make that gradient shrink; growing three times in a row
                # by 30 % each (C2, CO, N2 at stretched geometries: x2.2 per iteration up to 1e4, the energy
                # falling into the negative-energy continuum) means they diverge: frozen at the DHF projector
                if len(gp_hist) >= 4 and all(gp_hist[-k] > 1.3 * gp_hist[-k - 1] for k in (1, 2, 3)) and gpm > 1e-4:
                    ep_on = False
                    self.ep_frozen_at = it - 1
                    self.log(f"CASSCF: the electron-positron gradient grows ({gp_hist[-4]:.1e} -> {gpm:.1e}): those "
                             f"rotations are frozen (no-pair projector of the reference) from iteration {it - 1}")
                    Cp, Cn = Cp_ep, Cn_ep                  # back to the orbitals before the divergence started
                    res = self.evaluate(Cp, Cn, guess=res["ci_vectors"])
                    hist_s, hist_y = [], []
                    E_old = res["E"]
                    continue
                if len(gp_hist) == 1 or gpm <= min(gp_hist[:-1]):
                    Cp_ep, Cn_ep = Cp, Cn
            hd = self._hdiag(pairs, occ)
            hde = np.where(hd[: 2 * nel] > 0.05, hd[: 2 * nel], 0.05)
            # BFGS (two-loop recursion) on the electronic parameters, diagonal initial Hessian
            q = ge.copy()
            alphas = []
            for s_, y_ in reversed(list(zip(hist_s, hist_y))):
                rho = 1.0 / float(y_ @ s_)
                a = rho * float(s_ @ q)
                alphas.append((a, rho, s_, y_))
                q -= a * y_
            r = q / hde
            for a, rho, s_, y_ in reversed(alphas):
                b = rho * float(y_ @ r)
                r += s_ * (a - b)
            step_e = -r
            nrm = float(np.linalg.norm(step_e))
            if nrm > 0.3:
                step_e *= 0.3 / nrm
            # electron-positron rotations: Newton with the diagonal Hessian (negative: maximization)
            hdp = hd[2 * nel:]
            hdp = np.where(hdp < -1.0, hdp, -1.0) if hdp.size else hdp
            step_p = -gp / hdp if (gp.size and ep_on) else np.zeros_like(gp)
            npn = float(np.linalg.norm(step_p)) if step_p.size else 0.0
            if npn > 1e-2:
                step_p *= 1e-2 / npn
            step = np.concatenate([step_e, step_p])
            lam = 1.0
            while True:
                K = self._kappa(lam * step, pairs, nall)
                U = scipy.linalg.expm(K)
                Call = self._all(Cp, Cn) @ U
                Cp2, Cn2 = Call[:, :npos], Call[:, npos:]
                res2 = self.evaluate(Cp2, Cn2, guess=res["ci_vectors"])
                # electronic step must lower the energy (the e-p part changes E only at fourth order), but not by
                # more than 1 Eh below the first CASSCF energy: a fall that deep is a variational collapse
                collapse = res2["E"] < self.e_first - 1.0
                if (res2["E"] <= res["E"] + 1e-12 and not collapse) or lam < 1.0 / 64:
                    break
                lam *= 0.5
            if collapse:
                if not ep_on:
                    self.log("CASSCF: every step falls more than 1 Eh below the first energy (variational collapse): "
                             "stopped")
                    break
                ep_on = False
                self.ep_frozen_at = it - 1
                self.log("CASSCF: a step fell more than 1 Eh below the first energy: the electron-positron rotations "
                         "are frozen (no-pair projector of the reference) and the step is not taken")
                Cp, Cn = Cp_ep, Cn_ep
                res = self.evaluate(Cp, Cn, guess=res["ci_vectors"])
                hist_s, hist_y = [], []
                continue
            g2 = self._grad_vec(res2["G"], pairs)
            s_vec = lam * step_e
            y_vec = g2[: 2 * nel] - ge
            # BFGS memory: the basis changes every iteration, an approximation standard in MCSCF codes
            if float(y_vec @ s_vec) > 1e-12:
                hist_s.append(s_vec)
                hist_y.append(y_vec)
                hist_s, hist_y = hist_s[-12:], hist_y[-12:]
            E_old = res["E"]
            Cp, Cn, res = Cp2, Cn2, res2
        self.converged = conv
        self.iterations = it
        self.e_tot = res["E"]
        self.Cp_final, self.Cn_final = Cp, Cn
        self.result = res
        self.seconds = time.perf_counter() - t0
        g = self._grad_vec(res["G"], pairs)
        self.final_gradient = float(np.max(np.abs(g))) if g.size else 0.0
        self.log(f"CASSCF {'converged' if conv else 'NOT converged'} in {it} iterations ({self.seconds:.1f}s): "
                 f"E = {res['E']:.12f}, max|g| = {self.final_gradient:.2e}")
        return res
