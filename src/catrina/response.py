"""Matrix-free linear response (TDHF/TDDFT, RPA and TDA) for CATRINA's own SCF states: RHF/RKS, UHF/UKS and
GHF (any own two-component Hamiltonian: NR, sfX2C, X2C-1e with spin-orbit, DKH, ZORA), excitation energies and
oscillator strengths; no dense A/B matrices are formed.

All states are handled in the spin-orbital basis. With occupied/virtual spinors C_o, C_v and amplitudes X, Y
(n_occ x n_vir), the first-order density  dD = C_v X^T C_o^+ + C_o Y C_v^+  gives

    (A X + B Y)_ia = (e_a - e_i) X_ia + [C_v^+ G(dD) C_o]^T_ia,     G = J - a_x K + f_xc,
    (B* X + A* Y)  = conj( (A X + B Y) evaluated at (Y*, X*) ),

with J, K the Coulomb and exchange of the (generally non-Hermitian) transition density in the spin-orbital AO
basis and f_xc the collinear adiabatic kernel (RKS/UKS; LDA/GGA/hybrids, libxc through PySCF's numint) acting on
the alpha-alpha and beta-beta blocks. RPA: generalized Davidson on the paired space {[X;Y], [Y*;X*]} with the
metric diag(1,-1) (positive roots); TDA: Hermitian Davidson on A. Oscillator strengths in the length gauge with
the picture-changed dipole operator for two-component Hamiltonians (catrina.properties).

Generalized Kohn-Sham (GKS) states use the collinear kernel too (as PySCF's TDDFT with collinear='col'): the
exchange-correlation kernel acts on the alpha-alpha and beta-beta blocks of the transition density around the
z-projected ground-state densities; spin-flip blocks get exact exchange only. For closed-shell states (zero
magnetization) this is the usual adiabatic kernel; for open shells it is an approximation (a multicollinear
kernel is not implemented). Range-separated hybrids are not implemented in the matrix-free kernel.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.linalg


class MatrixFreeResponse:
    def __init__(self, scf_obj, result, tda=False, picture_change=True):
        self.s, self.r, self.tda = scf_obj, result, tda
        mol = scf_obj.mol
        self.mol = mol
        n = mol.nao_nr()
        self.n = n
        kind = scf_obj.kind
        self.note = ""
        if kind == "g" and scf_obj.dft:
            self.note = ("GKS response with the collinear kernel (alpha-alpha and beta-beta blocks; spin-flip "
                         "blocks: exact exchange only)")
        if scf_obj.dft and getattr(scf_obj, "omega", 0):
            raise NotImplementedError("range-separated hybrids in the matrix-free kernel")
        C, e, occ = result.mo_coeff, result.mo_energy, result.mo_occ
        if kind == "r":
            C, e, occ = np.asarray(C), np.asarray(e), np.asarray(occ)
            Z = np.zeros_like(C)
            Cs = np.hstack([np.vstack([C, Z]), np.vstack([Z, C])])
            es_, os_ = np.concatenate([e, e]), np.concatenate([occ, occ]) / 2
        elif kind == "u":
            Ca, Cb = np.asarray(C[0]), np.asarray(C[1])
            Z = np.zeros_like(Ca)
            Cs = np.hstack([np.vstack([Ca, Z]), np.vstack([Z, Cb])])
            es_, os_ = np.concatenate([e[0], e[1]]), np.concatenate([occ[0], occ[1]])
        else:
            Cs, es_, os_ = np.asarray(C), np.asarray(e), np.asarray(occ)
        o, v = os_ > 0.5, os_ < 0.5
        self.Co, self.Cv = Cs[:, o].astype(complex), Cs[:, v].astype(complex)
        self.eo, self.ev = es_[o], es_[v]
        self.no, self.nv = self.Co.shape[1], self.Cv.shape[1]
        self.de = self.ev[None, :] - self.eo[:, None]
        mask = np.ones((self.no, self.nv), bool)
        if kind == "u":
            # unrestricted reference: spin-conserving excitations only (standard TDUHF/TDUKS); spin-flip
            # excitations of a UHF determinant are a different (and possibly unstable) response problem
            so = np.concatenate([np.zeros(int(np.sum(occ[0] > 0.5)), bool), np.ones(int(np.sum(occ[1] > 0.5)), bool)])
            sv = np.concatenate([np.zeros(int(np.sum(occ[0] < 0.5)), bool), np.ones(int(np.sum(occ[1] < 0.5)), bool)])
            mask = so[:, None] == sv[None, :]
        self.sel = np.flatnonzero(mask.ravel())
        self.ax = scf_obj.ax if scf_obj.dft else 1.0
        self.kind = kind
        self.picture_change = picture_change
        if scf_obj.dft:
            from pyscf.dft import numint
            self.ni, self.grids = scf_obj.ni, scf_obj.grids
            if kind == "g":                             # the collinear kernel of the z-projected densities
                self.ni = numint.NumInt()
            dm = np.asarray(result.dm)
            if kind == "r":
                self._dm0 = (dm / 2, dm / 2)
            elif kind == "u":
                self._dm0 = (dm[0], dm[1])
            else:                                       # GKS: z-projected spin densities
                self._dm0 = (np.ascontiguousarray(dm[:n, :n].real), np.ascontiguousarray(dm[n:, n:].real))
            self._fxc = None
            self.numint = numint

    # ------------------------------------------------------------------ products
    def _G(self, D):
        """J - a_x K (+ f_xc) of a spin-orbital AO matrix D (2n x 2n, not necessarily Hermitian)."""
        from pyscf.scf import hf
        n, mol = self.n, self.mol
        blocks = [D[:n, :n], D[n:, n:], D[:n, n:], D[n:, :n]]
        re = [np.ascontiguousarray(b.real) for b in blocks]
        im = [np.ascontiguousarray(b.imag) for b in blocks]
        vj_r, vk_r = hf.get_jk(mol, re, hermi=0)
        vj_i, vk_i = hf.get_jk(mol, im, hermi=0)
        vj = np.asarray(vj_r) + 1j * np.asarray(vj_i)
        vk = np.asarray(vk_r) + 1j * np.asarray(vk_i)
        J = vj[0] + vj[1]
        G = np.zeros((2 * n, 2 * n), complex)
        G[:n, :n] = J - self.ax * vk[0]
        G[n:, n:] = J - self.ax * vk[1]
        G[:n, n:] = -self.ax * vk[2]
        G[n:, :n] = -self.ax * vk[3]
        if self.s.dft:
            # collinear kernel on the alpha-alpha / beta-beta blocks (real and imaginary parts separately)
            for part, fac in ((lambda x: x.real, 1.0), (lambda x: x.imag, 1j)):
                da, db = part(D[:n, :n]), part(D[n:, n:])
                if not (np.any(da) or np.any(db)):
                    continue
                da = 0.5 * (da + da.T)
                db = 0.5 * (db + db.T)
                va, vb = self.ni.nr_uks_fxc(self.mol, self.grids, self.s.xc, self._dm0, (da, db), hermi=1)
                G[:n, :n] += fac * va
                G[n:, n:] += fac * vb
        return G

    def _full(self, v):
        out = np.zeros(self.no * self.nv, complex)
        out[self.sel] = v
        return out.reshape(self.no, self.nv)

    def _row(self, X, Y):
        """A X + B Y on reduced amplitude vectors (allowed pairs only)."""
        X, Y = self._full(X), self._full(Y)
        D = self.Cv @ X.T @ self.Co.conj().T + self.Co @ Y @ self.Cv.conj().T
        G = self._G(D)
        return (self.de * X + (self.Cv.conj().T @ G @ self.Co).T).ravel()[self.sel]

    def matvec(self, x):
        """TDA product A x (reduced vectors)."""
        return self._row(x, np.zeros_like(x))

    # ------------------------------------------------------------------ Davidson
    def kernel(self, nroots=5, tol=1e-6, max_iter=100, max_space=400, log=lambda s: None):
        """Lowest ``nroots`` excitations. In spin-orbital form, triplets of a closed shell are threefold degenerate:
        ask for enough roots to complete the multiplets of interest."""
        t0 = time.perf_counter()
        N = len(self.sel)
        d = self.de.ravel()[self.sel]
        order = np.argsort(d)
        k0 = min(N, max(2 * nroots, nroots + 6))
        if self.tda:
            V = np.zeros((N, k0), complex)
            V[order[:k0], np.arange(k0)] = 1.0
            AV = np.column_stack([self.matvec(V[:, j]) for j in range(k0)])
            for it in range(max_iter):
                H = V.conj().T @ AV
                w, U = np.linalg.eigh(0.5 * (H + H.conj().T))
                w, U = w[:nroots], U[:, :nroots]
                Xs = V @ U
                R = AV @ U - Xs * w[None, :]
                rn = np.linalg.norm(R, axis=0)
                if np.all(rn < tol):
                    break
                new = []
                for k in range(nroots):
                    if rn[k] >= tol:
                        q = R[:, k] / (w[k] - d + 1e-10)
                        q -= V @ (V.conj().T @ q)
                        for t in new:
                            q -= t * np.vdot(t, q)
                        nq = np.linalg.norm(q)
                        if nq > 1e-8:
                            new.append(q / nq)
                if not new:
                    break
                if V.shape[1] + len(new) > max_space:
                    V, _ = np.linalg.qr(np.column_stack([Xs] + new))
                    AV = np.column_stack([self.matvec(V[:, j]) for j in range(V.shape[1])])
                else:
                    V = np.column_stack([V] + new)
                    AV = np.column_stack([AV] + [self.matvec(q) for q in new])
            self.omega, self.X, self.Y = w, np.array([self._full(Xs[:, k]) for k in range(nroots)]), None
        else:
            # RPA as two coupled real-linear problems on C^N = R^2N (Stratmann, Scuseria & Frisch 1998, extended to
            # complex orbitals): L+ v = A v + B v*,  L- v = A v - B v*  (symmetric in the real inner product),
            # L+ P = w Q, L- Q = w P with P = X + Y*, Q = X - Y*; in the subspace M- M+ p = w^2 p.
            def c2r(v):
                return np.concatenate([v.real, v.imag])

            def r2c(u):
                return u[:N] + 1j * u[N:]

            def Lp(u):
                v = r2c(u)
                return c2r(self._row(v, v.conj()))

            def Lm(u):
                v = r2c(u)
                return c2r(self._row(v, -v.conj()))
            dd = np.concatenate([d, d])
            orderr = np.argsort(dd)
            nwant = nroots
            nroots = min(2 * N, 2 * nwant + 4)          # real representation: roots may appear twice
            kk = min(2 * N, max(2 * nroots, nroots + 6))
            V = np.zeros((2 * N, kk))
            V[orderr[:kk], np.arange(kk)] = 1.0
            P_, M_ = [Lp(V[:, j]) for j in range(kk)], [Lm(V[:, j]) for j in range(kk)]
            for it in range(max_iter):
                LP, LM = np.column_stack(P_), np.column_stack(M_)
                Mp, Mm = V.T @ LP, V.T @ LM
                Mp, Mm = 0.5 * (Mp + Mp.T), 0.5 * (Mm + Mm.T)
                wm, um = np.linalg.eigh(Mm)
                Sh = um @ np.diag(np.sqrt(np.clip(wm, 1e-14, None))) @ um.T
                w2, tz = np.linalg.eigh(Sh @ Mp @ Sh)
                sel = np.argsort(w2)[:nroots]
                w = np.sqrt(np.clip(w2[sel], 0, None))
                pz = Sh @ tz[:, sel]
                qz = (Mp @ pz) / w[None, :]
                Pv, Qv = V @ pz, V @ qz
                Rp = LP @ pz - Qv * w[None, :]
                Rq = LM @ qz - Pv * w[None, :]
                rn = np.sqrt(np.linalg.norm(Rp, axis=0) ** 2 + np.linalg.norm(Rq, axis=0) ** 2)
                if np.all(rn < tol):
                    break
                new = []
                for k in range(len(w)):
                    if rn[k] < tol:
                        continue
                    den = dd - w[k]
                    den = np.where(np.abs(den) < 1e-6, 1e-6, den)
                    for q in (Rp[:, k] / den, Rq[:, k] / den):
                        for _ in range(2):
                            q = q - V @ (V.T @ q)
                            for t in new:
                                q = q - t * (t @ q)
                        nq = np.linalg.norm(q)
                        if nq > 1e-10:
                            new.append(q / nq)
                if not new:
                    break
                if V.shape[1] + len(new) > max_space:
                    base = np.column_stack([Pv / np.linalg.norm(Pv, axis=0), Qv / np.linalg.norm(Qv, axis=0)] + new)
                    V, _ = np.linalg.qr(base)
                    P_, M_ = [Lp(V[:, j]) for j in range(V.shape[1])], [Lm(V[:, j]) for j in range(V.shape[1])]
                else:
                    V = np.column_stack([V] + new)
                    P_ += [Lp(q) for q in new]
                    M_ += [Lm(q) for q in new]
            Pc = np.array([r2c(Pv[:, k]) for k in range(len(w))])
            Qc = np.array([r2c(Qv[:, k]) for k in range(len(w))])
            # the real representation doubles every root: (X, Y) and i(X, Y) are the same state. Within each group of
            # (near-)degenerate roots the complex span of the [X; Y] vectors is the set of physical states (the RPA
            # equations are complex-linear in (X, Y)); keep an orthonormal basis of it.
            Xc, Yc = 0.5 * (Pc + Qc), np.conj(0.5 * (Pc - Qc))
            Z = np.concatenate([Xc, Yc], axis=1)
            ws, Xs_, Ys_, rs = [], [], [], []
            k = 0
            while k < len(w):
                grp = [j for j in range(k, len(w)) if abs(w[j] - w[k]) < 1e-6]
                U, sv, Vh = np.linalg.svd(Z[grp].T, full_matrices=False)
                r_ = int(np.sum(sv > 1e-6 * sv[0]))
                for t in range(r_):
                    z = U[:, t]
                    x, y = z[:N], z[N:]
                    nrm = np.sqrt(abs(np.real(np.vdot(x, x) - np.vdot(y, y))))
                    ws.append(float(np.mean(w[grp]))); Xs_.append(x / nrm); Ys_.append(y / nrm)
                    rs.append(float(np.max(rn[grp])))
                k = grp[-1] + 1
            ws, rn = np.array(ws[:nwant]), np.array(rs[:nwant])
            self.omega = ws
            self.X = np.array([self._full(x) for x in Xs_[:nwant]])
            self.Y = np.array([self._full(y) for y in Ys_[:nwant]])
        self.converged = bool(np.all(rn < tol))
        self.f = self.oscillator_strengths()
        log(f"matrix-free {'TDA' if self.tda else 'RPA'}: {len(self.omega)} roots, {it + 1} iterations "
            f"({time.perf_counter() - t0:.1f} s)")
        return self.omega, self.f

    def oscillator_strengths(self):
        from catrina.properties import picture_changed_dipole_operator
        ham = getattr(self.s, "hamiltonian", "nr")
        r = picture_changed_dipole_operator(self.mol, ham) if self.picture_change else None
        if r is None:
            rr = self.mol.intor("int1e_r")
            r = np.array([scipy.linalg.block_diag(rr[k], rr[k]) for k in range(3)])
        dip = np.einsum("pi,xpq,qa->xia", self.Co.conj(), r, self.Cv, optimize=True)
        out = []
        for k in range(len(self.omega)):
            # transition dipole Tr(dD r) with the transition density dD = C_v X^T C_o^+ + C_o Y C_v^+ of the
            # response equations: sum_ia X_ia <i|r|a> + Y_ia <a|r|i> (complex spinors: the conjugation matters)
            t = np.einsum("xia,ia->x", dip, self.X[k], optimize=True)
            if self.Y is not None:
                t = t + np.einsum("xia,ia->x", dip.conj(), self.Y[k], optimize=True)
            out.append(2.0 / 3.0 * self.omega[k] * float(np.real(np.vdot(t, t))))
        return np.array(out)
