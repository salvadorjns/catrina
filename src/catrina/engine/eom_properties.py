"""EOM-EE-CCSD transition properties for CATRINA's own spinor CCSD (catrina.engine.ccsd): left eigenvectors,
transition moments of one-body operators, oscillator strengths, and EOM transition density matrices.

Theory (Stanton & Bartlett, J. Chem. Phys. 98, 7029 (1993)). With Hbar = e^{-T} H e^{T}, the excited states are
biorthonormal pairs  |Psi_n> = R_n e^{T}|0>  and  <Psi~_n| = <0| L_n e^{-T}  of Hbar in the singles-doubles space
(R_n = r0 + R1 + R2, L_n = L1 + L2), and the ground state has the left vector <0|(1 + Lambda). For an operator X:

    right moment  X_{0n} = <0|(1 + Lambda) Xbar R_n|0>,     left moment  X_{n0} = <0| L_n Xbar |0>,
    with  <0|L_n R_n|0> = 1  and  r0 = <0|Hbar R_n|0> / omega_n = -<0|Lambda R_n|0>,

and the oscillator strength is f_n = (2/3) omega_n Re sum_k mu_{0n,k} mu_{n0,k}.

Implementation: the projections <P|Xbar|0> (P = 0, S, D) are the CCSD equations with H -> X (one-body, no
two-electron part), and <P|[Xbar, R]|0> is their exact forward-mode derivative along R (JAX jvp);
<P|R Xbar|0> is assembled from the products of the excitation operators. Left vectors are the left
eigenvectors of the CC Jacobian, found with a non-Hermitian Davidson solver whose matrix-vector products are
reverse-mode derivatives (vjp). Contraction convention: <0|L X|0> = sum l1 x1 + 1/4 sum l2 x2 (antisymmetric
tensors, no complex conjugation), the same as the Lambda Lagrangian of catrina.engine.ccsd.
"""
from __future__ import annotations

import time

import numpy as np

from catrina.engine.ccsd import _jax, energy, residuals


def _dot(l1, l2, r1, r2):
    return np.sum(l1 * r1) + 0.25 * np.sum(l2 * r2)


def _asym_outer(a, b):
    """Doubles coefficient of (sum a_ia a^+ i)(sum b_jb b^+ j)|0>: P(ij)P(ab) a_ia b_jb."""
    x = np.einsum("ia,jb->ijab", a, b)
    return x - x.transpose(1, 0, 2, 3) - x.transpose(0, 1, 3, 2) + x.transpose(1, 0, 3, 2)


class EOMTransitions:
    def __init__(self, cc, omegas, rvecs, log=print):
        jax, jnp = _jax()
        self.cc, self.log = cc, log
        if cc.l1 is None:
            cc.solve_lambda()
        self.omegas = np.asarray(omegas, float)
        self.no, self.nv = cc.nocc, cc.nvir
        no = self.no
        f, V = jnp.asarray(cc.f), jnp.asarray(cc.V)
        t1, t2 = jnp.asarray(cc.t1), jnp.asarray(cc.t2)
        self._t = (t1, t2)

        def R(a1, a2):
            return residuals(a1, a2, f, V, no, jnp)

        self._R = R
        self._jvp = jax.jit(lambda r1, r2: jax.jvp(R, (t1, t2), (r1, r2))[1])
        _, vjp = jax.vjp(R, t1, t2)
        self._vjp = jax.jit(vjp)
        self._dE = jax.jit(lambda r1, r2: jax.jvp(lambda a, b: energy(a, b, f, V, no, jnp), (t1, t2), (r1, r2))[1])
        self.rvecs = [(np.asarray(a, complex), np.asarray(b, complex)) for a, b in rvecs]
        self.r0 = np.array([complex(self._dE(jnp.asarray(r1), jnp.asarray(r2))) / w
                            for w, (r1, r2) in zip(self.omegas, self.rvecs)])
        self.lvecs = self._left_vectors()
        # biorthonormalize: <L_n R_n> = 1 (scale L)
        for k, ((l1, l2), (r1, r2)) in enumerate(zip(self.lvecs, self.rvecs)):
            s = _dot(l1, l2, r1, r2)
            self.lvecs[k] = (l1 / s, l2 / s)

    # ------------------------------------------------------------------ left eigenvectors
    def _left_vectors(self, tol=1e-8, max_iter=200):
        jax, jnp = _jax()
        no, nv = self.no, self.nv
        iu, ju = np.triu_indices(no, 1)
        au, bu = np.triu_indices(nv, 1)
        n1 = no * nv

        def to_vec(r1, r2):
            return np.concatenate([np.asarray(r1).ravel(), np.asarray(r2)[iu[:, None], ju[:, None], au[None, :], bu[None, :]].ravel()])

        def ATl(x):
            """Transpose of the compact Jacobian Ac = P A U applied to x: U^T A^T P^T x."""
            c1 = x[:n1].reshape(no, nv)
            c2 = np.zeros((no, no, nv, nv), complex)
            c2[iu[:, None], ju[:, None], au[None, :], bu[None, :]] = x[n1:].reshape(len(iu), len(au))
            g1, g2 = self._vjp((jnp.asarray(c1), jnp.asarray(c2)))
            g2 = np.asarray(g2)
            g2 = g2 - g2.transpose(1, 0, 2, 3) - g2.transpose(0, 1, 3, 2) + g2.transpose(1, 0, 3, 2)
            return to_vec(g1, g2)

        cc = self.cc
        diag = np.concatenate([-cc.D1.ravel(), -cc.D2[iu[:, None], ju[:, None], au[None, :], bu[None, :]].ravel()]).astype(complex)
        out = []
        t0 = time.perf_counter()
        for w, (r1, r2) in zip(self.omegas, self.rvecs):
            Vs = to_vec(r1, r2)[:, None].astype(complex)
            Vs = Vs / np.linalg.norm(Vs)
            AV = ATl(Vs[:, 0])[:, None]
            for it in range(1, max_iter + 1):
                H = Vs.conj().T @ AV
                ev, U = np.linalg.eig(H)
                c = int(np.argmin(np.abs(ev - w)))
                x = Vs @ U[:, c]
                res = AV @ U[:, c] - ev[c] * x
                rn = np.linalg.norm(res)
                if rn < tol:
                    break
                q = res / (ev[c] - diag + 1e-12)
                for _ in range(2):
                    q -= Vs @ (Vs.conj().T @ q)
                nq = np.linalg.norm(q)
                if nq < 1e-12:
                    break
                q /= nq
                if Vs.shape[1] >= 40:
                    Q, _ = np.linalg.qr(np.column_stack([x, q]))
                    Vs = Q
                    AV = np.column_stack([ATl(Vs[:, j]) for j in range(Vs.shape[1])])
                else:
                    Vs = np.column_stack([Vs, q]); AV = np.column_stack([AV, ATl(q)])
            else:
                raise RuntimeError(f"left EOM-CCSD vector did not converge (residual {rn:.1e})")
            if abs(ev[c] - w) > 1e-6:
                raise RuntimeError(f"left eigenvalue {ev[c]} does not match the right one {w}")
            # compact -> full antisymmetric tensors (the compact vector holds the unique l2_ijab)
            l1 = x[:n1].reshape(no, nv)
            l2 = np.zeros((no, no, nv, nv), complex)
            blk = x[n1:].reshape(len(iu), len(au))
            l2[iu[:, None], ju[:, None], au[None, :], bu[None, :]] = blk
            l2[ju[:, None], iu[:, None], au[None, :], bu[None, :]] = -blk
            l2[iu[:, None], ju[:, None], bu[None, :], au[None, :]] = -blk
            l2[ju[:, None], iu[:, None], bu[None, :], au[None, :]] = blk
            out.append((l1, l2))
        self.log(f"CATRINA EOM-CCSD left vectors: {len(out)} roots ({time.perf_counter() - t0:.1f} s)")
        return out

    # ------------------------------------------------------------------ one-body operators
    def _xbar(self, X):
        """<0|Xbar|0>, <S|Xbar|0>, <D|Xbar|0> for a one-body operator X (MO basis, X_pq = <p|x|q>)."""
        jax, jnp = _jax()
        no, nmo = self.no, self.cc.nmo
        Xj = jnp.asarray(X, dtype=complex)
        Z = jnp.zeros((nmo,) * 4, complex)
        t1, t2 = self._t
        x0 = complex(np.trace(X[:no, :no]) + energy(t1, t2, Xj, Z, no, jnp))
        s, d = residuals(t1, t2, Xj, Z, no, jnp)
        return x0, np.asarray(s), np.asarray(d)

    def _xbar_R(self, X, r1, r2):
        """<P|[Xbar, R]|0> (jvp of the X-projected equations along R)."""
        jax, jnp = _jax()
        no, nmo = self.no, self.cc.nmo
        Xj = jnp.asarray(X, dtype=complex)
        Z = jnp.zeros((nmo,) * 4, complex)
        t1, t2 = self._t

        def F(a, b):
            return energy(a, b, Xj, Z, no, jnp), residuals(a, b, Xj, Z, no, jnp)
        _, (d0, (d1, d2)) = jax.jvp(F, (t1, t2), (jnp.asarray(r1), jnp.asarray(r2)))
        return complex(d0), np.asarray(d1), np.asarray(d2)

    def ground_expectation(self, X):
        x0, xs, xd = self._xbar(X)
        cc = self.cc
        return x0 + _dot(cc.l1, cc.l2, xs, xd)

    def moments(self, X):
        """Right and left transition moments (X_{0n}, X_{n0}) for every root."""
        cc = self.cc
        x0, xs, xd = self._xbar(X)
        right, left = [], []
        for (r1, r2), r0, (l1, l2) in zip(self.rvecs, self.r0, self.lvecs):
            c0, c1, c2 = self._xbar_R(X, r1, r2)
            # <P| Xbar R |0> = <P|[Xbar, R_ex]|0> + <P| R_ex Xbar |0> + r0 <P|Xbar|0>
            p0 = c0 + r0 * x0
            p1 = c1 + r1 * x0 + r0 * xs
            p2 = c2 + r2 * x0 + _asym_outer(r1, xs) + r0 * xd
            right.append(p0 + _dot(cc.l1, cc.l2, p1, p2))
            left.append(_dot(l1, l2, xs, xd))
        return np.array(right), np.array(left)

    def biorthogonality(self):
        """max |r0 - (-<Lambda R>)| and max |<L_m R_n> - delta_mn| (diagnostics)."""
        cc = self.cc
        e0 = max(abs(r0 + _dot(cc.l1, cc.l2, r1, r2)) for r0, (r1, r2) in zip(self.r0, self.rvecs)) if self.rvecs else 0.0
        n = len(self.rvecs)
        M = np.array([[_dot(*self.lvecs[m], *self.rvecs[k]) for k in range(n)] for m in range(n)])
        # degenerate roots may mix; check the diagonal and the non-degenerate off-diagonal pairs only
        off = [abs(M[m, k]) for m in range(n) for k in range(n)
               if m != k and abs(self.omegas[m] - self.omegas[k]) > 1e-6]
        return {"ground_orthogonality": float(e0), "diag": float(np.max(np.abs(np.diag(M) - 1))),
                "offdiag": float(max(off) if off else 0.0)}

    def oscillator_strengths(self, dipole_mo):
        """dipole_mo: (3, nmo, nmo) position operator in the MO basis."""
        prod = np.zeros(len(self.omegas), complex)
        for k in range(3):
            r, l = self.moments(dipole_mo[k])
            prod += r * l
        return 2.0 / 3.0 * self.omegas * np.real(prod), prod

    def transition_dm(self, n):
        """EOM transition 1-RDMs of root n, gamma^{0n}_pq = <Psi~_0|q^+ p|Psi_n>, gamma^{n0}, such that
        X_{0n} = sum_pq X_pq gamma^{0n}_qp (by linearity in X: one moment per elementary operator)."""
        nmo = self.cc.nmo
        g0n = np.zeros((nmo, nmo), complex)
        gn0 = np.zeros((nmo, nmo), complex)
        keep = self.rvecs, self.r0, self.lvecs
        self.rvecs, self.r0, self.lvecs = [keep[0][n]], keep[1][n:n + 1], [keep[2][n]]
        try:
            for p in range(nmo):
                for q in range(nmo):
                    E = np.zeros((nmo, nmo)); E[p, q] = 1.0
                    r, l = self.moments(E)
                    g0n[q, p], gn0[q, p] = r[0], l[0]
        finally:
            self.rvecs, self.r0, self.lvecs = keep
        return g0n, gn0


# ------------------------------------------------------------------------------------------------------------
# IP- and EA-EOM-CCSD (Fock-space CC sectors (0,1) and (1,0)) by the continuum-orbital construction
# ------------------------------------------------------------------------------------------------------------
def _davidson_nh(matvec, diag, nroots, tol=1e-8, max_iter=200, max_space=80):
    n = diag.size
    k0 = min(n, max(4 * nroots, nroots + 10))
    order = np.argsort(np.real(diag))
    Vs = np.zeros((n, k0), complex)
    Vs[order[:k0], np.arange(k0)] = 1.0
    AV = np.column_stack([matvec(Vs[:, c]) for c in range(k0)])
    for it in range(1, max_iter + 1):
        H = Vs.conj().T @ AV
        w, U = np.linalg.eig(H)
        idx = np.argsort(np.real(w))[:nroots]
        w, U = w[idx], U[:, idx]
        X = Vs @ U
        R = AV @ U - X * w[None, :]
        rn = np.linalg.norm(R, axis=0)
        if np.all(rn < tol):
            return w, X, True
        new = []
        for c in range(nroots):
            if rn[c] >= tol:
                q = R[:, c] / (w[c] - diag + 1e-12)
                for _ in range(2):
                    q -= Vs @ (Vs.conj().T @ q)
                    for v_ in new:
                        q -= v_ * np.vdot(v_, q)
                nq = np.linalg.norm(q)
                if nq > 1e-10:
                    new.append(q / nq)
        if not new:
            return w, X, False
        if Vs.shape[1] + len(new) > max_space:
            Q, _ = np.linalg.qr(np.column_stack([X] + new))
            Vs = Q
            AV = np.column_stack([matvec(Vs[:, c]) for c in range(Vs.shape[1])])
        else:
            Nn = np.column_stack(new)
            Vs = np.column_stack([Vs, Nn])
            AV = np.column_stack([AV] + [matvec(Nn[:, c]) for c in range(Nn.shape[1])])
    return w, X, False


def eom_ip_ea(cc, kind="ip", nroots=3, tol=1e-8, log=print):
    """IP-EOM-CCSD (kind='ip': ionization energies E(N-1) - E(N)) or EA-EOM-CCSD (kind='ea': E(N+1) - E(N)) of the
    own spinor CCSD, via an added non-interacting continuum spinor c (Stanton & Gauss, J. Chem. Phys. 111, 8785
    (1999)): with all integrals involving c equal to zero and f_cc = 0, the EE-EOM-CCSD Jacobian is block diagonal
    in the number of c indices, and its block with one c index is the IP (c virtual) or EA (c occupied)
    EOM-CCSD matrix. The ground-state amplitudes are unchanged (their c components vanish). These are the
    one-valence sectors of Fock-space coupled cluster, FS-CCSD (0,1) and (1,0)."""
    jax, jnp = _jax()
    no, nv = cc.nocc, cc.nvir
    nmo = no + nv
    t0 = time.perf_counter()
    if kind == "ip":
        # c = new last virtual
        noe, nve = no, nv + 1
    elif kind == "ea":
        # c = new last occupied (index no); the virtuals shift by one
        noe, nve = no + 1, nv
    else:
        raise ValueError("kind must be ip or ea")
    N = nmo + 1
    old = list(range(nmo + 1)) if kind == "ip" else list(range(no)) + list(range(no + 1, N))
    f = np.zeros((N, N), complex)
    V = np.zeros((N,) * 4, complex)
    ix = np.array(old[:nmo]) if kind == "ip" else np.array(old)
    f[np.ix_(ix, ix)] = cc.f
    V[np.ix_(ix, ix, ix, ix)] = cc.V
    t1 = np.zeros((noe, nve), complex)
    t2 = np.zeros((noe, noe, nve, nve), complex)
    if kind == "ip":
        t1[:, :nv] = cc.t1
        t2[:, :, :nv, :nv] = cc.t2
        c = nv                                       # virtual index of c
    else:
        t1[:no, :] = cc.t1
        t2[:no, :no] = cc.t2
        c = no                                       # occupied index of c
    fj, Vj, t1j, t2j = (jnp.asarray(x) for x in (f, V, t1, t2))

    @jax.jit
    def jac(r1, r2):
        return jax.jvp(lambda a, b: residuals(a, b, fj, Vj, noe, jnp), (t1j, t2j), (r1, r2))[1]

    d = np.real(np.diag(cc.f))
    eo, ev = d[:no], d[no:]
    if kind == "ip":
        iu, ju = np.triu_indices(no, 1)
        n1, n2 = no, len(iu) * nv

        def embed(x):
            r1 = np.zeros((noe, nve), complex); r2 = np.zeros((noe, noe, nve, nve), complex)
            r1[:, c] = x[:n1]
            blk = x[n1:].reshape(len(iu), nv)
            r2[iu, ju, :nv, c] = blk; r2[ju, iu, :nv, c] = -blk
            r2[iu, ju, c, :nv] = -blk; r2[ju, iu, c, :nv] = blk
            return r1, r2

        def extract(r1, r2):
            return np.concatenate([np.asarray(r1)[:, c], np.asarray(r2)[iu, ju, :nv, c].ravel()])
        diag = np.concatenate([-eo, (ev[None, :] - eo[iu][:, None] - eo[ju][:, None]).ravel()])
    else:
        au, bu = np.triu_indices(nv, 1)
        n1, n2 = nv, no * len(au)

        def embed(x):
            r1 = np.zeros((noe, nve), complex); r2 = np.zeros((noe, noe, nve, nve), complex)
            r1[c, :] = x[:n1]
            blk = x[n1:].reshape(no, len(au))
            jj = np.arange(no)[:, None]
            r2[c, jj, au[None, :], bu[None, :]] = blk; r2[jj, c, au[None, :], bu[None, :]] = -blk
            r2[c, jj, bu[None, :], au[None, :]] = -blk; r2[jj, c, bu[None, :], au[None, :]] = blk
            return r1, r2

        def extract(r1, r2):
            return np.concatenate([np.asarray(r1)[c, :], np.asarray(r2)[c, :no][:, au, bu].ravel()])
        diag = np.concatenate([ev, (ev[au][None, :] + ev[bu][None, :] - eo[:, None]).ravel()])

    def mv(x):
        r1, r2 = embed(x)
        a1, a2 = jac(jnp.asarray(r1), jnp.asarray(r2))
        return extract(a1, a2)
    w, X, conv = _davidson_nh(mv, diag.astype(complex), nroots, tol=tol)
    if not conv:
        raise RuntimeError(f"{kind.upper()}-EOM-CCSD did not converge")
    log(f"CATRINA {kind.upper()}-EOM-CCSD: " + ", ".join(f"{x.real:.8f}" for x in w)
        + f" ({time.perf_counter() - t0:.1f} s)")
    return np.real(w), X
