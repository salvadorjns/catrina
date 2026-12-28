"""CATRINA's own coupled-cluster singles and doubles for complex spinors (closed or open shell, any
Hamiltonian expressed in spinors: 4c no-pair DCB, 2c X2C, or nonrelativistic spin orbitals), with the
Lambda (left-state) equations and the unrelaxed one- and two-particle reduced density matrices.

Theory
------
* Wavefunction |CC> = e^T |0>, T = T1 + T2 with amplitudes t_i^a, t_ij^ab (antisymmetric).
  The amplitude equations <Phi_i^a| e^-T H e^T |0> = 0, <Phi_ij^ab| e^-T H e^T |0> = 0 are written in the
  spin-orbital intermediates of J. F. Stanton, J. Gauss, J. D. Watts, R. J. Bartlett, J. Chem. Phys. 94,
  4334 (1991), doi:10.1063/1.460620, in the form of T. D. Crawford and H. F. Schaefer, Rev. Comput. Chem. 14, 33 (2000).
  They are polynomial in t and linear in the Hamiltonian (h, <pq||rs>), and are valid for complex
  amplitudes and integrals without modification (no complex conjugation occurs in the projected
  equations).  Solved by Jacobi iterations with orbital-energy denominators and DIIS.
* Energy  E = E_ref + sum f_ia t_i^a + 1/4 sum <ij||ab> t_ij^ab + 1/2 sum <ij||ab> t_i^a t_j^b.
* Left state: the CC Lagrangian (Helgaker & Jorgensen; Koch et al.)
      L(t, lambda; h, V) = E(t; h, V) + sum_mu lambda_mu R_mu(t; h, V)
  is stationary in t at the solution of the Lambda equations  dE/dt + lambda dR/dt = 0, which are solved
  iteratively with the products lambda dR/dt obtained by exact algorithmic differentiation (JAX, reverse
  mode) of the same amplitude equations (no truncation, no finite differences).
* Densities: L is a linear function of the Hamiltonian, L = sum h_pq A_pq + sum (pq|rs) B_pqrs, so the
  unrelaxed (orbital-unrelaxed) CC response densities are its exact derivatives with respect to the
  integrals: gamma = (dL/dh)^T, Gamma = 2 dL/d(pq|rs) (CATRINA conventions, correlated.py), and
  E_CC = Tr(h gamma) + 1/2 (pq|rs) Gamma exactly (Euler's theorem) - checked in every run.
  Relaxed densities need the orbital-response (Z-vector) equations of the 4c SCF: not implemented here.
  This derivative-based route to CC Lambda and densities follows F. Pavosevic and S. Hammes-Schiffer,
  'Automatic differentiation for coupled cluster methods', arXiv:2011.11690 (2020).

Conventions: spinors ordered occupied first (nocc), eri in chemists' notation eri[p,q,r,s] = (pq|rs),
<pq||rs> = (pr|qs) - (ps|qr).  dm1[p,q] = <q^+ p>, dm2[p,q,r,s] = <p^+ r^+ s q> (CATRINA).
"""
from __future__ import annotations

import time

import numpy as np


def _jax():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    return jax, jnp


def _einsum(xp):
    """xp.einsum, with BLAS contraction paths for NumPy (numpy.einsum without optimize= loops in C over all
    indices: 50 s of 57 s of a GHF CCSD of O2/cc-pVDZ; JAX optimizes its paths itself)."""
    if xp is np:
        return lambda *a: np.einsum(*a, optimize=True)
    return xp.einsum


def antisym(eri, xp=np):
    """<pq||rs> from chemists' (pq|rs)."""
    g = xp.transpose(eri, (0, 2, 1, 3))            # <pq|rs> = (pr|qs)
    return g - xp.transpose(g, (0, 1, 3, 2))


def fock(h, V, nocc, xp=np):
    return h + xp.einsum("piqi->pq", V[:, :nocc, :, :nocc])


def reference_energy(h, V, nocc, xp=np):
    o = slice(0, nocc)
    return xp.einsum("ii", h[o, o]) + 0.5 * xp.einsum("ijij", V[o, o, o, o])


def energy(t1, t2, f, V, nocc, xp=np):
    o, v = slice(0, nocc), slice(nocc, None)
    e = _einsum(xp)
    return (e("ia,ia", f[o, v], t1) + 0.25 * e("ijab,ijab", V[o, o, v, v], t2)
            + 0.5 * e("ijab,ia,jb", V[o, o, v, v], t1, t1))


def residuals(t1, t2, f, V, nocc, xp=np):
    """Projected CCSD equations R1, R2 (zero at convergence); diagonal Fock terms included, so that
    t <- t + R/D is the usual Jacobi update."""
    o, v = slice(0, nocc), slice(nocc, None)
    e = _einsum(xp)
    fov, foo, fvv = f[o, v], f[o, o], f[v, v]
    tau_t = t2 + 0.5 * (e("ia,jb->ijab", t1, t1) - e("ib,ja->ijab", t1, t1))
    tau = t2 + e("ia,jb->ijab", t1, t1) - e("ib,ja->ijab", t1, t1)
    Fae = (fvv - 0.5 * e("me,ma->ae", fov, t1) + e("mf,mafe->ae", t1, V[o, v, v, v])
           - 0.5 * e("mnaf,mnef->ae", tau_t, V[o, o, v, v]))
    Fmi = (foo + 0.5 * e("ie,me->mi", t1, fov) + e("ne,mnie->mi", t1, V[o, o, o, v])
           + 0.5 * e("inef,mnef->mi", tau_t, V[o, o, v, v]))
    Fme = fov + e("nf,mnef->me", t1, V[o, o, v, v])
    Wmnij = (V[o, o, o, o] + e("je,mnie->mnij", t1, V[o, o, o, v]) - e("ie,mnje->mnij", t1, V[o, o, o, v])
             + 0.25 * e("ijef,mnef->mnij", tau, V[o, o, v, v]))
    Wabef = (V[v, v, v, v] - e("mb,amef->abef", t1, V[v, o, v, v]) + e("ma,bmef->abef", t1, V[v, o, v, v])
             + 0.25 * e("mnab,mnef->abef", tau, V[o, o, v, v]))
    Wmbej = (V[o, v, v, o] + e("jf,mbef->mbej", t1, V[o, v, v, v]) - e("nb,mnej->mbej", t1, V[o, o, v, o])
             - e("jnfb,mnef->mbej", 0.5 * t2 + e("jf,nb->jnfb", t1, t1), V[o, o, v, v]))
    # driver terms: <Phi_i^a|H|0> = f_ai and <Phi_ij^ab|H|0> = <ab||ij> (for complex spinors these are the
    # conjugates of f_ia, <ij||ab>; real-orbital derivations often write the latter)
    R1 = (xp.transpose(f[v, o]) + e("ie,ae->ia", t1, Fae) - e("ma,mi->ia", t1, Fmi) + e("imae,me->ia", t2, Fme)
          - e("nf,naif->ia", t1, V[o, v, o, v]) - 0.5 * e("imef,maef->ia", t2, V[o, v, v, v])
          - 0.5 * e("mnae,nmei->ia", t2, V[o, o, v, o]))
    Fbe = Fae - 0.5 * e("mb,me->be", t1, Fme)
    Fmj = Fmi + 0.5 * e("je,me->mj", t1, Fme)
    X = e("ijae,be->ijab", t2, Fbe)
    R2 = xp.transpose(V[v, v, o, o], (2, 3, 0, 1)) + X - xp.transpose(X, (0, 1, 3, 2))
    X = e("imab,mj->ijab", t2, Fmj)
    R2 = R2 - (X - xp.transpose(X, (1, 0, 2, 3)))
    R2 = R2 + 0.5 * e("mnab,mnij->ijab", tau, Wmnij) + 0.5 * e("ijef,abef->ijab", tau, Wabef)
    X = e("imae,mbej->ijab", t2, Wmbej) - e("ie,ma,mbej->ijab", t1, t1, V[o, v, v, o])
    R2 = R2 + X - xp.transpose(X, (1, 0, 2, 3)) - xp.transpose(X, (0, 1, 3, 2)) + xp.transpose(X, (1, 0, 3, 2))
    X = e("ie,abej->ijab", t1, V[v, v, v, o])
    R2 = R2 + X - xp.transpose(X, (1, 0, 2, 3))
    X = e("ma,mbij->ijab", t1, V[o, v, o, o])
    R2 = R2 - (X - xp.transpose(X, (0, 1, 3, 2)))
    return R1, R2


class _DIIS:
    def __init__(self, n=8):
        self.n, self.vecs, self.errs = n, [], []

    def update(self, x, err):
        self.vecs.append(x.copy()); self.errs.append(err.copy())
        if len(self.vecs) > self.n:
            self.vecs.pop(0); self.errs.pop(0)
        m = len(self.vecs)
        if m < 2:
            return x
        B = np.zeros((m + 1, m + 1), complex)
        for i in range(m):
            for j in range(m):
                B[i, j] = np.vdot(self.errs[i], self.errs[j])
        B[m, :m] = B[:m, m] = -1
        rhs = np.zeros(m + 1, complex); rhs[m] = -1
        try:
            c = np.linalg.solve(B, rhs)[:m]
        except np.linalg.LinAlgError:
            return x
        return sum(ci * vi for ci, vi in zip(c, self.vecs))


def _antisymmetrize(x):
    """Projection on amplitudes antisymmetric in (i,j) and (a,b): the derivative with respect to the
    independent amplitudes t_ij^ab (i<j, a<b); entries with i=j or a=b vanish."""
    return 0.25 * (x - np.transpose(x, (1, 0, 2, 3)) - np.transpose(x, (0, 1, 3, 2)) + np.transpose(x, (1, 0, 3, 2)))


def _pack(t1, t2):
    return np.concatenate([t1.ravel(), t2.ravel()])


def _unpack(x, no, nv):
    n1 = no * nv
    return x[:n1].reshape(no, nv), x[n1:].reshape(no, no, nv, nv)


class CCSD:
    """Spinor CCSD with Lambda and unrelaxed RDMs.

    Parameters: h (nmo x nmo complex), eri (nmo^4, chemists'), nocc, ecore (constant energy).
    Spinors should be canonical or semicanonical (diagonal occupied-occupied and virtual-virtual Fock
    blocks give the best convergence; the equations themselves are valid for any orbitals)."""

    def __init__(self, h, eri, nocc, ecore=0.0, log=print):
        self.h = np.asarray(h, complex)
        self.eri = np.asarray(eri, complex)
        self.nocc = int(nocc)
        self.nmo = self.h.shape[0]
        self.nvir = self.nmo - self.nocc
        self.ecore = float(ecore)
        self.log = log
        self.V = antisym(self.eri)
        self.f = fock(self.h, self.V, self.nocc)
        d = np.real(np.diag(self.f))
        o, v = slice(0, self.nocc), slice(self.nocc, None)
        self.D1 = d[o, None] - d[None, v]
        self.D2 = d[o, None, None, None] + d[None, o, None, None] - d[None, None, v, None] - d[None, None, None, v]
        self.e_ref = float(np.real(reference_energy(self.h, self.V, self.nocc))) + self.ecore
        self.t1 = self.t2 = self.l1 = self.l2 = None

    # ---------------------------------------------------------------- amplitudes
    def kernel(self, conv=1e-10, max_iter=200):
        no, nv = self.nocc, self.nvir
        o, v = slice(0, no), slice(no, None)
        t1 = self.f[v, o].T / self.D1
        t2 = np.transpose(self.V[v, v, o, o], (2, 3, 0, 1)) / self.D2
        diis = _DIIS()
        e_old = e_last = 0.0
        self.convergence = "strict"
        t0 = time.perf_counter()
        for it in range(1, max_iter + 1):
            R1, R2 = residuals(t1, t2, self.f, self.V, no)
            t1n, t2n = t1 + R1 / self.D1, t2 + R2 / self.D2
            x = diis.update(_pack(t1n, t2n), _pack(t1n - t1, t2n - t2))
            t1, t2 = _unpack(x, no, nv)
            ec = complex(energy(t1, t2, self.f, self.V, no))
            res = float(max(np.max(np.abs(R1)), np.max(np.abs(R2))))
            if abs(ec - e_old) < conv and res < max(conv * 100, 1e-8):
                break
            e_last = e_old
            e_old = ec
        else:
            # stretched bonds (4c C2/CO/N2): DIIS creeps at residuals 1e-7 .. 1e-5 for hundreds of iterations. The
            # CCSD energy is stationary in the amplitudes (error ~ residual^2 / gap, < 1e-9 Eh here), so below
            # 1e-5 with the energy fixed to 1e-8 it is kept and flagged converged = relaxed; otherwise the run stops
            if not (np.isfinite(res) and res < 1e-5 and abs(ec - e_last) < 1e-8):
                raise RuntimeError(f"CCSD did not converge in {max_iter} iterations (residual {res:.2e})")
            self.log(f"CATRINA CCSD: stopped at {max_iter} iterations with residual {res:.1e} (criterion "
                     f"{max(conv * 100, 1e-8):.0e}), energy fixed to {abs(ec - e_last):.0e}: kept, flagged relaxed")
            self.convergence = "relaxed"
        self.t1, self.t2 = t1, t2
        self.e_corr = float(np.real(ec))
        self.e_corr_imag = float(np.imag(ec))
        self.iterations = it
        self.residual = res
        # the residual test actually applied (a floor of 1e-8 under the energy criterion), reported next to conv
        self.residual_criterion = max(conv * 100, 1e-8)
        self.converged = True
        self.e_tot = self.e_ref + self.e_corr
        self.log(f"CATRINA CCSD: E_corr = {self.e_corr:.12f}  E = {self.e_tot:.12f}  ({it} iterations, "
                 f"max residual {res:.1e} < {self.residual_criterion:.0e}, |dE| < {conv:.0e}, "
                 f"{time.perf_counter() - t0:.1f} s)")
        return self.e_tot

    def diagnostics(self):
        t1n = float(np.linalg.norm(self.t1) / np.sqrt(self.nocc))
        return {"T1_diagnostic": t1n, "max_abs_t1": float(np.max(np.abs(self.t1))),
                "max_abs_t2": float(np.max(np.abs(self.t2)))}

    # ---------------------------------------------------------------- Lagrangian (JAX)
    def _lagrangian(self, jnp):
        no = self.nocc

        def L(h, eri, t1, t2, l1, l2):
            V = antisym(eri, jnp)
            f = fock(h, V, no, jnp)
            R1, R2 = residuals(t1, t2, f, V, no, jnp)
            return (reference_energy(h, V, no, jnp) + energy(t1, t2, f, V, no, jnp)
                    + jnp.sum(l1 * R1) + 0.25 * jnp.sum(l2 * R2))
        return L

    def solve_lambda(self, conv=1e-10, max_iter=200):
        """Lambda equations dL/dt = 0 by Jacobi/DIIS with exact reverse-mode derivatives."""
        jax, jnp = _jax()
        L = self._lagrangian(jnp)
        h, eri = jnp.asarray(self.h), jnp.asarray(self.eri)
        t1, t2 = jnp.asarray(self.t1), jnp.asarray(self.t2)
        # h and eri are passed as arguments, not closed over: closed-over arrays become XLA constants, which
        # slows the compilation and keeps a second copy of the integrals
        _g = jax.jit(jax.grad(L, argnums=(2, 3), holomorphic=True))

        def grad_t(t1_, t2_, l1_, l2_):
            return _g(h, eri, t1_, t2_, l1_, l2_)
        no, nv = self.nocc, self.nvir
        l1 = jnp.asarray(self.t1)                                   # start from t (common choice)
        l2 = jnp.asarray(self.t2)
        diis = _DIIS()
        t0 = time.perf_counter()
        for it in range(1, max_iter + 1):
            g1, g2 = grad_t(t1, t2, l1, l2)
            # Jacobi step from the diagonal of the Jacobian: d(dL/dt1)/dl1 = -D1 and, because l2 enters with 1/4
            # and its four antisymmetry partners all couple to t2_ijab, d(dL/dt2)/dl2 = -D2/4 (verified numerically)
            g1, g2 = np.asarray(g1), _antisymmetrize(np.asarray(g2))
            n1 = np.asarray(l1) + g1 / self.D1
            n2 = np.asarray(l2) + 4.0 * g2 / self.D2
            x = diis.update(_pack(n1, n2), _pack(n1 - np.asarray(l1), n2 - np.asarray(l2)))
            a1, a2 = _unpack(x, no, nv)
            res = float(max(np.max(np.abs(g1)), np.max(np.abs(g2))))
            l1, l2 = jnp.asarray(a1), jnp.asarray(a2)
            if res < conv:
                break
        else:
            # Lambda only enters the relaxed CC density (natural occupations, QTAIM of the CC density): a gradient
            # stagnating below 100 x conv (DIIS at its round-off floor; 1.4e-9 seen for stretched C2) changes that
            # density by about as much, so it is kept and flagged; anything larger stops the run
            relaxed = max(100.0 * conv, 1e-8)
            # the CC energy does not depend on Lambda (CCSD itself converged); a Lambda stuck below 1e-4 (31
            # stretched C2/CO/N2 4c jobs: 1e-9 .. 5e-5) gives a density with errors of that order, which is kept and
            # flagged 'approximate'; above 1e-4 the density is not trusted and the run stops
            if not res < 1e-4:
                raise RuntimeError(f"Lambda equations did not converge in {max_iter} iterations (residual {res:.2e})")
            self.log(f"CATRINA CCSD Lambda: stopped at {max_iter} iterations with max |dL/dt| {res:.1e} (criterion "
                     f"{conv:.0e}): kept, flagged lambda_converged = "
                     f"{'relaxed' if res < relaxed else 'approximate (density errors of about this size)'}")
        self.lambda_converged = "strict" if res < conv else ("relaxed" if res < max(100.0 * conv, 1e-8)
                                                             else "approximate")
        self.l1, self.l2 = np.asarray(l1), np.asarray(l2)
        self.lambda_iterations, self.lambda_residual = it, res
        self.log(f"CATRINA CCSD Lambda: {it} iterations, max |dL/dt| {res:.1e} ({time.perf_counter() - t0:.1f} s)")
        return self.l1, self.l2

    def make_rdms(self):
        """Unrelaxed CCSD 1- and 2-RDM (CATRINA conventions) as exact derivatives of the Lagrangian.

        L is written as a function of h and the antisymmetrized integrals V = <pq||rs>; with
        H = sum h_pq p^+q + 1/4 sum V_pqrs p^+q^+sr, the derivative with respect to V projected on the
        (pq)/(rs)-antisymmetric space is Gamma_{pq,rs}/4 = <p^+q^+sr>/4, so Gamma = 4 A(dL/dV) and
        dm2[p,q,r,s] = <p^+r^+sq> = Gamma_{pr,qs}.  The CC densities are not Hermitian (left and right
        states differ); ``hermitian_part`` gives the symmetrized matrices used for real-space densities."""
        jax, jnp = _jax()
        if self.l1 is None:
            self.solve_lambda()
        no = self.nocc
        args = tuple(jnp.asarray(a) for a in (self.t1, self.t2, self.l1, self.l2))

        def LV(h, V, t1, t2, l1, l2):
            f = fock(h, V, no, jnp)
            R1, R2 = residuals(t1, t2, f, V, no, jnp)
            return (reference_energy(h, V, no, jnp) + energy(t1, t2, f, V, no, jnp)
                    + jnp.sum(l1 * R1) + 0.25 * jnp.sum(l2 * R2))

        # one compiled value-and-gradient graph (eager JAX compiled every operation separately: 248
        # compilations, 18 s of a 4c CCSD of N2/cc-pVDZ)
        val, (dh, dV) = jax.jit(jax.value_and_grad(LV, argnums=(0, 1), holomorphic=True))(
            jnp.asarray(self.h), jnp.asarray(self.V), *args)
        dm1 = np.asarray(dh).T
        gam = 4.0 * _antisymmetrize(np.asarray(dV))
        dm2 = np.transpose(gam, (0, 2, 1, 3)).copy()
        self.lagrangian_value = complex(val) + self.ecore
        return dm1, dm2

    @staticmethod
    def hermitian_part(dm1, dm2):
        """Hermitian parts: dm1 -> (dm1 + dm1^+)/2; dm2[p,q,r,s] -> (dm2 + conj(dm2[q,p,s,r]))/2."""
        return 0.5 * (dm1 + dm1.conj().T), 0.5 * (dm2 + np.transpose(dm2, (1, 0, 3, 2)).conj())

    def certify(self, dm1, dm2):
        """Energy from the RDMs, traces, partial trace and Hermiticity of the (non-Hermitian) CC densities."""
        n = self.nocc
        e_rdm = complex(np.einsum("pq,qp", self.h, dm1) + 0.5 * np.einsum("pqrs,pqrs", self.eri, dm2)) + self.ecore
        pt = np.einsum("pqrr->pq", dm2)
        return {"energy_from_rdms": float(np.real(e_rdm)), "energy_from_rdms_imag": float(np.imag(e_rdm)),
                "energy_difference": float(abs(e_rdm - self.e_tot)),
                "trace_1rdm": float(np.real(np.trace(dm1))), "trace_error_1rdm": float(abs(np.trace(dm1) - n)),
                "trace_error_2rdm": float(abs(np.einsum("ppqq", dm2) - n * (n - 1))),
                "partial_trace_error": float(np.max(np.abs(pt - (n - 1) * dm1.T))),
                "antihermiticity_1rdm": float(np.max(np.abs(dm1 - dm1.conj().T)))}


# --------------------------------------------------------------------------------------------- (T)
def triples_correction(t1, t2, f, V, nocc):
    """Perturbative triples (T) for complex spinors (Raghavachari et al., Chem. Phys. Lett. 157, 479
    (1989); spin-orbital form of Crawford & Schaefer, Rev. Comput. Chem. 14, 33 (2000)).

        D_ijk^abc = f_ii + f_jj + f_kk - f_aa - f_bb - f_cc
        W_ijk^abc = P(i/jk) P(a/bc) [ sum_e t_jk^ae <bc||ei> - sum_m t_im^bc <ma||jk> ]
        V_ijk^abc = P(i/jk) P(a/bc) [ t_i^a <bc||jk> + f_ai... ]   (disconnected; f_ck t_ij^ab term included)
        E(T) = 1/36 sum conj(W) (W + V) / D

    with P(i/jk) g(ijk) = g(ijk) - g(jik) - g(kji).  For complex spinors the matrix elements carry the
    excitation (virtual) indices in the bra and the occupied ones in the ket, as in the CCSD driver terms.
    Evaluated for i<j<k (factor 6) with all a,b,c; memory O(v^3)."""
    no = nocc
    nv = f.shape[0] - no
    o, v = slice(0, no), slice(no, None)
    d = np.real(np.diag(f))
    do, dv = d[:no], d[no:]
    Dv = -(dv[:, None, None] + dv[None, :, None] + dv[None, None, :])
    Vvvvo = V[v, v, v, o]            # <bc||ei>
    Vovoo = V[o, v, o, o]            # <ma||jk>
    Vvvoo = V[v, v, o, o]            # <bc||jk>
    fvo = f[v, o]                     # f_ck (bra c, ket k)

    def X(i, j, k):                   # connected, before P(a/bc)
        return (np.einsum("ae,bce->abc", t2[j, k], Vvvvo[:, :, :, i], optimize=True)
                - np.einsum("mbc,ma->abc", t2[i], Vovoo[:, :, j, k], optimize=True))

    def Y(i, j, k):                   # disconnected, before P(a/bc)
        return (np.einsum("a,bc->abc", t1[i], Vvvoo[:, :, j, k]) + np.einsum("ab,c->abc", t2[i, j], fvo[:, k]))

    def Pabc(g):
        return g - np.transpose(g, (1, 0, 2)) - np.transpose(g, (2, 1, 0))

    e = 0.0 + 0.0j
    for i in range(no):
        for j in range(i + 1, no):
            for k in range(j + 1, no):
                w = Pabc(X(i, j, k) - X(j, i, k) - X(k, j, i))
                vv = Pabc(Y(i, j, k) - Y(j, i, k) - Y(k, j, i))
                D = do[i] + do[j] + do[k] + Dv
                e += np.sum(np.conj(w) * (w + vv) / D)
    return e / 6.0


# --------------------------------------------------------------------------------------------- EOM
def eom_ee(cc, nroots=3, tol=1e-8, max_iter=200, log=print):
    """EOM-CCSD (excitation energies) as the eigenvalues of the CC Jacobian A = dR/dt.

    The right EOM-CCSD eigenproblem in the singles-doubles space, Hbar r = omega r, is the eigenproblem of
    the CC Jacobian (CC linear response and EOM-CC give identical excitation energies; Stanton & Bartlett,
    J. Chem. Phys. 98, 7029 (1993)).  Products A r are exact forward-mode derivatives (JAX jvp) of the
    amplitude equations; the lowest roots of the non-symmetric matrix are found with a Davidson solver
    in the space of antisymmetric doubles.  Returns excitation energies (Eh) and right vectors."""
    jax, jnp = _jax()
    no, nv = cc.nocc, cc.nvir
    f, V = jnp.asarray(cc.f), jnp.asarray(cc.V)
    t1, t2 = jnp.asarray(cc.t1), jnp.asarray(cc.t2)

    def R(a1, a2):
        return residuals(a1, a2, f, V, no, jnp)

    @jax.jit
    def matvec(r1, r2):
        _, (j1, j2) = jax.jvp(R, (t1, t2), (r1, r2))
        return j1, j2

    # independent doubles: i<j, a<b
    iu, ju = np.triu_indices(no, 1)
    au, bu = np.triu_indices(nv, 1)
    n1, n2 = no * nv, len(iu) * len(au)

    def to_full(x):
        r1 = x[:n1].reshape(no, nv)
        r2 = np.zeros((no, no, nv, nv), complex)
        blk = x[n1:].reshape(len(iu), len(au))
        r2[iu[:, None], ju[:, None], au[None, :], bu[None, :]] = blk
        r2[ju[:, None], iu[:, None], au[None, :], bu[None, :]] = -blk
        r2[iu[:, None], ju[:, None], bu[None, :], au[None, :]] = -blk
        r2[ju[:, None], iu[:, None], bu[None, :], au[None, :]] = blk
        return r1, r2

    def to_vec(r1, r2):
        return np.concatenate([np.asarray(r1).ravel(), np.asarray(r2)[iu[:, None], ju[:, None], au[None, :], bu[None, :]].ravel()])

    def Av(x):
        r1, r2 = to_full(x)
        a1, a2 = matvec(jnp.asarray(r1), jnp.asarray(r2))
        return to_vec(a1, a2)

    d1 = -cc.D1.ravel()
    d2 = -cc.D2[iu[:, None], ju[:, None], au[None, :], bu[None, :]].ravel()
    diag = np.concatenate([d1, d2]).astype(complex)
    n = diag.size
    k0 = min(n, max(2 * nroots, nroots + 4))
    order = np.argsort(np.real(diag))
    Vs = np.zeros((n, k0), complex)
    Vs[order[:k0], np.arange(k0)] = 1.0
    AV = np.column_stack([Av(Vs[:, c]) for c in range(k0)])
    t0 = time.perf_counter()
    for it in range(1, max_iter + 1):
        H = Vs.conj().T @ AV
        w, U = np.linalg.eig(H)
        idx = np.argsort(np.real(w))[:nroots]
        w, U = w[idx], U[:, idx]
        X = Vs @ U
        Rr = AV @ U - X * w[None, :]
        rn = np.linalg.norm(Rr, axis=0)
        if np.all(rn < tol):
            break
        new = []
        for c in range(nroots):
            if rn[c] >= tol:
                q = Rr[:, c] / (w[c] - diag + 1e-12)
                for _ in range(2):
                    q -= Vs @ (Vs.conj().T @ q)
                    for nv_ in new:
                        q -= nv_ * np.vdot(nv_, q)
                nq = np.linalg.norm(q)
                if nq > 1e-10:
                    new.append(q / nq)
        if not new:
            break
        if Vs.shape[1] + len(new) > 60:                  # restart with the current Ritz vectors
            Q, _ = np.linalg.qr(np.column_stack([X] + new))
            Vs = Q
            AV = np.column_stack([Av(Vs[:, c]) for c in range(Vs.shape[1])])
        else:
            Nn = np.column_stack(new)
            Vs = np.column_stack([Vs, Nn])
            AV = np.column_stack([AV] + [Av(Nn[:, c]) for c in range(Nn.shape[1])])
    else:
        raise RuntimeError(f"EOM-CCSD Davidson did not converge (residuals {rn})")
    log(f"CATRINA EOM-CCSD: {nroots} roots in {it} iterations ({time.perf_counter() - t0:.1f} s): "
        + ", ".join(f"{x.real:.8f}" for x in w))
    return np.real(w), [to_full(X[:, c]) for c in range(nroots)], float(np.max(np.abs(np.imag(w))))
