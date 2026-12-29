"""Orbital-optimized MP2 (OMP2) and orbital-invariant MP2 for open shells, in spin orbitals.

The second-order Hylleraas functional with the Moller-Plesset partition H0 = f_oo + f_vv is

    E(kappa, t) = E_ref + 1/2 sum <ij||ab> t_ij^ab + sum_ab f_ab g_ab + sum_ij f_ij g_ij
    g_ab = 1/2 sum_ijc t_ij^ac t_ij^bc,  g_ij = -1/2 sum_kab t_ik^ab t_jk^ab

and is stationary in t when 0 = <ab||ij> + P(ab) f_bc t_ij^ac - P(ij) f_kj t_ik^ab (non-canonical MP2). With
canonical HF orbitals it is ordinary MP2; OMP2 (Bozkaya, Turney, Yamaguchi, Schaefer & Sherrill, J. Chem.
Phys. 135, 104103 (2011); Neese, Schwabe, Kossmann, Schirmer & Grimme, J. Chem. Theory Comput. 5, 3060 (2009))
minimizes it over occupied-virtual rotations C = C0 exp(kappa), separately for alpha and beta spin. Written as
E = sum h_pq G_pq + 1/4 sum <pq||rs> Gamma_pqrs, its exact orbital gradient is 2(F_pq - F_qp) with the
generalized Fock F_pq = sum h_pr G_rq + 1/2 sum <pr||st> Gamma_qrst (t is stationary, so no response).

Since canonical MP2 is one point of the search space, E(OMP2) <= E(MP2) always. For ROHF orbitals at kappa = 0
the functional plus the singles term sum |f_ia|^2 / (e_i - e_a) of the semicanonical orbitals is the RMP2 of
Knowles, Andrews, Amos, Handy & Pople (Chem. Phys. Lett. 186, 130 (1991))."""
from __future__ import annotations

import numpy as np
import scipy.linalg


class SpinOrbitalMP2:
    def __init__(self, mol, Ca, Cb, nocc_a, nocc_b):
        self.mol = mol
        self.n = Ca.shape[1]
        self.na, self.nb = nocc_a, nocc_b
        self.C0 = (np.array(Ca), np.array(Cb))
        self.h_ao = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
        self.eri_ao = mol.intor("int2e", aosym="s1")
        self.enuc = mol.energy_nuc()

    # ordering of spin orbitals: alpha occ, beta occ, alpha vir, beta vir
    def _so(self, Ca, Cb):
        n, na, nb = self.n, self.na, self.nb
        cols = [Ca[:, :na], Cb[:, :nb], Ca[:, na:], Cb[:, nb:]]
        spin = np.r_[np.zeros(na), np.ones(nb), np.zeros(n - na), np.ones(n - nb)].astype(int)
        C = np.hstack(cols)
        return C, spin

    def integrals(self, Ca, Cb):
        C, spin = self._so(Ca, Cb)
        same = (spin[:, None] == spin[None, :]).astype(float)
        h = C.T @ self.h_ao @ C * same
        g = np.einsum("pqrs,pi,qj,rk,sl->ijkl", self.eri_ao, C, C, C, C, optimize=True)   # (ij|kl)
        g = g * same[:, :, None, None] * same[None, None, :, :]
        g = g.transpose(0, 2, 1, 3)                                    # <ij|kl>
        return h, g - g.transpose(0, 1, 3, 2), spin

    def energy(self, Ca, Cb, t0=None, tol=1e-10, max_cycle=200, want_grad=False):
        h, G, spin = self.integrals(Ca, Cb)
        no = self.na + self.nb
        o, v = slice(0, no), slice(no, None)
        f = h + np.einsum("pkqk->pq", G[:, o, :, o])
        e_ref = float(np.trace(h[o, o]) + 0.5 * np.einsum("ijij", G[o, o, o, o]) + self.enuc)
        foo, fvv = f[o, o], f[v, v]
        eo, ev = np.diag(foo), np.diag(fvv)
        D = eo[:, None, None, None] + eo[None, :, None, None] - ev[None, None, :, None] - ev[None, None, None, :]
        gv = G[o, o, v, v]
        t = gv / D if t0 is None else t0
        fo_off, fv_off = foo - np.diag(eo), fvv - np.diag(ev)
        for it in range(max_cycle):
            r = (gv + np.einsum("bc,ijac->ijab", fv_off, t) - np.einsum("ac,ijbc->ijab", fv_off, t)
                 - np.einsum("kj,ikab->ijab", fo_off, t) + np.einsum("ki,jkab->ijab", fo_off, t))
            tn = r / D
            if np.max(np.abs(tn - t)) < tol:
                t = tn
                break
            t = tn
        g_vv = 0.5 * np.einsum("ijac,ijbc->ab", t, t)
        g_oo = -0.5 * np.einsum("ikab,jkab->ij", t, t)
        e2 = float(0.5 * np.einsum("ijab,ijab", gv, t) + np.einsum("ab,ab", fvv, g_vv) + np.einsum("ij,ij", foo, g_oo))
        out = {"e_ref": e_ref, "e2": e2, "e_tot": e_ref + e2, "t": t, "f": f, "spin": spin}
        if want_grad:
            nso = h.shape[0]
            gam = np.zeros((nso, nso))
            gam[o, o] = np.eye(no) + g_oo
            gam[v, v] = g_vv
            g2 = gam.copy()
            g2[o, o] -= np.eye(no)                                     # the second-order part
            Gam = np.zeros((nso,) * 4)
            I = np.eye(no)
            Gam[o, o, o, o] += np.einsum("ik,jl->ijkl", I, I) - np.einsum("il,jk->ijkl", I, I)
            # f-terms: sum_pq f_pq g2_pq, two-electron part sum_k <pk||qk> g2_pq
            Ik = np.zeros(nso)
            Ik[:no] = 1
            K = np.diag(Ik)
            Gam += (np.einsum("pq,kl->pkql", g2, K) + np.einsum("pq,kl->kplq", g2, K)
                    - np.einsum("pq,kl->pklq", g2, K) - np.einsum("pq,kl->kpql", g2, K))
            Gam[o, o, v, v] += t
            Gam[v, v, o, o] += t.transpose(2, 3, 0, 1)
            F = h @ gam + 0.5 * np.einsum("prst,qrst->pq", G, Gam)
            out["gradient"] = 2 * (F - F.T)
            out["check_energy"] = float(np.einsum("pq,pq", h, gam) + 0.25 * np.einsum("pqrs,pqrs", G, Gam)
                                        + self.enuc)
        return out

    # ---------------------------------------------------------------------------------------------- rotations
    def _unpack(self, x):
        n, na, nb = self.n, self.na, self.nb
        ka = np.zeros((n, n))
        kb = np.zeros((n, n))
        ma = na * (n - na)
        ka[na:, :na] = x[:ma].reshape(n - na, na)
        kb[nb:, :nb] = x[ma:].reshape(n - nb, nb)
        return ka - ka.T, kb - kb.T

    def orbitals(self, x):
        ka, kb = self._unpack(x)
        return self.C0[0] @ scipy.linalg.expm(ka), self.C0[1] @ scipy.linalg.expm(kb)

    def grad_vector(self, gso):
        """Map the spin-orbital gradient dE/dk_pq (k_pq = -k_qp, in so ordering) to the packed alpha/beta
        occupied-virtual parameters x (k_ai, a virtual, i occupied, same spin)."""
        n, na, nb = self.n, self.na, self.nb
        no = na + nb
        ia_o, ib_o = np.arange(na), na + np.arange(nb)
        ia_v, ib_v = no + np.arange(n - na), no + (n - na) + np.arange(n - nb)
        ga = gso[np.ix_(ia_v, ia_o)]
        gb = gso[np.ix_(ib_v, ib_o)]
        return np.r_[ga.ravel(), gb.ravel()]

    def omp2(self, gtol=1e-6, max_iter=200, log=None):
        log = log or (lambda s: None)
        nx = self.na * (self.n - self.na) + self.nb * (self.n - self.nb)
        cache = {}

        def fun(x):
            Ca, Cb = self.orbitals(x)
            r = self.energy(Ca, Cb, t0=cache.get("t"), want_grad=True)
            cache["t"] = r["t"]
            # dE/dx_ai: C(x) = C0 exp(K(x)); at the current point, a further step d gives C exp(d) to first order,
            # so the gradient in the rotated frame equals the gradient with respect to x near small rotations
            return r["e_tot"], self.grad_vector(r["gradient"])

        # second-order-free scheme: rotate in the current frame (C <- C exp(-step * g / diag Hessian estimate))
        x = np.zeros(nx)
        Ca, Cb = self.C0
        hist = []
        for it in range(1, max_iter + 1):
            r = self.energy(Ca, Cb, t0=cache.get("t"), want_grad=True)
            cache["t"] = r["t"]
            g = self.grad_vector(r["gradient"])
            gn = float(np.max(np.abs(g)))
            hist.append((r["e_tot"], gn))
            log(f"  OMP2 {it:3d}  E = {r['e_tot']:.10f}  |g| = {gn:.2e}")
            if gn < gtol:
                break
            # approximate diagonal Hessian 4 (f_aa - f_ii)
            f = r["f"]
            d = np.diag(f)
            n, na, nb = self.n, self.na, self.nb
            no = na + nb
            Ha = 4 * (d[no:no + n - na][:, None] - d[:na][None, :])
            Hb = 4 * (d[no + n - na:][:, None] - d[na:no][None, :])
            step = -g / np.maximum(np.r_[Ha.ravel(), Hb.ravel()], 0.05)
            ka, kb = self._unpack(step)
            Ca, Cb = Ca @ scipy.linalg.expm(ka), Cb @ scipy.linalg.expm(kb)
            self.C0 = (Ca, Cb)
        else:
            raise RuntimeError("OMP2 did not converge")
        r["iterations"] = it
        r["history"] = hist
        r["C"] = (Ca, Cb)
        return r


def from_mf(mf):
    """SpinOrbitalMP2 on the orbitals of an RHF/ROHF/UHF mean field."""
    mol = mf.mol
    C = mf.mo_coeff
    if getattr(C, "ndim", 0) == 2:
        Ca = Cb = C
        na, nb = mol.nelec
    else:
        Ca, Cb = C
        na, nb = int(round(mf.mo_occ[0].sum())), int(round(mf.mo_occ[1].sum()))
    return SpinOrbitalMP2(mol, Ca, Cb, na, nb)


def rmp2(mf):
    """RMP2 of an ROHF reference: the non-canonical functional at the ROHF orbitals plus the singles term of
    the semicanonical orbitals, sum_ia |f_ia|^2 / (e_i - e_a) (an independent route to PySCF's ROMP2)."""
    so = from_mf(mf)
    r = so.energy(*so.C0)
    f = r["f"]
    no = so.na + so.nb
    spin = r["spin"]
    es = 0.0
    for s in (0, 1):
        oi = [i for i in range(no) if spin[i] == s]
        vi = [a for a in range(no, len(spin)) if spin[a] == s]
        eo, Uo = np.linalg.eigh(f[np.ix_(oi, oi)])
        ev, Uv = np.linalg.eigh(f[np.ix_(vi, vi)])
        fov = Uo.T @ f[np.ix_(oi, vi)] @ Uv
        es += float(np.sum(fov ** 2 / (eo[:, None] - ev[None, :])))
    return {"e_ref": r["e_ref"], "e_doubles": r["e2"], "e_singles": es, "e_corr": r["e2"] + es,
            "e_tot": r["e_ref"] + r["e2"] + es}
