"""Spinor CCSD energy from factorized integrals: no four-virtual tensor is ever formed.

With (pq|rs) = sum_P B1^P_pq B2^P_rs (Cholesky or density-fitting vectors in the MO basis, e.g.
catrina.integrals_lowrank.spinor_cholesky + spinor_mo_eri_from_cholesky's half transformation), the
antisymmetrized integrals of each block are <pq||rs> = (pr|qs) - (ps|qr). All blocks with at most three
virtual indices are built explicitly (memory O(n_o n_v^3)); the particle-particle ladder

    1/2 sum_ef tau_ij^ef <ab||ef> = sum_ef tau_ij^ef (ae|bf)        (tau antisymmetric in e, f)

is contracted directly with the vectors, sum_P sum_ef tau_ij^ef B1^P_ae B2^P_bf, and the other parts of the
W_abef intermediate are applied without forming it. The amplitude equations are otherwise those of
catrina.engine.ccsd (Stanton-Gauss intermediates), so the energies are identical for the same integrals.
"""
from __future__ import annotations

import time

import numpy as np


class FactorizedCCSD:
    def __init__(self, h, B1, B2, nocc, ecore=0.0, log=print):
        self.h = np.asarray(h, complex)
        self.B1, self.B2 = np.asarray(B1, complex), np.asarray(B2, complex)
        self.nocc, self.nmo = int(nocc), self.h.shape[0]
        self.nvir = self.nmo - self.nocc
        self.ecore, self.log = float(ecore), log
        o, v = slice(0, self.nocc), slice(self.nocc, None)
        self.sl = {"o": o, "v": v}
        self.blk = {k: self._block(k) for k in ("oooo", "ooov", "oovv", "ovvv", "ovvo", "oovo", "ovov", "vvvo",
                                                  "vvoo", "ovoo")}
        # Fock matrix f_pq = h_pq + sum_i [(pq|ii) - (pi|iq)]
        Bo1 = self.B1[:, :, o]; Bo2 = self.B2[:, o, :]
        J = np.einsum("Ppq,Pii->pq", self.B1, self.B2[:, o, o], optimize=True)
        K = np.einsum("Ppi,Piq->pq", Bo1, Bo2, optimize=True)
        self.f = self.h + J - K
        d = np.real(np.diag(self.f))
        self.D1 = d[o, None] - d[None, v]
        self.D2 = d[o, None, None, None] + d[None, o, None, None] - d[None, None, v, None] - d[None, None, None, v]
        self.e_ref = float(np.real(np.trace(self.h[o, o]) + 0.5 * np.einsum("ijij", self.blk["oooo"]))) + self.ecore

    def _block(self, key):
        s = [self.sl[c] for c in key]
        # <AB||CD> = (AC|BD) - (AD|BC)
        g1 = np.einsum("Pac,Pbd->abcd", self.B1[:, s[0], s[2]], self.B2[:, s[1], s[3]], optimize=True)
        g2 = np.einsum("Pad,Pbc->abcd", self.B1[:, s[0], s[3]], self.B2[:, s[1], s[2]], optimize=True)
        return g1 - g2

    def memory_mb(self):
        return {"blocks": sum(b.nbytes for b in self.blk.values()) / 2 ** 20,
                "vectors": (self.B1.nbytes + self.B2.nbytes) / 2 ** 20,
                "dense_nmo4_would_be": 16.0 * self.nmo ** 4 / 2 ** 20}

    def _ladder(self, tau):
        v = self.sl["v"]
        X = np.einsum("ijef,Pae->Pijaf", tau, self.B1[:, v, v], optimize=True)
        return np.einsum("Pijaf,Pbf->ijab", X, self.B2[:, v, v], optimize=True)

    def residuals(self, t1, t2):
        e = np.einsum
        b, f, no = self.blk, self.f, self.nocc
        o, v = self.sl["o"], self.sl["v"]
        fov, foo, fvv = f[o, v], f[o, o], f[v, v]
        Voovv, Vooov, Vovvv = b["oovv"], b["ooov"], b["ovvv"]
        Vvovv = -np.transpose(Vovvv, (1, 0, 2, 3))                 # <am||ef> = -<ma||ef>
        tau_t = t2 + 0.5 * (e("ia,jb->ijab", t1, t1) - e("ib,ja->ijab", t1, t1))
        tau = t2 + e("ia,jb->ijab", t1, t1) - e("ib,ja->ijab", t1, t1)
        Fae = fvv - 0.5 * e("me,ma->ae", fov, t1) + e("mf,mafe->ae", t1, Vovvv) - 0.5 * e("mnaf,mnef->ae", tau_t, Voovv)
        Fmi = foo + 0.5 * e("ie,me->mi", t1, fov) + e("ne,mnie->mi", t1, Vooov) + 0.5 * e("inef,mnef->mi", tau_t, Voovv)
        Fme = fov + e("nf,mnef->me", t1, Voovv)
        Wmnij = (b["oooo"] + e("je,mnie->mnij", t1, Vooov) - e("ie,mnje->mnij", t1, Vooov)
                 + 0.25 * e("ijef,mnef->mnij", tau, Voovv))
        Wmbej = (b["ovvo"] + e("jf,mbef->mbej", t1, Vovvv) - e("nb,mnej->mbej", t1, b["oovo"])
                 - e("jnfb,mnef->mbej", 0.5 * t2 + e("jf,nb->jnfb", t1, t1), Voovv))
        R1 = (np.transpose(f[v, o]) + e("ie,ae->ia", t1, Fae) - e("ma,mi->ia", t1, Fmi) + e("imae,me->ia", t2, Fme)
              - e("nf,naif->ia", t1, b["ovov"]) - 0.5 * e("imef,maef->ia", t2, Vovvv)
              - 0.5 * e("mnae,nmei->ia", t2, b["oovo"]))
        Fbe = Fae - 0.5 * e("mb,me->be", t1, Fme)
        Fmj = Fmi + 0.5 * e("je,me->mj", t1, Fme)
        X = e("ijae,be->ijab", t2, Fbe)
        R2 = np.transpose(b["vvoo"], (2, 3, 0, 1)) + X - np.transpose(X, (0, 1, 3, 2))
        X = e("imab,mj->ijab", t2, Fmj)
        R2 = R2 - (X - np.transpose(X, (1, 0, 2, 3)))
        R2 = R2 + 0.5 * e("mnab,mnij->ijab", tau, Wmnij)
        # 1/2 tau.W_abef without W_abef: ladder from the vectors, t1 terms and the tau-tau term contracted directly
        R2 = R2 + self._ladder(tau)
        Y = e("ijef,amef->ijam", tau, Vvovv)                         # sum_ef tau_ijef <am||ef>
        R2 = R2 - 0.5 * e("mb,ijam->ijab", t1, Y) + 0.5 * e("ma,ijbm->ijab", t1, Y)
        Z = e("ijef,mnef->ijmn", tau, Voovv)
        R2 = R2 + 0.125 * e("mnab,ijmn->ijab", tau, Z)
        X = e("imae,mbej->ijab", t2, Wmbej) - e("ie,ma,mbej->ijab", t1, t1, b["ovvo"])
        R2 = R2 + X - np.transpose(X, (1, 0, 2, 3)) - np.transpose(X, (0, 1, 3, 2)) + np.transpose(X, (1, 0, 3, 2))
        X = e("ie,abej->ijab", t1, b["vvvo"])
        R2 = R2 + X - np.transpose(X, (1, 0, 2, 3))
        X = e("ma,mbij->ijab", t1, b["ovoo"])
        R2 = R2 - (X - np.transpose(X, (0, 1, 3, 2)))
        return R1, R2

    def energy(self, t1, t2):
        o, v = self.sl["o"], self.sl["v"]
        Voovv = self.blk["oovv"]
        return (np.einsum("ia,ia", self.f[o, v], t1) + 0.25 * np.einsum("ijab,ijab", Voovv, t2)
                + 0.5 * np.einsum("ijab,ia,jb", Voovv, t1, t1))

    def kernel(self, conv=1e-10, max_iter=200):
        from catrina.engine.ccsd import _DIIS, _pack, _unpack
        no, nv = self.nocc, self.nvir
        t1 = self.f[self.sl["v"], self.sl["o"]].T / self.D1
        t2 = np.transpose(self.blk["vvoo"], (2, 3, 0, 1)) / self.D2
        diis, e_old, t0 = _DIIS(), 0.0, time.perf_counter()
        for it in range(1, max_iter + 1):
            R1, R2 = self.residuals(t1, t2)
            t1n, t2n = t1 + R1 / self.D1, t2 + R2 / self.D2
            x = diis.update(_pack(t1n, t2n), _pack(t1n - t1, t2n - t2))
            t1, t2 = _unpack(x, no, nv)
            ec = self.energy(t1, t2)
            res = float(max(np.abs(R1).max(), np.abs(R2).max()))
            if abs(ec - e_old) < conv and res < np.sqrt(conv):
                break
            e_old = ec
        else:
            # the same contract as the dense CCSD of engine/ccsd.py: no amplitudes are kept when they did not converge
            raise RuntimeError(f"factorized CCSD did not converge in {max_iter} iterations (max residual {res:.2e}, "
                               f"needed {np.sqrt(conv):.1e}; last energy change {abs(ec - e_old):.2e})")
        self.t1, self.t2, self.iterations = t1, t2, it
        self.residual, self.residual_criterion, self.converged = res, float(np.sqrt(conv)), True
        self.e_corr = float(np.real(ec)); self.e_corr_imag = float(np.imag(ec))
        self.e_tot = self.e_ref + self.e_corr
        self.log(f"factorized CCSD: E_corr = {self.e_corr:.12f} in {it} iterations ({time.perf_counter() - t0:.1f} s)")
        return self.e_corr
