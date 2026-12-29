"""Closed-shell orbital-optimized MP2 with density fitting (DF-OMP2), for molecules of practical size.

At orbitals C the energy is the reference energy plus the MP2 Hylleraas functional with H0 = f_oo + f_vv,
stationary in the amplitudes. In the semicanonical basis (f_oo and f_vv diagonal; E is invariant to these
rotations) the amplitudes are t_ij^ab = (ia|jb) / (e_i + e_j - e_a - e_b) with density-fitted (ia|jb). Written as

    E = E_ref + sum_pq f_pq g_pq + 2 sum t~_ijab (ia|jb),   t~ = 2 t_ij^ab - t_ij^ba,

with the unrelaxed second-order densities g_ab, g_ij, the exact orbital gradient (t is stationary) has a
separable part built from Fock-type matrices (exact J/K) and an amplitude part from the three-index
intermediates G^P_ia = sum_jb t~_iajb B^P_jb (Bozkaya, J. Chem. Theory Comput. 10, 2371 (2014)). Cost per
iteration O(o^2 v^2 N_aux), memory O(N_aux n^2). The spin-orbital code (catrina.oomp2) is the reference: same
functional, exact integrals, small molecules."""
from __future__ import annotations

import numpy as np
import scipy.linalg


class DFOMP2:
    def __init__(self, mf, auxbasis=None):
        from pyscf import df
        self.mf = mf
        self.mol = mf.mol
        self.nocc = self.mol.nelectron // 2
        self.h = mf.get_hcore()
        self.S = mf.get_ovlp()
        self.enuc = self.mol.energy_nuc()
        aux = auxbasis or df.make_auxbasis(self.mol, mp2fit=True)
        self.auxbasis = aux
        cd = df.incore.cholesky_eri(self.mol, auxbasis=aux)
        n = self.mol.nao_nr()
        self.Bao = np.array([_unpack(c, n) for c in cd])                    # (naux, n, n)
        self.C = np.array(mf.mo_coeff)

    def _jk(self, D):
        vj, vk = self.mf.get_jk(self.mol, D)
        return vj, vk

    def energy(self, C, want_grad=False):
        o = self.nocc
        Co, Cv = C[:, :o], C[:, o:]
        D = Co @ Co.T
        J, K = self._jk(D)
        fao = self.h + 2 * J - K
        e_ref = float(np.einsum("ij,ji", D, self.h + fao) + self.enuc)
        f = C.T @ fao @ C
        eo, Uo = np.linalg.eigh(f[:o, :o])
        ev, Uv = np.linalg.eigh(f[o:, o:])
        Cs = np.hstack([Co @ Uo, Cv @ Uv])                                   # semicanonical orbitals
        Bov = np.einsum("Pmn,mi,na->Pia", self.Bao, Cs[:, :o], Cs[:, o:], optimize=True)
        g = np.einsum("Pia,Pjb->iajb", Bov, Bov, optimize=True)
        Dn = eo[:, None, None, None] - ev[None, :, None, None] + eo[None, None, :, None] - ev[None, None, None, :]
        t = g / Dn
        tt = 2 * t - t.transpose(0, 3, 2, 1)
        e2 = float(np.einsum("iajb,iajb", g, tt))
        out = {"e_ref": e_ref, "e2": e2, "e_tot": e_ref + e2}
        if not want_grad:
            return out
        # unrelaxed second-order densities in the semicanonical basis
        gvv = np.einsum("iajc,ibjc->ab", tt, t) + np.einsum("icja,icjb->ab", tt, t)
        goo = -(np.einsum("iakb,jakb->ij", tt, t) + np.einsum("kaib,kajb->ij", tt, t))
        gvv, goo = 0.5 * (gvv + gvv.T), 0.5 * (goo + goo.T)
        nmo = C.shape[1]
        gam2 = np.zeros((nmo, nmo))
        gam2[:o, :o], gam2[o:, o:] = goo, gvv
        P2 = Cs @ gam2 @ Cs.T
        J2, K2 = self._jk(P2)
        WD = 2 * fao + 2 * J2 - K2
        nvec = np.zeros(nmo)
        nvec[:o] = 1.0
        Y = 2 * (Cs.T @ WD @ Cs) * nvec[None, :] + 2 * (Cs.T @ fao @ Cs) @ gam2
        # amplitude part: dE = 4 sum_P sum_ia G^P_ia dB^P_ia
        G = np.einsum("iajb,Pjb->Pia", tt, Bov, optimize=True)
        Bfull_v = np.einsum("Pmn,mr,na->Pra", self.Bao, Cs, Cs[:, o:], optimize=True)
        Bfull_o = np.einsum("Pmn,mr,ni->Pri", self.Bao, Cs, Cs[:, :o], optimize=True)
        Y[:, :o] += 4 * np.einsum("Pra,Pia->ri", Bfull_v, G, optimize=True)
        Y[:, o:] += 4 * np.einsum("Pri,Pia->ra", Bfull_o, G, optimize=True)
        gs = Y - Y.T                                                         # antisymmetric gradient, semicanonical
        U = np.zeros((nmo, nmo))
        U[:o, :o], U[o:, o:] = Uo, Uv
        out["gradient"] = U @ gs @ U.T                                       # back to the basis of C
        out["f"] = f
        out["C_semicanonical"] = Cs
        return out

    def run(self, gtol=1e-6, max_iter=200, log=None):
        log = log or (lambda s: None)
        o = self.nocc
        C = self.C.copy()
        hist = []
        for it in range(1, max_iter + 1):
            r = self.energy(C, want_grad=True)
            g = r["gradient"][o:, :o]                                       # dE/dk_ai, C' = C exp(k)
            gn = float(np.max(np.abs(g)))
            hist.append((r["e_tot"], gn))
            log(f"  DF-OMP2 {it:3d}  E = {r['e_tot']:.10f}  |g| = {gn:.2e}")
            if gn < gtol:
                break
            d = np.diag(r["f"])
            Hd = 4 * (d[o:][:, None] - d[:o][None, :])
            step = -g / np.maximum(Hd, 0.05)
            k = np.zeros_like(r["f"])
            k[o:, :o] = step
            C = C @ scipy.linalg.expm(k - k.T)
        else:
            raise RuntimeError("DF-OMP2 did not converge")
        r["iterations"], r["history"], r["C"] = it, hist, C
        return r


def _unpack(c, n):
    from pyscf import lib
    return lib.unpack_tril(c, filltriu=lib.SYMMETRIC) if c.ndim == 1 and c.size == n * (n + 1) // 2 else c.reshape(n, n)
