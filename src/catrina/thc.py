"""Least-squares tensor hypercontraction (LS-THC) and THC-CCSD with a hypercontracted particle-particle ladder.

The four-virtual integrals are written in the THC form (Hohenstein, Parrish & Martinez, J. Chem. Phys. 137, 044103
(2012); Parrish, Hohenstein, Martinez & Sherrill, J. Chem. Phys. 137, 224106 (2012))

    (ae|bf) ~ sum_PQ rho_P(ae) Z_PQ rho_Q(bf),       rho_P(ae) = sum_sigma X*_{a P sigma} X_{e P sigma},

with X the spin-orbital (or two-component spinor) values on a set of grid points P. The points are chosen from a
molecular DFT grid by a column-pivoted QR of the weighted pair-density matrix (the interpolative decomposition
used in ISDF), and Z is the least-squares fit to the density-fitted integrals,

    Z = (R^T)^+ G R^+,    G = B^T B   (R: rows rho_P, B: density-fitting vectors; SVD pseudoinverse of R),

so no four-index tensor is formed (Z = ((R^+)^T B^T)(B R^+)). In CCSD the ladder sum_ef tau_ij^ef (ae|bf),
the O(o^2 v^4) step, becomes

    sum_PQ X*_aP X*_bQ Z_PQ [sum_ef tau_ij^ef X_eP X_fQ]        O(o^2 v^2 N_P + o^2 v N_P^2),

with memory O(o^2 N_P^2) instead of O(v^4). All other blocks come from the density-fitting vectors as in
catrina.engine.ccsd_factorized; only the ladder is hypercontracted. The THC error is controlled by the number of
points; at full rank (N_P equal to the rank of the pair space) it vanishes.
"""
from __future__ import annotations

import time

import numpy as np

from catrina.engine.ccsd_factorized import FactorizedCCSD


def _df_vectors(mol, C, auxbasis="def2-universal-jkfit"):
    """Spin-orbital DF vectors B^K_pq = sum_sigma C*_{sigma mu p} L^K_{mu nu} C_{sigma nu q} (C: (2 nao, nmo))."""
    from pyscf import df
    n = mol.nao_nr()
    L = df.incore.cholesky_eri(mol, auxbasis=auxbasis)                        # (naux, n(n+1)/2)
    from pyscf import lib
    L = lib.unpack_tril(L)                                                    # (naux, n, n)
    Ca, Cb = C[:n], C[n:]
    B = (np.einsum("mp,Kmn,nq->Kpq", Ca.conj(), L, Ca, optimize=True)
         + np.einsum("mp,Kmn,nq->Kpq", Cb.conj(), L, Cb, optimize=True))
    return B


def collocation(mol, C, level=1):
    """Spin-orbital values on a molecular grid: X (2, ng, nmo) and the grid weights."""
    from pyscf import dft
    g = dft.gen_grid.Grids(mol)
    g.level = level
    g.prune = dft.gen_grid.nwchem_prune
    g.build(with_non0tab=False)
    ao = dft.numint.eval_ao(mol, g.coords)
    n = mol.nao_nr()
    return np.stack([ao @ C[:n], ao @ C[n:]]), g.weights


def ls_thc(mol, C, cols, B, npts=None, tol=1e-6, level=1, rcond=1e-7, log=print):
    """THC factors of the pair block (cols x cols): X (2, NP, len(cols)) and Z (NP, NP).

    npts: number of points, or None to take the points whose pivoted-QR diagonal exceeds tol times the largest."""
    import scipy.linalg
    t0 = time.time()
    Xg, w = collocation(mol, C[:, cols], level)
    Xg = Xg * (np.abs(w) ** 0.25)[None, :, None]
    nv = Xg.shape[2]
    R = np.einsum("sPa,sPe->Pae", Xg.conj(), Xg, optimize=True).reshape(len(w), nv * nv)     # (ng, v^2)
    # interpolative point selection: pivoted QR of R^T (columns = grid points)
    _, rr, piv = scipy.linalg.qr(R.T, mode="economic", pivoting=True)
    d = np.abs(np.diag(rr))
    if npts is None:
        npts = int(np.count_nonzero(d > tol * d[0]))
    npts = int(min(max(npts, 1), len(piv)))
    sel = np.sort(piv[:npts])
    X = Xg[:, sel]
    Rs = R[sel]                                                               # (NP, v^2)
    Bv = B[:, cols][:, :, cols].reshape(B.shape[0], nv * nv)                  # (K, v^2)
    # Z = (R^T)^+ G R^+ with the pseudoinverse of R itself (SVD, relative cut rcond): forming S = R R^H would
    # square the condition number, and the nearly dependent points then amplify noise into Z
    Rp = np.linalg.pinv(Rs, rcond=rcond)                                      # (v^2, NP)
    Z = (Rp.T @ Bv.T) @ (Bv @ Rp)
    info = {"points": npts, "grid_points": int(len(w)), "pair_rank": int(nv * nv), "seconds": round(time.time() - t0, 1)}
    log(f"LS-THC: {npts} of {len(w)} grid points for the {nv}x{nv} virtual pairs ({info['seconds']} s)")
    return X, Z, info


def thc_error(X, Z, B, cols):
    """Largest absolute error of the THC (ae|bf) against the density-fitted ones (small systems only)."""
    nv = X.shape[2]
    rho = np.einsum("sPa,sPe->Pae", X.conj(), X)
    g_thc = np.einsum("Pae,PQ,Qbf->aebf", rho, Z, rho, optimize=True)
    Bv = B[:, cols][:, :, cols]
    g_df = np.einsum("Kae,Kbf->aebf", Bv, Bv, optimize=True)
    return float(np.max(np.abs(g_thc - g_df))), nv


class THCCCSD(FactorizedCCSD):
    """FactorizedCCSD with the ladder from THC factors (X: (2, NP, nvir) virtual values, Z: (NP, NP))."""

    def __init__(self, h, B, nocc, X, Z, ecore=0.0, log=print):
        super().__init__(h, B, B, nocc, ecore, log)
        self.X, self.Z = np.asarray(X), np.asarray(Z)

    def _ladder(self, tau):
        # (ae|bf) = sum_PQ rho_P(ae) Z_PQ rho_Q(bf),  rho_P(ae) = sum_s X*_sPa X_sPe
        X, Z = self.X, self.Z
        no, nv, npt = tau.shape[0], tau.shape[2], Z.shape[0]
        Xc = X.conj()
        out = np.zeros_like(tau)
        flat = tau.reshape(no * no, nv, nv)
        res = out.reshape(no * no, nv, nv)
        # pairs ij in blocks: the intermediate (block, 2, 2, NP, NP) stays below ~256 MB
        nb = max(1, int(256 * 2 ** 20 // (16 * 4 * npt * npt)))
        for k0 in range(0, no * no, nb):
            t = flat[k0:k0 + nb]
            A = np.einsum("kef,sPe->ksPf", t, X, optimize=True)                  # sum_e tau X_e
            T = np.einsum("ksPf,tQf->kstPQ", A, X, optimize=True) * Z           # sum_f ... X_f, times Z
            A = np.einsum("kstPQ,tQb->ksPb", T, Xc, optimize=True)
            res[k0:k0 + nb] = np.einsum("ksPb,sPa->kab", A, Xc, optimize=True)
        return out

    def memory_mb(self):
        m = super().memory_mb()
        m["thc_ladder_intermediate"] = 16.0 * self.nocc ** 2 * 4 * self.Z.shape[0] ** 2 / 2 ** 20
        return m


def thc_ccsd(mol, C, nocc, h, ecore, npts=None, tol=1e-6, level=1, auxbasis="def2-universal-jkfit", conv=1e-9,
             log=print):
    """THC-CCSD correlation energy of a spin-orbital or spinor reference (C: (2 nao, nmo) active orbitals with
    the nocc occupied ones first; h: their one-electron operator, frozen core folded; ecore: the frozen-core and
    nuclear energy). Returns the THCCCSD object (e_corr, e_tot) and the THC information."""
    B = _df_vectors(mol, C, auxbasis)
    v = np.arange(nocc, C.shape[1])
    X, Z, info = ls_thc(mol, C, v, B, npts=npts, tol=tol, level=level, log=log)
    cc = THCCCSD(h, B, nocc, X, Z, ecore, log=log)
    cc.kernel(conv=conv)
    return cc, info


def _frozen_spinors(mol):
    """Noble-gas core spinors (2 per frozen spatial orbital): the cores of He, Ne, Ar, Kr, Xe, Rn below each atom."""
    cores = (0, 2, 10, 18, 36, 54, 86)
    n = 0
    for a in range(mol.natm):
        z = mol.atom_charge(a)
        n += max(c for c in cores if c < z) if z > 2 else 0
    return n


def reference(mol, two_component=False, frozen_core=True, nvirt=None, conv_tol=1e-10, log=print):
    """SCF reference in CATRINA's spin-orbital layout for THC-CCSD: (C active (2 nao, nact), nocc, h, ecore,
    e_scf). Nonrelativistic RHF (spin orbitals), or the two-component X2C-1e spinors (PySCF x2c.UHF, carried
    from the j-adapted spinor basis to the spin-orbital one with the unitary sph2spinor matrix)."""
    from pyscf import scf
    n = mol.nao_nr()
    if two_component:
        from pyscf import x2c
        mf = x2c.UHF(mol)
        mf.conv_tol, mf.verbose = conv_tol, 0
        mf.kernel()
        ca, cb = mol.sph2spinor_coeff()
        U = np.vstack([ca, cb])
        Cs = U @ mf.mo_coeff
        order = np.argsort(mf.mo_energy, kind="stable")
        Cs = Cs[:, order]
        hc = U @ mf.get_hcore() @ U.conj().T
    else:
        mf = scf.RHF(mol)
        mf.conv_tol, mf.verbose = conv_tol, 0
        mf.kernel()
        nmo = mf.mo_coeff.shape[1]
        Cs = np.zeros((2 * n, 2 * nmo))
        Cs[:n, 0::2] = mf.mo_coeff                     # alpha and beta spin orbitals interleaved, by energy
        Cs[n:, 1::2] = mf.mo_coeff
        h1 = mf.get_hcore()
        hc = np.block([[h1, np.zeros_like(h1)], [np.zeros_like(h1), h1]])
    if not mf.converged:
        raise SystemExit("THC-CCSD: the SCF reference did not converge")
    nel = mol.nelectron
    nf = _frozen_spinors(mol) if frozen_core else 0
    g = scf.GHF(mol)
    Cc = Cs[:, :nf]
    dc = Cc @ Cc.conj().T
    if nf:
        vj, vk = g.get_jk(mol, dc, hermi=1)
    else:
        vj = vk = np.zeros_like(hc)
    F = hc + vj - vk
    top = Cs.shape[1] if nvirt is None else min(Cs.shape[1], nel + int(nvirt))
    C = Cs[:, nf:top]
    h = C.conj().T @ F @ C
    ecore = mol.energy_nuc() + float(np.real(np.einsum("ij,ji", hc + 0.5 * (vj - vk), dc)))
    log(f"THC-CCSD reference: {'X2C-1e spinors' if two_component else 'RHF spin orbitals'}, E(SCF) = "
        f"{mf.e_tot:.10f} Eh, {nf} frozen, {nel - nf} occupied and {C.shape[1] - nel + nf} virtual active")
    return C, nel - nf, h, ecore, float(mf.e_tot)
