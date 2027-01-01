"""Correlated relativistic NMR shielding with London orbitals: four-component Dirac-Coulomb(-Gaunt) Hartree-Fock
and no-pair MP2 at finite magnetic field and finite nuclear moment.

    sigma_kl = d2E / dB_k dm_l,  [E(b, m) - E(b, -m) - E(-b, m) + E(-b, -m)] / (4 b m),

with E(b, m) the 4c HF or MP2 energy of the Hamiltonian linearized in B (exact for the first B derivative; the
error O(b^2) is even in b and cancels in the central difference, as in catrina.nmr_london_fd):

    S(b)   = S + b S^B,       h(b, m) = h + b h^B + m h^m + b m h^mB,
    g(b)   = g + b (A_pqrs + A_rspq),

where S^B, h^B, h^m, h^mB and A (= -i int2e_ig1, every Coulomb and Gaunt class) are those of
catrina.dirac_london.LondonUKB (analytic London derivatives of the UKB/RKB scalar basis, each large and small
function with its own London phase). The field-dependent SCF is a complex generalized Roothaan problem in the
non-orthogonal London basis, electronic solutions above -c^2. MP2 is the no-pair MP2 of those spinors
(positive-energy virtuals only, as in DIRAC): E2 = 1/4 sum |<ij||ab>|^2 / (e_i + e_j - e_a - e_b) with the
four-component integrals (ia|jb) built class by class (Coulomb: spin-diagonal; Gaunt: -sum_x sigma_x sigma_x).

The two-electron Fock matrix is written for arbitrary (complex, non-symmetric) class tensors: for
E = sum W_pqrs (D_qp D_sr - D_qr D_sp), F_pq += sum W_pqrs D_sr, F_rs += sum W_pqrs D_qp,
F_rq -= sum W_pqrs D_sp, F_ps -= sum W_pqrs D_qr (with the spin factors). With the field-free integrals it equals
DiracUKB.veff to round-off (tested).

Limits: every integral class in memory (n_S^4 complex): small molecules only (about 15 large and 60 small
functions at 8 GB).
"""
from __future__ import annotations

import math

import numpy as np

from catrina.dirac_london import LondonUKB
from catrina.dirac_ukb import PAULI, DiracUKB

_SWAP = {"LLLL": "LLLL", "LLSS": "SSLL", "SSLL": "LLSS", "SSSS": "SSSS",
         "LSLS": "LSLS", "SLLS": "LSSL", "LSSL": "SLLS", "SLSL": "SLSL"}
COULOMB = ("LLLL", "LLSS", "SSLL", "SSSS")
GAUNT = ("LSLS", "SLLS", "LSSL", "SLSL")


def _classes(plain_or_ig, gaunt, pq_sign, rs_sign):
    """All Coulomb and Gaunt class tensors from the stored LLLL, LLSS, SSLL, SSSS, LSLS (as LondonUKB.e2_all)."""
    out = {c: plain_or_ig[c] for c in COULOMB}
    if gaunt:
        W = plain_or_ig["LSLS"]
        out["LSLS"] = W
        out["SLLS"] = pq_sign * np.transpose(W, (1, 0, 2, 3))
        out["LSSL"] = rs_sign * np.transpose(W, (0, 1, 3, 2))
        out["SLSL"] = pq_sign * rs_sign * np.transpose(W, (1, 0, 3, 2))
    return out


class LondonFD4C:
    def __init__(self, mol, nucleus=0, gaunt=False, restrict="ukb", c=None, log=print):
        kw = {} if c is None else {"c": c}
        self.d = d = DiracUKB(mol, gaunt=gaunt, restrict=restrict, log=log, **kw)
        try:
            from catrina import memguard
            nL, nS = d.nL, d.nS
            n4 = nL ** 4 + 2 * nL ** 2 * nS ** 2 + nS ** 4 + (4 * (nL * nS) ** 2 if gaunt else 0)
            # int2e_ig1 (3 components, transient) + one kept component + the field-dependent copy, all complex
            need = 16.0 * n4 * 5 / 2 ** 20
            memguard.admit("four-component London finite-field HF/MP2 (integrals in memory)", need,
                           memguard.budget_mb()[0], advice="a smaller basis", log=log)
        except SystemExit:
            raise
        except Exception:                                          # noqa: BLE001
            pass
        self.lon = LondonUKB(d)
        self.hm, self.hmB = self.lon.moment(mol.atom_coord(nucleus))
        self.gaunt = bool(gaunt)
        self.plain = _classes(self.lon.plain_ints(), self.gaunt, 1.0, 1.0)
        self._A = None
        nL, nS = d.nL, d.nS
        self.sl = {"L": slice(0, 2 * nL), "S": slice(2 * nL, 2 * nL + 2 * nS)}
        self.nb = {"L": nL, "S": nS}
        self.log = log
        self.err_tol = 1e-9

    def A(self, k):
        """London two-electron derivative classes for field component k (only that component is kept)."""
        if self._A is None or self._A[0] != k:
            self._A = None
            self.lon._ig = None
            ig = self.lon._ig1()
            one = {c: np.ascontiguousarray(v[k]) for c, v in ig.items()}
            self.lon._ig = None
            del ig
            self._A = (k, _classes(one, self.gaunt, -1.0, 1.0))
        return self._A[1]

    def g(self, b, k):
        """Two-electron class tensors at field b along k: g + b (A_pqrs + A_rspq)."""
        if b == 0.0:
            return self.plain
        A = self.A(k)
        return {c: self.plain[c] + b * (A[c] + np.transpose(A[_SWAP[c]], (2, 3, 0, 1))) for c in self.plain}

    # ------------------------------------------------------------------ generic Fock and energy
    def _blk(self, D, X, Y):
        return D[self.sl[X], self.sl[Y]].reshape(2, self.nb[X], 2, self.nb[Y])

    def fock2(self, G, D):
        """dE/dD^T of E = sum_cls sum W Gamma (the full, not halved, two-electron energy functional)."""
        F = np.zeros_like(D, dtype=complex)

        def add(X, Y, M):
            F[self.sl[X], self.sl[Y]] += M.reshape(2 * self.nb[X], 2 * self.nb[Y])
        I2 = np.eye(2)
        for cls, W in G.items():
            X, Y, Z, Wc = cls
            DYX, DWZ = self._blk(D, Y, X), self._blk(D, Wc, Z)
            DWX, DYZ = self._blk(D, Wc, X), self._blk(D, Y, Z)
            if cls in COULOMB:
                t1 = np.einsum("asar->sr", DWZ)
                t2 = np.einsum("aqap->qp", DYX)
                add(X, Y, np.einsum("ab,pq->apbq", I2, np.einsum("pqrs,sr->pq", W, t1, optimize=True)))
                add(Z, Wc, np.einsum("cd,rs->crds", I2, np.einsum("pqrs,qp->rs", W, t2, optimize=True)))
                add(Z, Y, -np.einsum("pqrs,csbp->crbq", W, DWX, optimize=True))
                add(X, Wc, -np.einsum("pqrs,aqdr->apds", W, DYZ, optimize=True))
            else:
                for x in range(3):
                    P = PAULI[x]
                    t1 = np.einsum("cd,dscr->sr", P, DWZ)
                    t2 = np.einsum("ab,bqap->qp", P, DYX)
                    add(X, Y, -np.einsum("ab,pq->apbq", P, np.einsum("pqrs,sr->pq", W, t1, optimize=True)))
                    add(Z, Wc, -np.einsum("cd,rs->crds", P, np.einsum("pqrs,qp->rs", W, t2, optimize=True)))
                    # K1: F[(c r),(b q)] += sum_{a,d} P_ab P_cd sum_ps W D[(d s),(a p)]
                    add(Z, Y, np.einsum("ab,cd,pqrs,dsap->crbq", P, P, W, DWX, optimize=True))
                    # K2: F[(a p),(d s)] += sum_{b,c} P_ab P_cd sum_qr W D[(b q),(c r)]
                    add(X, Wc, np.einsum("ab,cd,pqrs,bqcr->apds", P, P, W, DYZ, optimize=True))
        return F

    # ------------------------------------------------------------------ SCF at finite (b, m)
    def scf(self, b=0.0, k=0, m=0.0, l=0, dm0=None, conv=1e-12, err_tol=None, max_cycle=300):
        d = self.d
        if err_tol is None:
            err_tol = self.err_tol * max(1.0, (d.c / 137.035999084) ** 2)
        G = self.g(b, k)
        h = d.h0 + b * self.lon.hB[k] + m * self.hm[l] + b * m * self.hmB[l, k]
        S = d.s + b * self.lon.SB[k]
        w, U = np.linalg.eigh(S)
        keep = w > 1e-9 * w.max()
        X = U[:, keep] / np.sqrt(w[keep])
        nel = d.mol.nelectron
        c2 = d.c ** 2

        def solve(F):
            e, V = np.linalg.eigh(X.conj().T @ F @ X)
            Cm = X @ V
            pos = np.where(e > -c2)[0]
            return e, Cm, pos
        if dm0 is None:
            e, Cm, pos = solve(h)
            D = Cm[:, pos[:nel]] @ Cm[:, pos[:nel]].conj().T
        else:
            D = dm0
        fs, es = [], []
        E_old = 0.0
        for it in range(max_cycle):
            F = h + 0.5 * self.fock2(G, D)
            E = float(np.real(np.einsum("ij,ji", D, h) + 0.5 * np.einsum("ij,ji", D, F - h))) + d.enuc
            err = X.conj().T @ (F @ D @ S - S @ D @ F) @ X
            fs.append(F); es.append(err)
            if len(fs) > 10:
                fs.pop(0); es.pop(0)
            nd = len(fs)
            B = -np.ones((nd + 1, nd + 1)); B[nd, nd] = 0
            for i in range(nd):
                for j in range(nd):
                    B[i, j] = np.real(np.vdot(es[i], es[j]))
            rhs = np.zeros(nd + 1); rhs[nd] = -1
            try:
                cv = np.linalg.solve(B, rhs)[:nd]
                Fd = sum(ci * fi for ci, fi in zip(cv, fs))
            except np.linalg.LinAlgError:
                Fd = F
            e, Cm, pos = solve(Fd)
            Dn = Cm[:, pos[:nel]] @ Cm[:, pos[:nel]].conj().T
            # tight orbital convergence: the MP2 energy is not stationary, its error is first order in the
            # orbital error (1e-6 in the commutator spoiled the c -> infinity check by 4 %); the floor of the commutator
            # grows with c^2 (the -2c^2 of the small-small block), hence the scaled tolerance
            # floor of the commutator in double precision: ~1e-12 of the largest Fock element (2 c^2 scale)
            if abs(E - E_old) < conv and np.abs(err).max() < max(err_tol, 1e-12 * np.abs(F).max()):
                D = Dn
                break
            D, E_old = Dn, E
        else:
            raise RuntimeError(f"LondonFD4C SCF did not converge (dE {abs(E - E_old):.1e}, commutator "
                               f"{np.abs(err).max():.1e})")
        F = h + 0.5 * self.fock2(G, D)
        e, Cm, pos = solve(F)
        E = float(np.real(np.einsum("ij,ji", D, h) + 0.5 * np.einsum("ij,ji", D, F - h))) + d.enuc
        return {"e_hf": E, "dm": D, "mo_energy": e[pos], "mo_coeff": Cm[:, pos], "G": G}

    # ------------------------------------------------------------------ no-pair MP2
    def mp2(self, res, frozen=0, vir_cut=None):
        """No-pair MP2 correlation energy of an SCF result (frozen: number of lowest electronic spinors kept
        uncorrelated; vir_cut: drop virtual spinors above this orbital energy, Eh)."""
        nel = self.d.mol.nelectron
        e, C = res["mo_energy"], res["mo_coeff"]
        o = slice(frozen, nel)
        vsel = np.arange(nel, len(e)) if vir_cut is None else np.arange(nel, len(e))[e[nel:] < vir_cut]
        Co, Cv = C[:, o], C[:, vsel]
        eo, ev = e[o], e[vsel]

        def sp(Cx, X):
            return Cx[self.sl[X]].reshape(2, self.nb[X], Cx.shape[1])
        ov = 0.0
        for cls, W in res["G"].items():
            X, Y, Z, Wc = cls
            oX, vY, oZ, vW = sp(Co, X), sp(Cv, Y), sp(Co, Z), sp(Cv, Wc)
            if cls in COULOMB:
                # spin-diagonal: sum_sigma conj(C[sigma p i]) C[sigma q a]
                M1 = np.einsum("spi,sqa->pqia", oX.conj(), vY, optimize=True)
                M2 = np.einsum("trj,tsb->rsjb", oZ.conj(), vW, optimize=True)
                half = np.einsum("pqrs,pqia->iars", W, M1, optimize=True)
                ov = ov + np.einsum("iars,rsjb->iajb", half, M2, optimize=True)
            else:
                for x in range(3):
                    P = PAULI[x]
                    M1 = np.einsum("api,ab,bqc->pqic", oX.conj(), P, vY, optimize=True)
                    M2 = np.einsum("crj,cd,dsb->rsjb", oZ.conj(), P, vW, optimize=True)
                    half = np.einsum("pqrs,pqia->iars", W, M1, optimize=True)
                    ov = ov - np.einsum("iars,rsjb->iajb", half, M2, optimize=True)
        anti = ov - np.transpose(ov, (0, 3, 2, 1))
        den = eo[:, None, None, None] - ev[None, :, None, None] + eo[None, None, :, None] - ev[None, None, None, :]
        return float(np.real(0.25 * np.sum(np.abs(anti) ** 2 / den)))

    def energy(self, b, k, m, l, mp2=True, dm0=None, **kw):
        r = self.scf(b, k, m, l, dm0=dm0)
        out = {"hf": r["e_hf"], "dm": r["dm"]}
        if mp2:
            out["mp2"] = r["e_hf"] + self.mp2(r, **kw)
        return out


def shielding(mol, nucleus=0, gaunt=False, restrict="ukb", b=2e-3, m=0.5, mp2=True, components=(0, 1, 2),
              c=None, err_tol=1e-9, log=print, **mp2_kw):
    """Diagonal shielding components (ppm) at the 4c HF and no-pair MP2 levels with London orbitals, by the
    four-point finite-field stencil. Returns {"hf": 3x3, "mp2": 3x3, ...}."""
    L = LondonFD4C(mol, nucleus, gaunt=gaunt, restrict=restrict, c=c, log=log)
    L.err_tol = err_tol
    r0 = L.scf()
    dm0 = r0["dm"]
    out = {"hf": np.zeros((3, 3)), "mp2": np.zeros((3, 3)), "e_hf": r0["e_hf"]}
    if mp2:
        out["e_mp2"] = r0["e_hf"] + L.mp2(r0, **mp2_kw)
    for k in components:
        vals = {}
        for sb in (1, -1):
            for sm in (1, -1):
                vals[sb, sm] = L.energy(sb * b, k, sm * m, k, mp2=mp2, dm0=dm0, **mp2_kw)
        for lev in (("hf", "mp2") if mp2 else ("hf",)):
            v = (vals[1, 1][lev] - vals[1, -1][lev] - vals[-1, 1][lev] + vals[-1, -1][lev]) / (4 * b * m)
            out[lev][k, k] = v * 1e6
        log(f"  sigma_{'xyz'[k]}{'xyz'[k]}: " + "  ".join(f"{lev} {out[lev][k, k]:.4f}" for lev in
                                                          (("hf", "mp2") if mp2 else ("hf",))) + " ppm")
    out.update(n_large=L.d.nL, n_small=L.d.nS, gaunt=gaunt, restrict=restrict, b=b, m=m)
    return out
