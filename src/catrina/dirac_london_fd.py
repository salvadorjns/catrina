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
            # one component of int2e_ig1 + the field-dependent copy (complex) + the plain classes
            need = 16.0 * n4 * 2.5 / 2 ** 20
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

    def _ig1_component(self, k):
        """-i int2e_ig1, component k only, class by class and shell by shell of the first index (libcint returns
        the three components together: computing them in one piece needed 3x the memory; PH2/STO-3G was killed)."""
        d = self.d
        cm, mol = d.cm, d.mol
        nb = mol.nbas
        shL, shS = (0, nb), (nb, cm.nbas)
        c2s = d._Tt[:d._Tt.shape[0] - d.nS, :d.nL]                # cart (L) -> sph (L), block diagonal by shell
        ao_loc = cm.ao_loc_nr()
        nLc = ao_loc[nb]

        def cls(a, b, c, e, which):
            sub = []
            for ish in range(a[0], a[1]):
                x = cm.intor("int2e_ig1", comp=3, shls_slice=(ish, ish + 1) + b + c + e)[k]
                if which[0]:
                    rows = slice(ao_loc[ish], ao_loc[ish + 1])
                    sub.append(("L", rows, x))
                else:
                    sub.append(("S", None, x))
            if which[0]:
                x = sum(np.einsum("pqrs,pz->zqrs", blk, c2s[rows]) for _, rows, blk in sub)
            else:
                x = np.concatenate([blk for _, _, blk in sub], axis=0)
            for pos in (1, 2, 3):
                if which[pos]:
                    x = np.moveaxis(np.tensordot(x, c2s, axes=([pos], [0])), -1, pos)
            return -1j * x
        out = {"LLLL": cls(shL, shL, shL, shL, (1, 1, 1, 1)), "LLSS": cls(shL, shL, shS, shS, (1, 1, 0, 0)),
               "SSLL": cls(shS, shS, shL, shL, (0, 0, 1, 1)), "SSSS": cls(shS, shS, shS, shS, (0, 0, 0, 0))}
        if d.gaunt:
            out["LSLS"] = cls(shL, shS, shL, shS, (1, 0, 1, 0))
        return out

    def gradient(self, D, h_total):
        """dE/dB at B = 0 (analytic, as LondonUKB.gradient) with the London integrals one component at a time."""
        d = self.d
        F = h_total + d.veff(D)
        W = D @ F @ D
        g = np.zeros(3)
        for k in range(3):
            base = self._ig1_component(k)
            base["_pq_sign"], base["_rs_sign"] = -1.0, 1.0
            one = np.einsum("ij,ji->", D, self.lon.hB[k])
            two = self.lon.e2_all(base, D)
            ovl = np.einsum("ij,ji->", W, self.lon.SB[k])
            g[k] = float(np.real(one + two - ovl))
        return g

    def A(self, k):
        """London two-electron derivative classes for field component k (only that component is computed)."""
        if self._A is None or self._A[0] != k:
            self._A = None
            self._A = (k, _classes(self._ig1_component(k), self.gaunt, -1.0, 1.0))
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
    def scf(self, b=0.0, k=0, m=0.0, l=0, dm0=None, conv=1e-12, err_tol=None, max_cycle=300, hextra=None,
            pin=None):
        """pin = (u, Lambda): penalty 1/2 Lambda sum_(a perp u) <Sigma_a>^2 keeping the magnetization of a
        Kramers-unrestricted state along u (it vanishes at the field-free solution polarized along u)."""
        d = self.d
        if err_tol is None:
            err_tol = self.err_tol * max(1.0, (d.c / 137.035999084) ** 2)
        G = self.g(b, k)
        h = d.h0 + b * self.lon.hB[k] + m * self.hm[l] + b * m * self.hmB[l, k]
        if hextra is not None:
            h = h + hextra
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
        def occupy(Cm, pos):
            return Cm[:, pos[:nel]] @ Cm[:, pos[:nel]].conj().T
        if dm0 is None:
            e, Cm, pos = solve(h)
            D = occupy(Cm, pos)
        else:
            D = dm0
        if pin is not None:
            u, Lam = np.asarray(pin[0], float), float(pin[1])
            Sg = _spin_ops(d)
            perp = [a for a in range(3) if abs(u[a]) < 0.5]

        def fock_energy(D):
            F = h + 0.5 * self.fock2(G, D)
            E = float(np.real(np.einsum("ij,ji", D, h) + 0.5 * np.einsum("ij,ji", D, F - h))) + d.enuc
            if pin is not None:
                for a in perp:
                    sa = float(np.real(np.einsum("ij,ji", D, Sg[a])))
                    F = F + Lam * sa * Sg[a]
                    E += 0.5 * Lam * sa * sa
            return F, E
        fs, es = [], []
        E_old = 0.0
        for it in range(max_cycle):
            F, E = fock_energy(D)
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
            Dn = occupy(Cm, pos)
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
        F, E = fock_energy(D)
        e, Cm, pos = solve(F)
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


# ---------------------------------------------------------------------------------------------- open shells
def nr_guess(L):
    """4c density from a converged non-relativistic UHF (ground state found with PySCF's stability analysis):
    large components = the UHF orbitals, small = (1/2c) sigma.p of them projected on the small basis (the RKB
    map of DiracUKB), Loewdin-orthonormalized in the 4c metric. A core-Hamiltonian guess put the KU DHF of
    NH2 into a state 0.096 Eh too high."""
    from pyscf import scf as _scf
    d = L.d
    mol = d.mol
    mf = _scf.UHF(mol)
    mf.conv_tol = 1e-10
    mf.kernel()
    mo, st, _, _ = mf.stability(return_status=True)
    if not st:
        mf.kernel(dm0=mf.make_rdm1(mo, mf.mo_occ))
    nL, nS = d.nL, d.nS
    Pk = np.array([np.linalg.solve(d.SSS, d.Pi[k].conj().T) for k in range(3)])
    X = np.einsum("kst,knm->sntm", PAULI, Pk).reshape(2 * nS, 2 * nL)
    na, nb = mol.nelec
    vecs = []
    for spin, C, n in ((0, mf.mo_coeff[0], na), (1, mf.mo_coeff[1], nb)):
        for i in range(n):
            v = np.zeros(2 * nL, complex)
            v[spin * nL:(spin + 1) * nL] = C[:, i]
            vecs.append(v)
    Lg = np.array(vecs).T
    C4 = np.vstack([Lg, X @ Lg / (2 * d.c)])
    w, U = np.linalg.eigh(C4.conj().T @ d.s @ C4)
    C4 = C4 @ (U / np.sqrt(w)) @ U.conj().T
    return C4 @ C4.conj().T


def _spin_ops(d):
    """4c spin matrices Sigma_k = sigma_k (x) metric, in the L and S blocks (Tr(D Sigma_k) = <sigma_k>)."""
    nL = d.nL
    out = []
    from catrina.dirac_ukb import PAULI as P
    for k in range(3):
        M = np.zeros((d.n4, d.n4), complex)
        M[:2 * nL, :2 * nL] = np.kron(P[k], d.SLL)
        M[2 * nL:, 2 * nL:] = np.kron(P[k], d.SSS)
        out.append(M)
    return out


def _spin_rotation(d, axis, angle):
    from catrina.dirac_ukb import PAULI as P
    n = np.asarray(axis, float)
    nn = np.linalg.norm(n)
    if nn < 1e-14:
        return np.eye(d.n4, dtype=complex)
    n = n / nn
    u = math.cos(angle / 2) * np.eye(2) - 1j * math.sin(angle / 2) * np.einsum("k,kab->ab", n, P)
    return np.block([[np.kron(u, np.eye(d.nL)), np.zeros((2 * d.nL, 2 * d.nS))],
                     [np.zeros((2 * d.nS, 2 * d.nL)), np.kron(u, np.eye(d.nS))]])


def polarized_doublets(L, log=print):
    """Three Kramers-unrestricted DHF solutions of a doublet with the magnetization along x, y, z: a bare KU
    solution is spin-rotated towards each axis and re-converged. Returns [(D, E, <sigma>)]."""
    d = L.d
    Sg = _spin_ops(d)
    r0 = L.scf(dm0=nr_guess(L))
    D0 = r0["dm"]
    m0 = np.real([np.einsum("ij,ji", D0, S) for S in Sg])
    out = []
    for u in np.eye(3):
        mhat = m0 / np.linalg.norm(m0)
        axis = np.cross(mhat, u)
        ang = math.acos(max(-1.0, min(1.0, float(mhat @ u))))
        if np.linalg.norm(axis) < 1e-10 and ang > 1:
            axis = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
        U = _spin_rotation(d, axis, ang)
        r = L.scf(dm0=U @ D0 @ U.conj().T)
        mv = np.real([np.einsum("ij,ji", r["dm"], S) for S in Sg])
        log(f"  KU doublet along {'xyz'[int(np.argmax(u))]}: E = {r['e_hf']:.10f}  <sigma> = "
            + " ".join(f"{x:+.5f}" for x in mv))
        out.append((r["dm"], r["e_hf"], mv))
    return out


def paramagnetic_shielding(mol, nucleus=0, temperature=298.15, gaunt=False, restrict="ukb", b=2e-3, m=0.5,
                           c=None, pin=100.0, log=print):
    """Four-component shielding of a doublet (Kramers pair, no zero-field splitting):

        sigma_kl = sigma_orb,kl - (1/kT) sum_u <dH/dB_k>_u <dH/dm_l>_u,

    the Curie term from the first derivatives in three Kramers-unrestricted DHF states polarized along u = x, y,
    z (for an effective spin 1/2: sum_u <M>_u <N>_u = Tr(M N)/2 over the doublet, the thermal covariance),
    dE/dB_k analytic with London orbitals (catrina.dirac_london.LondonUKB.gradient), dE/dm_l = Tr(D h_m,l);
    sigma_orb,kk by finite fields on the KU state magnetized along k, with the magnetization pinned by a penalty
    1/2 Lambda sum_(a perp k) <Sigma_a>^2 (LondonFD4C.scf(pin=...)), extrapolated from Lambda and 2 Lambda.
    Without the pin the KU magnetization is a free rotor (the three orientations agree in energy to 1e-8 Eh)
    and the fields rotate it: sigma_orb came out -334468 ppm. (Within a Kramers doublet a time-even operator is
    a multiple of the identity, so the exact sigma_orb does not depend on the orientation.) Two time-reversal-
    symmetric references were tried and dropped: a half-filled Kramers pair (1/4 J of self-interaction, NH2
    0.19 Eh too high) and a Kramers-restricted average of configuration with Guest-Saunders coupling blocks (it
    collapsed into the negative-energy continuum). Also returns g (g_ku = 4 <dH/dB_k>_u) and A (MHz)."""
    from pyscf.data import nist
    from pyscf.data.gyro import get_nuc_g_factor
    if mol.nelectron % 2 == 0:
        raise ValueError("paramagnetic_shielding (4c): doublets, odd electron count")
    L = LondonFD4C(mol, nucleus, gaunt=gaunt, restrict=restrict, c=c, log=log)
    d = L.d
    # orbital part: sigma_kk from the KU state magnetized along k (the field then exerts no torque on it), with
    # the magnetization pinned (penalty Lambda and 2 Lambda, extrapolated linearly in 1/Lambda)
    states = polarized_doublets(L, log=log)
    orb = np.zeros((3, 3))
    orb_lam = np.zeros((2, 3))
    for k in range(3):
        u = np.eye(3)[k]
        D = states[k][0]
        for j, lam in enumerate((pin, 2 * pin)):
            v = {}
            for sb in (1, -1):
                for sm in (1, -1):
                    v[sb, sm] = L.scf(sb * b, k, sm * m, k, dm0=D, pin=(u, lam))["e_hf"]
            orb_lam[j, k] = (v[1, 1] - v[1, -1] - v[-1, 1] + v[-1, -1]) / (4 * b * m) * 1e6
        orb[k, k] = 2 * orb_lam[1, k] - orb_lam[0, k]
    # Curie part
    Mu = np.array([L.gradient(D, d.h0) for D, _, _ in states])                          # (u, k)
    Nu = np.array([[float(np.real(np.einsum("ij,ji", D, L.hm[l]))) for l in range(3)] for D, _, _ in states])
    kT = nist.BOLTZMANN * temperature / nist.HARTREE2J
    curie = -np.einsum("uk,ul->kl", Mu, Nu) / kT * 1e6
    g = 4.0 * Mu.T                                                                       # g[k, u]
    gN = get_nuc_g_factor(mol.atom_symbol(nucleus))
    mu_N = 0.5 * nist.E_MASS / nist.PROTON_MASS                                      # a.u.
    A = 2.0 * gN * mu_N * Nu.T * nist.HARTREE2J / nist.PLANCK / 1e6                 # A[l, u] MHz
    total = orb + curie
    return {"orbital": orb, "orbital_at_lambda": orb_lam.tolist(), "temperature_dependent": curie, "total": total, "g": g, "A_MHz": A,
            "isotropic_ppm": float(np.trace(total) / 3), "E_ku": [e for _, e, _ in states],
            "magnetization": [list(mv) for _, _, mv in states], "temperature": temperature, "gaunt": gaunt}
