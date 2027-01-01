"""Native four-component Dirac-Hartree-Fock in a scalar Gaussian basis with unrestricted kinetic balance, the
Coulomb and Gaunt interactions, and NMR shieldings with the Gaunt term (finite nuclear-moment fields).

Basis. Two-spinors g_mu alpha, g_mu beta for the large component (the molecule's basis) and h_nu alpha, h_nu beta
for the small one, where {h} holds, for every primitive (l, zeta) of the large basis, the shells (l+1, zeta) and
(l-1, zeta) (unrestricted kinetic balance, UKB). The derivatives and the r-multiples of every large function lie
exactly in span{h}, so the small space contains sigma.p chi (restricted kinetic balance) and sigma.(r x B) chi
(magnetic balance for a field with a common gauge origin). With restrict="rkb" the small space is cut down to
sigma.p chi exactly (projection onto span{h}), which reproduces PySCF's DHF.

Every integral is a scalar libcint integral combined with Pauli algebra:
  one-electron    S, V (nuclear), <g|-i d_k|h> (from int1e_ipovlp), <g|r_k|h>, <g|(r-R)_k/|r-R|^3|h>;
  Coulomb         (LL|LL), (LL|SS), (SS|SS) scalar ERIs, spin-diagonal densities;
  Gaunt           -sum_k (alpha_k)_1 (alpha_k)_2 / r12 with (L sigma|alpha_k|S tau) = [sigma_k]_{sigma tau} g h,
                  so only scalar (LS|LS) ERIs appear.
Dirac matrix (energies with the rest mass removed, as PySCF):
  H = [[V_LL, c sigma.Pi_LS], [c sigma.Pi_SL, V_SS - 2 c^2 S_SS]],  Pi = <.|-i grad|.>.
Magnetic perturbations c alpha.A (L-S blocks):
  field B, origin O:      (c/2) B . <g|(r-O) x sigma|h>
  nuclear moment m at R:  (1/c) m . <g|(r-R) x sigma / |r-R|^3|h>      (A_m = alpha^2 m x r / r^3)
Shielding sigma_kl = d<h_B,k>/dm_l (Hellmann-Feynman: the basis does not depend on the field), by finite nuclear
moments on Kramers-unrestricted complex SCFs. For atoms with the origin at the nucleus the common gauge is exact.
"""
from __future__ import annotations

import math

import numpy as np

C_LIGHT = 137.035999084
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)
EPS = np.zeros((3, 3, 3))
for _a, _b, _c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    EPS[_a, _b, _c], EPS[_a, _c, _b] = 1.0, -1.0


def small_basis(mol):
    """Per-atom uncontracted shells (l+1, zeta) and (l-1, zeta) for every primitive (l, zeta) of mol's basis."""
    from pyscf import gto
    out = {}
    for ia in range(mol.natm):
        sym = mol.atom_symbol(ia)
        if sym in out:
            continue
        pairs = set()
        for b in range(mol.nbas):
            if mol.bas_atom(b) != ia:
                continue
            l = mol.bas_angular(b)
            for z in mol.bas_exp(b):
                pairs.add((l + 1, float(z)))
                if l > 0:
                    pairs.add((l - 1, float(z)))
        out[sym] = [[l, [z, 1.0]] for l, z in sorted(pairs)]
    s = mol.copy()
    s.basis = out
    s.cart = True               # Cartesian l+1 shells contain r^2 x (l-1): derivatives and r-multiples exactly
    s.build(False, False)
    return s


def _combined(mol, smol):
    """Large (as Cartesian) + small Cartesian functions in one molecule; the large block is brought back to
    mol's spherical functions with mol.cart2sph_coeff() after each integral."""
    from pyscf import gto
    lc = mol.copy()
    lc.cart = True
    lc.build(False, False)
    s = smol.copy()
    s._atm[:, gto.CHARGE_OF] = 0
    s._env[s._atm[:, gto.PTR_ZETA]] = 0
    cm = gto.conc_mol(lc, s)
    cm.cart = True
    return cm


class DiracUKB:
    def __init__(self, mol, gaunt=False, restrict="ukb", c=C_LIGHT, lindep=1e-9, log=print):
        self.mol, self.gaunt, self.c, self.log = mol, bool(gaunt), float(c), log
        self.smol = small_basis(mol)
        cm = _combined(mol, self.smol)
        self.cm = cm
        nLc = sum((mol.bas_angular(b) + 1) * (mol.bas_angular(b) + 2) // 2 * mol.bas_nctr(b) for b in range(mol.nbas))
        nL = mol.nao_nr()
        nS = self.smol.nao_nr()
        self.nL, self.nS = nL, nS
        # memory admission: the four-index integral classes are held in memory (x3 complex for London terms)
        try:
            from catrina import memguard
            need = 8.0 * (nL ** 4 + 2 * nL ** 2 * nS ** 2 + nS ** 4 + (2 * (nL * nS) ** 2 if gaunt else 0)) / 2 ** 20
            need *= 2.5                                           # einsum intermediates of the Fock build
            memguard.admit("native 4c DHF (UKB, integrals in memory)", need, memguard.budget_mb()[0],
                           advice="a smaller basis", log=log)
        except SystemExit:
            raise
        except Exception:                                          # noqa: BLE001 - no guard available
            pass
        c2s = np.eye(nLc) if mol.cart else mol.cart2sph_coeff()
        Tt = np.zeros((nLc + nS, nL + nS))
        Tt[:nLc, :nL] = c2s
        Tt[nLc:, nL:] = np.eye(nS)
        self._Tt = Tt
        L, S = slice(0, nL), slice(nL, nL + nS)
        self.L, self.S = L, S
        t1 = lambda a: Tt.T @ a @ Tt                                                  # noqa: E731
        ov = t1(cm.intor("int1e_ovlp"))
        nuc = t1(cm.intor("int1e_nuc"))
        ip = np.array([t1(x) for x in cm.intor("int1e_ipovlp")])                # <grad a | b>
        self.Pi = 1j * ip[:, L, S]                                               # <g| -i d_k |h> = +i <d_k g | h>
        self.SLL, self.SSS = ov[L, L], ov[S, S]
        self.VLL, self.VSS = nuc[L, L], nuc[S, S]
        nb = mol.nbas
        shL, shS = (0, nb), (nb, cm.nbas)
        cL = c2s
        e = lambda a, b, cc, d: cm.intor("int2e", shls_slice=a + b + cc + d)     # noqa: E731
        self.eLLLL = np.einsum("pqrs,pm,qn,rk,sl->mnkl", e(shL, shL, shL, shL), cL, cL, cL, cL, optimize=True)
        self.eLLSS = np.einsum("pqrs,pm,qn->mnrs", e(shL, shL, shS, shS), cL, cL, optimize=True)
        self.eSSSS = e(shS, shS, shS, shS)
        self.eLSLS = (np.einsum("pqrs,pm,rk->mqks", e(shL, shS, shL, shS), cL, cL, optimize=True)
                      if self.gaunt else None)
        self.enuc = mol.energy_nuc()
        # spin-blocked 4c index: (L alpha, L beta, S alpha, S beta)
        I2 = np.eye(2)
        n4 = 2 * (nL + nS)
        self.n4 = n4
        h = np.zeros((n4, n4), complex)
        s = np.zeros((n4, n4), complex)
        cs = self.c * np.einsum("kst,kmn->smtn", PAULI, self.Pi).reshape(2 * nL, 2 * nS)
        h[:2 * nL, :2 * nL] = np.kron(I2, self.VLL)
        h[:2 * nL, 2 * nL:] = cs
        h[2 * nL:, :2 * nL] = cs.conj().T
        h[2 * nL:, 2 * nL:] = np.kron(I2, self.VSS - 2 * self.c ** 2 * self.SSS)
        s[:2 * nL, :2 * nL] = np.kron(I2, self.SLL)
        s[2 * nL:, 2 * nL:] = np.kron(I2, self.SSS)
        self.h0, self.s = h, s
        # variational space: orthonormal (canonical) vectors; RKB = sigma.p g projected onto span{h}
        if restrict == "rkb":
            # sigma.p g_mu = sum_k sigma_k (-i d_k) g_mu, expanded exactly in span{h}: coefficients S_SS^-1 <h|-i d_k|g>
            Pk = np.array([np.linalg.solve(self.SSS, self.Pi[k].conj().T) for k in range(3)])      # (3, nS, nL)
            X = np.einsum("kst,knm->sntm", PAULI, Pk).reshape(2 * nS, 2 * nL)
            T = np.zeros((n4, 4 * nL), complex)
            T[:2 * nL, :2 * nL] = np.eye(2 * nL)
            T[2 * nL:, 2 * nL:] = X
        else:
            T = np.eye(n4, dtype=complex)
        st = T.conj().T @ s @ T
        w, U = np.linalg.eigh(st)
        keep = w > lindep * w.max()
        self.Xorth = T @ (U[:, keep] / np.sqrt(w[keep]))
        self.restrict = restrict

    # ------------------------------------------------------------------ two-electron Fock contributions
    def _blocks(self, D):
        nL, nS = self.nL, self.nS
        DLL = D[:2 * nL, :2 * nL].reshape(2, nL, 2, nL)
        DLS = D[:2 * nL, 2 * nL:].reshape(2, nL, 2, nS)
        DSL = D[2 * nL:, :2 * nL].reshape(2, nS, 2, nL)
        DSS = D[2 * nL:, 2 * nL:].reshape(2, nS, 2, nS)
        return DLL, DLS, DSL, DSS

    def veff(self, D):
        """J - K (Coulomb, plus Gaunt if requested) for a 4c density matrix D (n4, n4), any Hermitian complex D."""
        nL, nS = self.nL, self.nS
        DLL, DLS, DSL, DSS = self._blocks(D)
        tLL = DLL[0, :, 0] + DLL[1, :, 1]                           # spin traces (Coulomb densities)
        tSS = DSS[0, :, 0] + DSS[1, :, 1]
        JLL = np.einsum("mnkl,lk->mn", self.eLLLL, tLL) + np.einsum("mnkl,lk->mn", self.eLLSS, tSS)
        JSS = np.einsum("klmn,lk->mn", self.eLLSS, tLL) + np.einsum("mnkl,lk->mn", self.eSSSS, tSS)
        F = np.zeros_like(D)
        I2 = np.eye(2)
        F[:2 * nL, :2 * nL] += np.kron(I2, JLL)
        F[2 * nL:, 2 * nL:] += np.kron(I2, JSS)
        # exchange: K_pq = sum_rs (ps|rq) D_sr (spin-diagonal integrals)
        KLL = np.einsum("mkln,sktl->smtn", self.eLLLL, DLL)
        KSS = np.einsum("mkln,sktl->smtn", self.eSSSS, DSS)
        # K_LS[(s,m),(t,n)] = sum_{k in L, l in S} (m k | l n)_{LL,SS} D[(L s k),(S t l)]
        KLS = np.einsum("mkln,sktl->smtn", self.eLLSS, DLS)
        F[:2 * nL, :2 * nL] -= KLL.reshape(2 * nL, 2 * nL)
        F[2 * nL:, 2 * nL:] -= KSS.reshape(2 * nS, 2 * nS)
        F[:2 * nL, 2 * nL:] -= KLS.reshape(2 * nL, 2 * nS)
        F[2 * nL:, :2 * nL] -= KLS.reshape(2 * nL, 2 * nS).conj().T
        if self.gaunt:
            F += self._gaunt(DLL, DLS, DSL, DSS)
        return F

    def _gaunt(self, DLL, DLS, DSL, DSS):
        """Gaunt term -sum_k alpha_k(1) alpha_k(2) / r12; I[m,n,k,l] = (g_m h_n | g_k h_l)."""
        nL, nS = self.nL, self.nS
        I = self.eLSLS
        P = PAULI
        F = np.zeros((self.n4, self.n4), complex)
        # Coulomb-like (direct): current densities d^k_{kl} = sum_{ab} [s_k]_{ab} (D[(S b l),(L a k)] + D[(L b k),(S a l)])
        #   r = (L a k), s = (S b l): D_sr = D[(S b l),(L a k)], spin factor [s_k]_{a b}
        #   r = (S a l), s = (L b k): D_sr = D[(L b k),(S a l)], spin factor [s_k]_{a b}; scalar (h_l g_k) = (g_k h_l)
        dk = (np.einsum("xab,blak->xkl", P, DSL) + np.einsum("xab,bkal->xkl", P, DLS))
        JLS = -np.einsum("xst,mnkl,xkl->smtn", P, I, dk)             # (2, nL, 2, nS)
        # exchange K_pq = sum_rs Gt[p s, r q] D_sr
        # LL: p=(L a m), s=(S b n), r=(S c n'), q=(L d m'): Gt = -sum_x [s_x]_{ab} [s_x]_{cd} (g_m h_n | g_m' h_n')
        KLL = -np.einsum("xab,mnpq,bncq,xcd->amdp", P, I, DSS, P)
        # SS: p=(S a n), s=(L b m), r=(L c m'), q=(S d n'): (h_n g_m | g_m' h_n') = I[m,n,m',n']
        KSS = -np.einsum("xab,mnpq,bmcp,xcd->andq", P, I, DLL, P)
        # LS: p=(L a m), s=(S b n), r=(L c k), q=(S d l): (g_m h_n | g_k h_l) D[(S b n),(L c k)]
        KLS = -np.einsum("xab,mnkl,bnck,xcd->amdl", P, I, DSL, P)
        F[:2 * nL, 2 * nL:] += (JLS.reshape(2 * nL, 2 * nS) - KLS.reshape(2 * nL, 2 * nS))
        F[2 * nL:, :2 * nL] += (JLS.reshape(2 * nL, 2 * nS) - KLS.reshape(2 * nL, 2 * nS)).conj().T
        F[:2 * nL, :2 * nL] -= KLL.reshape(2 * nL, 2 * nL)
        F[2 * nL:, 2 * nL:] -= KSS.reshape(2 * nS, 2 * nS)
        return F

    # ------------------------------------------------------------------ magnetic operators
    def h_field(self, origin):
        """(3, n4, n4): (c/2) <g|(r-O) x sigma|h> in the L-S blocks (Hermitian)."""
        nL, nS = self.nL, self.nS
        self.cm.set_common_origin(origin)
        r = np.array([self._Tt.T @ x @ self._Tt for x in self.cm.intor("int1e_r")])[:, self.L, self.S]
        # [(r - O) x sigma]_k = eps_kab r_a sigma_b
        op = 0.5 * self.c * np.einsum("kab,amn,bst->ksmtn", EPS, r, PAULI).reshape(3, 2 * nL, 2 * nS)
        return self._ls(op)

    def h_moment(self, R):
        """(3, n4, n4): (1/c) <g|(r-R) x sigma / |r-R|^3|h> in the L-S blocks."""
        nL, nS = self.nL, self.nS
        with self.cm.with_rinv_origin(R):
            ipr = self.cm.intor("int1e_iprinv")                   # <grad a | 1/|r-R| | b>
        ipr = np.array([self._Tt.T @ x @ self._Tt for x in ipr])
        # (r-R)_b/|r-R|^3 = d/dR_b (1/|r-R|) = -d/dr_b (1/|r-R|):  <a|..|b> = <d a|1/r|b> + <a|1/r|d b>
        q = (ipr + np.transpose(ipr, (0, 2, 1)))[:, self.L, self.S]
        op = (1.0 / self.c) * np.einsum("kab,amn,bst->ksmtn", EPS, q, PAULI).reshape(3, 2 * nL, 2 * nS)
        return self._ls(op)

    def _ls(self, op):
        nL = self.nL
        out = np.zeros((3, self.n4, self.n4), complex)
        out[:, :2 * nL, 2 * nL:] = op
        out[:, 2 * nL:, :2 * nL] = np.conj(np.transpose(op, (0, 2, 1)))
        return out

    # ------------------------------------------------------------------ SCF
    def kernel(self, hpert=None, dm0=None, conv=1e-11, max_cycle=200):
        h = self.h0 if hpert is None else self.h0 + hpert
        X = self.Xorth
        nel = self.mol.nelectron
        c2 = self.c ** 2

        def solve(F):
            e, U = np.linalg.eigh(X.conj().T @ F @ X)
            Cm = X @ U
            pos = np.where(e > -c2)[0]
            occ = pos[:nel]
            return e, Cm, occ
        if dm0 is None:
            e, Cm, occ = solve(h)
            D = Cm[:, occ] @ Cm[:, occ].conj().T
        else:
            D = dm0
        diis_f, diis_e = [], []
        E_old = 0.0
        for it in range(max_cycle):
            F = h + self.veff(D)
            E = float(np.real(np.einsum("ij,ji", D, h) + 0.5 * np.einsum("ij,ji", D, F - h))) + self.enuc
            err = X.conj().T @ (F @ D @ self.s - self.s @ D @ F) @ X
            diis_f.append(F)
            diis_e.append(err)
            if len(diis_f) > 10:
                diis_f.pop(0)
                diis_e.pop(0)
            nd = len(diis_f)
            B = -np.ones((nd + 1, nd + 1))
            B[nd, nd] = 0
            for i in range(nd):
                for j in range(nd):
                    B[i, j] = np.real(np.vdot(diis_e[i], diis_e[j]))
            rhs = np.zeros(nd + 1)
            rhs[nd] = -1
            try:
                cvec = np.linalg.solve(B, rhs)[:nd]
                Fd = sum(ci * fi for ci, fi in zip(cvec, diis_f))
            except np.linalg.LinAlgError:
                Fd = F
            e, Cm, occ = solve(Fd)
            Dn = Cm[:, occ] @ Cm[:, occ].conj().T
            if abs(E - E_old) < conv and np.abs(err).max() < math.sqrt(conv):
                D = Dn
                break
            D, E_old = Dn, E
        else:
            raise RuntimeError(f"DiracUKB SCF did not converge (dE {abs(E - E_old):.1e})")
        F = h + self.veff(D)
        self.e_tot = float(np.real(np.einsum("ij,ji", D, h) + 0.5 * np.einsum("ij,ji", D, F - h))) + self.enuc
        self.dm, self.iterations = D, it
        return self.e_tot


def shielding(mol, nucleus=0, gaunt=False, restrict="ukb", origin=None, moment=1.0, log=print, components=(0, 1, 2)):
    """Shielding tensor (ppm) of `nucleus` by finite nuclear moments: sigma_kl = d<h_B,k>/dm_l * 1e6, common gauge
    origin (default: the nucleus). Returns (tensor, info)."""
    d = DiracUKB(mol, gaunt=gaunt, restrict=restrict, log=log)
    e0 = d.kernel()
    D0 = d.dm
    R = mol.atom_coord(nucleus)
    O = R if origin is None else np.asarray(origin, float)
    hB = d.h_field(O)
    hm = d.h_moment(R)
    sig = np.zeros((3, 3))
    for l in components:
        vals = []
        for sgn in (1.0, -1.0):
            d.kernel(hpert=sgn * moment * hm[l], dm0=D0)
            vals.append([float(np.real(np.einsum("ij,ji", hB[k], d.dm))) for k in range(3)])
        sig[:, l] = (np.array(vals[0]) - np.array(vals[1])) / (2 * moment) * 1e6
    return sig, {"e_tot": e0, "n_small": d.nS, "n_large": d.nL, "restrict": restrict, "gaunt": gaunt}
