"""Open-shell MP2-F12/3C(FIX): spin-unrestricted (UHF) or semicanonical restricted open-shell (ROHF, the RMP2-F12
of Knizia & Werner, J. Chem. Phys. 128, 154103 (2008)) references, optionally with the scalar-relativistic
one-electron Hamiltonian (sfX2C-1e) in the Fock operators.

Every intermediate of the closed-shell code (catrina.f12.mp2f12: V, X, C, B of Werner, Adler & Manby, J. Chem. Phys.
126, 164102 (2007), in Psi4's form) is built for the spin blocks (s1, s2) of the two electrons: electron 1 with the
orbitals, occupied space and Fock operator of spin s1, electron 2 with those of s2; the OBS and CABS projectors are
spin independent. Each closed-shell term written as t + t^T(1,0,3,2) (the same one-electron operator acting on
electron 2, then on electron 1) becomes t(s1, s2) + t(s2, s1)^T(1,0,3,2).

Fixed geminal amplitudes (Ten-no's SP ansatz in spin orbitals): 1/2 for opposite-spin pairs, 1/4 for the
antisymmetrized same-spin pairs,
    E(i_a j_b) = V_ijij + B~_ijij / 4,         E(i_s j_s, i<j) = (V_ijij - V_ijji) / 2 + (B~_ijij - B~_ijji) / 16,
with V and B~ = B - (e_i + e_j) X coupled to the conventional (semicanonical) MP2 amplitudes as in the closed-shell
code. flip=True adds the spin-flip geminal (3/8, 1/8) to opposite-spin pairs; with identical alpha and beta orbitals
(an RHF reference) this is the spin-adapted closed-shell ansatz, which the tests use to check the spin-block code
against catrina.f12.mp2f12 term by term. Singles: all occupied-to-(OBS virtual + CABS) Fock couplings of each spin
in the semicanonical basis (the OBS part is the RMP2 singles term for ROHF, zero for UHF).

Relativistic (hamiltonian="sfx2c1e"): one sfX2C-1e operator matrix in the combined OBS + RI basis; the SCF is
redone in the OBS with its OBS block, so the orbitals, the Fock matrices and the CABS couplings see the same operator; the cusp and the commutator terms of B keep the
non-relativistic kinetic energy (the approximation used with DKH/X2C in F12 codes; the relativistic coalescence
conditions of Li, Shao & Liu, J. Chem. Phys. 136, 144117 (2012) are not imposed).
"""
from __future__ import annotations

import numpy as np

from catrina.f12 import cabs, f12_integrals, jk_big, t4


def _semicanonical(mf):
    """(mo_coeff[2], mo_energy[2], nocc[2]): UHF orbitals as they are; ROHF orbitals semicanonicalized per spin."""
    from pyscf import scf
    if isinstance(mf, scf.uhf.UHF):
        C = [np.asarray(mf.mo_coeff[s]) for s in range(2)]
        nocc = [int(np.count_nonzero(mf.mo_occ[s] > 0)) for s in range(2)]
        return C, nocc
    # ROHF / RHF: alpha occupied = mo_occ > 0, beta occupied = mo_occ > 1
    C0 = np.asarray(mf.mo_coeff)
    occ = np.asarray(mf.mo_occ)
    na, nb = int(np.count_nonzero(occ > 0)), int(np.count_nonzero(occ > 1.5))
    Da = C0[:, :na] @ C0[:, :na].T
    Db = C0[:, :nb] @ C0[:, :nb].T
    from pyscf.scf import uhf as _u
    h = mf.get_hcore()
    v = _u.UHF(mf.mol).get_veff(mf.mol, np.array([Da, Db]))
    F = [h + v[0], h + v[1]]
    Cs = []
    for s, n in ((0, na), (1, nb)):
        Fm = C0.T @ F[s] @ C0
        wo, Uo = np.linalg.eigh(Fm[:n, :n])
        wv, Uv = np.linalg.eigh(Fm[n:, n:])
        U = np.zeros_like(Fm)
        U[:n, :n], U[n:, n:] = Uo, Uv
        Cs.append(C0 @ U)
    return Cs, [na, nb]


def ump2f12(mf, ribasis, beta=1.0, frozen=0, flip=False, hamiltonian="nr", log=print):
    """Open-shell MP2-F12/3C(FIX) correlation energy (Eh) for a UHF or ROHF mean field (PySCF object). Returns a dict
    with the OBS MP2 doubles, the F12 doubles, the singles (OBS + CABS) and their sum."""
    mol = mf.mol
    C, nocc = _semicanonical(mf)
    nfz = int(frozen)
    big, nsh, _Cobs, Ccabs = cabs(mol, _Wrap(C[0]), ribasis)
    nbo, nbig = mol.nao_nr(), big.nao_nr()
    nobs = C[0].shape[1]
    ncab = Ccabs.shape[1]
    C1 = []
    for s in range(2):
        Cp = np.zeros((nbig, nobs))
        Cp[:nbo] = C[s]
        C1.append(np.hstack([Cp, Ccabs]))
    nri = nobs + ncab
    obs, allsh = (0, nsh), (0, big.nbas)
    log(f"open-shell MP2-F12: {nobs} OBS MOs, {ncab} CABS, occupied alpha/beta {nocc[0]}/{nocc[1]}, "
        f"beta = {beta}, {'spin-flip' if flip else 'SP'} ansatz, hamiltonian {hamiltonian}")

    # one-electron operator and Fock matrices in the RI space (per spin)
    if hamiltonian == "nr":
        hcore = big.intor("int1e_kin") + big.intor("int1e_nuc")
    elif hamiltonian == "sfx2c1e":
        # one sfX2C-1e operator for everything: its matrix in the combined OBS + RI basis; the SCF is redone in the
        # OBS with the OBS block of that matrix (an sfX2C-1e matrix built in the OBS alone is a different matrix,
        # and mixing the two gave -0.08 to -0.14 Eh of spurious singles for Ar/cc-pVDZ-F12)
        from pyscf import scf as _scf
        hcore = _scf.RHF(big).sfx2c1e().get_hcore()
        mf = _rescf(mf, hcore[:nbo, :nbo])
        C, nocc = _semicanonical(mf)
        C1 = []
        for s_ in range(2):
            Cp = np.zeros((nbig, nobs))
            Cp[:nbo] = C[s_]
            C1.append(np.hstack([Cp, Ccabs]))
    else:
        raise ValueError("hamiltonian: 'nr' or 'sfx2c1e'")
    D = [C[s][:, :nocc[s]] @ C[s][:, :nocc[s]].T for s in range(2)]
    Ja, Ka = jk_big(big, D[0], nbo)
    Jb, Kb = jk_big(big, D[1], nbo)
    J, K = Ja + Jb, [Ka, Kb]
    f = [C1[s].T @ (hcore + J - K[s]) @ C1[s] for s in range(2)]
    k = [C1[s].T @ K[s] @ C1[s] for s in range(2)]

    # transformed integrals, batched over the AOs of the two occupied indices (no AO four-index tensor in memory)
    Ca = [C[s][:, nfz:nocc[s]] for s in range(2)]
    blocks = {}
    for s1, s2 in ((0, 0), (0, 1), (1, 0), (1, 1)):
        with f12_integrals():
            big.set_f12_zeta(beta)
            Fb = -t4(big, "int2e_stg", (obs, allsh, obs, allsh), (Ca[s1], C1[s1], Ca[s2], C1[s2])) / beta
            big.set_f12_zeta(2 * beta)
            F2o1 = t4(big, "int2e_stg", (obs, obs, obs, allsh), (Ca[s1], Ca[s1], Ca[s2], C1[s2]))
        Gb = t4(big, "int2e", (obs, allsh, obs, allsh), (Ca[s1], C1[s1], Ca[s2], C1[s2]))
        blocks[(s1, s2)] = {"F": Fb.transpose(0, 2, 1, 3), "G": Gb.transpose(0, 2, 1, 3),
                            "F2o1": F2o1.transpose(0, 2, 1, 3) / beta ** 2}

    def oooo(name, zeta, s1, s2):
        with f12_integrals():
            big.set_f12_zeta(zeta)
            return t4(big, name, (obs, obs, obs, obs), (Ca[s1], Ca[s1], Ca[s2], Ca[s2])).transpose(0, 2, 1, 3)

    def e2_terms(s1, s2):
        """The electron-2 parts of V, X, C and B for block (s1, s2) (closed-shell 't' terms)."""
        b = blocks[(s1, s2)]
        F, G = b["F"], b["G"]
        o1, o2 = slice(0, nocc[s1]), slice(0, nocc[s2])
        ob, cb = slice(0, nobs), slice(nobs, nri)
        v1, v2 = slice(nocc[s1], nobs), slice(nocc[s2], nobs)
        f2, k2 = f[s2], k[s2]
        tV = np.einsum("ijmq,klmq->ijkl", G[:, :, o1, cb], F[:, :, o1, cb], optimize=True)
        tX = np.einsum("ijmq,klmq->ijkl", F[:, :, o1, cb], F[:, :, o1, cb], optimize=True)
        tC = np.einsum("klaq,bq->klab", F[:, :, v1, cb], f2[v2, cb], optimize=True)
        fk = f2[nfz:nocc[s2]] + k2[nfz:nocc[s2]]
        tB = np.einsum("lknI,mI->lknm", b["F2o1"], fk, optimize=True)
        r4 = np.einsum("lkPC,CA->lkPA", F, k2, optimize=True)
        tB = tB - np.einsum("lkPA,nmPA->lknm", r4, F, optimize=True)
        Fo1 = F[:, :, o1, :]
        r4 = np.einsum("lkjC,CA->lkjA", Fo1, f2, optimize=True)
        tB = tB - np.einsum("lkjA,nmjA->lknm", r4, Fo1, optimize=True)
        Fco = F[:, :, cb, o2]
        r4 = np.einsum("lkpj,ji->lkpi", Fco, f2[o2, o2], optimize=True)
        tB = tB + np.einsum("lkpi,nmpi->lknm", r4, Fco, optimize=True)
        Fvq = F[:, :, v1, ob]
        r4 = np.einsum("lkbr,rp->lkbp", Fvq, f2[ob, ob], optimize=True)
        tB = tB - np.einsum("lkbp,nmbp->lknm", r4, Fvq, optimize=True)
        r4 = np.einsum("lkpI,jI->lkpj", F[:, :, cb, :], f2[o2, :], optimize=True)
        tB = tB - 2.0 * np.einsum("lkpj,nmpj->lknm", r4, Fco, optimize=True)
        r4 = np.einsum("lkbr,rq->lkbq", Fvq, f2[ob, cb], optimize=True)
        tB = tB - 2.0 * np.einsum("lkbq,nmbq->lknm", r4, F[:, :, v1, cb], optimize=True)
        return tV, tX, tC, tB

    terms = {key: e2_terms(*key) for key in blocks}
    T = lambda a: a.transpose(1, 0, 3, 2)                                          # noqa: E731
    out_blocks = {}
    for s1, s2 in ((0, 0), (0, 1), (1, 1)):
        b = blocks[(s1, s2)]
        F, G = b["F"], b["G"]
        ob = slice(0, nobs)
        tV, tX, tC, tB = terms[(s1, s2)]
        mV, mX, mC, mB = terms[(s2, s1)]
        FG = -oooo("int2e_yp", beta, s1, s2) / beta
        Uf = oooo("int2e_stg", 2 * beta, s1, s2)
        F2 = Uf / beta ** 2
        V = FG - tV - T(mV) - np.einsum("ijpq,klpq->ijkl", G[:, :, ob, ob], F[:, :, ob, ob], optimize=True)
        X = F2 - tX - T(mX) - np.einsum("ijpq,klpq->ijkl", F[:, :, ob, ob], F[:, :, ob, ob], optimize=True)
        Cm = tC + T(mC)
        B = Uf + tB + T(mB)
        B = 0.5 * (B + B.transpose(2, 3, 0, 1))
        out_blocks[(s1, s2)] = (V, X, Cm, B, G)

    e_mp2 = e_f12 = 0.0
    parts = {}
    for (s1, s2), (V, X, Cm, B, G) in out_blocks.items():
        eo1 = np.diag(f[s1])[nfz:nocc[s1]]
        eo2 = np.diag(f[s2])[nfz:nocc[s2]]
        ev1 = np.diag(f[s1])[nocc[s1]:nobs]
        ev2 = np.diag(f[s2])[nocc[s2]:nobs]
        Gab = G[:, :, nocc[s1]:nobs, nocc[s2]:nobs]
        Dab = 1.0 / (ev1[None, None, :, None] + ev2[None, None, None, :] - eo1[:, None, None, None]
                     - eo2[None, :, None, None])
        GD = Gab * Dab
        n1, n2 = len(eo1), len(eo2)
        em = ef = 0.0
        if s1 != s2:
            em = -float(np.sum(Gab * GD))
            for i in range(n1):
                for j in range(n2):
                    fs = eo1[i] + eo2[j]
                    if flip and s1 != s2:
                        gem = [(i, j), (j, i)]
                        c = np.array([3.0 / 8, 1.0 / 8])
                    else:
                        gem = [(i, j)]
                        c = np.array([0.5])
                    v = np.array([V[i, j, k, l] - np.sum(Cm[k, l] * GD[i, j]) for k, l in gem])
                    Bt = np.array([[B[k, l, m, n] - fs * X[k, l, m, n] - np.sum(Cm[k, l] * Cm[m, n] * Dab[i, j])
                                    for m, n in gem] for k, l in gem])
                    ef += 2 * float(c @ v) + float(c @ Bt @ c)
        else:
            Ga = Gab - Gab.transpose(0, 1, 3, 2)
            em = -0.25 * float(np.sum(Ga * Ga * Dab))
            for i in range(n1):
                for j in range(i + 1, n2):
                    fs = eo1[i] + eo2[j]
                    Vij = V[i, j, i, j] - np.sum(Cm[i, j] * GD[i, j])
                    Vji = V[i, j, j, i] - np.sum(Cm[j, i] * GD[i, j])
                    Bijij = B[i, j, i, j] - fs * X[i, j, i, j] - np.sum(Cm[i, j] * Cm[i, j] * Dab[i, j])
                    Bijji = B[i, j, j, i] - fs * X[i, j, j, i] - np.sum(Cm[j, i] * Cm[i, j] * Dab[i, j])
                    ef += 0.5 * (Vij - Vji) + (Bijij - Bijji) / 16.0
        parts[f"{'ab'[s1]}{'ab'[s2]}"] = {"mp2": em, "f12": ef}
        e_mp2 += em
        e_f12 += ef
    # singles: occupied -> OBS virtual + CABS, semicanonical per spin
    e_s = 0.0
    for s in range(2):
        no = nocc[s]
        wo, Uo = np.linalg.eigh(f[s][:no, :no])
        wv, Uv = np.linalg.eigh(f[s][no:, no:])
        fia = Uo.T @ f[s][:no, no:] @ Uv
        e_s += float(np.sum(fia ** 2 / (wo[:, None] - wv[None, :])))
    out = {"e_scf": float(mf.e_tot), "e_mp2_corr": e_mp2, "e_f12_doubles": e_f12, "e_singles": e_s, "e_corr": e_mp2 + e_f12 + e_s,
           "spin_blocks": parts, "n_cabs": ncab, "beta": beta, "frozen": nfz, "ansatz": "flip" if flip else "SP",
           "hamiltonian": hamiltonian}
    log(f"open-shell MP2-F12/3C(FIX): MP2 {e_mp2:.12f}  F12 doubles {e_f12:.12f}  singles {e_s:.12f}  "
        f"total {out['e_corr']:.12f} Eh")
    return out


def _rescf(mf, h_obs):
    """The same SCF (UHF, ROHF or RHF) in the OBS with the one-electron matrix h_obs, from mf's density."""
    m2 = mf.__class__(mf.mol)
    m2.get_hcore = lambda *a, **k: h_obs
    m2.conv_tol = 1e-11
    m2.kernel(dm0=mf.make_rdm1())
    if not m2.converged:
        m2 = m2.newton()
        m2.kernel(dm0=mf.make_rdm1())
    return m2


class _Wrap:
    """Minimal mean-field stand-in for catrina.f12.cabs (it only needs mo_coeff)."""

    def __init__(self, C):
        self.mo_coeff = C
