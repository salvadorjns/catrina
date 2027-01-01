"""MP2-F12/3C(FIX) for closed-shell RHF references (Ten-no's fixed amplitudes; Werner, Adler & Manby, J. Chem. Phys.
126, 164102 (2007); Kong, Bischoff & Valeev, Chem. Rev. 112, 75 (2012)), with a Slater geminal
f12 = -exp(-beta r12)/beta, a complementary auxiliary basis (CABS) built from the orbital basis and an RI basis
(OptRI), and the CABS singles correction.

Integrals: libcint (BSD-2, github.com/sunqm/libcint) provides the Slater-geminal integrals int2e_stg (exp(-z r12))
and int2e_yp (exp(-z r12)/r12) when it is compiled with WITH_F12; the libcint inside PySCF's wheels is not, so
CATRINA builds its own copy (``catrina-f12 build``: git clone + cmake, the same tag and options as PySCF plus
WITH_F12) and routes only the F12 integral names to it. Operators in that basis:
    F  = f12            = -stg(beta) / beta
    FG = f12 / r12      = -yp(beta) / beta
    F2 = f12^2          =  stg(2 beta) / beta^2
    Uf = (1/2)[f12,[T1+T2,f12]] = (1/2)[(grad_1 f12)^2 + (grad_2 f12)^2] = exp(-2 beta r12) = stg(2 beta)
         (the symmetric part of f12 [T1+T2, f12] in B; the rest is carried by the F2 (f+k) terms).
The intermediates V, X, C, B and the energy expression follow Psi4's MP2-F12/3C(FIX) (open source; E. Mitchell,
J. Turney et al.), which reproduces MPQC4; Psi4 uses a 6-Gaussian fit of the Slater function, CATRINA the exact
Slater function, so the F12 doubles may differ from Psi4's by the fitting error (the CABS singles may not).
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np

LIBCINT_TAG = "v6.2.0"
DEST = Path(os.environ.get("CATRINA_LIBCINT_F12", Path.home() / ".local" / "share" / "catrina" / "libcint-f12"))


def library_path():
    for p in (os.environ.get("CATRINA_LIBCINT_F12_SO"), DEST / "build" / "libcint.so",
              Path(__file__).with_name("_lib") / "libcint_f12.so"):
        if p and Path(p).exists():
            return Path(p)
    b = DEST / "build"
    for pat in ("libcint*.dylib", "Release/cint.dll", "*cint*.dll"):
        hit = next(b.glob(pat), None) if b.exists() else None
        if hit:
            return hit
    return None


def build(dest=DEST, log=print):
    """Clone libcint at the tag PySCF uses and compile it with the F12 integrals (needs git, cmake, a C compiler)."""
    dest = Path(dest)
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "https://github.com/sunqm/libcint.git", str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", LIBCINT_TAG], check=True)
    b = dest / "build"
    b.mkdir(exist_ok=True)
    subprocess.run(["cmake", "..", "-DCMAKE_BUILD_TYPE=RELEASE", "-DWITH_F12=1", "-DWITH_RANGE_COULOMB=1",
                    "-DWITH_FORTRAN=0", "-DWITH_CINT2_INTERFACE=0", "-DWITH_4C1E=1", "-DMIN_EXPCUTOFF=20",
                    "-DKEEP_GOING=1"], cwd=b, check=True, capture_output=True)
    subprocess.run(["cmake", "--build", ".", "--config", "Release", "-j", str(os.cpu_count() or 2)], cwd=b, check=True,
                   capture_output=True)
    lib = next((p for pat in ("libcint.so*", "libcint*.dylib", "Release/cint.dll", "*cint*.dll") for p in b.glob(pat)),
               b / "libcint.so")
    log(f"libcint {LIBCINT_TAG} with F12 integrals: {lib}")
    return lib


class _Lib:
    def __init__(self, base, extra):
        self.base, self.extra = base, extra

    def __getattr__(self, name):
        try:
            return getattr(self.base, name)
        except AttributeError:
            return getattr(self.extra, name)


@contextmanager
def f12_integrals():
    """While active, the integral names missing from PySCF's libcint (int2e_stg, int2e_yp, ...) come from the
    F12-enabled libcint; every other integral still comes from PySCF's own."""
    from pyscf.gto import moleintor
    p = library_path()
    if p is None:
        raise SystemExit("MP2-F12 needs libcint with its F12 integrals: run  catrina-f12 build  (git, cmake and a C "
                         "compiler; about 30 s)")
    lib = ctypes.CDLL(str(p))
    old = moleintor.libcgto
    moleintor.libcgto = _Lib(old, lib)
    try:
        yield
    finally:
        moleintor.libcgto = old


def _combined(mol, ribasis):
    """One molecule with the orbital basis followed by the RI basis (shells 0..nobs-1 are the orbital basis)."""
    from pyscf import gto
    ri = mol.copy()
    ri.basis = ribasis
    ri.build(False, False)
    ri._atm[:, gto.CHARGE_OF] = 0                           # basis functions only: the nuclei stay with mol
    ri._env[ri._atm[:, gto.PTR_ZETA]] = 0
    return gto.conc_mol(mol, ri), mol.nbas



def _shell_batches(big, sh, max_ao):
    """Split the shell range sh = (a, b) into consecutive batches of at most max_ao AOs (at least one shell)."""
    loc = big.ao_loc_nr()
    out, a = [], sh[0]
    while a < sh[1]:
        b = a + 1
        while b < sh[1] and loc[b + 1] - loc[a] <= max_ao:
            b += 1
        out.append((a, b))
        a = b
    return out


def t4(big, name, sls, Cs, max_mb=256.0):
    """Chemist-order four-index integrals (p q | r s) of operator `name` over the shell ranges sls (4 tuples),
    transformed with Cs (4 matrices, rows = the AOs of the corresponding range), without ever holding the AO
    tensor: batches over the shells of the first and third index, each batch contracted at once. Returns
    (n0, n1, n2, n3) with n_k = Cs[k].shape[1]."""
    loc = big.ao_loc_nr()
    n = [loc[sl[1]] - loc[sl[0]] for sl in sls]
    per_ao_pair = n[1] * n[3] * 8.0 / 2 ** 20                      # MB per (first AO, third AO) pair
    side = max(1, int((max_mb / max(per_ao_pair, 1e-12)) ** 0.5))
    b0s, b2s = _shell_batches(big, sls[0], side), _shell_batches(big, sls[2], side)
    out = np.zeros((Cs[0].shape[1], Cs[1].shape[1], Cs[2].shape[1], Cs[3].shape[1]))
    o0, o2 = loc[sls[0][0]], loc[sls[2][0]]
    for a0, a1 in b0s:
        r0 = slice(loc[a0] - o0, loc[a1] - o0)
        for c0, c1 in b2s:
            r2 = slice(loc[c0] - o2, loc[c1] - o2)
            g = big.intor(name, shls_slice=(a0, a1) + tuple(sls[1]) + (c0, c1) + tuple(sls[3]))
            g = g.reshape(loc[a1] - loc[a0], n[1], loc[c1] - loc[c0], n[3])
            out += np.einsum("mnls,mi,nj,lk,sp->ijkp", g, Cs[0][r0], Cs[1], Cs[2][r2], Cs[3], optimize=True)
    return out


def jk_big(big, D_obs, nbo):
    """J and K of an OBS density (nbo x nbo) in the combined basis (direct, no four-index tensor in memory)."""
    from pyscf import scf
    nb = big.nao_nr()
    Dp = np.zeros((nb, nb))
    Dp[:nbo, :nbo] = D_obs
    vj, vk = scf.hf.get_jk(big, Dp, hermi=1)
    return vj, vk

def cabs(mol, mf, ribasis, lindep=1e-8):
    """CABS coefficients in the combined (OBS + RI) AO basis: the orthonormal complement of the OBS MOs within the
    span of OBS + RI. Returns (combined molecule, OBS shell count, C_obs (padded), C_cabs)."""
    big, nsh = _combined(mol, ribasis)
    nao = mol.nao_nr()
    S = big.intor("int1e_ovlp")
    w, U = np.linalg.eigh(S)
    keep = w > lindep * w.max()
    Xf = U[:, keep] / np.sqrt(w[keep])                      # orthonormal basis of the whole span
    Cobs = np.zeros((big.nao_nr(), mf.mo_coeff.shape[1]))
    Cobs[:nao] = mf.mo_coeff
    # project the OBS MOs out of the span: SVD of their overlap with the orthonormal basis
    M = Cobs.T @ S @ Xf
    _, sv, Vt = np.linalg.svd(M, full_matrices=True)
    nob = int(np.sum(sv > 1e-6))
    Ccabs = Xf @ Vt[nob:].T
    return big, nsh, Cobs, Ccabs


def mp2f12(mf, ribasis, beta=1.0, frozen=0, singles=True, log=print, tau=None, two_electron_coupling=False,
           mode="mp2", cabs_in_vab=False, return_coupling=False):
    """MP2-F12/3C(FIX) energy pieces (Eh): MP2 correlation in the orbital basis, the F12 doubles correction, the
    CABS singles correction and their sum.
    tau (nact, nact, nvir, nvir), PySCF order: doubles amplitudes that replace the MP2 ones in the geminal-doubles
    coupling term V + sum_ab C^{kl}_{ab} T^{ab}_{ij} (Fock coupling of the 3C ansatz); with tau = the MP2 amplitudes
    G/(e_i + e_j - e_a - e_b) the energy is the MP2-F12 one exactly."""
    from pyscf import ao2mo
    mol = mf.mol
    nocc = int(np.count_nonzero(mf.mo_occ > 0))
    nfz = int(frozen)
    nact = nocc - nfz
    big, nsh, Cobs, Ccabs = cabs(mol, mf, ribasis)
    nobs = Cobs.shape[1]
    ncab = Ccabs.shape[1]
    C1 = np.hstack([Cobs, Ccabs])                           # all of the RI space: OBS MOs then CABS
    nri = nobs + ncab
    nbo = mol.nao_nr()
    Co = Cobs[:, :nocc]
    Ca = Cobs[:, nfz:nocc]
    obs = (0, nsh)
    allsh = (0, big.nbas)
    log(f"MP2-F12: {nobs} orbital-basis MOs, {ncab} CABS functions, {nact} active occupied, beta = {beta}")

    # Fock and exchange in the RI space (closed shell): f = h + 2J - K, k = K
    D = Co[:nbo] @ Co[:nbo].T
    hcore = big.intor("int1e_kin") + big.intor("int1e_nuc")
    J, K = jk_big(big, D, nbo)
    f = C1.T @ (hcore + 2 * J - K) @ C1
    k = C1.T @ K @ C1

    def phys(name, zeta=None, ket_all=True):
        """<i j | op | P Q> with i,j active occupied, P,Q over the RI space (or OBS MOs)."""
        if zeta is not None:
            big.set_f12_zeta(zeta)
        k = allsh if ket_all else obs
        Ck = C1 if ket_all else Cobs[:nbo]
        Ca_ = Ca[:nbo]
        # chemist (i P | j Q) -> physicist <i j | P Q>, batched over the AOs of i and j
        t = t4(big, name, (obs, k, obs, k), (Ca_, Ck, Ca_, Ck))
        return t.transpose(0, 2, 1, 3)

    def oooo(name, zeta):
        big.set_f12_zeta(zeta)
        return t4(big, name, (obs, obs, obs, obs), (Ca[:nbo],) * 4).transpose(0, 2, 1, 3)

    with f12_integrals():
        F = -phys("int2e_stg", beta) / beta                  # <ij|f12|PQ>, P,Q over the RI space
        G = phys("int2e", None)                              # <ij|r12^-1|PQ>
        FG = -oooo("int2e_yp", beta) / beta
        F2 = oooo("int2e_stg", 2 * beta) / beta ** 2
        Uf = oooo("int2e_stg", 2 * beta)        # symmetric part of f12 [T1+T2, f12]: (1/2)[f12,[T1+T2,f12]]
    o_all, ob, cb = slice(0, nocc), slice(0, nobs), slice(nobs, nri)
    vir = slice(nocc, nobs)

    # V and X
    V, X = FG.copy(), F2.copy()
    Fmx = F[:, :, o_all, cb]
    Gmx = G[:, :, o_all, cb]
    tmp = np.einsum("ijmq,klmq->ijkl", Fmx, Fmx, optimize=True)
    X -= tmp + tmp.transpose(1, 0, 3, 2)
    tmp = np.einsum("ijmq,klmq->ijkl", Gmx, Fmx, optimize=True)
    V -= tmp + tmp.transpose(1, 0, 3, 2)
    Fpq, Gpq = F[:, :, ob, ob], G[:, :, ob, ob]
    X -= np.einsum("ijpq,klpq->ijkl", Fpq, Fpq, optimize=True)
    V -= np.einsum("ijpq,klpq->ijkl", Gpq, Fpq, optimize=True)

    # two-electron geminal-doubles coupling V^{kl}_{ab} = <kl| f12 Q12 r12^-1 |ab> (3C projector in the same RI
    # form as V: Q12 = 1 - sum_{pq in OBS} - sum_{m occ, q' CABS} (both orders)); enters only with CC amplitudes
    Vab = None
    if return_coupling or (tau is not None and (two_electron_coupling or mode == "f12b")):
        with f12_integrals():
            FGv = -phys("int2e_yp", beta, ket_all=False)[:, :, vir, vir] / beta          # <kl|f12 g|ab>
        Cv = Cobs[:nbo, nocc:nobs]
        Cobs0 = Cobs[:nbo]
        gobs = t4(big, "int2e", (obs, obs, obs, obs), (Cobs0, Cv, Cobs0, Cv))                 # (p a | q b)
        Vab = FGv - np.einsum("klpq,paqb->klab", F[:, :, ob, ob], gobs, optimize=True)
        del gobs
        if cabs_in_vab:          # the |ix><ix| + |xi><xi| terms of Eq. (28) of Knizia, Adler & Werner (2009)
            W = t4(big, "int2e", (obs, obs, allsh, obs), (Co[:nbo], Cv, Ccabs, Cv)).transpose(0, 2, 1, 3)
            # W[i, Q, a, b] = (m a | q' b)
            Fmc, Fcm = F[:, :, o_all, cb], F[:, :, cb, o_all]
            Vab -= np.einsum("klmq,mqab->klab", Fmc, W, optimize=True)
            Vab -= np.einsum("klqm,mqba->klab", Fcm, W, optimize=True)                     # <q'm|g|ab> = <mq'|g|ba>
            del W

    # C
    Fvc = F[:, :, vir, cb]
    tmp = np.einsum("klaq,bq->klab", Fvc, f[vir, cb], optimize=True)
    Cm = tmp + tmp.transpose(1, 0, 3, 2)
    if return_coupling:
        # (V + C)^{kl}_{ab} for the CCSD-F12a doubles residual (Knizia, Adler & Werner 2009, Eq. 31)
        return {"VC": Cm + Vab, "C": Cm, "Vab": Vab}
    if mode in ("f12a", "f12b"):
        # energy functional of Eq. (41) (+ Eq. (42) for F12b): 2cV + cBc + c (C [+ V_ab]) tau with the converged
        # coupled CCSD amplitudes; the code below forms 2 c V_eff, hence the factor 1/2, and no T relaxation of B
        Ccpl = 0.5 * (Cm if mode == "f12a" else Cm + Vab)
        Crel = np.zeros_like(Cm)
    else:
        Ccpl = Cm if Vab is None else Cm + Vab              # coupling of the geminal to the doubles amplitudes
        Crel = Ccpl

    # B
    B = Uf.copy()
    fk = f[nfz:nocc] + k[nfz:nocc]                          # (nact, nri)
    with f12_integrals():
        big.set_f12_zeta(2 * beta)
        F2o1 = t4(big, "int2e_stg", (obs, obs, obs, allsh), (Ca[:nbo], Ca[:nbo], Ca[:nbo], C1))   # (i k | j P)
    F2o1 = F2o1.transpose(0, 2, 1, 3) / beta ** 2            # [i, j, k, P] = <ij|F2|kP>
    # psi4: tmp(l,k,n,m) = sum_I F2(l,k,n,I) fk(m,I);  B(k,l,m,n) += tmp(k,l,m,n) + tmp(l,k,n,m)
    t = np.einsum("lknI,mI->lknm", F2o1, fk, optimize=True)
    B += t + t.transpose(1, 0, 3, 2)
    # -  F(lk P C) K(C A) F(nm P A)
    r4 = np.einsum("lkPC,CA->lkPA", F, k, optimize=True)
    t = np.einsum("lkPA,nmPA->lknm", r4, F, optimize=True)
    B -= t + t.transpose(1, 0, 3, 2)
    # -  F(lk j C) f(C A) F(nm j A)
    Fo1 = F[:, :, o_all, :]
    r4 = np.einsum("lkjC,CA->lkjA", Fo1, f, optimize=True)
    t = np.einsum("lkjA,nmjA->lknm", r4, Fo1, optimize=True)
    B -= t + t.transpose(1, 0, 3, 2)
    # +  F(lk p j) f(j i) F(nm p i),  p in CABS, i, j occupied
    Fco = F[:, :, cb, o_all]
    r4 = np.einsum("lkpj,ji->lkpi", Fco, f[o_all, o_all], optimize=True)
    t = np.einsum("lkpi,nmpi->lknm", r4, Fco, optimize=True)
    B += t + t.transpose(1, 0, 3, 2)
    # -  F(lk b r) f(r p) F(nm b p),  b virtual, r, p OBS
    Fvq = F[:, :, vir, ob]
    r4 = np.einsum("lkbr,rp->lkbp", Fvq, f[ob, ob], optimize=True)
    t = np.einsum("lkbp,nmbp->lknm", r4, Fvq, optimize=True)
    B -= t + t.transpose(1, 0, 3, 2)
    # - 2 F(lk p I) f(j I) F(nm p j),  p CABS, I over the RI space, j occupied
    Fc1 = F[:, :, cb, :]
    r4 = np.einsum("lkpI,jI->lkpj", Fc1, f[o_all, :], optimize=True)
    t = 2.0 * np.einsum("lkpj,nmpj->lknm", r4, Fco, optimize=True)
    B -= t + t.transpose(1, 0, 3, 2)
    # - 2 F(lk b r) f(r q) F(nm b q),  r OBS, q CABS
    r4 = np.einsum("lkbr,rq->lkbq", Fvq, f[ob, cb], optimize=True)
    t = 2.0 * np.einsum("lkbq,nmbq->lknm", r4, Fvc, optimize=True)
    B -= t + t.transpose(1, 0, 3, 2)
    B = 0.5 * (B + B.transpose(2, 3, 0, 1))

    # MP2 in the orbital basis and the 3C(FIX) energy
    ev = np.diag(f)[vir]
    eo = np.diag(f)[nfz:nocc]
    Gab = G[:, :, vir, vir]
    Dab = 1.0 / (ev[None, None, :, None] + ev[None, None, None, :] - eo[:, None, None, None] - eo[None, :, None, None])
    e_mp2 = float(np.einsum("ijab,ijab,ijab->", Gab, 2 * Gab - Gab.transpose(0, 1, 3, 2), -Dab, optimize=True))

    def t_(p, q, r, s):
        if p == q == r == s:
            return 0.5
        if p == r and q == s:
            return 0.375
        if q == r and p == s:
            return 0.125
        raise ValueError
    Es = Et = 0.0
    for i in range(nact):
        for j in range(i, nact):
            fs = eo[i] + eo[j]
            Bijij = B[i, j, i, j] - fs * X[i, j, i, j]
            Bijji = B[i, j, j, i] - fs * X[i, j, j, i]
            Vij, Vji = V[i, j, i, j], V[i, j, j, i]
            GD = Gab[i, j] * Dab[i, j] if tau is None else -tau[i, j]   # minus the doubles amplitudes
            CDij = Crel[i, j] * Dab[i, j]
            Vij -= np.sum(Ccpl[i, j] * GD)
            Bijij -= np.sum(Crel[i, j] * CDij)
            Vji -= np.sum(Ccpl[j, i] * GD)
            Bijji -= np.sum(Crel[j, i] * CDij)
            kd = 1 if i == j else 2
            ts = t_(i, j, i, j) + t_(i, j, j, i)
            Es += kd * (2.0 * 0.25 * ts * kd * (Vij + Vji) + 0.125 * ts * kd * (Bijij + Bijji) * ts * kd)
            if i != j:
                tt = t_(i, j, i, j) - t_(i, j, j, i)
                Et += 3.0 * kd * (2.0 * 0.25 * tt * kd * (Vij - Vji) + 0.125 * tt * kd * (Bijij - Bijji) * tt * kd)
    e_f12 = Es + Et
    e_s = 0.0
    if singles:
        wo, Uo = np.linalg.eigh(f[o_all, o_all])
        wv, Uv = np.linalg.eigh(f[nocc:, nocc:])
        fia = Uo.T @ f[o_all, nocc:] @ Uv
        e_s = float(np.sum(2 * fia ** 2 / (wo[:, None] - wv[None, :])))
    out = {"e_mp2_corr": e_mp2, "e_f12_doubles": float(e_f12), "e_f12_singlet": float(Es),
           "e_f12_triplet": float(Et), "e_cabs_singles": e_s, "e_corr": e_mp2 + e_f12 + e_s,
           "n_cabs": ncab, "beta": beta, "frozen": nfz}
    log(f"MP2-F12/3C(FIX): MP2 {e_mp2:.12f}  F12 doubles {e_f12:.12f}  CABS singles {e_s:.12f}  "
        f"total correlation {out['e_corr']:.12f} Eh")
    return out


def ccsd_f12ab(mf, ribasis, beta=1.0, frozen=0, triples=True, variant="f12b", log=print, cabs_in_vab=False,
               conv_tol=1e-9):
    """CCSD(T)-F12a / -F12b of Knizia, Adler & Werner, J. Chem. Phys. 130, 054104 (2009), closed shell, fixed
    (SP) geminal amplitudes, 3C ansatz, CABS:
      doubles residual + [V^{mn}_{ab} + C^{mn}_{ab}] T^{ij}_{mn}            (Eq. 31; V_ab with 1 - |rs><rs| by default)
      E = E_CCSD(D) + sum (2T - T~)(2V + (B - e X) T + C D)                  (Eq. 41, F12a)
                    + sum (2T - T~) tr[(W - K(F)) D]                         (Eq. 42, F12b)
    D = T2 + t1 t1 of the coupled CCSD; (T) scaled by E_MP2-F12/E_MP2 (T*). The F12 corrections to the singles
    residual (internal-external blocks of K(D + T), Eq. 38) are not included."""
    from pyscf import cc as _cc
    from pyscf.cc import rccsd as _rccsd
    nfz = int(frozen)
    f0 = mp2f12(mf, ribasis, beta=beta, frozen=nfz, log=log)
    cp = mp2f12(mf, ribasis, beta=beta, frozen=nfz, log=lambda *a: None, return_coupling=True, cabs_in_vab=cabs_in_vab)
    A = cp["VC"]                                                # (V + C)^{kl}_{ab}, kl active occupied
    X = 0.375 * A + 0.125 * A.transpose(1, 0, 2, 3)             # sum_mn (V + C)^{mn}_{ab} T^{ij}_{mn}, SP amplitudes

    class _F12aCCSD(_rccsd.RCCSD):
        def update_amps(self, t1, t2, eris):
            t1n, t2n = super().update_amps(t1, t2, eris)
            nocc = t1.shape[0]
            e = eris.mo_energy
            eia = e[:nocc, None] - e[None, nocc:]
            return t1n, t2n + X / (eia[:, None, :, None] + eia[None, :, None, :])
    c = _F12aCCSD(mf, frozen=list(range(nfz)) if nfz else None)
    c.verbose, c.conv_tol = 0, conv_tol
    c.kernel()
    if not c.converged:
        raise SystemExit("CCSD-F12 did not converge")
    tau = c.t2 + np.einsum("ia,jb->ijab", c.t1, c.t1)
    fe = mp2f12(mf, ribasis, beta=beta, frozen=nfz, log=lambda *a: None, tau=tau, mode=variant, cabs_in_vab=cabs_in_vab)
    e_cc = float(c.e_corr)
    # direct check of the F12b term, Eq. (42) with SP amplitudes: sum_ij sum_ab D^ij_ab (5/8 V^ij_ab - 1/8 V^ji_ab)
    Vb = cp["Vab"]
    dEb = float(np.einsum("ijab,ijab->", tau, 0.625 * Vb - 0.125 * Vb.transpose(1, 0, 2, 3)))
    dEc = float(np.einsum("ijab,ijab->", tau, 0.625 * cp["C"] - 0.125 * cp["C"].transpose(1, 0, 2, 3)))
    e_t = float(c.ccsd_t()) if triples else 0.0
    scale = (f0["e_mp2_corr"] + f0["e_f12_doubles"]) / f0["e_mp2_corr"]
    e = e_cc + fe["e_f12_doubles"] + f0["e_cabs_singles"] + e_t * scale
    log(f"CCSD{'(T)' if triples else ''}-{variant.upper()}: CCSD (coupled) {e_cc:.10f}  F12 {fe['e_f12_doubles']:.10f}  "
        f"CABS singles {f0['e_cabs_singles']:.10f}" + (f"  (T*) {e_t * scale:.10f}" if triples else "")
        + f"  total correlation {e:.10f} Eh")
    return {"e_ccsd_coupled": e_cc, "e_f12": fe["e_f12_doubles"], "e_cabs_singles": f0["e_cabs_singles"],
            "e_triples": e_t, "e_triples_scaled": e_t * scale, "triples_scale": scale, "e_corr": e,
            "e_corr_ccsd_f12": e_cc + fe["e_f12_doubles"], "variant": variant, "dE_f12b_direct": dEb,
            "dE_C_direct": dEc}


def ccsd_t_f12(mf, f12, frozen=0, triples=True, log=print, coupled=False, ribasis=None, beta=1.0,
               two_electron_coupling=False):
    """CCSD(T)+F12 in the decoupled approximation (CCSD(T)(F12+) style): the orbital-basis CCSD(T) correlation
    plus the MP2-F12 geminal doubles and CABS singles of `f12` (the dict of mp2f12), with the triples scaled by
    E_corr(MP2-F12 doubles)/E_corr(MP2), the (T*) of Knizia, Adler & Werner, J. Chem. Phys. 130, 054104 (2009)."""
    from pyscf import cc as _cc
    nfz = int(frozen)
    c = _cc.CCSD(mf, frozen=list(range(nfz)) if nfz else None)
    c.verbose = 0
    c.conv_tol = 1e-9
    c.kernel()
    if not c.converged:
        raise SystemExit("CCSD did not converge")
    e_ccsd = float(c.e_corr)
    e_t = float(c.ccsd_t()) if triples else 0.0
    coupling = "decoupled (additive MP2-F12 correction)"
    if coupled:
        # geminal-doubles coupling through the CCSD amplitudes: V + sum_ab C^{kl}_{ab} tau^{ab}_{ij}
        tau = c.t2 + np.einsum("ia,jb->ijab", c.t1, c.t1)
        fc = mp2f12(mf, ribasis, beta=beta, frozen=nfz, singles=True, log=log, tau=tau,
                    two_electron_coupling=two_electron_coupling)
        f12 = dict(f12, e_f12_doubles=fc["e_f12_doubles"], e_f12_doubles_decoupled=f12["e_f12_doubles"])
        coupling = "coupled: Fock coupling of the geminal with the CCSD amplitudes (C.tau in place of C.T_MP2)"
    scale = (f12["e_mp2_corr"] + f12.get("e_f12_doubles_decoupled", f12["e_f12_doubles"])) / f12["e_mp2_corr"]
    e_ts = e_t * scale
    e = e_ccsd + f12["e_f12_doubles"] + f12["e_cabs_singles"] + e_ts
    log(f"CCSD{'(T)' if triples else ''}+F12: CCSD {e_ccsd:.12f}" + (f"  (T) {e_t:.12f}  (T*) {e_ts:.12f} "
        f"(scale {scale:.5f})" if triples else "") + f"  F12 doubles {f12['e_f12_doubles']:.12f}  CABS singles "
        f"{f12['e_cabs_singles']:.12f}  total correlation {e:.12f} Eh")
    return {"e_ccsd_corr": e_ccsd, "e_triples": e_t, "e_triples_scaled": e_ts, "triples_scale": scale,
            "e_corr": e, "f12_coupling": coupling, "e_f12_doubles": f12["e_f12_doubles"]}


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="catrina-f12", description="libcint with its F12 integrals for MP2-F12")
    p.add_argument("action", choices=["build", "status"])
    p.add_argument("--dest", default=str(DEST))
    a = p.parse_args(argv)
    if a.action == "build":
        build(a.dest)
    pth = library_path()
    print(f"F12 libcint: {pth}" if pth else "F12 libcint: not built (catrina-f12 build)")
    return 0 if pth else 1


if __name__ == "__main__":
    raise SystemExit(main())
