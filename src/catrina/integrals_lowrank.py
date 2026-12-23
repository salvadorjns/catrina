"""Low-rank factorizations of the electron-repulsion integrals: pivoted Cholesky (CD) and density fitting (RI/DF).

Both write the two-electron integrals in the Gaussian basis as a sum of products of three-index vectors,

    (pq|rs) ~= sum_P  L^P_pq L^P_rs ,

which is what makes large basis sets for heavy elements affordable: storage drops from n^4 to n^2 M and
Coulomb/exchange builds and molecular-orbital transformations become matrix products.

Pivoted (incomplete) Cholesky decomposition (Beebe & Linderberg 1977; Koch, Sanchez de Meras & Pedersen 2003;
Aquilante et al. 2011). The ERI matrix V_(pq),(rs) is positive semidefinite. Starting from its diagonal
D_pq = (pq|pq), repeat: choose the pivot J = argmax D, compute the column V_(.),J, subtract the previous
vectors, L^P = column / sqrt(D_J), update D <- D - (L^P)^2, until max D < tau. Every remaining element of
V - L L^T is then bounded by tau in absolute value (Cauchy-Schwarz on the positive semidefinite residual),
which makes tau a rigorous a-priori error control. Columns are computed one shell pair at a time from libcint
(through PySCF's intor) so the full four-index tensor is never formed; the diagonal is computed shell pair
by shell pair as well.

Density fitting with the Coulomb metric (Whitten 1973; Dunlap, Connolly & Sabin 1979; Vahtras, Almlof &
Feyereisen 1993): with an auxiliary basis {P}, J_PQ = (P|Q) and (P|pq), the vectors are
L^P_pq = sum_Q (J^{-1/2})_PQ (Q|pq), obtained here by a Cholesky factor of the metric, J = U U^T,
L = U^{-1} (Q|pq). The fitted integrals are variational in the Coulomb norm (errors are second order).

Spinor (two-component, generalized spin-orbital) molecular integrals follow from the scalar vectors because
the Coulomb operator is spin free: with C = (C^alpha ; C^beta),
L^P_ij = C^alpha_i^dagger L^P C^alpha_j + C^beta_i^dagger L^P C^beta_j.
"""
from __future__ import annotations

import math

import numpy as np


# ------------------------------------------------------------------------------------------------ Cholesky
def _shell_pairs(mol):
    loc = mol.ao_loc_nr()
    return [(i, j) for i in range(mol.nbas) for j in range(i + 1)], loc


def _pair_index(nao):
    """Index of the packed lower-triangular pair p>=q."""
    idx = np.zeros((nao, nao), dtype=np.int64)
    k = 0
    for p in range(nao):
        for q in range(p + 1):
            idx[p, q] = idx[q, p] = k
            k += 1
    return idx


def eri_diagonal(mol, intor="int2e"):
    """D_pq = (pq|pq) for p>=q in packed order, computed shell pair by shell pair."""
    nao = mol.nao_nr()
    idx = _pair_index(nao)
    D = np.zeros(nao * (nao + 1) // 2)
    pairs, loc = _shell_pairs(mol)
    for i, j in pairs:
        blk = mol.intor(intor, shls_slice=(i, i + 1, j, j + 1, i, i + 1, j, j + 1))
        ni, nj = blk.shape[0], blk.shape[1]
        for a in range(ni):
            for b in range(nj):
                p, q = loc[i] + a, loc[j] + b
                if p >= q:
                    D[idx[p, q]] = blk[a, b, a, b]
    return D


def cholesky_eri(mol, tau: float = 1e-8, intor: str = "int2e", max_vectors: int | None = None):
    """Pivoted Cholesky vectors L[P, p, q] (symmetric in p, q) with max |V - L L^T| <= tau.

    Returns (L, info) where info has the number of vectors, the final maximum residual diagonal and the
    number of shell-pair column batches computed."""
    nao = mol.nao_nr()
    idx = _pair_index(nao)
    npair = nao * (nao + 1) // 2
    pq = np.array([(p, q) for p in range(nao) for q in range(p + 1)])
    loc = mol.ao_loc_nr()
    shell_of = np.repeat(np.arange(mol.nbas), np.diff(loc))
    D = eri_diagonal(mol, intor)
    Dmax0 = float(D.max())
    vecs = []                                    # packed vectors (npair,)
    batches = 0
    cache = {}                                   # columns of the current shell pair
    max_vectors = max_vectors or npair
    while len(vecs) < max_vectors:
        J = int(np.argmax(D))
        dJ = float(D[J])
        if dJ < tau:
            break
        p, q = pq[J]
        key = (shell_of[p], shell_of[q])
        if key not in cache:
            cache.clear()
            si, sj = key
            blk = mol.intor(intor, shls_slice=(0, mol.nbas, 0, mol.nbas, si, si + 1, sj, sj + 1))
            batches += 1
            # blk[a, b, c, d] = (ab|cd) with c in shell si, d in shell sj; store packed columns
            for c in range(blk.shape[2]):
                for d in range(blk.shape[3]):
                    pp, qq = loc[si] + c, loc[sj] + d
                    if pp >= qq:
                        col = blk[:, :, c, d]
                        cache[idx[pp, qq]] = col[pq[:, 0], pq[:, 1]].copy()
        col = cache[J].copy()
        for v in vecs:
            col -= v * v[J]
        v = col / np.sqrt(dJ)
        vecs.append(v)
        D = D - v * v
        D[J] = 0.0
        # later pivots of the same shell pair reuse the cached columns (already exact integrals)
    L = np.zeros((len(vecs), nao, nao))
    for P, v in enumerate(vecs):
        L[P][pq[:, 0], pq[:, 1]] = v
        L[P][pq[:, 1], pq[:, 0]] = v
    info = {"method": "pivoted Cholesky", "tau": tau, "n_vectors": len(vecs), "n_pairs": npair,
            "max_residual_diagonal": float(max(D.max(), 0.0)), "initial_max_diagonal": Dmax0,
            "shell_pair_batches": batches}
    return L, info


# ------------------------------------------------------------------------------------------------ DF
_DEF2_FITS = ("weigend", "def2-universal-jfit", "def2-universal-jkfit", "def2-svp-jkfit", "def2-tzvp-jkfit")


def resolve_auxbasis(mol, auxbasis="auto"):
    """The auxiliary basis actually used. 'auto' (default): def2-universal-jkfit for elements up to Kr and for
    heavier elements with an ECP, and an even-tempered set generated from the orbital basis (PySCF aug_etb,
    beta = 2) for heavier elements described with all electrons. The def2 fitting sets of Rb-Rn were made for
    the def2 ECPs: they have no functions for the core, and with an all-electron basis the fitted Coulomb
    energy collapses (SbH3/x2c-SVPall with 'weigend': 83 Eh below the exact energy). A def2 set named
    explicitly gets the same treatment for those elements."""
    from pyscf.df import addons
    if not isinstance(auxbasis, str):
        return auxbasis
    name = auxbasis.lower()
    if name not in ("auto", "default") + _DEF2_FITS:
        return auxbasis
    light = "def2-universal-jkfit" if name in ("auto", "default") else auxbasis
    ecp = set(getattr(mol, "_ecp", {}) or {})
    elements = sorted({mol.atom_symbol(i) for i in range(mol.natm)})
    from pyscf.data.elements import charge as _z
    heavy = [e for e in elements if _z(e) > 36 and e not in ecp]
    if not heavy:
        return light
    etb = addons.aug_etb(mol, beta=2.0)
    return {e: (etb[e] if e in heavy else light) for e in elements}


def density_fitting(mol, auxbasis: str | dict = "auto", metric_cutoff: float = 1e-12):
    """Coulomb-metric density-fitting vectors L[P, p, q] = sum_Q (U^-1)_PQ (Q|pq) with (P|Q) = U U^T.

    The auxiliary basis is any name or dictionary PySCF understands (e.g. 'weigend', 'def2-universal-jkfit',
    'cc-pvdz-ri'); it is built as a separate molecule and the three-centre integrals are computed by libcint."""
    from pyscf.df import addons
    auxbasis = resolve_auxbasis(mol, auxbasis)
    auxmol = addons.make_auxmol(mol, auxbasis)
    j2c = auxmol.intor("int2c2e")
    j3c = _int3c(mol, auxmol)                    # (p, q, P)
    w, U = np.linalg.eigh(j2c)
    keep = w > metric_cutoff * w.max()
    # J^{-1/2} on the kept eigenspace (eigenvalue cut handles near-linear dependence of the auxiliary set)
    Jm12 = (U[:, keep] / np.sqrt(w[keep])) @ U[:, keep].T
    L = np.einsum("PQ,pqQ->Ppq", Jm12, j3c, optimize=True)
    info = {"method": "density fitting (Coulomb metric)", "auxbasis": auxbasis if isinstance(auxbasis, str) else "custom",
            "n_aux": auxmol.nao_nr(), "n_vectors": int(keep.sum()), "metric_condition": float(w.max() / w[keep].min())}
    return L, info


def _int3c(mol, auxmol):
    from pyscf import gto
    pmol = gto.mole.conc_mol(mol, auxmol)
    nbas = mol.nbas
    return pmol.intor("int3c2e", shls_slice=(0, nbas, 0, nbas, nbas, pmol.nbas))


# ------------------------------------------------------------------------------------------------ uses
def eri_from_vectors(L):
    """Four-index AO integrals (pq|rs) = sum_P L^P_pq L^P_rs (for checks on small systems)."""
    return np.einsum("Ppq,Prs->pqrs", L, L, optimize=True)


def jk(L, dm):
    """Coulomb and exchange matrices from factorized integrals: J_pq = sum_P L^P_pq (L^P . D),
    K_pq = sum_P (L^P D L^P)_pq (real symmetric or complex Hermitian D)."""
    return jk_gemm(L, np.asarray(dm))


def jk_gemm(L, dm):
    """J and K from vectors L (M, n, n) with matrix products only (the same sums as the einsum forms):
    rho_P = vec(L_P) . vec(D^T); J = sum_P rho_P L_P; K = sum_P L_P D L_P = [L D]_(r,Ps) [L]_(Ps,q)."""
    if np.iscomplexobj(dm) and not np.iscomplexobj(L):              # two real products, not a complex copy of L
        jr, kr = jk_gemm(L, np.ascontiguousarray(dm.real))
        ji, ki = jk_gemm(L, np.ascontiguousarray(dm.imag))
        return jr + 1j * ji, kr + 1j * ki
    M, n, _ = L.shape
    Lf = L.reshape(M, n * n)
    rho = Lf @ np.ascontiguousarray(dm.T).reshape(n * n)
    J = (rho @ Lf).reshape(n, n)
    T = np.matmul(L, dm)                                           # (M, n, n): L_P D
    K = np.ascontiguousarray(T.transpose(1, 0, 2)).reshape(n, M * n) @ Lf.reshape(M * n, n)
    return J, K


def spinor_mo_vectors(L, C):
    """Generalized spin-orbital vectors L^P_ij = Ca^+ L^P Ca + Cb^+ L^P Cb for C of shape (2 nao, nmo)."""
    nao = L.shape[1]
    Ca, Cb = C[:nao], C[nao:]
    return (np.einsum("pi,Ppq,qj->Pij", Ca.conj(), L, Ca, optimize=True)
            + np.einsum("pi,Ppq,qj->Pij", Cb.conj(), L, Cb, optimize=True))


def spinor_mo_eri(L, C):
    """(ij|kl) in chemists' notation for generalized spinors, from factorized AO integrals."""
    B = spinor_mo_vectors(L, C)
    return np.einsum("Pij,Pkl->ijkl", B, B, optimize=True)


# ------------------------------------------------------------------------------------------------ 4c spinor Cholesky
def spinor_cholesky(mol, tau: float = 1e-8, c=None, small=True):
    """Pivoted Cholesky decomposition of the four-component Dirac-Coulomb integrals in the j-adapted spinor basis.

    The pair space contains the large-large pairs (chi^L_p, chi^L_q) and, with small=True, the small-small pairs
    of the RKB functions (sigma.p chi_p, sigma.p chi_q)/(2c). With rho_pq = phi_p^+ phi_q the matrix
    M_(pq),(rs) = int rho_pq^* rho_rs / r12 = (qp|rs) is Hermitian positive semidefinite (Coulomb metric of the
    charge distributions), so M ~= sum_P v_P v_P^+ with every residual element bounded by tau. The classes
    (LL|LL), (SS|LL), (LL|SS), (SS|SS) are the libcint spinor integrals int2e_spinor, int2e_spsp1_spinor and
    int2e_spsp1spsp2_spinor scaled by (1/2c)^2 per small-component pair, as in pyscf.scf.dhf.

    Returns (V, info) with V of shape (M, ncls, n2c, n2c): V[P, X, p, q] the vector element of pair (p, q) of
    class X (0 = LL, 1 = SS)."""
    import itertools
    if c is None:
        from pyscf import lib
        c = lib.param.LIGHT_SPEED
    n2c = int(mol.nao_2c())
    loc = mol.ao_loc_2c()
    nb = mol.nbas
    classes = (0, 1) if small else (0,)
    fac = {0: 1.0, 1: (0.5 / c) ** 2}
    shell_of = np.repeat(np.arange(nb), np.diff(loc))

    def block(X, Y, sl):
        """(qp|rs) tensor T[q, p, r, s] (shell slice sl) of class pair (X: electron 1, Y: electron 2)."""
        if X == 0 and Y == 0:
            T = mol.intor("int2e_spinor", shls_slice=sl)
        elif X == 1 and Y == 0:
            T = mol.intor("int2e_spsp1_spinor", shls_slice=sl)
        elif X == 0 and Y == 1:
            s2 = sl[4:] + sl[:4]
            T = mol.intor("int2e_spsp1_spinor", shls_slice=s2).transpose(2, 3, 0, 1)
        else:
            T = mol.intor("int2e_spsp1spsp2_spinor", shls_slice=sl)
        return T * fac[X] * fac[Y]

    ncls = len(classes)
    D = np.zeros((ncls, n2c, n2c))
    for X in classes:
        for I, J in itertools.product(range(nb), range(nb)):
            T = block(X, X, (J, J + 1, I, I + 1, I, I + 1, J, J + 1))       # [q, p, p', q']
            ni, nj = loc[I + 1] - loc[I], loc[J + 1] - loc[J]
            for a in range(ni):
                for b in range(nj):
                    D[X, loc[I] + a, loc[J] + b] = T[b, a, a, b].real
    D0 = float(D.max())
    vecs, batches, cache = [], 0, {}
    Df = D.reshape(-1)
    while True:
        J = int(np.argmax(Df))
        dJ = float(Df[J])
        if dJ < tau:
            break
        Y, r, s = np.unravel_index(J, D.shape)
        key = (Y, shell_of[r], shell_of[s])
        if key not in cache:
            cache.clear()
            R, S = key[1], key[2]
            cols = np.zeros((ncls, n2c, n2c, loc[R + 1] - loc[R], loc[S + 1] - loc[S]), complex)
            for X in classes:
                T = block(X, Y, (0, nb, 0, nb, R, R + 1, S, S + 1))       # [q, p, r, s]
                cols[X] = T.transpose(1, 0, 2, 3)                          # [p, q, r, s] = (qp|rs)
            cache[key] = cols
            batches += 1
        col = cache[key][:, :, :, r - loc[key[1]], s - loc[key[2]]].reshape(-1).copy()
        for v in vecs:
            col -= v * np.conj(v[J])
        v = col / math.sqrt(dJ)
        vecs.append(v)
        Df = Df - np.abs(v) ** 2
        Df[J] = 0.0
    V = np.array(vecs).reshape(len(vecs), ncls, n2c, n2c)
    info = {"method": "pivoted Cholesky, 4c spinor Dirac-Coulomb", "tau": tau, "n_vectors": len(vecs),
            "n_pairs": int(ncls * n2c * n2c), "initial_max_diagonal": D0,
            "max_residual_diagonal": float(max(Df.max(), 0.0)), "shell_pair_batches": batches,
            "small_component": bool(small)}
    return V, info


def spinor_mo_eri_from_cholesky(V, C1, C2, C3, C4, c=None):
    """(ij|kl) = sum_pqrs C1*_pi C2_qj C3*_rk C4_sl (pq|rs) over 4c spinors in PySCF's [L; S] coefficient
    layout (small-component coefficients relative to sigma.p chi), from spinor_cholesky vectors.

    (pq|rs) = M_(qp),(rs) = sum_P v_P[(q,p)] conj(v_P[(r,s)])."""
    if c is None:
        from pyscf import lib
        c = lib.param.LIGHT_SPEED
    n2c = V.shape[-1]
    ncls = V.shape[1]

    def parts(Cx):
        Cx = np.asarray(Cx, complex)
        out = [Cx[:n2c]]
        if ncls == 2:
            out.append(Cx[n2c:])          # the 1/(2c) of the RKB functions is inside V
        return out
    A, B, Cc, Dd = parts(C1), parts(C2), parts(C3), parts(C4)
    B1 = sum(np.einsum("pi,Pqp,qj->Pij", A[X].conj(), V[:, X], B[X], optimize=True) for X in range(ncls))
    B2 = sum(np.einsum("rk,Prs,sl->Pkl", Cc[X].conj(), V[:, X].conj(), Dd[X], optimize=True) for X in range(ncls))
    return np.einsum("Pij,Pkl->ijkl", B1, B2, optimize=True)
