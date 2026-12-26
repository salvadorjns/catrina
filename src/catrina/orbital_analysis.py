"""Intrinsic atomic orbitals (IAO) and intrinsic bond orbitals (IBO) for CATRINA's own SCF states, real (RHF/RKS)
and complex generalized spinors (GHF/GKS with any two-component Hamiltonian, incl. spin-orbit X2C).

IAO (Knizia, J. Chem. Theory Comput. 9, 4834 (2013)): with the AO basis B1 (overlap S1), a free-atom minimal
basis B2 (MINAO; overlap S2, cross overlap S12), P12 = S1^-1 S12, the depolarized occupied orbitals
C~ = orth(S1^-1 S12 S2^-1 S21 C) and the projectors O = C C^+ S1, O~ = C~ C~^+ S1,

    A = P12 + 2 O O~ P12 - O P12 - O~ P12,     IAOs = Loewdin-orthonormalized columns of A.

For spinors the same formulas hold in the spin-orbital AO basis (block-diagonal S1, S12) with complex C.

IBO: the occupied orbitals are rotated to maximize L = sum_i sum_A (n_A^i)^p (p = 4), with n_A^i the IAO
population of orbital i on atom A. The unitary is optimized on the manifold U = exp(kappa) U0 with the exact
gradient  dL/dkappa_ki = sum_A p [ (n_A^i)^(p-1) - (n_A^k)^(p-1) ] (Q_A)_ik  (Q_A = projected IAO metric of atom
A in the occupied space) by Jacobi-free BFGS steps with line search; complex rotations are allowed for spinors.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg


def _lowdin(C, S):
    M = C.conj().T @ S @ C
    w, U = np.linalg.eigh(M)
    if w.min() < 1e-12 * max(1.0, w.max()):
        raise ValueError("IAO/IBO: the reference minimal basis does not span the occupied orbitals (linear "
                         "dependence); give a fuller minimal basis (--minao ano-rcc-mb)")
    return C @ (U @ np.diag(w ** -0.5) @ U.conj().T)


def _minao(mol, minao="minao"):
    """Reference minimal basis. PySCF's MINAO stops at the valence shells of heavy atoms (Pb: s, p, d only, 17
    functions for PbH4 against 45 occupied orbitals), so atoms beyond Kr take ANO-RCC-MB (all-electron minimal
    basis: Pb 6s5p3d1f) unless a basis is given."""
    from pyscf.lo.iao import reference_mol
    if isinstance(minao, str) and minao.lower() == "minao" and any(z > 36 for z in mol.atom_charges()):
        minao = {mol.atom_pure_symbol(i): ("ano-rcc-mb" if mol.atom_charge(i) > 36 else "minao")
                 for i in range(mol.natm)}
    return reference_mol(mol, minao)


def _spin_block(M, spinor):
    if not spinor:
        return M
    n, m = M.shape
    out = np.zeros((2 * n, 2 * m), dtype=M.dtype)
    out[:n, :m] = M
    out[n:, m:] = M
    return out


def iao(mol, C_occ, minao="minao"):
    """IAO coefficients (columns) in the AO basis of C_occ: n_AO x n_IAO (n_AO doubled for spinors)."""
    from pyscf import gto
    pmol = _minao(mol, minao)
    spinor = C_occ.shape[0] == 2 * mol.nao_nr()
    S1 = _spin_block(mol.intor_symmetric("int1e_ovlp"), spinor)
    S2 = _spin_block(pmol.intor_symmetric("int1e_ovlp"), spinor)
    S12 = _spin_block(gto.mole.intor_cross("int1e_ovlp", mol, pmol), spinor)
    C = np.asarray(C_occ)
    P12 = np.linalg.solve(S1, S12)
    Ct = np.linalg.solve(S1, S12 @ np.linalg.solve(S2, S12.conj().T @ C))
    Ct = _lowdin(Ct, S1)
    O = C @ C.conj().T @ S1
    Ot = Ct @ Ct.conj().T @ S1
    A = P12 + 2 * O @ Ot @ P12 - O @ P12 - Ot @ P12
    return _lowdin(A, S1), pmol, spinor


def _iao_atoms(pmol, spinor):
    lab = np.zeros(pmol.nao_nr(), int)
    loc = pmol.ao_loc_nr()
    for b in range(pmol.nbas):
        lab[loc[b]:loc[b + 1]] = pmol.bas_atom(b)
    return np.concatenate([lab, lab]) if spinor else lab


def iao_charges(mol, C_occ, occ=None, minao="minao"):
    """IAO partial charges Z_A - sum_i n_i |<IAO_A|i>|^2 (occupations 2 for real closed-shell orbitals, 1 for
    spinors unless given)."""
    A, pmol, spinor = iao(mol, C_occ, minao)
    S1 = _spin_block(mol.intor_symmetric("int1e_ovlp"), spinor)
    X = A.conj().T @ S1 @ C_occ                      # IAO coefficients of the occupied orbitals
    occ = (np.ones(C_occ.shape[1]) if spinor else 2 * np.ones(C_occ.shape[1])) if occ is None else np.asarray(occ)
    atoms = _iao_atoms(pmol, spinor)
    pop = np.array([np.sum(occ * np.sum(np.abs(X[atoms == a]) ** 2, axis=0)) for a in range(mol.natm)])
    return mol.atom_charges() - pop


def _jacobi_sweeps(Q0, p, complex_, tol=1e-10, max_sweeps=50):
    """2x2 Jacobi sweeps (Knizia 2013; complex rotations for spinors): for each orbital pair the rotation
    i' = c i + s w k, k' = -s w* i + c k (w = e^{i phi}) maximizing the pair part of the functional is found by a
    grid search refined with a local optimizer. Escapes the saddle points a gradient method started from the
    canonical orbitals may stop at."""
    from scipy.optimize import minimize
    Q = np.array(Q0, dtype=complex)                  # (natm, nocc, nocc)
    nocc = Q.shape[1]
    U = np.eye(nocc, dtype=complex)
    th_grid = np.linspace(0, np.pi, 25, endpoint=False)
    ph_grid = np.linspace(0, 2 * np.pi, 12, endpoint=False) if complex_ else np.zeros(1)

    def pair_value(x, a, b, z):
        th, ph = x[0], (x[1] if complex_ else 0.0)
        c2, s2, sc2 = np.cos(th) ** 2, np.sin(th) ** 2, np.sin(2 * th)
        rz = np.real(np.exp(1j * ph) * z)
        return np.sum((c2 * a + s2 * b + sc2 * rz) ** p + (s2 * a + c2 * b - sc2 * rz) ** p)

    for sweep in range(max_sweeps):
        gain = 0.0
        for i in range(nocc):
            for k in range(i + 1, nocc):
                a, b, z = np.real(Q[:, i, i]), np.real(Q[:, k, k]), Q[:, i, k]
                f0 = pair_value((0.0, 0.0), a, b, z)
                best = max(((pair_value((t, f), a, b, z), t, f) for t in th_grid for f in ph_grid))
                x0 = [best[1], best[2]] if complex_ else [best[1]]
                res = minimize(lambda x: -pair_value(x, a, b, z), x0, method="Nelder-Mead",
                               options={"xatol": 1e-12, "fatol": 1e-15, "maxiter": 400})
                fbest = -res.fun
                if fbest - f0 <= 1e-14:
                    continue
                th, ph = res.x[0], (res.x[1] if complex_ else 0.0)
                c, sn, w = np.cos(th), np.sin(th), np.exp(1j * ph)
                R = np.eye(nocc, dtype=complex)
                R[i, i], R[k, i], R[i, k], R[k, k] = c, sn * w, -sn * np.conj(w), c
                Rs = R[np.ix_([i, k], [i, k])]
                U[:, [i, k]] = U[:, [i, k]] @ Rs
                Q[:, :, [i, k]] = Q[:, :, [i, k]] @ Rs
                Q[:, [i, k], :] = np.einsum("ji,ajk->aik", Rs.conj(), Q[:, [i, k], :], optimize=True)
                gain += fbest - f0
        if gain < tol:
            break
    return U


def ibo(mol, C_occ, p=4, minao="minao", gtol=1e-9, max_iter=500):
    """Intrinsic bond orbitals: unitary rotation of C_occ maximizing sum_i sum_A (n_A^i)^p."""
    A, pmol, spinor = iao(mol, C_occ, minao)
    S1 = _spin_block(mol.intor_symmetric("int1e_ovlp"), spinor)
    X = A.conj().T @ S1 @ np.asarray(C_occ)          # n_IAO x n_occ, orthonormal columns (span preserved)
    atoms = _iao_atoms(pmol, spinor)
    complex_ = np.iscomplexobj(C_occ)
    Q0 = [X[atoms == a].conj().T @ X[atoms == a] for a in range(mol.natm)]
    nocc = X.shape[1]
    iu = np.triu_indices(nocc, 1)

    def L_and_grad(U):
        L, G = 0.0, np.zeros((nocc, nocc), complex)
        for Q in Q0:
            Qr = U.conj().T @ Q @ U
            q = np.real(np.diag(Qr))
            L += np.sum(q ** p)
            f = p * q ** (p - 1)
            # dL/dkappa for U -> U exp(kappa): sum_i f_i d(Qr_ii) = sum_ik (f_i - f_k) Qr_ik kappa_ki
            G += (f[:, None] - f[None, :]) * Qr
        return L, G

    def pack(G):
        # dL = 2 Re sum_{i<k} G_ik kappa_ki: derivative w.r.t. Re and Im of kappa_ki
        g = G[iu]
        return 2 * (np.concatenate([np.real(g), -np.imag(g)]) if complex_ else np.real(g))

    def unpack(x):
        K = np.zeros((nocc, nocc), complex)
        m = len(iu[0])
        z = x[:m] + (1j * x[m:] if complex_ else 0)
        K[iu[1], iu[0]] = z
        K[iu[0], iu[1]] = -np.conj(z)
        return K

    U = _jacobi_sweeps(Q0, p, complex_)
    L, G = L_and_grad(U)
    if len(iu[0]) == 0:
        # a single occupied orbital (H2, He, Li+...): it is its own intrinsic bond orbital
        C = np.asarray(C_occ) @ (U if complex_ else np.real(U))
        pops = np.array([[np.real((U.conj().T @ Q @ U)[i, i]) for Q in Q0] for i in range(nocc)])
        return C, {"functional": float(L), "iterations": 0, "max_gradient": 0.0, "atomic_populations": pops,
                   "note": "one occupied orbital: no rotation to optimize"}
    hist_s, hist_y = [], []
    it = 0
    for it in range(max_iter):
        g = pack(G)
        # ascent direction (L-BFGS on -L)
        q = -g.copy()
        al = []
        for s_, y_ in reversed(list(zip(hist_s, hist_y))):
            rho = 1.0 / float(y_ @ s_)
            a = rho * float(s_ @ q); al.append((a, rho, s_, y_)); q -= a * y_
        r = q * 0.25
        for a, rho, s_, y_ in reversed(al):
            b = rho * float(y_ @ r); r += s_ * (a - b)
        step = -r
        if float(step @ g) <= 0:
            step = g * 0.25
            hist_s, hist_y = [], []
        lam = 1.0
        while True:
            U2 = U @ scipy.linalg.expm(unpack(lam * step))
            L2, G2 = L_and_grad(U2)
            if L2 >= L - 1e-14 or lam < 1e-6:
                break
            lam *= 0.5
        s_vec = lam * step
        y_vec = -(pack(G2) - g)
        if float(y_vec @ s_vec) > 1e-14:
            hist_s.append(s_vec); hist_y.append(y_vec)
            hist_s, hist_y = hist_s[-20:], hist_y[-20:]
        U, L, G = U2, L2, G2
        if np.max(np.abs(pack(G))) < gtol:
            break
    C = np.asarray(C_occ) @ (U if complex_ else np.real(U))
    pops = np.array([[np.real((U.conj().T @ Q @ U)[i, i]) for Q in Q0] for i in range(nocc)])
    gmax = float(np.max(np.abs(pack(G))))
    return C, {"functional": float(L), "iterations": it + 1, "max_gradient": gmax, "gradient_tolerance": gtol,
               "converged": bool(gmax < gtol), "atomic_populations": pops}
